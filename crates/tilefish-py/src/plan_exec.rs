//! Single-FFI-call plan executor (`NativePlanExecutor`) operating on a caller-owned arena.
//!
//! Keeps Python's `_Arena` lifecycle and `_ordered` synchronization intact while executing
//! external-tensor extraction, bucket matching, shape/alias/step precondition validation,
//! device-scalar staging, and step enqueueing inside one Rust call.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use tilefish::cudarc::driver::sys::{self, CUevent, CUevent_flags, CUstream};
use tilefish::{
    Access, Arch, BufferRole, Conv, DType, DevicePtr, Error, Gemm, Kernel, LaunchPlan, PreconditionKind, ShapeDim,
    StepKind, TensorArg, ZERO_KERNEL_MAX_BYTES, ZeroKernels,
};

use crate::context::{Ctx, KeepCurrent, NativeContext, ScopedCurrent, require_driver};
use crate::error::{runtime_err, to_py_err, type_err};
use crate::plan::NativeLaunchPlan;
use crate::tensor::{OwnedTensor, ShapeBuf, check_not_neg_or_conj, lookup_torch_dtype, parse_dtype};

struct ExecBuffer {
    name: String,
    role: BufferRole,
    dtype: DType,
    rank: usize,
    static_dims: Vec<Option<usize>>,
    arena_offset: Option<u64>,
    carried_offset: Option<u64>,
}

struct ExecDevScalar {
    name: String,
    offset: u64,
    dtype: DType,
}

struct BucketMeta {
    values: Vec<(String, u64)>,
    dim_vals: Vec<u64>,
    shapes: Vec<Vec<usize>>,
    region_bytes: Vec<u64>,
}

#[derive(Clone)]
enum ExecStepOp {
    Kernel(Kernel),
    Gemm(Gemm),
    Conv(Conv),
    Copy,
    Memset(Option<Arc<ZeroKernels>>),
}

struct ExecArg {
    buffer: usize,
    shape: Vec<usize>,
    view: Option<(Vec<usize>, usize)>,
    dtype: DType,
    access: Access,
}

struct ExecStep {
    stem: String,
    op: ExecStepOp,
    args: Vec<ExecArg>,
    workspace: Option<(usize, [usize; 1])>,
    given: Vec<(String, i64)>,
}

struct ExecBucket {
    steps: Vec<ExecStep>,
}

enum PreparedDevScalar {
    Device { dst: u64, src: u64, bytes: usize },
    Host { dst: u64, data: [u8; 8], len: usize },
}

/// Pinned host ring buffer for async H2D device-scalar copies (mirrors `tilefish`'s staging ring).
struct PinnedStaging {
    ptr: *mut u8,
    events: Vec<CUevent>,
    next: usize,
    ctx: Arc<Ctx>,
}

// SAFETY: accessed only under `NativePlanExecutor.staging` mutex; memory and events belong to `ctx`.
unsafe impl Send for PinnedStaging {}

impl PinnedStaging {
    const SLOTS: usize = 256;
    const SLOT_BYTES: usize = 8;

    fn new(ctx: Arc<Ctx>) -> std::result::Result<Self, Error> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer and `ctx` is current on the calling thread.
        unsafe { sys::cuMemHostAlloc(&mut raw, Self::SLOTS * Self::SLOT_BYTES, 0) }
            .result()
            .map_err(|source| Error::Driver { call: "cuMemHostAlloc", source })?;
        Ok(Self { ptr: raw.cast::<u8>(), events: vec![std::ptr::null_mut(); Self::SLOTS], next: 0, ctx })
    }

    fn copy_host(&mut self, stream: CUstream, dst: u64, data: &[u8; 8], len: usize) -> std::result::Result<(), Error> {
        let slot = self.next;
        self.next = (self.next + 1) % Self::SLOTS;
        let ev = self.events[slot];
        if !ev.is_null() {
            // SAFETY: `ev` is a live CUevent recorded on an earlier copy from this slot.
            unsafe { sys::cuEventSynchronize(ev) }
                .result()
                .map_err(|source| Error::Driver { call: "cuEventSynchronize", source })?;
        }
        // SAFETY: `slot < SLOTS`, `len <= SLOT_BYTES`, and any prior copy from `slot` has completed.
        let slot_ptr = unsafe { self.ptr.add(slot * Self::SLOT_BYTES) };
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), slot_ptr, len) };
        // SAFETY: `slot_ptr` is pinned host memory of at least `len` bytes; `dst` is inside the caller's arena.
        unsafe { sys::cuMemcpyHtoDAsync_v2(dst, slot_ptr.cast::<c_void>(), len, stream) }
            .result()
            .map_err(|source| Error::Driver { call: "cuMemcpyHtoDAsync", source })?;
        let ev = if ev.is_null() {
            let mut new_ev: CUevent = std::ptr::null_mut();
            // SAFETY: valid out-pointer with context current.
            unsafe { sys::cuEventCreate(&mut new_ev, CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) }
                .result()
                .map_err(|source| Error::Driver { call: "cuEventCreate", source })?;
            self.events[slot] = new_ev;
            new_ev
        } else {
            ev
        };
        // SAFETY: `ev` and `stream` are valid handles in `self.ctx`.
        unsafe { sys::cuEventRecord(ev, stream) }
            .result()
            .map_err(|source| Error::Driver { call: "cuEventRecord", source })?;
        Ok(())
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        let _ = self.ctx.ctx.bind_to_thread();
        for ev in &self.events {
            if !ev.is_null() {
                // SAFETY: destroys each CUevent created by this ring.
                let _ = unsafe { sys::cuEventDestroy_v2(*ev) };
            }
        }
        if !self.ptr.is_null() {
            // SAFETY: frees pinned host memory allocated via `cuMemHostAlloc`.
            let _ = unsafe { sys::cuMemFreeHost(self.ptr.cast::<c_void>()) };
        }
    }
}

fn is_dense(shape: &[usize], strides: &[usize]) -> bool {
    if shape.contains(&0) {
        return true;
    }
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().zip(strides.iter()).rev() {
        if dim != 1 {
            if stride != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
    }
    true
}

fn describe_values(values: &[(String, u64)]) -> String {
    let parts: Vec<String> = values.iter().map(|(k, v)| format!("{k}={v}")).collect();
    format!("{{{}}}", parts.join(", "))
}

fn step_err(e: Error, what: &str) -> Error {
    match e {
        Error::Precondition { kind, arg, message } => {
            Error::Precondition { kind, arg, message: format!("{what}: {message}") }
        }
        Error::Launch(m) => Error::Launch(format!("{what}: {m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{what}: {m}")),
        other => other,
    }
}

fn exec_arg_ptr(a: &ExecArg, bases: &[u64]) -> u64 {
    let off = a.view.as_ref().map_or(0, |(_, offset)| *offset as u64);
    bases[a.buffer] + off * a.dtype.size() as u64
}

fn exec_arg_bytes(a: &ExecArg) -> usize {
    a.shape.iter().product::<usize>() * a.dtype.size()
}

/// Executes a verified `LaunchPlan` on a caller-owned arena (such as Python's `_Arena`) in a
/// single PyO3 call: extracts externals, selects the bucket, checks every external and step
/// precondition fail-closed, stages device scalars, and enqueues all steps on the raw stream.
#[pyclass(name = "NativePlanExecutor", module = "tilefish._native", frozen)]
pub(crate) struct NativePlanExecutor {
    ctx: Arc<Ctx>,
    plan: LaunchPlan,
    device: i32,
    graph: String,
    shared: bool,
    external_bufs: Vec<usize>,
    n_param_exts: usize,
    buffers: Vec<ExecBuffer>,
    devscalar_bufs: Vec<ExecDevScalar>,
    bucket_meta: Vec<BucketMeta>,
    buckets: Box<[OnceLock<ExecBucket>]>,
    dim_names: Vec<String>,
    dim_allowed: Vec<Vec<u64>>,
    dim_extractors: Option<Vec<(usize, usize)>>,
    staging: Mutex<Option<PinnedStaging>>,
}

impl NativePlanExecutor {
    fn extract_externals(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        expected_len: usize,
    ) -> PyResult<Vec<OwnedTensor>> {
        if let Ok(tup) = obj.downcast::<PyTuple>() {
            if tup.len() != expected_len {
                return Err(runtime_err(py, format!("expected {expected_len} external tensor(s), got {}", tup.len())));
            }
            let mut out = Vec::with_capacity(expected_len);
            for (ext_idx, item) in tup.iter().enumerate() {
                match OwnedTensor::from_py(py, &item, Access::InOut) {
                    Ok(t) => out.push(t),
                    Err(err) => return Err(self.classify_extract_err(py, ext_idx, &item, err)),
                }
            }
            return Ok(out);
        }
        if let Ok(list) = obj.downcast::<PyList>() {
            if list.len() != expected_len {
                return Err(runtime_err(py, format!("expected {expected_len} external tensor(s), got {}", list.len())));
            }
            let mut out = Vec::with_capacity(expected_len);
            for (ext_idx, item) in list.iter().enumerate() {
                match OwnedTensor::from_py(py, &item, Access::InOut) {
                    Ok(t) => out.push(t),
                    Err(err) => return Err(self.classify_extract_err(py, ext_idx, &item, err)),
                }
            }
            return Ok(out);
        }
        let mut out = Vec::with_capacity(expected_len);
        for (ext_idx, item_res) in obj.try_iter()?.enumerate() {
            let item = item_res?;
            if ext_idx >= expected_len {
                return Err(runtime_err(py, format!("expected {expected_len} external tensor(s), got more")));
            }
            match OwnedTensor::from_py(py, &item, Access::InOut) {
                Ok(t) => out.push(t),
                Err(err) => return Err(self.classify_extract_err(py, ext_idx, &item, err)),
            }
        }
        if out.len() != expected_len {
            return Err(runtime_err(py, format!("expected {expected_len} external tensor(s), got {}", out.len())));
        }
        Ok(out)
    }

    /// Cold error path: aligns non-CUDA device and unsupported-dtype extraction failures with
    /// Python's `TilefishPreconditionError` kinds while leaving `TilefishTypeError` untouched.
    fn classify_extract_err(&self, py: Python<'_>, ext_idx: usize, item: &Bound<'_, PyAny>, err: PyErr) -> PyErr {
        let is_runtime = err
            .get_type(py)
            .name()
            .ok()
            .and_then(|s| s.to_cow().ok().map(|c| c == "TilefishRuntimeError"))
            .unwrap_or(false);
        if !is_runtime {
            return err;
        }
        let buf = &self.buffers[self.external_bufs[ext_idx]];
        let is_output = ext_idx >= self.n_param_exts;
        if let Ok(dtype_obj) = item.getattr(intern!(py, "dtype")) {
            let parsed = lookup_torch_dtype(py, &dtype_obj).or_else(|| {
                let s = dtype_obj.str().ok()?;
                let cow = s.to_cow().ok()?;
                parse_dtype(py, &cow).ok()
            });
            if parsed != Some(buf.dtype) {
                let got = dtype_obj.str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|_| "?".to_owned());
                return to_py_err(
                    py,
                    Error::Precondition {
                        kind: if is_output { PreconditionKind::Shape } else { PreconditionKind::Dtype },
                        arg: Some(buf.name.clone()),
                        message: format!(
                            "argument '{}' has dtype {got}, but the signature requires {}",
                            buf.name,
                            buf.dtype.name()
                        ),
                    },
                );
            }
        }
        if let Ok(is_cuda_obj) = item.getattr(intern!(py, "is_cuda"))
            && let Ok(false) = is_cuda_obj.extract::<bool>()
        {
            let dev_str = item
                .getattr(intern!(py, "device"))
                .and_then(|d| d.str())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "non-CUDA".to_owned());
            return to_py_err(
                py,
                Error::Precondition {
                    kind: PreconditionKind::Device,
                    arg: Some(buf.name.clone()),
                    message: format!(
                        "the external '{}' is on {dev_str}, but the plan runs on device {}",
                        buf.name, self.device
                    ),
                },
            );
        }
        err
    }

    fn shape_mismatch_err(&self, py: Python<'_>, ext_idx: usize, actual: &[usize], want: &[usize]) -> PyErr {
        let buf = &self.buffers[self.external_bufs[ext_idx]];
        if ext_idx < self.n_param_exts {
            for (axis, (&a, &st)) in actual.iter().zip(&buf.static_dims).enumerate() {
                if let Some(expected) = st
                    && a != expected
                {
                    return to_py_err(
                        py,
                        Error::Precondition {
                            kind: PreconditionKind::StaticSize,
                            arg: Some(buf.name.clone()),
                            message: format!(
                                "{}: argument '{}': dimension {axis} is {a}, but the plan has {expected}",
                                self.graph, buf.name
                            ),
                        },
                    );
                }
            }
        }
        to_py_err(
            py,
            Error::Precondition {
                kind: PreconditionKind::Shape,
                arg: Some(buf.name.clone()),
                message: format!("argument '{}' has shape {actual:?}, but the plan has {want:?}", buf.name),
            },
        )
    }

    fn validate_external_basics(&self, py: Python<'_>, owned: &[OwnedTensor], count: usize) -> PyResult<()> {
        for (ext_idx, t) in owned.iter().take(count).enumerate() {
            let buf = &self.buffers[self.external_bufs[ext_idx]];
            let is_output = ext_idx >= self.n_param_exts;
            if t.dtype != buf.dtype {
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: if is_output { PreconditionKind::Shape } else { PreconditionKind::Dtype },
                        arg: Some(buf.name.clone()),
                        message: format!(
                            "argument '{}' has dtype {}, but the signature requires {}",
                            buf.name,
                            t.dtype.name(),
                            buf.dtype.name()
                        ),
                    },
                ));
            }
            let shape = t.shape.as_slice();
            if shape.len() != buf.rank {
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: if is_output { PreconditionKind::Shape } else { PreconditionKind::Rank },
                        arg: Some(buf.name.clone()),
                        message: format!(
                            "argument '{}' has rank {} (shape {shape:?}), but the plan has rank {}",
                            buf.name,
                            shape.len(),
                            buf.rank
                        ),
                    },
                ));
            }
            if shape.contains(&0) {
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: PreconditionKind::Shape,
                        arg: Some(buf.name.clone()),
                        message: format!(
                            "argument '{}' is empty (shape {shape:?}); a binary needs every dimension to be at least 1",
                            buf.name
                        ),
                    },
                ));
            }
            if let Some(strides) = t.strides.as_deref()
                && !is_dense(shape, strides)
            {
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: if is_output { PreconditionKind::Shape } else { PreconditionKind::Contiguous },
                        arg: Some(buf.name.clone()),
                        message: format!(
                            "argument '{}' is not contiguous (shape {shape:?}, strides {strides:?}): a tensor of a plan is dense and row-major",
                            buf.name
                        ),
                    },
                ));
            }
            if t.device != self.device {
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: PreconditionKind::Device,
                        arg: Some(buf.name.clone()),
                        message: format!(
                            "the external '{}' is on device {}, but the plan runs on device {}",
                            buf.name, t.device, self.device
                        ),
                    },
                ));
            }
        }
        Ok(())
    }

    fn check_static_dims(&self, py: Python<'_>, owned: &[OwnedTensor], count: usize) -> PyResult<()> {
        for (ext_idx, t) in owned.iter().take(count).enumerate() {
            let buf = &self.buffers[self.external_bufs[ext_idx]];
            for (axis, (&actual, &want)) in t.shape.as_slice().iter().zip(&buf.static_dims).enumerate() {
                if let Some(expected) = want
                    && actual != expected
                {
                    return Err(to_py_err(
                        py,
                        Error::Precondition {
                            kind: PreconditionKind::StaticSize,
                            arg: Some(buf.name.clone()),
                            message: format!(
                                "{}: argument '{}': dimension {axis} is {actual}, but the signature requires {expected}",
                                self.graph, buf.name
                            ),
                        },
                    ));
                }
            }
        }
        Ok(())
    }

    fn match_bucket_index(&self, py: Python<'_>, owned: &[OwnedTensor]) -> PyResult<usize> {
        if self.bucket_meta.len() == 1 {
            // Still verify static dims and bucket-dim values against the single bucket.
            self.check_static_dims(py, owned, self.n_param_exts)?;
            if let Some(extractors) = &self.dim_extractors {
                let meta = &self.bucket_meta[0];
                for (di, &(ext_pos, axis)) in extractors.iter().enumerate() {
                    let actual = owned[ext_pos].shape.as_slice()[axis] as u64;
                    if actual != meta.dim_vals[di] {
                        return Err(to_py_err(
                            py,
                            Error::Precondition {
                                kind: PreconditionKind::Bucket,
                                arg: Some(self.dim_names[di].clone()),
                                message: format!(
                                    "dimension {} is {actual}, which is not one of the buckets {:?} of the plan of graph '{}'",
                                    self.dim_names[di], self.dim_allowed[di], self.graph
                                ),
                            },
                        ));
                    }
                }
            }
            return Ok(0);
        }

        if let Some(extractors) = &self.dim_extractors {
            let mut vals = [0u64; 16];
            let ndims = extractors.len();
            if ndims <= vals.len() {
                for (di, &(ext_pos, axis)) in extractors.iter().enumerate() {
                    vals[di] = owned[ext_pos].shape.as_slice()[axis] as u64;
                }
                let slice = &vals[..ndims];
                if let Some(bi) = self.bucket_meta.iter().position(|m| m.dim_vals.as_slice() == slice) {
                    return Ok(bi);
                }
                // Check static sizes first so static mismatches report `static_size` rather than `bucket`.
                self.check_static_dims(py, owned, self.n_param_exts)?;
                for (di, &val) in slice.iter().enumerate() {
                    if !self.dim_allowed[di].contains(&val) {
                        return Err(to_py_err(
                            py,
                            Error::Precondition {
                                kind: PreconditionKind::Bucket,
                                arg: Some(self.dim_names[di].clone()),
                                message: format!(
                                    "dimension {} is {val}, which is not one of the buckets {:?} of the plan of graph '{}'",
                                    self.dim_names[di], self.dim_allowed[di], self.graph
                                ),
                            },
                        ));
                    }
                }
                let combo: Vec<String> = self.dim_names.iter().zip(slice).map(|(n, v)| format!("{n}: {v}")).collect();
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: PreconditionKind::Bucket,
                        arg: self.dim_names.first().cloned(),
                        message: format!(
                            "the combination {{{}}} is not one of the buckets of the plan of graph '{}'",
                            combo.join(", "),
                            self.graph
                        ),
                    },
                ));
            }
        }

        // Compound dim expressions fallback: match parameter shapes directly against every bucket.
        self.check_static_dims(py, owned, self.n_param_exts)?;
        for (bi, meta) in self.bucket_meta.iter().enumerate() {
            let all_match = (0..self.n_param_exts)
                .all(|ext_idx| owned[ext_idx].shape.as_slice() == meta.shapes[self.external_bufs[ext_idx]].as_slice());
            if all_match {
                return Ok(bi);
            }
        }
        Err(to_py_err(
            py,
            Error::Precondition {
                kind: PreconditionKind::Bucket,
                arg: self.dim_names.first().cloned(),
                message: format!(
                    "the tensor shapes do not match any of the buckets of the plan of graph '{}'",
                    self.graph
                ),
            },
        ))
    }

    fn verify_external_shapes_and_aliasing(
        &self,
        py: Python<'_>,
        owned: &[OwnedTensor],
        meta: &BucketMeta,
        arena_ptr: u64,
        arena_nbytes: u64,
    ) -> PyResult<Vec<u64>> {
        let mut bases = vec![0u64; self.buffers.len()];
        for (bi, buf) in self.buffers.iter().enumerate() {
            if let Some(off) = buf.carried_offset {
                bases[bi] = arena_ptr + off;
            } else if let Some(off) = buf.arena_offset {
                bases[bi] = arena_ptr + off;
            }
        }

        let arena_lo = u128::from(arena_ptr);
        let arena_hi = arena_lo + u128::from(arena_nbytes);
        let mut ranges: Vec<(usize, bool, u128, u128)> = Vec::with_capacity(owned.len());

        for (ext_idx, t) in owned.iter().enumerate() {
            let bi = self.external_bufs[ext_idx];
            let buf = &self.buffers[bi];
            let want = meta.shapes[bi].as_slice();
            let actual = t.shape.as_slice();
            if actual != want {
                return Err(self.shape_mismatch_err(py, ext_idx, actual, want));
            }
            let nbytes = meta.region_bytes[bi];
            let byte_off = (t.offset as u64).checked_mul(t.dtype.size() as u64);
            let elem_ptr = byte_off
                .and_then(|o| t.addr.checked_add(o))
                .ok_or_else(|| runtime_err(py, format!("argument '{}' storage offset overflows address", buf.name)))?;
            if byte_off.and_then(|o| o.checked_add(nbytes)).is_none_or(|end| end > t.len_bytes) {
                return Err(type_err(
                    py,
                    format!(
                        "argument '{}' reaches past the end of its storage ({} bytes): the storage was resized under it",
                        buf.name, t.len_bytes
                    ),
                ));
            }
            let lo = u128::from(elem_ptr);
            let hi = lo + u128::from(nbytes);
            if arena_nbytes > 0 && lo < arena_hi && arena_lo < hi {
                let shared_note = if self.shared {
                    " (the arena is shared with other plans, which write all of its bytes: a value that outlives a run is a returned value, in a tensor of the caller, or a carried buffer of the arena)"
                } else {
                    ""
                };
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: PreconditionKind::Alias,
                        arg: Some(buf.name.clone()),
                        message: format!(
                            "'{}' overlaps the arena of the plan (the memory the plan keeps its intermediates, device scalars and workspace in): a tensor of the caller must not be in it{shared_note}",
                            buf.name
                        ),
                    },
                ));
            }
            let writable = buf.role.is_writable();
            for &(other_bi, other_writable, olo, ohi) in &ranges {
                if (writable || other_writable) && lo < ohi && olo < hi {
                    let (w_name, o_name) = if writable {
                        (&buf.name, &self.buffers[other_bi].name)
                    } else {
                        (&self.buffers[other_bi].name, &buf.name)
                    };
                    return Err(to_py_err(
                        py,
                        Error::Precondition {
                            kind: PreconditionKind::Alias,
                            arg: Some(w_name.clone()),
                            message: format!(
                                "'{w_name}' is written by the plan but overlaps '{o_name}': the tensors of a plan must not alias when one of them is written"
                            ),
                        },
                    ));
                }
            }
            ranges.push((bi, writable, lo, hi));
            bases[bi] = elem_ptr;
        }
        Ok(bases)
    }

    fn prepare_devscalars(
        &self,
        py: Python<'_>,
        devscalars: Option<&Bound<'_, PyAny>>,
        arena_ptr: u64,
        capturing: bool,
    ) -> PyResult<Vec<PreparedDevScalar>> {
        if self.devscalar_bufs.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ds_obj) = devscalars else {
            return Err(runtime_err(
                py,
                format!("plan of graph '{}' requires {} device scalar(s)", self.graph, self.devscalar_bufs.len()),
            ));
        };
        let items: Vec<Bound<'_, PyAny>> = if let Ok(tup) = ds_obj.downcast::<PyTuple>() {
            tup.iter().collect()
        } else if let Ok(list) = ds_obj.downcast::<PyList>() {
            list.iter().collect()
        } else {
            ds_obj.try_iter()?.collect::<PyResult<Vec<_>>>()?
        };
        if items.len() != self.devscalar_bufs.len() {
            return Err(runtime_err(
                py,
                format!("expected {} device scalar(s), got {}", self.devscalar_bufs.len(), items.len()),
            ));
        }

        let mut prepared = Vec::with_capacity(items.len());
        for (ds, val) in self.devscalar_bufs.iter().zip(items.iter()) {
            let dst = arena_ptr + ds.offset;
            if val.is_instance_of::<PyBool>() {
                return Err(type_err(py, format!("device scalar '{}' cannot be a bool", ds.name)));
            }
            if val.is_instance_of::<PyInt>() || val.is_instance_of::<PyFloat>() {
                if capturing {
                    return Err(runtime_err(
                        py,
                        format!(
                            "the device scalar '{}' was passed as a host value (an int, a number or a CPU tensor), which is written by a host copy that cannot be captured in a CUDA graph",
                            ds.name
                        ),
                    ));
                }
                let (data, len) = encode_host_scalar(py, &ds.name, ds.dtype, val)?;
                prepared.push(PreparedDevScalar::Host { dst, data, len });
                continue;
            }
            // Tensor-like device scalar (CPU or CUDA, shape () or (1,))
            check_not_neg_or_conj(py, val)?;
            let dtype_obj = val.getattr(intern!(py, "dtype")).map_err(|_| {
                type_err(py, format!("device scalar '{}' must be a number or tensor, got {}", ds.name, val.get_type()))
            })?;
            let actual_dt = match lookup_torch_dtype(py, &dtype_obj) {
                Some(dt) => dt,
                None => parse_dtype(py, &dtype_obj.str()?.to_cow()?)?,
            };
            if actual_dt != ds.dtype {
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: PreconditionKind::Dtype,
                        arg: Some(ds.name.clone()),
                        message: format!(
                            "argument '{}' has dtype {}, but the signature requires {}",
                            ds.name,
                            actual_dt.name(),
                            ds.dtype.name()
                        ),
                    },
                ));
            }
            let shape = ShapeBuf::from_py(&val.getattr(intern!(py, "shape"))?)?;
            let sl = shape.as_slice();
            if !sl.is_empty() && sl != [1usize] {
                return Err(to_py_err(
                    py,
                    Error::Precondition {
                        kind: PreconditionKind::Shape,
                        arg: Some(ds.name.clone()),
                        message: format!(
                            "argument '{}' has shape {sl:?}, but a device scalar requires shape [] or [1]",
                            ds.name
                        ),
                    },
                ));
            }
            let ptr: u64 = val.call_method0(intern!(py, "data_ptr"))?.extract()?;
            if ptr == 0 {
                return Err(type_err(py, format!("device scalar '{}' has data pointer 0", ds.name)));
            }
            let storage_offset: isize = val.call_method0(intern!(py, "storage_offset"))?.extract()?;
            if storage_offset < 0 {
                return Err(runtime_err(py, "negative storage_offset is not supported"));
            }
            let storage = val.call_method0(intern!(py, "untyped_storage"))?;
            let storage_nbytes: u64 = storage.call_method0(intern!(py, "nbytes"))?.extract()?;
            let reached = (storage_offset as u128).checked_add(1).and_then(|e| e.checked_mul(ds.dtype.size() as u128));
            if reached.is_none_or(|r| r > u128::from(storage_nbytes)) {
                return Err(type_err(
                    py,
                    format!(
                        "device scalar '{}' reaches past the end of its storage ({storage_nbytes} bytes): the storage was resized under it",
                        ds.name
                    ),
                ));
            }
            let is_cuda: bool = val.getattr(intern!(py, "is_cuda"))?.extract()?;
            if is_cuda {
                let dev: i32 = val.call_method0(intern!(py, "get_device"))?.extract()?;
                if dev != self.device {
                    return Err(to_py_err(
                        py,
                        Error::Precondition {
                            kind: PreconditionKind::Device,
                            arg: Some(ds.name.clone()),
                            message: format!(
                                "the device scalar '{}' is on device {dev}, but the plan runs on device {}",
                                ds.name, self.device
                            ),
                        },
                    ));
                }
                prepared.push(PreparedDevScalar::Device { dst, src: ptr, bytes: ds.dtype.size() });
            } else {
                let dev_type_obj = val.getattr(intern!(py, "device"))?.getattr(intern!(py, "type"))?;
                let dev_type = dev_type_obj.downcast::<PyString>()?.to_cow()?;
                if dev_type != "cpu" {
                    return Err(to_py_err(
                        py,
                        Error::Precondition {
                            kind: PreconditionKind::Device,
                            arg: Some(ds.name.clone()),
                            message: format!("the device scalar '{}' is on {dev_type}, expected cpu or cuda", ds.name),
                        },
                    ));
                }
                if capturing {
                    return Err(runtime_err(
                        py,
                        format!(
                            "the device scalar '{}' was passed as a host value (an int, a number or a CPU tensor), which is written by a host copy that cannot be captured in a CUDA graph",
                            ds.name
                        ),
                    ));
                }
                let len = ds.dtype.size();
                let mut data = [0u8; 8];
                // SAFETY: `val` is a live 1-element CPU tensor of `len <= 8` bytes at `ptr`.
                unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, data.as_mut_ptr(), len) };
                prepared.push(PreparedDevScalar::Host { dst, data, len });
            }
        }
        Ok(prepared)
    }

    fn build_step_args<'a>(
        &self,
        step: &'a ExecStep,
        bases: &[u64],
        meta: &BucketMeta,
        what: &str,
    ) -> std::result::Result<Vec<TensorArg<'a>>, Error> {
        let mut args = Vec::with_capacity(step.args.len() + usize::from(step.workspace.is_some()));
        for a in &step.args {
            // SAFETY: caller guarantees external tensors and arena remain live for the duration of the launch.
            let region = unsafe { DevicePtr::from_raw(bases[a.buffer], meta.region_bytes[a.buffer], self.device) };
            let arg = match &a.view {
                Some((strides, offset)) => {
                    TensorArg::new_strided(region, &a.shape, strides, *offset, a.dtype, a.access)
                }
                None => TensorArg::new(region, &a.shape, a.dtype, a.access),
            };
            args.push(arg.map_err(|e| step_err(e, what))?);
        }
        if let Some((w, ref shape)) = step.workspace {
            // SAFETY: workspace lives in the caller's live arena.
            let region = unsafe { DevicePtr::from_raw(bases[w], meta.region_bytes[w], self.device) };
            args.push(TensorArg::new(region, shape, DType::U8, Access::InOut).map_err(|e| step_err(e, what))?);
        }
        Ok(args)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_and_enqueue_bucket(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        bucket_idx: usize,
        exec_bucket: &ExecBucket,
        bases: &[u64],
        devscalars: &[PreparedDevScalar],
        before_enqueue: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let meta = &self.bucket_meta[bucket_idx];
        let mut all_step_args: Vec<Vec<TensorArg<'_>>> = Vec::with_capacity(exec_bucket.steps.len());
        let needs_precheck = exec_bucket.steps.len() > 1 || !devscalars.is_empty() || before_enqueue.is_some();

        // Phase 1: build every step's TensorArgs and verify all preconditions fail-closed before any launch.
        for (si, step) in exec_bucket.steps.iter().enumerate() {
            let what = || format!("step #{si} ({}) at {}", step.stem, describe_values(&meta.values));
            let args = self.build_step_args(step, bases, meta, &what()).map_err(|e| to_py_err(py, e))?;
            if needs_precheck {
                match &step.op {
                    ExecStepOp::Kernel(k) => {
                        let given_refs: Vec<(&str, i64)> = step.given.iter().map(|(n, v)| (n.as_str(), *v)).collect();
                        k.check_with(&args, &given_refs).map_err(|e| to_py_err(py, step_err(e, &what())))?;
                    }
                    ExecStepOp::Gemm(g) => {
                        g.check(&args).map_err(|e| to_py_err(py, step_err(e, &what())))?;
                    }
                    ExecStepOp::Conv(c) => {
                        c.check(&args).map_err(|e| to_py_err(py, step_err(e, &what())))?;
                    }
                    ExecStepOp::Copy => {
                        let bytes = exec_arg_bytes(&step.args[0]) as u64;
                        let src = exec_arg_ptr(&step.args[0], bases);
                        let dst = exec_arg_ptr(&step.args[1], bases);
                        if src < dst + bytes && dst < src + bytes {
                            return Err(to_py_err(
                                py,
                                Error::Precondition {
                                    kind: PreconditionKind::Alias,
                                    arg: Some("dst".to_owned()),
                                    message: format!("{}: the source and the destination of the copy overlap", what()),
                                },
                            ));
                        }
                    }
                    ExecStepOp::Memset(_) => {}
                }
            }
            all_step_args.push(args);
        }

        // Phase 1.5: all preconditions passed; let the caller run pre-enqueue ordering (e.g. wait_event).
        if let Some(cb) = before_enqueue {
            cb.call0()?;
        }

        // Phase 2: bind context only if needed, copy devscalars, and enqueue all steps in order.
        let _cur = ScopedCurrent::make(py, &self.ctx.ctx)?;
        let raw_stream = stream_ptr as CUstream;

        for ds in devscalars {
            match ds {
                PreparedDevScalar::Device { dst, src, bytes } => {
                    // SAFETY: `src` is a live CUDA devscalar tensor and `dst` is its arena slot; `raw_stream` is valid.
                    unsafe { sys::cuMemcpyDtoDAsync_v2(*dst, *src, *bytes, raw_stream) }
                        .result()
                        .map_err(|source| to_py_err(py, Error::Driver { call: "cuMemcpyDtoDAsync", source }))?;
                }
                PreparedDevScalar::Host { dst, data, len } => {
                    let mut guard = self.staging.lock().map_err(|_| runtime_err(py, "staging lock poisoned"))?;
                    let staging = match guard.as_mut() {
                        Some(s) => s,
                        None => guard.insert(PinnedStaging::new(Arc::clone(&self.ctx)).map_err(|e| to_py_err(py, e))?),
                    };
                    staging.copy_host(raw_stream, *dst, data, *len).map_err(|e| to_py_err(py, e))?;
                }
            }
        }

        for ((si, step), args) in exec_bucket.steps.iter().enumerate().zip(all_step_args.iter()) {
            match &step.op {
                ExecStepOp::Memset(zk) => {
                    let dst = exec_arg_ptr(&step.args[0], bases);
                    let bytes = exec_arg_bytes(&step.args[0]);
                    if bytes > 0 {
                        if let Some(zk) = zk {
                            // SAFETY: `dst..dst+bytes` is a checked dense buffer view inside arena or writable
                            // external, and `raw_stream` is a live stream of `self.ctx` (bound by `_cur`).
                            unsafe { zk.launch_raw(raw_stream, dst, bytes) }
                                .map_err(|e| to_py_err(py, step_err(e, &format!("step #{si} (memset)"))))?;
                        } else {
                            // SAFETY: `dst..dst+bytes` is a checked dense buffer view inside arena or writable external.
                            unsafe { sys::cuMemsetD8Async(dst, 0, bytes, raw_stream) }
                                .result()
                                .map_err(|source| to_py_err(py, Error::Driver { call: "cuMemsetD8Async", source }))?;
                        }
                    }
                }
                ExecStepOp::Copy => {
                    let src = exec_arg_ptr(&step.args[0], bases);
                    let dst = exec_arg_ptr(&step.args[1], bases);
                    let bytes = exec_arg_bytes(&step.args[0]);
                    if bytes > 0 {
                        if !needs_precheck && src < dst + bytes as u64 && dst < src + bytes as u64 {
                            return Err(to_py_err(
                                py,
                                Error::Precondition {
                                    kind: PreconditionKind::Alias,
                                    arg: Some("dst".to_owned()),
                                    message: format!(
                                        "step #{si} (copy): the source and the destination of the copy overlap"
                                    ),
                                },
                            ));
                        }
                        // SAFETY: `src` and `dst` are non-overlapping dense buffer views of `bytes` bytes on `self.device`.
                        unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, raw_stream) }
                            .result()
                            .map_err(|source| to_py_err(py, Error::Driver { call: "cuMemcpyDtoDAsync", source }))?;
                    }
                }
                ExecStepOp::Kernel(k) => {
                    let given_refs: Vec<(&str, i64)> = step.given.iter().map(|(n, v)| (n.as_str(), *v)).collect();
                    // SAFETY: `args` reference live externals/arena; `raw_stream` is a valid stream of `self.ctx`.
                    unsafe { k.launch_raw_with(raw_stream, args, &given_refs) }
                        .map_err(|e| to_py_err(py, step_err(e, &format!("step #{si} ({})", step.stem))))?;
                }
                ExecStepOp::Gemm(g) => {
                    // SAFETY: `args` reference live externals/arena; `raw_stream` is a valid stream of `self.ctx`.
                    unsafe { g.launch_raw(raw_stream, args) }
                        .map_err(|e| to_py_err(py, step_err(e, &format!("step #{si} ({})", step.stem))))?;
                }
                ExecStepOp::Conv(c) => {
                    // SAFETY: `args` reference live externals/arena; `raw_stream` is a valid stream of `self.ctx`.
                    unsafe { c.launch_raw(raw_stream, args) }
                        .map_err(|e| to_py_err(py, step_err(e, &format!("step #{si} ({})", step.stem))))?;
                }
            }
        }
        Ok(())
    }
}

fn extract_exact_int_in_range(
    py: Python<'_>,
    name: &str,
    dtype: DType,
    lo: i128,
    hi: i128,
    val: &Bound<'_, PyAny>,
) -> PyResult<i128> {
    let bad = || -> PyResult<i128> {
        let repr = val.repr().map(|r| r.to_string_lossy().into_owned()).unwrap_or_else(|_| "?".to_owned());
        Err(to_py_err(
            py,
            Error::Precondition {
                kind: PreconditionKind::Shape,
                arg: Some(name.to_owned()),
                message: format!(
                    "the device scalar '{name}' is {repr}, which is not an integer that fits {} ({lo} to {hi})",
                    dtype.name()
                ),
            },
        ))
    };
    if val.is_instance_of::<PyInt>() {
        let Ok(v) = val.extract::<i128>() else {
            return bad();
        };
        if v < lo || v > hi {
            return bad();
        }
        return Ok(v);
    }
    if val.is_instance_of::<PyFloat>() {
        let v: f64 = val.extract()?;
        if !v.is_finite() || v.fract() != 0.0 {
            return bad();
        }
        // Check exact integer value against [lo, hi] using Python's `int(val)` semantics.
        let as_int = val.call_method0(intern!(py, "__int__"))?;
        let Ok(iv) = as_int.extract::<i128>() else {
            return bad();
        };
        if iv < lo || iv > hi {
            return bad();
        }
        return Ok(iv);
    }
    bad()
}

fn encode_host_scalar(py: Python<'_>, name: &str, dtype: DType, val: &Bound<'_, PyAny>) -> PyResult<([u8; 8], usize)> {
    let mut buf = [0u8; 8];
    match dtype {
        DType::I32 => {
            let v = extract_exact_int_in_range(py, name, dtype, i128::from(i32::MIN), i128::from(i32::MAX), val)?;
            buf[..4].copy_from_slice(&(v as i32).to_le_bytes());
            Ok((buf, 4))
        }
        DType::I64 => {
            let v = extract_exact_int_in_range(py, name, dtype, i128::from(i64::MIN), i128::from(i64::MAX), val)?;
            buf[..8].copy_from_slice(&(v as i64).to_le_bytes());
            Ok((buf, 8))
        }
        DType::U8 => {
            let v = extract_exact_int_in_range(py, name, dtype, 0, i128::from(u8::MAX), val)?;
            buf[0] = v as u8;
            Ok((buf, 1))
        }
        DType::F32 => {
            let v: f64 = val.extract()?;
            let v32 = v as f32;
            buf[..4].copy_from_slice(&v32.to_le_bytes());
            Ok((buf, 4))
        }
        other => Err(runtime_err(
            py,
            format!("host numeric device scalar '{name}' of dtype {} must be passed as a tensor", other.name()),
        )),
    }
}

#[pymethods]
impl NativePlanExecutor {
    #[new]
    #[pyo3(signature = (plan, ctx, carried_offsets=None, shared=false))]
    fn new(
        py: Python<'_>,
        plan: &NativeLaunchPlan,
        ctx: &NativeContext,
        carried_offsets: Option<&Bound<'_, PyAny>>,
        shared: bool,
    ) -> PyResult<Self> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let lp = &plan.inner;
        let arch = Arch::of_context(&ctx.inner.ctx).map_err(|e| to_py_err(py, e))?;
        if arch.to_string() != lp.arch() {
            return Err(runtime_err(
                py,
                format!(
                    "the plan of graph '{}' was built for {}, but device {} is {arch}",
                    lp.graph(),
                    lp.arch(),
                    ctx.inner.ctx.ordinal()
                ),
            ));
        }

        let mut carried_map: HashMap<String, u64> = HashMap::new();
        if let Some(co) = carried_offsets
            && !co.is_none()
        {
            if let Ok(dict) = co.downcast::<PyDict>() {
                for (k, v) in dict.iter() {
                    carried_map.insert(k.extract::<String>()?, v.extract::<u64>()?);
                }
            } else {
                for pair in co.try_iter()? {
                    let (k, v): (String, u64) = pair?.extract()?;
                    carried_map.insert(k, v);
                }
            }
        }

        let plan_bufs = lp.buffers();
        let mut by_name: HashMap<&str, usize> = HashMap::with_capacity(plan_bufs.len());
        let mut buffers = Vec::with_capacity(plan_bufs.len());
        let mut param_bufs = Vec::new();
        let mut devscalar_bufs = Vec::new();

        for (i, b) in plan_bufs.iter().enumerate() {
            by_name.insert(b.name.as_str(), i);
            let static_dims: Vec<Option<usize>> = b
                .shape
                .iter()
                .map(|d| match d {
                    ShapeDim::Static(n) => Some(*n as usize),
                    ShapeDim::Expr(_) => None,
                })
                .collect();
            let carried_offset = if b.role == BufferRole::Carried { carried_map.get(&b.name).copied() } else { None };
            if b.role.is_parameter() {
                param_bufs.push(i);
            } else if b.role == BufferRole::Devscalar {
                let offset =
                    b.offset.ok_or_else(|| runtime_err(py, format!("devscalar '{}' missing arena offset", b.name)))?;
                devscalar_bufs.push(ExecDevScalar { name: b.name.clone(), offset, dtype: b.dtype });
            }
            buffers.push(ExecBuffer {
                name: b.name.clone(),
                role: b.role,
                dtype: b.dtype,
                rank: b.shape.len(),
                static_dims,
                arena_offset: b.offset,
                carried_offset,
            });
        }

        let n_param_exts = param_bufs.len();
        let mut external_bufs = param_bufs;
        for out_name in lp.outputs() {
            let idx = *by_name
                .get(out_name.as_str())
                .ok_or_else(|| runtime_err(py, format!("plan output '{out_name}' not found in buffers")))?;
            external_bufs.push(idx);
        }

        let dim_names: Vec<String> = lp.dims().iter().map(|(n, _)| n.clone()).collect();
        let dim_allowed: Vec<Vec<u64>> = lp.dims().iter().map(|(_, allowed)| allowed.clone()).collect();

        let mut bucket_meta = Vec::with_capacity(lp.buckets().len());
        for bkt in lp.buckets() {
            let mut dim_vals = Vec::with_capacity(dim_names.len());
            for dname in &dim_names {
                let v = bkt
                    .values
                    .iter()
                    .find_map(|(k, v)| (k == dname).then_some(*v))
                    .ok_or_else(|| runtime_err(py, format!("bucket missing dim '{dname}'")))?;
                dim_vals.push(v);
            }
            let mut shapes = Vec::with_capacity(plan_bufs.len());
            let mut region_bytes = Vec::with_capacity(plan_bufs.len());
            for (bi, buf) in plan_bufs.iter().enumerate() {
                let sh = bkt
                    .shape_of(bi)
                    .ok_or_else(|| runtime_err(py, format!("bucket missing shape for buffer '{}'", buf.name)))?;
                let bytes = sh.iter().product::<usize>() as u64 * buf.dtype.size() as u64;
                shapes.push(sh.to_vec());
                region_bytes.push(bytes);
            }
            bucket_meta.push(BucketMeta { values: bkt.values.clone(), dim_vals, shapes, region_bytes });
        }

        // Fill `static_dims` for any `ShapeDim::Expr` that references no dynamic plan dim (constant expression).
        if let Some(first_meta) = bucket_meta.first() {
            for (bi, b) in plan_bufs.iter().enumerate() {
                for (axis, dim) in b.shape.iter().enumerate() {
                    if let ShapeDim::Expr(expr) = dim {
                        let mentions_dynamic = expr
                            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .any(|tok| !tok.is_empty() && dim_names.iter().any(|d| d == tok));
                        if !mentions_dynamic {
                            buffers[bi].static_dims[axis] = Some(first_meta.shapes[bi][axis]);
                        }
                    }
                }
            }
        }

        // Build O(1) direct shape extractors only when the physical axis equals the dim value in every bucket.
        let mut extractors: Vec<(usize, usize)> = Vec::with_capacity(dim_names.len());
        let mut all_direct = !bucket_meta.is_empty();
        for (di, dname) in dim_names.iter().enumerate() {
            if !all_direct {
                break;
            }
            let mut found = None;
            'search: for (ext_idx, &bi) in external_bufs[..n_param_exts].iter().enumerate() {
                for (axis, dim) in plan_bufs[bi].shape.iter().enumerate() {
                    if let ShapeDim::Expr(expr) = dim
                        && expr.trim() == dname.as_str()
                        && bucket_meta.iter().all(|m| m.shapes[bi][axis] as u64 == m.dim_vals[di])
                    {
                        found = Some((ext_idx, axis));
                        break 'search;
                    }
                }
            }
            match found {
                Some(pair) => extractors.push(pair),
                None => {
                    all_direct = false;
                    break;
                }
            }
        }
        let dim_extractors = if all_direct { Some(extractors) } else { None };

        let buckets = (0..bucket_meta.len()).map(|_| OnceLock::new()).collect::<Vec<_>>().into_boxed_slice();
        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            plan: lp.clone(),
            device: ctx.inner.ctx.ordinal() as i32,
            graph: lp.graph().to_owned(),
            shared,
            external_bufs,
            n_param_exts,
            buffers,
            devscalar_bufs,
            bucket_meta,
            buckets,
            dim_names,
            dim_allowed,
            dim_extractors,
            staging: Mutex::new(None),
        })
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.external_bufs[..self.n_param_exts].iter().map(|&bi| self.buffers[bi].name.clone()).collect()
    }

    #[getter]
    fn output_names(&self) -> Vec<String> {
        self.external_bufs[self.n_param_exts..].iter().map(|&bi| self.buffers[bi].name.clone()).collect()
    }

    #[getter]
    fn devscalar_names(&self) -> Vec<String> {
        self.devscalar_bufs.iter().map(|d| d.name.clone()).collect()
    }

    #[getter]
    fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    fn is_bucket_prepared(&self, bucket_idx: usize) -> bool {
        self.buckets.get(bucket_idx).is_some_and(|cell| cell.get().is_some())
    }

    /// Load kernels/GEMMs/convs for `bucket_idx` into this executor (hits Rust's shared caches).
    fn prepare_bucket(&self, py: Python<'_>, bucket_idx: usize) -> PyResult<()> {
        let Some(cell) = self.buckets.get(bucket_idx) else {
            return Err(runtime_err(py, format!("bucket index {bucket_idx} out of range")));
        };
        if cell.get().is_some() {
            return Ok(());
        }
        let _keep = KeepCurrent::new(py)?;
        let lp = &self.plan;
        let arch = Arch::parse(lp.arch()).map_err(|e| to_py_err(py, e))?;
        let manifest = lp.manifest();
        let plan_bufs = lp.buffers();
        let by_name: HashMap<&str, usize> = plan_bufs.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
        let bkt = &lp.buckets()[bucket_idx];

        let mut loaded_ops: HashMap<(bool, String), ExecStepOp> = HashMap::new();
        let mut zero_kernels: Option<Option<Arc<ZeroKernels>>> = None;
        let mut steps = Vec::with_capacity(bkt.steps.len());

        for st in &bkt.steps {
            let op = match st.kind {
                StepKind::Copy => ExecStepOp::Copy,
                StepKind::Memset => {
                    let dst_arg = &st.args[0];
                    let bi = *by_name.get(dst_arg.binding.as_str()).ok_or_else(|| {
                        runtime_err(py, format!("step arg binding '{}' not found in plan buffers", dst_arg.binding))
                    })?;
                    let buf = &plan_bufs[bi];
                    let dst_shape = match &dst_arg.view {
                        Some(v) => v.shape.as_slice(),
                        None => self.bucket_meta[bucket_idx].shapes[bi].as_slice(),
                    };
                    let bytes = dst_shape.iter().product::<usize>() * buf.dtype.size();
                    if bytes > 0 && bytes <= ZERO_KERNEL_MAX_BYTES {
                        let zk = match &zero_kernels {
                            Some(cached) => cached.clone(),
                            None => {
                                let loaded = ZeroKernels::try_load(&self.ctx.ctx).map_err(|e| to_py_err(py, e))?;
                                zero_kernels = Some(loaded.clone());
                                loaded
                            }
                        };
                        ExecStepOp::Memset(zk)
                    } else {
                        ExecStepOp::Memset(None)
                    }
                }
                StepKind::Kernel | StepKind::Library => {
                    let key = (st.kind == StepKind::Library, st.entry.clone());
                    if let Some(existing) = loaded_ops.get(&key) {
                        existing.clone()
                    } else {
                        let new_op = match st.kind {
                            StepKind::Kernel => {
                                let k = manifest
                                    .kernel(&self.ctx.ctx, &st.entry, &[], arch)
                                    .map_err(|e| to_py_err(py, e))?;
                                ExecStepOp::Kernel(k)
                            }
                            StepKind::Library => {
                                if manifest.conv_entry(&st.entry, lp.arch()).is_some() {
                                    let c = manifest
                                        .conv(&self.ctx.ctx, &st.entry, &[], arch)
                                        .map_err(|e| to_py_err(py, e))?;
                                    ExecStepOp::Conv(c)
                                } else {
                                    let g = manifest
                                        .gemm(&self.ctx.ctx, &st.entry, &[], arch)
                                        .map_err(|e| to_py_err(py, e))?;
                                    ExecStepOp::Gemm(g)
                                }
                            }
                            StepKind::Copy | StepKind::Memset => unreachable!(),
                        };
                        loaded_ops.insert(key, new_op.clone());
                        new_op
                    }
                }
            };

            let stem = match st.kind {
                StepKind::Copy => "copy".to_owned(),
                StepKind::Memset => "memset".to_owned(),
                _ => st.entry.clone(),
            };
            let mut args = Vec::with_capacity(st.args.len());
            for a in &st.args {
                let bi = *by_name.get(a.binding.as_str()).ok_or_else(|| {
                    runtime_err(py, format!("step arg binding '{}' not found in plan buffers", a.binding))
                })?;
                let buf = &plan_bufs[bi];
                let (shape, view) = match &a.view {
                    Some(v) => (v.shape.clone(), Some((v.strides.clone(), v.offset))),
                    None => (self.bucket_meta[bucket_idx].shapes[bi].clone(), None),
                };
                let access = if buf.role.is_writable() { Access::InOut } else { Access::In };
                args.push(ExecArg { buffer: bi, shape, view, dtype: buf.dtype, access });
            }
            let workspace = match &st.workspace {
                Some(ws_name) => {
                    let wi = *by_name
                        .get(ws_name.as_str())
                        .ok_or_else(|| runtime_err(py, format!("workspace '{ws_name}' not found in plan buffers")))?;
                    let ws_len = self.bucket_meta[bucket_idx].shapes[wi][0];
                    Some((wi, [ws_len]))
                }
                None => None,
            };
            steps.push(ExecStep { stem, op, args, workspace, given: st.given.clone() });
        }

        let _ = cell.set(ExecBucket { steps });
        Ok(())
    }

    /// Match the bucket index for parameter externals alone (used before allocating `outputs=None`).
    fn match_bucket(&self, py: Python<'_>, param_tensors: &Bound<'_, PyAny>) -> PyResult<usize> {
        let owned = self.extract_externals(py, param_tensors, self.n_param_exts)?;
        self.validate_external_basics(py, &owned, self.n_param_exts)?;
        let bi = self.match_bucket_index(py, &owned)?;
        let meta = &self.bucket_meta[bi];
        for (ext_idx, t) in owned.iter().enumerate() {
            let bi_buf = self.external_bufs[ext_idx];
            let want = meta.shapes[bi_buf].as_slice();
            let actual = t.shape.as_slice();
            if actual != want {
                return Err(self.shape_mismatch_err(py, ext_idx, actual, want));
            }
        }
        Ok(bi)
    }

    /// Single-call check + enqueue on caller-owned arena `(arena_ptr, arena_nbytes)`.
    ///
    /// Returns:
    /// - `bucket_idx >= 0`: all preconditions passed and all steps were enqueued on `stream_ptr`.
    /// - `-(bucket_idx + 1) < 0`: externals matched `bucket_idx`, which has not been prepared yet
    ///   (nothing was enqueued; caller should run bucket preparation and retry).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (stream_ptr, arena_ptr, arena_nbytes, externals, devscalars=None, capturing=false, before_enqueue=None))]
    fn launch_on_arena(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        arena_ptr: u64,
        arena_nbytes: u64,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
        capturing: bool,
        before_enqueue: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<isize> {
        let owned = self.extract_externals(py, externals, self.external_bufs.len())?;
        self.validate_external_basics(py, &owned, owned.len())?;
        let bucket_idx = self.match_bucket_index(py, &owned)?;
        let meta = &self.bucket_meta[bucket_idx];
        let bases = self.verify_external_shapes_and_aliasing(py, &owned, meta, arena_ptr, arena_nbytes)?;
        let Some(exec_bucket) = self.buckets[bucket_idx].get() else {
            return Ok(-(bucket_idx as isize + 1));
        };
        if self.plan.arena_bytes() > arena_nbytes {
            return Err(runtime_err(
                py,
                format!(
                    "the plan of graph '{}' needs an arena of {} bytes, but the provided arena has {arena_nbytes}",
                    self.graph,
                    self.plan.arena_bytes()
                ),
            ));
        }
        let prepared_ds = self.prepare_devscalars(py, devscalars, arena_ptr, capturing)?;
        self.check_and_enqueue_bucket(py, stream_ptr, bucket_idx, exec_bucket, &bases, &prepared_ds, before_enqueue)?;
        Ok(bucket_idx as isize)
    }
}
