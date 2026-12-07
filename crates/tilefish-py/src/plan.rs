//! Launch plans, plan sets, shared arenas, weighted runs, and captured CUDA graphs (Phase 1 + Phase 2).

use std::sync::{Arc, Mutex};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use tilefish::{Access, CapturedPlan, LaunchPlan, PlanRun, PlanSet, SetRun, SharedArena, Tap, WeightedRun};

use crate::context::{Ctx, KeepCurrent, NativeContext, require_driver};
use crate::error::{runtime_err, to_py_err};
use crate::json_elf::value_to_py;
use crate::manifest::{NativeManifest, extract_buckets, parse_pin};
use crate::tensor::{OwnedNamed, OwnedTensor, extract_devscalar, extract_devscalars};

/// Verified launch plan (`plan.json`) backed by `tilefish::LaunchPlan`.
#[pyclass(name = "NativeLaunchPlan", module = "tilefish._native", frozen)]
#[derive(Clone)]
pub(crate) struct NativeLaunchPlan {
    pub(crate) inner: LaunchPlan,
}

#[pymethods]
impl NativeLaunchPlan {
    /// Load and strictly verify a plan directory (or `plan.json`) and its manifest via Rust.
    #[staticmethod]
    #[pyo3(signature = (path, *, pin=None, trust_directory=false, instrumented=false))]
    fn load(
        py: Python<'_>,
        path: &str,
        pin: Option<&str>,
        trust_directory: bool,
        instrumented: bool,
    ) -> PyResult<Self> {
        let pin = parse_pin(py, pin, trust_directory)?;
        let res = if instrumented { LaunchPlan::load_instrumented(path, pin) } else { LaunchPlan::load(path, pin) };
        Ok(Self { inner: res.map_err(|e| to_py_err(py, e))? })
    }

    #[staticmethod]
    #[pyo3(signature = (path, manifest, *, pin=None, trust_directory=false))]
    fn load_with_manifest(
        py: Python<'_>,
        path: &str,
        manifest: &NativeManifest,
        pin: Option<&str>,
        trust_directory: bool,
    ) -> PyResult<Self> {
        let pin = parse_pin(py, pin, trust_directory)?;
        let plan = LaunchPlan::load_with_manifest(path, &manifest.inner, pin).map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: plan })
    }

    #[staticmethod]
    #[pyo3(signature = (plan_bytes, manifest, *, pin=None, trust_directory=false))]
    fn from_embedded(
        py: Python<'_>,
        plan_bytes: &[u8],
        manifest: &NativeManifest,
        pin: Option<&str>,
        trust_directory: bool,
    ) -> PyResult<Self> {
        let pin = parse_pin(py, pin, trust_directory)?;
        let plan = LaunchPlan::from_embedded(plan_bytes, manifest.inner.clone(), pin).map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: plan })
    }

    #[getter]
    fn digest(&self) -> &str {
        self.inner.digest()
    }

    #[getter]
    fn manifest_digest(&self) -> &str {
        self.inner.manifest_digest()
    }

    #[getter]
    fn graph(&self) -> &str {
        self.inner.graph()
    }

    #[getter]
    fn arch(&self) -> &str {
        self.inner.arch()
    }

    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn arena_bytes(&self) -> u64 {
        self.inner.arena_bytes()
    }

    #[getter]
    fn roles_declared(&self) -> bool {
        self.inner.roles_declared()
    }

    #[getter]
    fn explicit_buckets(&self) -> bool {
        self.inner.explicit_buckets()
    }

    #[getter]
    fn outputs(&self) -> Vec<String> {
        self.inner.outputs().to_vec()
    }

    #[getter]
    fn dims(&self) -> Vec<(String, Vec<u64>)> {
        self.inner.dims().to_vec()
    }

    #[getter]
    fn buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for b in self.inner.buffers() {
            let d = PyDict::new(py);
            d.set_item("name", b.name.as_str())?;
            d.set_item("role", b.role.as_str())?;
            d.set_item("dtype", b.dtype.name())?;
            d.set_item("rank", b.shape.len())?;
            d.set_item("bytes", b.bytes)?;
            d.set_item("offset", b.offset)?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[getter]
    fn manifest(&self) -> NativeManifest {
        NativeManifest { inner: self.inner.manifest().clone() }
    }

    #[getter]
    fn sm_partition(&self) -> Option<u64> {
        self.inner.sm_partition()
    }

    /// Return a clone of this plan configured for an SM partition (`None` for the whole device).
    #[pyo3(signature = (sms=None))]
    fn with_sm_partition(&self, sms: Option<u64>) -> Self {
        Self { inner: self.inner.with_sm_partition(sms) }
    }

    /// Instantiate the plan in `ctx` on `stream_ptr` (all buckets when `buckets=None`).
    #[pyo3(signature = (ctx, stream_ptr, buckets=None, probed=false))]
    fn instantiate(
        &self,
        py: Python<'_>,
        ctx: &NativeContext,
        stream_ptr: usize,
        buckets: Option<&Bound<'_, PyAny>>,
        probed: bool,
    ) -> PyResult<NativePlanRun> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let b = extract_buckets(buckets)?;
        let b_refs: Vec<(&str, u64)> = b.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        // SAFETY: caller provides a valid stream of `ctx`.
        let stream = unsafe { ctx.inner.borrow_stream(stream_ptr) };
        let run = match (b_refs.is_empty(), probed) {
            (true, false) => self.inner.instantiate_all(&stream),
            (false, false) => self.inner.instantiate(&stream, &b_refs),
            (true, true) => self.inner.instantiate_all_probed(&stream),
            (false, true) => self.inner.instantiate_probed(&stream, &b_refs),
        }
        .map_err(|e| to_py_err(py, e))?;
        Ok(NativePlanRun { inner: run, ctx: Arc::clone(&ctx.inner) })
    }

    /// Instantiate the plan on a shared arena.
    #[pyo3(signature = (arena, buckets=None))]
    fn instantiate_in(
        &self,
        py: Python<'_>,
        arena: &NativeSharedArena,
        buckets: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<NativePlanRun> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let b = extract_buckets(buckets)?;
        let b_refs: Vec<(&str, u64)> = b.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let run = if b_refs.is_empty() {
            self.inner.instantiate_all_in(&arena.inner)
        } else {
            self.inner.instantiate_in(&arena.inner, &b_refs)
        }
        .map_err(|e| to_py_err(py, e))?;
        Ok(NativePlanRun { inner: run, ctx: Arc::clone(&arena.ctx) })
    }
}

/// Verified plan set (`plans.json`) backed by `tilefish::PlanSet`.
#[pyclass(name = "NativePlanSet", module = "tilefish._native", frozen)]
pub(crate) struct NativePlanSet {
    inner: PlanSet,
}

#[pymethods]
impl NativePlanSet {
    #[staticmethod]
    #[pyo3(signature = (directory, *, pin=None, trust_directory=false, instrumented=false))]
    fn load(
        py: Python<'_>,
        directory: &str,
        pin: Option<&str>,
        trust_directory: bool,
        instrumented: bool,
    ) -> PyResult<Self> {
        let pin = parse_pin(py, pin, trust_directory)?;
        let res = if instrumented { PlanSet::load_instrumented(directory, pin) } else { PlanSet::load(directory, pin) };
        Ok(Self { inner: res.map_err(|e| to_py_err(py, e))? })
    }

    #[getter]
    fn digest(&self) -> &str {
        self.inner.digest()
    }

    #[getter]
    fn manifest_digest(&self) -> &str {
        self.inner.manifest().digest()
    }

    #[getter]
    fn arch(&self) -> &str {
        self.inner.arch()
    }

    #[getter]
    fn plan_names(&self) -> Vec<String> {
        self.inner.names().map(str::to_owned).collect()
    }

    #[getter]
    fn manifest(&self) -> NativeManifest {
        NativeManifest { inner: self.inner.manifest().clone() }
    }

    #[getter]
    fn sm_partition(&self) -> Option<u64> {
        self.inner.sm_partition()
    }

    /// Return a clone of this plan configured for an SM partition (`None` for the whole device).
    #[pyo3(signature = (sms=None))]
    fn with_sm_partition(&self, sms: Option<u64>) -> Self {
        Self { inner: self.inner.with_sm_partition(sms) }
    }

    fn plan(&self, py: Python<'_>, name: &str) -> PyResult<NativeLaunchPlan> {
        let plan = self.inner.plan(name).map_err(|e| to_py_err(py, e))?;
        Ok(NativeLaunchPlan { inner: plan })
    }

    fn instantiate(
        &self,
        py: Python<'_>,
        ctx: &NativeContext,
        stream_ptr: usize,
        names: Vec<String>,
    ) -> PyResult<NativeSetRun> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        // SAFETY: caller provides a valid stream of `ctx`.
        let stream = unsafe { ctx.inner.borrow_stream(stream_ptr) };
        let run = self.inner.instantiate(&stream, &name_refs).map_err(|e| to_py_err(py, e))?;
        Ok(NativeSetRun { inner: run, ctx: Arc::clone(&ctx.inner) })
    }
}

/// Shared arena across plans of a set that run one at a time.
#[pyclass(name = "NativeSharedArena", module = "tilefish._native", frozen)]
pub(crate) struct NativeSharedArena {
    inner: SharedArena,
    ctx: Arc<Ctx>,
}

#[pymethods]
impl NativeSharedArena {
    #[new]
    fn new(
        py: Python<'_>,
        ctx: &NativeContext,
        stream_ptr: usize,
        plans: Vec<PyRef<'_, NativeLaunchPlan>>,
    ) -> PyResult<Self> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let refs: Vec<&LaunchPlan> = plans.iter().map(|p| &p.inner).collect();
        // SAFETY: caller provides a valid stream of `ctx`.
        let stream = unsafe { ctx.inner.borrow_stream(stream_ptr) };
        let arena = SharedArena::new(&stream, &refs).map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: arena, ctx: Arc::clone(&ctx.inner) })
    }

    #[getter]
    fn bytes(&self) -> u64 {
        self.inner.bytes()
    }

    #[getter]
    fn address(&self) -> u64 {
        self.inner.address()
    }
}

/// Instantiated set of plans sharing one arena.
#[pyclass(name = "NativeSetRun", module = "tilefish._native", frozen)]
pub(crate) struct NativeSetRun {
    inner: SetRun,
    ctx: Arc<Ctx>,
}

#[pymethods]
impl NativeSetRun {
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names().map(str::to_owned).collect()
    }

    #[getter]
    fn arena_bytes(&self) -> u64 {
        self.inner.arena().bytes()
    }

    fn run(&self, py: Python<'_>, graph: &str) -> PyResult<NativePlanRun> {
        let r = self.inner.run(graph).map_err(|e| to_py_err(py, e))?;
        Ok(NativePlanRun { inner: r.clone(), ctx: Arc::clone(&self.ctx) })
    }
}

struct OwnedTap {
    buffer: String,
    after: Option<usize>,
    into: OwnedTensor,
}

fn extract_taps(py: Python<'_>, taps: &Bound<'_, PyAny>) -> PyResult<Vec<OwnedTap>> {
    let mut out = Vec::new();
    for item in taps.try_iter()? {
        let item = item?;
        let (buffer, after, tensor): (String, Option<usize>, Bound<'_, PyAny>) = item.extract()?;
        let into = OwnedTensor::from_py(py, &tensor, Access::Out)?;
        out.push(OwnedTap { buffer, after, into });
    }
    Ok(out)
}

/// Instantiated plan run ready to check, launch, bind weights, or capture into a CUDA graph.
#[pyclass(name = "NativePlanRun", module = "tilefish._native", frozen)]
pub(crate) struct NativePlanRun {
    inner: PlanRun,
    ctx: Arc<Ctx>,
}

#[pymethods]
impl NativePlanRun {
    #[getter]
    fn arena_bytes(&self) -> u64 {
        self.inner.arena_bytes()
    }

    #[getter]
    fn probed(&self) -> bool {
        self.inner.probed()
    }

    #[getter]
    fn buckets(&self) -> Vec<Vec<(String, u64)>> {
        self.inner.buckets().into_iter().map(|b| b.to_vec()).collect()
    }

    #[pyo3(signature = (externals, devscalars=None))]
    fn check(
        &self,
        py: Python<'_>,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        // SAFETY: `owned` stays alive for `check`.
        let ext = unsafe { owned.as_args(py)? };
        self.inner.check(&ext, &s_refs).map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (stream_ptr, externals, devscalars=None))]
    fn launch(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` stays alive during launch; `stream_ptr` is a valid CUstream of this context.
        let mut ext = unsafe { owned.as_args(py)? };
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        self.inner.launch(&stream, &mut ext, &s_refs).map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (stream_ptr, externals, devscalars, taps))]
    fn launch_tapped(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
        taps: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let owned_taps = extract_taps(py, taps)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` and `owned_taps` stay alive during launch.
        let mut ext = unsafe { owned.as_args(py)? };
        let mut tap_args: Vec<Tap<'_>> = Vec::with_capacity(owned_taps.len());
        for t in &owned_taps {
            tap_args.push(Tap { buffer: t.buffer.as_str(), after: t.after, into: unsafe { t.into.as_arg(py)? } });
        }
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        self.inner.launch_tapped(&stream, &mut ext, &s_refs, &mut tap_args).map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (stream_ptr, bucket, step, buffers))]
    fn launch_step(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        bucket: &Bound<'_, PyAny>,
        step: usize,
        buffers: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let b = extract_buckets(Some(bucket))?;
        let b_refs: Vec<(&str, u64)> = b.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let owned = OwnedNamed::from_py(py, buffers, Access::InOut)?;
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` stays alive during launch.
        let mut bufs = unsafe { owned.as_args(py)? };
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        self.inner.launch_step(&stream, &b_refs, step, &mut bufs).map_err(|e| to_py_err(py, e))
    }

    /// Bind weights once; keeps references to the Python weight tensors alive for the lifetime of the run.
    fn bind_weights(&self, py: Python<'_>, weights: &Bound<'_, PyAny>) -> PyResult<NativeWeightedRun> {
        let mut owned = OwnedNamed::from_py(py, weights, Access::In)?;
        // SAFETY: `owned` is stored inside `Weighted` in a field declared AFTER `run`, so shapes/strides
        // and Python tensor owners outlive `WeightedRun<'static>`.
        let args = unsafe { owned.as_static_args(py)? };
        let run = self.inner.bind_weights(args).map_err(|e| to_py_err(py, e))?;
        Ok(NativeWeightedRun { inner: Arc::new(Weighted { run, _weights: owned, ctx: Arc::clone(&self.ctx) }) })
    }

    /// Capture the plan into a CUDA graph; keeps references to external Python tensors alive.
    #[pyo3(signature = (stream_ptr, externals, devscalars=None))]
    fn capture(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<NativeCapturedPlan> {
        let mut owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` is stored in `NativeCapturedPlan` after `plan`, so shapes and Python tensors outlive it.
        let args = unsafe { owned.as_static_args(py)? };
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        let plan = self.inner.capture(&stream, args, &s_refs).map_err(|e| to_py_err(py, e))?;
        Ok(NativeCapturedPlan {
            inner: Mutex::new(Captured {
                plan,
                _externals: owned,
                _taps: Vec::new(),
                _weighted: None,
                ctx: Arc::clone(&self.ctx),
            }),
        })
    }

    #[pyo3(signature = (stream_ptr, externals, devscalars, taps))]
    fn capture_tapped(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
        taps: &Bound<'_, PyAny>,
    ) -> PyResult<NativeCapturedPlan> {
        let mut owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let mut owned_taps = extract_taps(py, taps)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` and `owned_taps` are stored after `plan`.
        let args = unsafe { owned.as_static_args(py)? };
        let mut tap_args: Vec<Tap<'static>> = Vec::with_capacity(owned_taps.len());
        for t in &mut owned_taps {
            let buf_str: &'static str =
                unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(t.buffer.as_ptr(), t.buffer.len())) };
            tap_args.push(Tap { buffer: buf_str, after: t.after, into: unsafe { t.into.as_static_arg(py)? } });
        }
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        let plan = self.inner.capture_tapped(&stream, args, &s_refs, tap_args).map_err(|e| to_py_err(py, e))?;
        Ok(NativeCapturedPlan {
            inner: Mutex::new(Captured {
                plan,
                _externals: owned,
                _taps: owned_taps,
                _weighted: None,
                ctx: Arc::clone(&self.ctx),
            }),
        })
    }

    /// Collect probe launches from an instrumented `PlanRun` as a list of JSON dicts.
    fn collect_probes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let _keep = KeepCurrent::new(py)?;
        let launches = self.inner.collect_probes().map_err(|e| to_py_err(py, e))?;
        let out = PyList::empty(py);
        for l in launches {
            out.append(value_to_py(py, &l.to_json())?)?;
        }
        Ok(out)
    }
}

struct Weighted {
    // Field drop order matters: `run` must drop BEFORE `_weights`.
    run: WeightedRun<'static>,
    _weights: OwnedNamed,
    ctx: Arc<Ctx>,
}

// SAFETY: Every `TensorArg` in `Weighted` wraps raw device addresses (`DevicePtr::from_raw`) plus immutable
// heap-allocated shapes/strides; `Py<PyAny>` is `Send + Sync` in PyO3 0.24, and `PlanRun` is `Send + Sync`.
unsafe impl Send for Weighted {}
unsafe impl Sync for Weighted {}

/// Plan run with weights bound once.
#[pyclass(name = "NativeWeightedRun", module = "tilefish._native", frozen)]
pub(crate) struct NativeWeightedRun {
    inner: Arc<Weighted>,
}

#[pymethods]
impl NativeWeightedRun {
    #[getter]
    fn weights(&self) -> Vec<String> {
        self.inner.run.weights().map(str::to_owned).collect()
    }

    #[pyo3(signature = (externals, devscalars=None))]
    fn check(
        &self,
        py: Python<'_>,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        // SAFETY: `owned` stays alive for `check`.
        let ext = unsafe { owned.as_args(py)? };
        self.inner.run.check(&ext, &s_refs).map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (stream_ptr, externals, devscalars=None))]
    fn launch(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` stays alive during launch.
        let mut ext = unsafe { owned.as_args(py)? };
        let stream = unsafe { self.inner.ctx.borrow_stream(stream_ptr) };
        self.inner.run.launch(&stream, &mut ext, &s_refs).map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (stream_ptr, externals, devscalars, taps))]
    fn launch_tapped(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
        taps: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let owned_taps = extract_taps(py, taps)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` and `owned_taps` stay alive during launch.
        let mut ext = unsafe { owned.as_args(py)? };
        let mut tap_args: Vec<Tap<'_>> = Vec::with_capacity(owned_taps.len());
        for t in &owned_taps {
            tap_args.push(Tap { buffer: t.buffer.as_str(), after: t.after, into: unsafe { t.into.as_arg(py)? } });
        }
        let stream = unsafe { self.inner.ctx.borrow_stream(stream_ptr) };
        self.inner.run.launch_tapped(&stream, &mut ext, &s_refs, &mut tap_args).map_err(|e| to_py_err(py, e))
    }

    #[pyo3(signature = (stream_ptr, externals, devscalars=None))]
    fn capture(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        externals: &Bound<'_, PyAny>,
        devscalars: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<NativeCapturedPlan> {
        let mut owned = OwnedNamed::from_py(py, externals, Access::InOut)?;
        let scalars = extract_devscalars(py, devscalars)?;
        let s_refs: Vec<(&str, _)> = scalars.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `_weighted` and `_externals` are stored after `plan` in `Captured`.
        let args = unsafe { owned.as_static_args(py)? };
        let stream = unsafe { self.inner.ctx.borrow_stream(stream_ptr) };
        let plan = self.inner.run.capture(&stream, args, &s_refs).map_err(|e| to_py_err(py, e))?;
        Ok(NativeCapturedPlan {
            inner: Mutex::new(Captured {
                plan,
                _externals: owned,
                _taps: Vec::new(),
                _weighted: Some(Arc::clone(&self.inner)),
                ctx: Arc::clone(&self.inner.ctx),
            }),
        })
    }
}

struct Captured {
    // Field drop order matters: `plan` must drop BEFORE `_externals`, `_taps`, and `_weighted`.
    plan: CapturedPlan<'static>,
    _externals: OwnedNamed,
    _taps: Vec<OwnedTap>,
    _weighted: Option<Arc<Weighted>>,
    ctx: Arc<Ctx>,
}

// SAFETY: guarded by `Mutex` in `NativeCapturedPlan`; every tensor is a raw region with Python owners held.
unsafe impl Send for Captured {}

/// CUDA graph captured from a `NativePlanRun` or `NativeWeightedRun`.
#[pyclass(name = "NativeCapturedPlan", module = "tilefish._native", frozen)]
pub(crate) struct NativeCapturedPlan {
    inner: Mutex<Captured>,
}

#[pymethods]
impl NativeCapturedPlan {
    #[getter]
    fn bucket(&self, py: Python<'_>) -> PyResult<Vec<(String, u64)>> {
        let guard = self.inner.lock().map_err(|_| runtime_err(py, "captured plan lock poisoned"))?;
        Ok(guard.plan.bucket().to_vec())
    }

    fn set_devscalar(&self, py: Python<'_>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_devscalar(py, value)?;
        let mut guard = self.inner.lock().map_err(|_| runtime_err(py, "captured plan lock poisoned"))?;
        guard.plan.set_devscalar(name, v).map_err(|e| to_py_err(py, e))
    }

    fn replay(&self, py: Python<'_>, stream_ptr: usize) -> PyResult<()> {
        let _keep = KeepCurrent::new(py)?;
        let mut guard = self.inner.lock().map_err(|_| runtime_err(py, "captured plan lock poisoned"))?;
        // SAFETY: caller provides a valid stream of `ctx`.
        let stream = unsafe { guard.ctx.borrow_stream(stream_ptr) };
        guard.plan.replay(&stream).map_err(|e| to_py_err(py, e))
    }
}
