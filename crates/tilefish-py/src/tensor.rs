//! Zero-copy conversion from Python tensors (`torch.Tensor` or explicit region specs) and device scalars
//! into `tilefish::TensorArg` and `tilefish::DevScalar`.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyTuple};
use tilefish::{Access, DType, DevScalar, DevicePtr, TensorArg};

use crate::error::{runtime_err, to_py_err};

pub(crate) fn parse_dtype(py: Python<'_>, name: &str) -> PyResult<DType> {
    let canonical = match name {
        "bf16" | "bfloat16" | "torch.bfloat16" => "bf16",
        "f16" | "float16" | "torch.float16" => "f16",
        "f32" | "float32" | "torch.float32" => "f32",
        "i32" | "int32" | "torch.int32" => "i32",
        "i64" | "int64" | "torch.int64" => "i64",
        "u8" | "uint8" | "torch.uint8" => "u8",
        "e4m3" | "float8_e4m3fn" | "torch.float8_e4m3fn" => "e4m3",
        "e5m2" | "float8_e5m2" | "torch.float8_e5m2" => "e5m2",
        other => return Err(runtime_err(py, format!("unsupported tensor dtype {other:?}"))),
    };
    DType::from_name(canonical).ok_or_else(|| runtime_err(py, format!("unsupported tensor dtype {name:?}")))
}

pub(crate) fn parse_access(py: Python<'_>, access: &str) -> PyResult<Access> {
    match access {
        "in" => Ok(Access::In),
        "out" => Ok(Access::Out),
        "inout" => Ok(Access::InOut),
        other => Err(runtime_err(py, format!("access must be 'in', 'out', or 'inout', got {other:?}"))),
    }
}

/// Heap-owned metadata for one tensor argument so `TensorArg` can borrow `shape` and `strides` with
/// stable addresses (identical in spirit to `tilefish-capi`'s `OwnedDims`).
pub(crate) struct OwnedTensor {
    pub(crate) addr: u64,
    pub(crate) len_bytes: u64,
    pub(crate) device: i32,
    pub(crate) dtype: DType,
    pub(crate) access: Access,
    pub(crate) shape: Box<[usize]>,
    pub(crate) strides: Option<Box<[usize]>>,
    pub(crate) offset: usize,
    /// Keeps the underlying Python object (e.g. `torch.Tensor`) alive so GC cannot free device memory.
    pub(crate) _owner: Py<PyAny>,
}

impl OwnedTensor {
    /// Extract a zero-copy tensor descriptor from either:
    /// 1. A `dict` with keys `addr`, `len_bytes`, `device`, `dtype`, `shape`, optional `strides`, `offset`, `access`, `owner`;
    /// 2. A PyTorch `torch.Tensor` (or any tensor-like object with `.data_ptr()`, `.shape`, `.stride()`, `.storage_offset()`, `.dtype`, `.device`, `.untyped_storage()`).
    pub(crate) fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>, default_access: Access) -> PyResult<Self> {
        if let Ok(dict) = obj.downcast::<PyDict>() {
            let addr: u64 = dict
                .get_item("addr")?
                .ok_or_else(|| runtime_err(py, "tensor dict missing 'addr'"))?
                .extract()?;
            let len_bytes: u64 = dict
                .get_item("len_bytes")?
                .ok_or_else(|| runtime_err(py, "tensor dict missing 'len_bytes'"))?
                .extract()?;
            let device: i32 = dict
                .get_item("device")?
                .ok_or_else(|| runtime_err(py, "tensor dict missing 'device'"))?
                .extract()?;
            let dtype_str: String = dict
                .get_item("dtype")?
                .ok_or_else(|| runtime_err(py, "tensor dict missing 'dtype'"))?
                .extract()?;
            let dtype = parse_dtype(py, &dtype_str)?;
            let shape_vec: Vec<usize> = dict
                .get_item("shape")?
                .ok_or_else(|| runtime_err(py, "tensor dict missing 'shape'"))?
                .extract()?;
            let strides = match dict.get_item("strides")? {
                Some(v) if !v.is_none() => Some(v.extract::<Vec<usize>>()?.into_boxed_slice()),
                _ => None,
            };
            let offset: usize = match dict.get_item("offset")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0,
            };
            let access = match dict.get_item("access")? {
                Some(v) if !v.is_none() => parse_access(py, &v.extract::<String>()?)?,
                _ => default_access,
            };
            let owner = match dict.get_item("owner")? {
                Some(v) if !v.is_none() => v.unbind(),
                _ => obj.clone().unbind(),
            };
            return Ok(Self {
                addr,
                len_bytes,
                device,
                dtype,
                access,
                shape: shape_vec.into_boxed_slice(),
                strides,
                offset,
                _owner: owner,
            });
        }

        // Duck-typed `torch.Tensor` path (zero-copy, no libtorch link dependency).
        let device_obj = obj.getattr("device")?;
        let dev_type: String = device_obj.getattr("type")?.extract()?;
        if dev_type != "cuda" {
            return Err(runtime_err(py, format!("expected a CUDA tensor, got device type {dev_type:?}")));
        }
        let device: i32 = device_obj.getattr("index")?.extract::<Option<i32>>()?.unwrap_or_default();
        let dtype_str: String = obj.getattr("dtype")?.str()?.extract()?;
        let dtype = parse_dtype(py, &dtype_str)?;
        let shape_vec: Vec<usize> = obj.getattr("shape")?.extract()?;
        let raw_strides: Vec<isize> = obj.call_method0("stride")?.extract()?;
        if raw_strides.iter().any(|&s| s < 0) {
            return Err(runtime_err(py, "negative tensor strides are not supported"));
        }
        let strides_vec: Vec<usize> = raw_strides.into_iter().map(|s| s as usize).collect();
        let storage_offset: isize = obj.call_method0("storage_offset")?.extract()?;
        if storage_offset < 0 {
            return Err(runtime_err(py, "negative storage_offset is not supported"));
        }
        let offset = storage_offset as usize;
        let storage = obj.call_method0("untyped_storage")?;
        let storage_addr: u64 = storage.call_method0("data_ptr")?.extract()?;
        let storage_nbytes: u64 = storage.call_method0("nbytes")?.extract()?;

        let is_contiguous: bool = obj.call_method0("is_contiguous")?.extract()?;
        let (addr, len_bytes, strides, elem_offset) = if is_contiguous && offset == 0 {
            let ptr: u64 = obj.call_method0("data_ptr")?.extract()?;
            (ptr, storage_nbytes, None, 0)
        } else {
            (storage_addr, storage_nbytes, Some(strides_vec.into_boxed_slice()), offset)
        };

        Ok(Self {
            addr,
            len_bytes,
            device,
            dtype,
            access: default_access,
            shape: shape_vec.into_boxed_slice(),
            strides,
            offset: elem_offset,
            _owner: obj.clone().unbind(),
        })
    }

    /// Build a `TensorArg<'a>` borrowing `self.shape` and `self.strides`.
    ///
    /// # Safety
    ///
    /// The underlying device memory (`addr..addr+len_bytes` on `device`) must remain valid for the
    /// lifetime of the call or captured graph.
    pub(crate) unsafe fn as_arg<'a>(&'a self, py: Python<'_>) -> PyResult<TensorArg<'a>> {
        // SAFETY: caller vouches for the device pointer and `_owner` keeps Python's tensor alive.
        let region = unsafe { DevicePtr::from_raw(self.addr, self.len_bytes, self.device) };
        let res = match &self.strides {
            Some(strides) => TensorArg::new_strided(region, &self.shape, strides, self.offset, self.dtype, self.access),
            None => TensorArg::new(region, &self.shape, self.dtype, self.access),
        };
        res.map_err(|e| to_py_err(py, e))
    }

    /// Build a `TensorArg<'static>` for storage inside `WeightedRun<'static>` or `CapturedPlan<'static>`.
    ///
    /// # Safety
    ///
    /// `self` must stay pinned on the heap (`Box<[usize]>` slices are never moved or dropped) until
    /// after the `WeightedRun` / `CapturedPlan` referencing it is dropped.
    pub(crate) unsafe fn as_static_arg(&self, py: Python<'_>) -> PyResult<TensorArg<'static>> {
        // SAFETY: `self.shape` and `self.strides` are heap-allocated `Box<[usize]>` kept alive by the
        // owning struct in a field declared AFTER the `WeightedRun`/`CapturedPlan`.
        let shape: &'static [usize] = unsafe { std::slice::from_raw_parts(self.shape.as_ptr(), self.shape.len()) };
        let region = unsafe { DevicePtr::from_raw(self.addr, self.len_bytes, self.device) };
        let res = match &self.strides {
            Some(st) => {
                let strides: &'static [usize] = unsafe { std::slice::from_raw_parts(st.as_ptr(), st.len()) };
                TensorArg::new_strided(region, shape, strides, self.offset, self.dtype, self.access)
            }
            None => TensorArg::new(region, shape, self.dtype, self.access),
        };
        res.map_err(|e| to_py_err(py, e))
    }
}

/// Heap-owned named tensors keeping names, shapes, strides, and Python tensor references alive.
pub(crate) struct OwnedNamed {
    pub(crate) items: Vec<(String, OwnedTensor)>,
}

impl OwnedNamed {
    pub(crate) fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>, default_access: Access) -> PyResult<Self> {
        let mut items = Vec::new();
        if let Ok(dict) = obj.downcast::<PyDict>() {
            for (k, v) in dict.iter() {
                let name: String = k.extract()?;
                let tensor = OwnedTensor::from_py(py, &v, default_access)?;
                items.push((name, tensor));
            }
            return Ok(Self { items });
        }
        for pair in obj.try_iter()? {
            let pair = pair?;
            let (name, val): (String, Bound<'_, PyAny>) = pair.extract()?;
            let tensor = OwnedTensor::from_py(py, &val, default_access)?;
            items.push((name, tensor));
        }
        Ok(Self { items })
    }

    /// Build transient `Vec<(&str, TensorArg<'_>)>` for a single call.
    ///
    /// # Safety
    ///
    /// Device regions must stay valid for the call.
    pub(crate) unsafe fn as_args<'a>(&'a self, py: Python<'_>) -> PyResult<Vec<(&'a str, TensorArg<'a>)>> {
        let mut out = Vec::with_capacity(self.items.len());
        for (name, t) in &self.items {
            // SAFETY: caller's contract.
            out.push((name.as_str(), unsafe { t.as_arg(py)? }));
        }
        Ok(out)
    }

    /// Build `Vec<(&str, TensorArg<'static>)>` for `bind_weights` / `capture`.
    ///
    /// # Safety
    ///
    /// `self` must outlive the resulting `WeightedRun<'static>` / `CapturedPlan<'static>`.
    pub(crate) unsafe fn as_static_args<'a>(&'a self, py: Python<'_>) -> PyResult<Vec<(&'a str, TensorArg<'static>)>> {
        let mut out = Vec::with_capacity(self.items.len());
        for (name, t) in &self.items {
            // SAFETY: caller guarantees `self` outlives the handle.
            out.push((name.as_str(), unsafe { t.as_static_arg(py)? }));
        }
        Ok(out)
    }
}

/// Convert a Python value (`int`, `float`, or `("bits", u64)`) to `tilefish::DevScalar`.
pub(crate) fn extract_devscalar(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<DevScalar> {
    if obj.is_instance_of::<PyBool>() {
        return Err(runtime_err(py, "device scalar value cannot be a bool"));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(DevScalar::Int(obj.extract::<i64>()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(DevScalar::F32(obj.extract::<f32>()?));
    }
    if let Ok(tup) = obj.downcast::<PyTuple>()
        && tup.len() == 2
        && let Ok(tag) = tup.get_item(0)?.extract::<String>()
        && tag == "bits"
    {
        let bits: u64 = tup.get_item(1)?.extract()?;
        return Ok(DevScalar::Bits(bits));
    }
    Err(runtime_err(
        py,
        format!("device scalar must be int, float, or ('bits', u64), got {obj:?}"),
    ))
}

pub(crate) fn extract_devscalars(py: Python<'_>, obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(String, DevScalar)>> {
    let Some(obj) = obj else { return Ok(Vec::new()) };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Ok(dict) = obj.downcast::<PyDict>() {
        for (k, v) in dict.iter() {
            out.push((k.extract::<String>()?, extract_devscalar(py, &v)?));
        }
        return Ok(out);
    }
    for pair in obj.try_iter()? {
        let pair = pair?;
        let (name, val): (String, Bound<'_, PyAny>) = pair.extract()?;
        out.push((name, extract_devscalar(py, &val)?));
    }
    Ok(out)
}
