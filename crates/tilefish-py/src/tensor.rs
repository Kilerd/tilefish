//! Zero-copy conversion from Python tensors (`torch.Tensor` or explicit region specs) and device scalars
//! into `tilefish::TensorArg` and `tilefish::DevScalar`.

use std::sync::OnceLock;

use pyo3::exceptions::PyAttributeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString, PyTuple};
use tilefish::{Access, DType, DevScalar, DevicePtr, TensorArg};

use crate::error::{runtime_err, to_py_err, type_err};

type TorchDtypeCache = Box<[(usize, DType, Py<PyAny>)]>;
static TORCH_DTYPES: OnceLock<TorchDtypeCache> = OnceLock::new();

pub(crate) fn lookup_torch_dtype(py: Python<'_>, dtype_obj: &Bound<'_, PyAny>) -> Option<DType> {
    let ptr = dtype_obj.as_ptr() as usize;
    if let Some(cache) = TORCH_DTYPES.get() {
        return cache.iter().find_map(|&(p, dt, _)| (p == ptr).then_some(dt));
    }
    // Check `sys.modules` without ever importing `torch` on CPU-only paths.
    let modules = py.import(intern!(py, "sys")).ok()?.getattr(intern!(py, "modules")).ok()?;
    let torch = modules.get_item(intern!(py, "torch")).ok()?;
    let specs = [
        ("bfloat16", DType::Bf16),
        ("float16", DType::F16),
        ("float32", DType::F32),
        ("int32", DType::I32),
        ("int64", DType::I64),
        ("uint8", DType::U8),
        ("float8_e4m3fn", DType::E4m3),
        ("float8_e5m2", DType::E5m2),
    ];
    let mut entries = Vec::with_capacity(specs.len());
    for (attr, dt) in specs {
        if let Ok(obj) = torch.getattr(attr) {
            entries.push((obj.as_ptr() as usize, dt, obj.unbind()));
        }
    }
    if entries.is_empty() {
        return None;
    }
    let cache = TORCH_DTYPES.get_or_init(|| entries.into_boxed_slice());
    cache.iter().find_map(|&(p, dt, _)| (p == ptr).then_some(dt))
}

/// Inline small-array buffer for tensor shapes (zero heap allocation up to 8D).
pub(crate) enum ShapeBuf {
    Inline { data: [usize; 8], len: u8 },
    Heap(Box<[usize]>),
}

impl ShapeBuf {
    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { data, len } => &data[..usize::from(*len)],
            Self::Heap(slice) => slice,
        }
    }

    /// Move inline shape data to the heap so its address stays stable across moves (for `'static` borrows).
    pub(crate) fn ensure_heap(&mut self) {
        if let Self::Inline { data, len } = self {
            let boxed: Box<[usize]> = data[..usize::from(*len)].into();
            *self = Self::Heap(boxed);
        }
    }

    pub(crate) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(tup) = obj.downcast::<PyTuple>() {
            let n = tup.len();
            if n <= 8 {
                let mut data = [0usize; 8];
                for (i, slot) in data.iter_mut().take(n).enumerate() {
                    *slot = tup.get_item(i)?.extract::<usize>()?;
                }
                return Ok(Self::Inline { data, len: n as u8 });
            }
            let mut vec = Vec::with_capacity(n);
            for i in 0..n {
                vec.push(tup.get_item(i)?.extract::<usize>()?);
            }
            return Ok(Self::Heap(vec.into_boxed_slice()));
        }
        let mut data = [0usize; 8];
        let mut len = 0usize;
        let mut heap: Option<Vec<usize>> = None;
        for item in obj.try_iter()? {
            let dim = item?.extract::<usize>()?;
            if let Some(vec) = &mut heap {
                vec.push(dim);
            } else if len < 8 {
                data[len] = dim;
                len += 1;
            } else {
                let mut vec = Vec::with_capacity(16);
                vec.extend_from_slice(&data);
                vec.push(dim);
                heap = Some(vec);
            }
        }
        Ok(match heap {
            Some(vec) => Self::Heap(vec.into_boxed_slice()),
            None => Self::Inline { data, len: len as u8 },
        })
    }
}

fn extract_device(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<i32> {
    if let Ok(is_cuda_obj) = obj.getattr(intern!(py, "is_cuda"))
        && let Ok(is_cuda) = is_cuda_obj.extract::<bool>()
    {
        if is_cuda {
            if let Ok(dev_obj) = obj.call_method0(intern!(py, "get_device"))
                && let Ok(dev) = dev_obj.extract::<i32>()
                && dev >= 0
            {
                return Ok(dev);
            }
        } else {
            if let Ok(device_obj) = obj.getattr(intern!(py, "device"))
                && let Ok(dev_type_obj) = device_obj.getattr(intern!(py, "type"))
            {
                if let Ok(s) = dev_type_obj.downcast::<PyString>() {
                    let dev_type = s.to_cow()?;
                    return Err(runtime_err(py, format!("expected a CUDA tensor, got device type {dev_type:?}")));
                }
                if let Ok(dev_type) = dev_type_obj.extract::<String>() {
                    return Err(runtime_err(py, format!("expected a CUDA tensor, got device type {dev_type:?}")));
                }
            }
            return Err(runtime_err(py, "expected a CUDA tensor"));
        }
    }
    let device_obj = obj
        .getattr(intern!(py, "device"))
        .map_err(|_| type_err(py, format!("expected a tensor-like object with '.device', got {}", obj.get_type())))?;
    let dev_type_obj = device_obj.getattr(intern!(py, "type"))?;
    if let Ok(s) = dev_type_obj.downcast::<PyString>() {
        let dev_type = s.to_cow()?;
        if dev_type != "cuda" {
            return Err(runtime_err(py, format!("expected a CUDA tensor, got device type {dev_type:?}")));
        }
    } else {
        let dev_type: String = dev_type_obj.extract()?;
        if dev_type != "cuda" {
            return Err(runtime_err(py, format!("expected a CUDA tensor, got device type {dev_type:?}")));
        }
    }
    let device: i32 = device_obj.getattr(intern!(py, "index"))?.extract::<Option<i32>>()?.unwrap_or_default();
    Ok(device)
}

pub(crate) fn check_not_neg_or_conj(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
    match obj.call_method0(intern!(py, "is_neg")) {
        Ok(val) => {
            if val.extract::<bool>()? {
                return Err(type_err(
                    py,
                    "tensor is a negated view (is_neg() is True): its memory does not hold its values; pass tensor.resolve_neg()",
                ));
            }
        }
        Err(err) if err.is_instance_of::<PyAttributeError>(py) => {}
        Err(err) => return Err(err),
    }
    match obj.call_method0(intern!(py, "is_conj")) {
        Ok(val) => {
            if val.extract::<bool>()? {
                return Err(type_err(
                    py,
                    "tensor is a conjugated view (is_conj() is True): its memory does not hold its values; pass tensor.resolve_conj()",
                ));
            }
        }
        Err(err) if err.is_instance_of::<PyAttributeError>(py) => {}
        Err(err) => return Err(err),
    }
    Ok(())
}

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

/// Owned metadata for one tensor argument so `TensorArg` can borrow `shape` and `strides` with
/// stable addresses (identical in spirit to `tilefish-capi`'s `OwnedDims`).
pub(crate) struct OwnedTensor {
    pub(crate) addr: u64,
    pub(crate) len_bytes: u64,
    pub(crate) device: i32,
    pub(crate) dtype: DType,
    pub(crate) access: Access,
    pub(crate) shape: ShapeBuf,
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
            return Self::from_dict(py, dict, obj, default_access);
        }

        // Duck-typed `torch.Tensor` path (zero-copy, no libtorch link dependency).
        let device = extract_device(py, obj)?;
        let dtype_obj = obj.getattr(intern!(py, "dtype"))?;
        let dtype = match lookup_torch_dtype(py, &dtype_obj) {
            Some(dt) => dt,
            None => {
                let s = dtype_obj.str()?;
                let cow = s.to_cow()?;
                parse_dtype(py, &cow)?
            }
        };
        check_not_neg_or_conj(py, obj)?;
        let shape = ShapeBuf::from_py(&obj.getattr(intern!(py, "shape"))?)?;
        let storage_offset: isize = obj.call_method0(intern!(py, "storage_offset"))?.extract()?;
        if storage_offset < 0 {
            return Err(runtime_err(py, "negative storage_offset is not supported"));
        }
        let offset = storage_offset as usize;
        let is_contiguous: bool = obj.call_method0(intern!(py, "is_contiguous"))?.extract()?;

        // Fast path: contiguous, offset == 0, non-neg, non-conj skips `.stride()` and `storage.data_ptr()`,
        // while still checking `untyped_storage().nbytes()` so resized/shrunk storages are caught identically to `run`.
        if is_contiguous && offset == 0 {
            let ptr: u64 = obj.call_method0(intern!(py, "data_ptr"))?.extract()?;
            let storage = obj.call_method0(intern!(py, "untyped_storage"))?;
            let storage_nbytes: u64 = storage.call_method0(intern!(py, "nbytes"))?.extract()?;
            let numel = shape.as_slice().iter().try_fold(1u128, |acc, &d| acc.checked_mul(d as u128));
            if let Some(numel) = numel
                && let Some(bytes) = numel.checked_mul(dtype.size() as u128)
            {
                if numel > 0 && ptr == 0 {
                    return Err(type_err(
                        py,
                        format!(
                            "tensor has {numel} elements (shape {:?}) but its data pointer is 0: its storage was resized or freed",
                            shape.as_slice()
                        ),
                    ));
                }
                if numel > 0 && bytes > u128::from(storage_nbytes) {
                    return Err(type_err(
                        py,
                        format!(
                            "tensor reaches {bytes} bytes into its storage (from storage offset 0, {bytes} bytes of elements of {} bytes, shape {:?}), \
                             but its storage holds {storage_nbytes} bytes: the storage was resized under it, and a kernel would read and write past its end",
                            dtype.size(),
                            shape.as_slice(),
                        ),
                    ));
                }
                return Ok(Self {
                    addr: ptr,
                    len_bytes: storage_nbytes,
                    device,
                    dtype,
                    access: default_access,
                    shape,
                    strides: None,
                    offset: 0,
                    _owner: obj.clone().unbind(),
                });
            }
        }

        // Slow path: strided views, non-zero storage offsets, or byte-count overflow.
        let raw_strides: Vec<isize> = obj.call_method0(intern!(py, "stride"))?.extract()?;
        if raw_strides.iter().any(|&s| s < 0) {
            return Err(runtime_err(py, "negative tensor strides are not supported"));
        }
        let strides_vec: Vec<usize> = raw_strides.into_iter().map(|s| s as usize).collect();
        let storage = obj.call_method0(intern!(py, "untyped_storage"))?;
        let storage_addr: u64 = storage.call_method0(intern!(py, "data_ptr"))?.extract()?;
        let storage_nbytes: u64 = storage.call_method0(intern!(py, "nbytes"))?.extract()?;
        let has_elements = !shape.as_slice().contains(&0);
        if has_elements && storage_addr == 0 {
            return Err(type_err(
                py,
                format!(
                    "tensor has shape {:?} but its storage data pointer is 0: its storage was resized or freed",
                    shape.as_slice()
                ),
            ));
        }
        if has_elements && strides_vec.len() == shape.as_slice().len() {
            let max_elem =
                shape.as_slice().iter().zip(strides_vec.iter()).try_fold(offset as u128, |acc, (&d, &st)| {
                    acc.checked_add(((d - 1) as u128).checked_mul(st as u128)?)
                });
            let reached = max_elem.and_then(|m| m.checked_add(1)?.checked_mul(dtype.size() as u128));
            if reached.is_none_or(|r| r > u128::from(storage_nbytes)) {
                let reached_str = reached.map_or_else(|| "overflow".to_owned(), |r| r.to_string());
                let span_bytes = max_elem
                    .and_then(|m| m.checked_sub(offset as u128)?.checked_add(1)?.checked_mul(dtype.size() as u128))
                    .map_or_else(|| "overflow".to_owned(), |b| b.to_string());
                return Err(type_err(
                    py,
                    format!(
                        "tensor reaches {reached_str} bytes into its storage (from storage offset {offset}, {span_bytes} bytes of elements of {} bytes, shape {:?}), \
                         but its storage holds {storage_nbytes} bytes: the storage was resized under it, and a kernel would read and write past its end",
                        dtype.size(),
                        shape.as_slice(),
                    ),
                ));
            }
        }

        let (addr, len_bytes, strides, elem_offset) = if is_contiguous && offset == 0 {
            let ptr: u64 = obj.call_method0(intern!(py, "data_ptr"))?.extract()?;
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
            shape,
            strides,
            offset: elem_offset,
            _owner: obj.clone().unbind(),
        })
    }

    fn from_dict(
        py: Python<'_>,
        dict: &Bound<'_, PyDict>,
        obj: &Bound<'_, PyAny>,
        default_access: Access,
    ) -> PyResult<Self> {
        let addr: u64 = dict
            .get_item(intern!(py, "addr"))?
            .ok_or_else(|| runtime_err(py, "tensor dict missing 'addr'"))?
            .extract()?;
        let len_bytes: u64 = dict
            .get_item(intern!(py, "len_bytes"))?
            .ok_or_else(|| runtime_err(py, "tensor dict missing 'len_bytes'"))?
            .extract()?;
        let device: i32 = dict
            .get_item(intern!(py, "device"))?
            .ok_or_else(|| runtime_err(py, "tensor dict missing 'device'"))?
            .extract()?;
        let dtype_item =
            dict.get_item(intern!(py, "dtype"))?.ok_or_else(|| runtime_err(py, "tensor dict missing 'dtype'"))?;
        let dtype = if let Ok(s) = dtype_item.downcast::<PyString>() {
            parse_dtype(py, &s.to_cow()?)?
        } else {
            parse_dtype(py, &dtype_item.extract::<String>()?)?
        };
        let shape_item =
            dict.get_item(intern!(py, "shape"))?.ok_or_else(|| runtime_err(py, "tensor dict missing 'shape'"))?;
        let shape = ShapeBuf::from_py(&shape_item)?;
        let strides = match dict.get_item(intern!(py, "strides"))? {
            Some(v) if !v.is_none() => Some(v.extract::<Vec<usize>>()?.into_boxed_slice()),
            _ => None,
        };
        let offset: usize = match dict.get_item(intern!(py, "offset"))? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 0,
        };
        let access = match dict.get_item(intern!(py, "access"))? {
            Some(v) if !v.is_none() => {
                if let Ok(s) = v.downcast::<PyString>() {
                    parse_access(py, &s.to_cow()?)?
                } else {
                    parse_access(py, &v.extract::<String>()?)?
                }
            }
            _ => default_access,
        };
        let owner = match dict.get_item(intern!(py, "owner"))? {
            Some(v) if !v.is_none() => v.unbind(),
            _ => obj.clone().unbind(),
        };
        Ok(Self { addr, len_bytes, device, dtype, access, shape, strides, offset, _owner: owner })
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
            Some(strides) => {
                TensorArg::new_strided(region, self.shape.as_slice(), strides, self.offset, self.dtype, self.access)
            }
            None => TensorArg::new(region, self.shape.as_slice(), self.dtype, self.access),
        };
        res.map_err(|e| to_py_err(py, e))
    }

    /// Build a `TensorArg<'static>` for storage inside `WeightedRun<'static>` or `CapturedPlan<'static>`.
    ///
    /// # Safety
    ///
    /// `self` must remain alive (never dropped) until after the `WeightedRun` / `CapturedPlan`
    /// referencing it is dropped. `ensure_heap` guarantees `self.shape` lives on the heap even if
    /// `self` is moved afterward.
    pub(crate) unsafe fn as_static_arg(&mut self, py: Python<'_>) -> PyResult<TensorArg<'static>> {
        self.shape.ensure_heap();
        let shape_slice = self.shape.as_slice();
        // SAFETY: `self.shape` (promoted to heap via `ensure_heap`) and `self.strides` (`Box<[usize]>`)
        // have stable heap addresses kept alive by the owning struct in a field declared AFTER the
        // `WeightedRun` / `CapturedPlan`.
        let shape: &'static [usize] = unsafe { std::slice::from_raw_parts(shape_slice.as_ptr(), shape_slice.len()) };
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
    pub(crate) unsafe fn as_static_args<'a>(
        &'a mut self,
        py: Python<'_>,
    ) -> PyResult<Vec<(&'a str, TensorArg<'static>)>> {
        let mut out = Vec::with_capacity(self.items.len());
        for (name, t) in &mut self.items {
            // SAFETY: caller guarantees `self` outlives the handle; `ensure_heap` pins `shape`.
            out.push((name.as_str(), unsafe { t.as_static_arg(py)? }));
        }
        Ok(out)
    }
}

type TensorMeta = (u64, u64, i32, &'static str, Vec<usize>, Option<Vec<usize>>, usize);

/// Internal CPU-test helper exposing `OwnedTensor::from_py` extraction metadata.
#[pyfunction]
pub(crate) fn _tensor_meta(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<TensorMeta> {
    let t = OwnedTensor::from_py(py, obj, Access::InOut)?;
    Ok((
        t.addr,
        t.len_bytes,
        t.device,
        t.dtype.name(),
        t.shape.as_slice().to_vec(),
        t.strides.as_deref().map(<[usize]>::to_vec),
        t.offset,
    ))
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
    Err(runtime_err(py, format!("device scalar must be int, float, or ('bits', u64), got {obj:?}")))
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
