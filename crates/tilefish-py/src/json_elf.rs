//! Phase 1 (CPU): strict JSON, canonical JSON, manifest/plan/plan-set digests, and ELF64 cubin parsing.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyNone, PyString, PyTuple};
use serde_json::{Map, Number, Value};
use tilefish::elf::{self, Elf};
use tilefish::json;

use crate::error::{build_err, manifest_err};

/// Convert a `serde_json::Value` into native Python objects (`dict`, `list`, `str`, `int`, `float`, `bool`, `None`).
pub(crate) fn value_to_py(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Err(manifest_err(py, format!("JSON number out of range: {n}")))
            }
        }
        Value::String(s) => Ok(PyString::new(py, s).into_any().unbind()),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(value_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, value_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Convert a plain Python JSON value (`dict`, `list`, `tuple`, `str`, `int`, `float`, `bool`, `None`) into `serde_json::Value`.
pub(crate) fn py_to_value(py: Python<'_>, obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<Value> {
    if depth > 64 {
        return Err(manifest_err(py, "JSON document is nested too deeply"));
    }
    if obj.is_instance_of::<PyNone>() {
        return Ok(Value::Null);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(obj.extract::<bool>()?));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(i) = obj.extract::<i64>() {
            return Ok(Value::Number(Number::from(i)));
        }
        if let Ok(u) = obj.extract::<u64>() {
            return Ok(Value::Number(Number::from(u)));
        }
        return Err(pyo3::exceptions::PyOverflowError::new_err("JSON integer does not fit in 64 bits"));
    }
    if obj.is_instance_of::<PyFloat>() {
        let f = obj.extract::<f64>()?;
        if !f.is_finite() {
            return Err(manifest_err(py, format!("non-finite float {f} is not valid JSON")));
        }
        let num = Number::from_f64(f).ok_or_else(|| manifest_err(py, format!("non-finite float {f}")))?;
        return Ok(Value::Number(num));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_owned()));
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(py_to_value(py, &item, depth + 1)?);
        }
        return Ok(Value::Array(out));
    }
    if let Ok(tuple) = obj.downcast::<PyTuple>() {
        let mut out = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            out.push(py_to_value(py, &item, depth + 1)?);
        }
        return Ok(Value::Array(out));
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let mut map = Map::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key = k
                .downcast::<PyString>()
                .map_err(|_| manifest_err(py, format!("JSON object keys must be strings, got {k:?}")))?
                .to_str()?
                .to_owned();
            map.insert(key, py_to_value(py, &v, depth + 1)?);
        }
        return Ok(Value::Object(map));
    }
    Err(manifest_err(py, format!("cannot serialize {} as plain JSON data", obj.get_type().name()?)))
}

/// Strict JSON parser backed by `tilefish::json::parse_strict`.
#[pyfunction]
pub(crate) fn parse_strict_json(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    let val = json::parse_strict(text).map_err(|e| manifest_err(py, e))?;
    value_to_py(py, &val)
}

/// Canonical JSON serializer matching Python's `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False)`.
#[pyfunction]
pub(crate) fn canonical_json(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<String> {
    let val = py_to_value(py, obj, 0)?;
    Ok(json::canonical(&val))
}

/// Compute the manifest digest (schema 3 or legacy schema 2) via `tilefish::manifest_digest`.
#[pyfunction]
pub(crate) fn manifest_digest(py: Python<'_>, doc: &Bound<'_, PyAny>) -> PyResult<String> {
    let val = py_to_value(py, doc, 0)
        .map_err(|e| manifest_err(py, format!("the manifest cannot be digested, it is not plain JSON data: {e}")))?;
    tilefish::manifest_digest(&val)
        .map_err(|e| manifest_err(py, format!("the manifest cannot be digested, it is not plain JSON data: {e}")))
}

/// Compute the launch plan digest (`tilefish.plan-digest.v1`) via `tilefish::plan_digest`.
#[pyfunction]
pub(crate) fn plan_digest(py: Python<'_>, doc: &Bound<'_, PyAny>) -> PyResult<String> {
    let val = py_to_value(py, doc, 0)?;
    Ok(tilefish::plan_digest(&val))
}

/// Compute the plan set digest (`tilefish.plan-set-digest.v1`) via `tilefish::plan_set_digest`.
#[pyfunction]
pub(crate) fn plan_set_digest(py: Python<'_>, doc: &Bound<'_, PyAny>) -> PyResult<String> {
    let val = py_to_value(py, doc, 0)?;
    Ok(tilefish::plan_set_digest(&val))
}

/// Whether an ELF section name is debug information (`.debug_*`, `.nv_debug_*`, or wrapped variants).
#[pyfunction]
pub(crate) fn elf_is_debug_section(name: &str) -> bool {
    elf::is_debug_section(name)
}

/// Parse an ELF64 little-endian file strictly via `tilefish::elf::Elf::parse`.
///
/// Returns `(ident_bytes, e_type, machine, version, flags, shstrndx, sections)` where each section is
/// `(index, name, type, flags, addr, offset, size, link, info, addralign, entsize)`.
#[pyfunction]
pub(crate) fn elf_parse<'py>(py: Python<'py>, blob: &[u8]) -> PyResult<Bound<'py, PyTuple>> {
    let parsed = Elf::parse(blob).map_err(|e| build_err(py, e))?;
    let sections = PyList::empty(py);
    for s in &parsed.sections {
        let tup =
            (s.index, s.name.as_str(), s.ty, s.flags, s.addr, s.offset, s.size, s.link, s.info, s.addralign, s.entsize);
        sections.append(tup)?;
    }
    let ident = PyBytes::new(py, parsed.ident());
    (ident, parsed.ty(), parsed.machine(), parsed.version(), parsed.flags(), parsed.shstrndx(), sections)
        .into_pyobject(py)
}

/// Compute the canonical machine-code sha256 digest of a cubin ELF64 via `tilefish::elf::Elf::code_digest`.
#[pyfunction]
pub(crate) fn elf_code_digest(py: Python<'_>, blob: &[u8]) -> PyResult<String> {
    let parsed = Elf::parse(blob).map_err(|e| build_err(py, e))?;
    Ok(parsed.code_digest())
}

/// Return the SM version of a cubin from its ELF header (`103` for `sm_103`), or `None`.
#[pyfunction]
pub(crate) fn elf_sm(py: Python<'_>, blob: &[u8]) -> PyResult<Option<u32>> {
    let parsed = Elf::parse(blob).map_err(|e| build_err(py, e))?;
    Ok(parsed.sm())
}

/// Return whether the ELF has a `.nv.shared.<symbol>` section.
#[pyfunction]
pub(crate) fn elf_uses_shared(py: Python<'_>, blob: &[u8], symbol: &str) -> PyResult<bool> {
    let parsed = Elf::parse(blob).map_err(|e| build_err(py, e))?;
    Ok(parsed.uses_shared(symbol))
}

/// Return `(declared, reserved)` static shared memory section sizes for `symbol`.
#[pyfunction]
pub(crate) fn elf_shared_sizes(py: Python<'_>, blob: &[u8], symbol: &str) -> PyResult<(u64, u64)> {
    let parsed = Elf::parse(blob).map_err(|e| build_err(py, e))?;
    Ok(parsed.shared_sizes(symbol))
}

/// Validate one schema-3 manifest `library` entry JSON string via Rust `tilefish::Manifest::validate_library_entry`.
#[pyfunction]
#[pyo3(signature = (json_text, index=0))]
pub(crate) fn validate_library_entry(py: Python<'_>, json_text: &str, index: usize) -> PyResult<()> {
    tilefish::Manifest::validate_library_entry(json_text, index).map_err(|e| crate::error::to_py_err(py, e))
}

/// Swizzle a row-major `[rows, k_blocks]` 1-byte scale matrix into NVIDIA cuBLASLt's 128x4 tiled layout.
#[pyfunction]
pub(crate) fn swizzle_scales_128x4<'py>(
    py: Python<'py>,
    scales: &[u8],
    rows: usize,
    k_blocks: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = tilefish::swizzle_scales_128x4(scales, rows, k_blocks).map_err(|e| crate::error::to_py_err(py, e))?;
    Ok(PyBytes::new(py, &out))
}

/// Inverse of `swizzle_scales_128x4`, recovering the unpadded row-major `[rows, k_blocks]` scale matrix.
#[pyfunction]
pub(crate) fn unswizzle_scales_128x4<'py>(
    py: Python<'py>,
    swizzled: &[u8],
    rows: usize,
    k_blocks: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = tilefish::unswizzle_scales_128x4(swizzled, rows, k_blocks).map_err(|e| crate::error::to_py_err(py, e))?;
    Ok(PyBytes::new(py, &out))
}

/// Compute Rust's zeroing dispatch and launch geometry `(mode, grid_x, block_x, count)` for parity tests.
#[pyfunction]
pub(crate) fn plan_zero(dst: u64, nbytes: usize) -> (&'static str, u32, u32, u64) {
    match tilefish::plan_zero(dst, nbytes) {
        tilefish::ZeroDispatch::Noop => ("noop", 0, 0, 0),
        tilefish::ZeroDispatch::Memset => ("memset", 0, 0, nbytes as u64),
        tilefish::ZeroDispatch::Kernel { use_v4, grid_x, block_x, count } => {
            (if use_v4 { "v4" } else { "bytes" }, grid_x, block_x, count)
        }
    }
}

/// Whether numeric CUDA driver status code `code` triggers PTX JIT fallback to `cuMemsetD8Async`.
#[pyfunction]
pub(crate) fn is_ptx_jit_fallback_code(code: u32) -> bool {
    tilefish::is_ptx_jit_fallback_code(code)
}

/// Unload any partially loaded Rust zeroing libraries/modules whose cleanup was deferred during PTX JIT fallback.
#[pyfunction]
pub(crate) fn unload_deferred_zero_kernels() -> usize {
    tilefish::ZeroKernels::unload_deferred()
}

/// Number of partially loaded Rust zeroing libraries/modules awaiting `unload_deferred_zero_kernels`.
#[pyfunction]
pub(crate) fn deferred_zero_unload_count() -> usize {
    tilefish::ZeroKernels::deferred_unload_count()
}
