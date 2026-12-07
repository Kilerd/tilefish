//! Manifest loading/validation (Phase 1) and single-op GPU execution: Kernel, Gemm, Conv, Probes (Phase 2).

use std::sync::{Arc, Mutex};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use tilefish::cudarc::driver::sys::CUstream;
use tilefish::{Access, Arch, Conv, Gemm, Kernel, Manifest, Pin, ProbeBuffer};

use crate::context::{Ctx, KeepCurrent, NativeContext, require_driver};
use crate::error::{manifest_err, runtime_err, to_py_err};
use crate::json_elf::value_to_py;
use crate::tensor::OwnedTensor;

pub(crate) fn parse_pin<'a>(py: Python<'_>, pin: Option<&'a str>, trust_directory: bool) -> PyResult<Pin<'a>> {
    match (pin, trust_directory) {
        (Some(_), true) => Err(manifest_err(py, "pass either pin= or trust_directory=True, not both")),
        (Some(d), false) => Ok(Pin::Digest(d)),
        (None, true) => Ok(Pin::TrustDirectory),
        (None, false) => Err(manifest_err(py, "loading requires pin=<digest> or trust_directory=True")),
    }
}

pub(crate) fn extract_buckets(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(String, u64)>> {
    let Some(obj) = obj else { return Ok(Vec::new()) };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Ok(dict) = obj.downcast::<PyDict>() {
        for (k, v) in dict.iter() {
            out.push((k.extract::<String>()?, v.extract::<u64>()?));
        }
        return Ok(out);
    }
    for pair in obj.try_iter()? {
        let pair = pair?;
        let (name, val): (String, u64) = pair.extract()?;
        out.push((name, val));
    }
    Ok(out)
}

fn extract_given(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(String, i64)>> {
    let Some(obj) = obj else { return Ok(Vec::new()) };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Ok(dict) = obj.downcast::<PyDict>() {
        for (k, v) in dict.iter() {
            out.push((k.extract::<String>()?, v.extract::<i64>()?));
        }
        return Ok(out);
    }
    for pair in obj.try_iter()? {
        let pair = pair?;
        let (name, val): (String, i64) = pair.extract()?;
        out.push((name, val));
    }
    Ok(out)
}

fn resolve_arch(py: Python<'_>, arch: Option<&str>, ctx: &Ctx) -> PyResult<Arch> {
    match arch {
        Some(a) => Arch::parse(a).map_err(|e| to_py_err(py, e)),
        None => Arch::of_context(&ctx.ctx).map_err(|e| to_py_err(py, e)),
    }
}

/// RAII guard holding preloaded library entries alive so weak caches stay warm across subsequent loads.
#[pyclass(name = "NativePreloadedEntries", module = "tilefish._native", frozen)]
pub(crate) struct NativePreloadedEntries {
    inner: tilefish::PreloadedEntries,
}

#[pymethods]
impl NativePreloadedEntries {
    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// Verified schema-3 manifest backed by `tilefish::Manifest`.
#[pyclass(name = "NativeManifest", module = "tilefish._native", frozen)]
#[derive(Clone)]
pub(crate) struct NativeManifest {
    pub(crate) inner: Manifest,
}

#[pymethods]
impl NativeManifest {
    /// Load and strictly verify a manifest directory (or `manifest.json`) via Rust.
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
        let res = if instrumented { Manifest::load_instrumented(path, pin) } else { Manifest::load(path, pin) };
        Ok(Self { inner: res.map_err(|e| to_py_err(py, e))? })
    }

    /// Load and verify an in-memory manifest + cubins (`[(filename, bytes), ...]`).
    #[staticmethod]
    #[pyo3(signature = (manifest_bytes, cubins, *, pin=None, trust_directory=false, instrumented=false))]
    fn from_embedded(
        py: Python<'_>,
        manifest_bytes: &[u8],
        cubins: Vec<(String, Vec<u8>)>,
        pin: Option<&str>,
        trust_directory: bool,
        instrumented: bool,
    ) -> PyResult<Self> {
        let pin = parse_pin(py, pin, trust_directory)?;
        let refs: Vec<(&str, &[u8])> = cubins.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
        let res = if instrumented {
            Manifest::from_embedded_instrumented(manifest_bytes, &refs, pin)
        } else {
            Manifest::from_embedded(manifest_bytes, &refs, pin)
        };
        Ok(Self { inner: res.map_err(|e| to_py_err(py, e))? })
    }

    #[getter]
    fn digest(&self) -> &str {
        self.inner.digest()
    }

    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn is_instrumented(&self) -> bool {
        self.inner.is_instrumented()
    }

    #[getter]
    fn entry_keys(&self) -> Vec<(String, String)> {
        self.inner.entries().iter().map(|e| (e.stem.clone(), e.arch.clone())).collect()
    }

    #[getter]
    fn library_keys(&self) -> Vec<(String, String)> {
        self.inner.library().iter().map(|e| (e.stem.clone(), e.arch.clone())).collect()
    }

    #[getter]
    fn conv_keys(&self) -> Vec<(String, String)> {
        self.inner.convolutions().iter().map(|e| (e.stem.clone(), e.arch.clone())).collect()
    }

    /// Return the verified cubin bytes for `(stem, arch)`, or `None`.
    fn cubin_bytes<'py>(&self, py: Python<'py>, stem: &str, arch: &str) -> Option<Bound<'py, PyBytes>> {
        self.inner.entry(stem, arch).map(|e| PyBytes::new(py, &e.cubin))
    }

    fn require_digest(&self, py: Python<'_>, pinned: &str) -> PyResult<()> {
        self.inner.require_digest(pinned).map_err(|e| to_py_err(py, e))
    }

    fn check_cuda_math(&self, py: Python<'_>, cuda: &str) -> PyResult<()> {
        self.inner.check_cuda_math(cuda).map_err(|e| to_py_err(py, e))
    }

    fn with_sm_partition(&self, sms: Option<u64>) -> Self {
        Self { inner: self.inner.with_sm_partition(sms) }
    }

    /// Batch-preload and batch-verify library entries (cuBLASLt GEMMs and cuDNN convolutions) in `ctx`.
    /// Returns a guard keeping weak caches warm until dropped.
    #[pyo3(signature = (ctx, arch, stems))]
    fn preload_library_entries(
        &self,
        py: Python<'_>,
        ctx: &NativeContext,
        arch: &str,
        stems: Vec<String>,
    ) -> PyResult<NativePreloadedEntries> {
        let _ = arch;
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        ctx.inner
            .ctx
            .bind_to_thread()
            .map_err(|e| to_py_err(py, tilefish::Error::Driver { call: "cuCtxSetCurrent", source: e }))?;
        let refs: Vec<&str> = stems.iter().map(String::as_str).collect();
        let inner = self.inner.preload_library_entries_retained(&ctx.inner.ctx, &refs).map_err(|e| to_py_err(py, e))?;
        Ok(NativePreloadedEntries { inner })
    }

    /// Load a verified kernel binary in `ctx`.
    #[pyo3(signature = (ctx, name, buckets=None, arch=None))]
    fn kernel(
        &self,
        py: Python<'_>,
        ctx: &NativeContext,
        name: &str,
        buckets: Option<&Bound<'_, PyAny>>,
        arch: Option<&str>,
    ) -> PyResult<NativeKernel> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        ctx.inner
            .ctx
            .bind_to_thread()
            .map_err(|e| to_py_err(py, tilefish::Error::Driver { call: "cuCtxSetCurrent", source: e }))?;
        let b = extract_buckets(buckets)?;
        let b_refs: Vec<(&str, u64)> = b.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let arch = resolve_arch(py, arch, &ctx.inner)?;
        let kernel = self.inner.kernel(&ctx.inner.ctx, name, &b_refs, arch).map_err(|e| to_py_err(py, e))?;
        Ok(NativeKernel { inner: kernel, ctx: Arc::clone(&ctx.inner) })
    }

    /// Load a pinned cuBLASLt GEMM in `ctx`.
    #[pyo3(signature = (ctx, name, buckets=None, arch=None))]
    fn gemm(
        &self,
        py: Python<'_>,
        ctx: &NativeContext,
        name: &str,
        buckets: Option<&Bound<'_, PyAny>>,
        arch: Option<&str>,
    ) -> PyResult<NativeGemm> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        ctx.inner
            .ctx
            .bind_to_thread()
            .map_err(|e| to_py_err(py, tilefish::Error::Driver { call: "cuCtxSetCurrent", source: e }))?;
        let b = extract_buckets(buckets)?;
        let b_refs: Vec<(&str, u64)> = b.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let arch = resolve_arch(py, arch, &ctx.inner)?;
        let gemm = self.inner.gemm(&ctx.inner.ctx, name, &b_refs, arch).map_err(|e| to_py_err(py, e))?;
        Ok(NativeGemm { inner: gemm, ctx: Arc::clone(&ctx.inner) })
    }

    /// Load a pinned cuDNN forward convolution in `ctx`.
    #[pyo3(signature = (ctx, name, buckets=None, arch=None))]
    fn conv(
        &self,
        py: Python<'_>,
        ctx: &NativeContext,
        name: &str,
        buckets: Option<&Bound<'_, PyAny>>,
        arch: Option<&str>,
    ) -> PyResult<NativeConv> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        ctx.inner
            .ctx
            .bind_to_thread()
            .map_err(|e| to_py_err(py, tilefish::Error::Driver { call: "cuCtxSetCurrent", source: e }))?;
        let b = extract_buckets(buckets)?;
        let b_refs: Vec<(&str, u64)> = b.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let arch = resolve_arch(py, arch, &ctx.inner)?;
        let conv = self.inner.conv(&ctx.inner.ctx, name, &b_refs, arch).map_err(|e| to_py_err(py, e))?;
        Ok(NativeConv { inner: conv, ctx: Arc::clone(&ctx.inner) })
    }
}

fn extract_tensor_list(py: Python<'_>, tensors: &Bound<'_, PyAny>) -> PyResult<Vec<OwnedTensor>> {
    if let Ok(list) = tensors.downcast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(OwnedTensor::from_py(py, &item, Access::InOut)?);
        }
        return Ok(out);
    }
    if let Ok(tup) = tensors.downcast::<PyTuple>() {
        let mut out = Vec::with_capacity(tup.len());
        for item in tup.iter() {
            out.push(OwnedTensor::from_py(py, &item, Access::InOut)?);
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for item in tensors.try_iter()? {
        let item = item?;
        out.push(OwnedTensor::from_py(py, &item, Access::InOut)?);
    }
    Ok(out)
}

/// Loaded kernel binary (Triton, Gluon, CuTe DSL, or prebuilt PTX/cubin) ready to check and launch.
#[pyclass(name = "NativeKernel", module = "tilefish._native", frozen)]
pub(crate) struct NativeKernel {
    inner: Kernel,
    ctx: Arc<Ctx>,
}

#[pymethods]
impl NativeKernel {
    #[getter]
    fn stem(&self) -> &str {
        self.inner.stem()
    }

    #[getter]
    fn arch(&self) -> &str {
        self.inner.arch()
    }

    #[getter]
    fn tensor_names(&self) -> Vec<String> {
        self.inner.plan().tensor_names().map(str::to_owned).collect()
    }

    #[getter]
    fn global_scratch(&self) -> Option<u64> {
        self.inner.plan().global_scratch()
    }

    #[getter]
    fn block(&self) -> [u32; 3] {
        self.inner.plan().block()
    }

    /// Check every precondition of a call without launching.
    #[pyo3(signature = (tensors, given=None))]
    fn check(&self, py: Python<'_>, tensors: &Bound<'_, PyAny>, given: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let owned = extract_tensor_list(py, tensors)?;
        let given = extract_given(given)?;
        let given_refs: Vec<(&str, i64)> = given.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        // SAFETY: `owned` stays alive for the duration of `check_with`.
        let args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        self.inner.check_with(&args, &given_refs).map_err(|e| to_py_err(py, e))?;
        Ok(())
    }

    /// Return the required probe buffer size in bytes for this call, or `None` for a production kernel.
    #[pyo3(signature = (tensors, given=None))]
    fn probe_bytes(
        &self,
        py: Python<'_>,
        tensors: &Bound<'_, PyAny>,
        given: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<u64>> {
        let owned = extract_tensor_list(py, tensors)?;
        let given = extract_given(given)?;
        let given_refs: Vec<(&str, i64)> = given.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        // SAFETY: `owned` stays alive for `check_with`.
        let args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        let prepared = self.inner.check_with(&args, &given_refs).map_err(|e| to_py_err(py, e))?;
        Ok(self.inner.probe_bytes(&prepared))
    }

    /// Check all preconditions and launch on raw `CUstream` (`stream_ptr`, 0 for default stream).
    #[pyo3(signature = (stream_ptr, tensors, given=None))]
    fn launch(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        tensors: &Bound<'_, PyAny>,
        given: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let owned = extract_tensor_list(py, tensors)?;
        let given = extract_given(given)?;
        let given_refs: Vec<(&str, i64)> = given.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        // SAFETY: `owned` stays alive during launch; `stream_ptr` is a valid CUstream of this context.
        // `launch_raw_with` binds/restores the context only when it differs from the calling thread's.
        let args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        let raw = stream_ptr as CUstream;
        unsafe { self.inner.launch_raw_with(raw, &args, &given_refs) }.map_err(|e| to_py_err(py, e))
    }

    /// Launch an instrumented binary recording probes into `probes`.
    #[pyo3(signature = (stream_ptr, tensors, probes, given=None))]
    fn launch_probed(
        &self,
        py: Python<'_>,
        stream_ptr: usize,
        tensors: &Bound<'_, PyAny>,
        probes: &NativeProbeBuffer,
        given: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let owned = extract_tensor_list(py, tensors)?;
        let given = extract_given(given)?;
        let given_refs: Vec<(&str, i64)> = given.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let _keep = KeepCurrent::new(py)?;
        let mut guard = probes.buf.lock().map_err(|_| runtime_err(py, "probe buffer lock poisoned"))?;
        // SAFETY: `owned` stays alive during launch; `stream_ptr` is a valid CUstream of this context.
        let mut args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        self.inner.launch_probed_with(&stream, &mut args, &given_refs, &mut guard).map_err(|e| to_py_err(py, e))
    }
}

/// Loaded pinned cuBLASLt GEMM ready to check and launch.
#[pyclass(name = "NativeGemm", module = "tilefish._native", frozen)]
pub(crate) struct NativeGemm {
    inner: Gemm,
    ctx: Arc<Ctx>,
}

#[pymethods]
impl NativeGemm {
    #[getter]
    fn stem(&self) -> &str {
        self.inner.stem()
    }

    #[getter]
    fn workspace_required(&self) -> u64 {
        self.inner.workspace_required()
    }

    #[getter]
    fn workspace_bytes(&self) -> u64 {
        self.inner.workspace_bytes()
    }

    #[getter]
    fn has_c(&self) -> bool {
        self.inner.has_c()
    }

    fn check(&self, py: Python<'_>, tensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let owned = extract_tensor_list(py, tensors)?;
        // SAFETY: `owned` stays alive for `check`.
        let args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        self.inner.check(&args).map_err(|e| to_py_err(py, e))
    }

    fn launch(&self, py: Python<'_>, stream_ptr: usize, tensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let owned = extract_tensor_list(py, tensors)?;
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` stays alive during launch; `stream_ptr` is a valid CUstream of this context.
        let mut args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        self.inner.launch(&stream, &mut args).map_err(|e| to_py_err(py, e))
    }
}

/// Loaded pinned cuDNN forward convolution ready to check and launch.
#[pyclass(name = "NativeConv", module = "tilefish._native", frozen)]
pub(crate) struct NativeConv {
    inner: Conv,
    ctx: Arc<Ctx>,
}

#[pymethods]
impl NativeConv {
    #[getter]
    fn stem(&self) -> &str {
        self.inner.stem()
    }

    #[getter]
    fn workspace_required(&self) -> u64 {
        self.inner.workspace_required()
    }

    #[getter]
    fn workspace_bytes(&self) -> u64 {
        self.inner.workspace_bytes()
    }

    fn check(&self, py: Python<'_>, tensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let owned = extract_tensor_list(py, tensors)?;
        // SAFETY: `owned` stays alive for `check`.
        let args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        self.inner.check(&args).map_err(|e| to_py_err(py, e))
    }

    fn launch(&self, py: Python<'_>, stream_ptr: usize, tensors: &Bound<'_, PyAny>) -> PyResult<()> {
        let owned = extract_tensor_list(py, tensors)?;
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: `owned` stays alive during launch; `stream_ptr` is a valid CUstream of this context.
        let mut args: Vec<_> = owned.iter().map(|t| unsafe { t.as_arg(py) }).collect::<PyResult<_>>()?;
        let stream = unsafe { self.ctx.borrow_stream(stream_ptr) };
        self.inner.launch(&stream, &mut args).map_err(|e| to_py_err(py, e))
    }
}

/// Device buffer holding probe records for an instrumented kernel launch.
#[pyclass(name = "NativeProbeBuffer", module = "tilefish._native", frozen)]
pub(crate) struct NativeProbeBuffer {
    buf: Mutex<ProbeBuffer>,
    _ctx: Arc<Ctx>,
}

#[pymethods]
impl NativeProbeBuffer {
    #[new]
    fn new(py: Python<'_>, ctx: &NativeContext, stream_ptr: usize, bytes: usize) -> PyResult<Self> {
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        // SAFETY: caller provides a valid stream of `ctx`.
        let stream = unsafe { ctx.inner.borrow_stream(stream_ptr) };
        let buf = ProbeBuffer::new(&stream, bytes).map_err(|e| to_py_err(py, e))?;
        Ok(Self { buf: Mutex::new(buf), _ctx: Arc::clone(&ctx.inner) })
    }

    #[getter]
    fn bytes(&self, py: Python<'_>) -> PyResult<usize> {
        let guard = self.buf.lock().map_err(|_| runtime_err(py, "probe buffer lock poisoned"))?;
        Ok(guard.bytes())
    }

    /// Synchronize and decode recorded probes into a JSON-compatible dict.
    fn collect(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let _keep = KeepCurrent::new(py)?;
        let mut guard = self.buf.lock().map_err(|_| runtime_err(py, "probe buffer lock poisoned"))?;
        let launch = guard.collect().map_err(|e| to_py_err(py, e))?;
        value_to_py(py, &launch.to_json())
    }
}
