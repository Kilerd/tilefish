//! Phase 2 (GPU): CUDA context management, stream borrowing, and PyTorch CUDA library preloading.

use std::sync::{Arc, OnceLock};

use pyo3::prelude::*;
use tilefish::cudarc::driver::sys::{self, CUcontext, CUstream};
use tilefish::cudarc::driver::{CudaContext, CudaStream, DriverError, result};
use tilefish::{Arch, CudnnHandle, Error, GreenContext, ZeroKernels};

use crate::error::{runtime_err, to_py_err};

static DRIVER: OnceLock<bool> = OnceLock::new();

pub(crate) fn require_driver(py: Python<'_>) -> PyResult<()> {
    if *DRIVER.get_or_init(tilefish::driver_available) {
        Ok(())
    } else {
        Err(runtime_err(py, "no NVIDIA CUDA driver is available on this machine"))
    }
}

fn driver_err(py: Python<'_>, call: &'static str, source: DriverError) -> PyErr {
    to_py_err(py, Error::Driver { call, source })
}

/// Restores the calling thread's current `CUcontext` on drop (matches `tilefish-capi::KeepCurrent`).
pub(crate) struct KeepCurrent(CUcontext);

impl KeepCurrent {
    pub(crate) fn new(py: Python<'_>) -> PyResult<Self> {
        let mut ctx: CUcontext = std::ptr::null_mut();
        // SAFETY: `ctx` is a valid out-pointer; driver is initialized before this call.
        let status = unsafe { sys::cuCtxGetCurrent(&mut ctx) };
        status.result().map_err(|e| driver_err(py, "cuCtxGetCurrent", e))?;
        Ok(Self(ctx))
    }
}

impl Drop for KeepCurrent {
    fn drop(&mut self) {
        let mut current: CUcontext = std::ptr::null_mut();
        // SAFETY: `current` is a valid out-pointer; driver was initialized before `KeepCurrent::new`.
        let unchanged =
            unsafe { sys::cuCtxGetCurrent(&mut current) } == sys::CUresult::CUDA_SUCCESS && current == self.0;
        if !unchanged {
            // SAFETY: restores the context handle observed on entry.
            let _ = unsafe { result::ctx::set_current(self.0) };
        }
    }
}

/// Ensures `target` is the calling thread's current `CUcontext`, restoring the prior context on drop
/// only when a switch actually happened (0 `cuCtxSetCurrent` calls on the common hot path).
pub(crate) struct ScopedCurrent {
    changed: bool,
    previous: CUcontext,
}

impl ScopedCurrent {
    pub(crate) fn make(py: Python<'_>, target: &CudaContext) -> PyResult<Self> {
        let mut previous: CUcontext = std::ptr::null_mut();
        // SAFETY: `previous` is a valid out-pointer; driver is initialized before this call.
        unsafe { sys::cuCtxGetCurrent(&mut previous) }.result().map_err(|e| driver_err(py, "cuCtxGetCurrent", e))?;
        if previous == target.cu_ctx() {
            return Ok(Self { changed: false, previous });
        }
        target.bind_to_thread().map_err(|e| driver_err(py, "cuCtxSetCurrent", e))?;
        Ok(Self { changed: true, previous })
    }
}

impl Drop for ScopedCurrent {
    fn drop(&mut self) {
        if self.changed {
            // SAFETY: restores the exact context handle observed on entry.
            let _ = unsafe { result::ctx::set_current(self.previous) };
        }
    }
}

/// Shared context wrapper keeping a tracking stream (and optional owning `GreenContext`) alive so cudarc tracks its internal arena memory.
pub(crate) struct Ctx {
    _tracking: Arc<CudaStream>,
    pub(crate) ctx: Arc<CudaContext>,
    _green: Option<Arc<GreenContext>>,
}

impl Ctx {
    fn new(py: Python<'_>, ctx: Arc<CudaContext>) -> PyResult<Arc<Self>> {
        Self::new_with_green(py, ctx, None)
    }

    fn new_with_green(py: Python<'_>, ctx: Arc<CudaContext>, green: Option<Arc<GreenContext>>) -> PyResult<Arc<Self>> {
        // SAFETY: no allocations happen between disabling and re-enabling event tracking.
        unsafe { ctx.disable_event_tracking() };
        let tracking = ctx.new_stream();
        // SAFETY: as above.
        unsafe { ctx.enable_event_tracking() };
        let tracking = tracking.map_err(|e| driver_err(py, "cuStreamCreate", e))?;
        Ok(Arc::new(Self { _tracking: tracking, ctx, _green: green }))
    }

    /// Borrow a caller's raw `CUstream` (0 for legacy default stream) as a `cudarc::CudaStream`.
    ///
    /// # Safety
    ///
    /// `stream_ptr` must be 0 or a valid `CUstream` belonging to `self.ctx` for the duration of use.
    pub(crate) unsafe fn borrow_stream(&self, stream_ptr: usize) -> Arc<CudaStream> {
        let raw = stream_ptr as CUstream;
        // SAFETY: caller guarantees `raw` is a valid stream of `self.ctx` or NULL.
        unsafe { self.ctx.wrap_borrowed_stream(raw) }
    }
}

/// Whether `libcuda` can be loaded on this machine.
#[pyfunction]
pub(crate) fn driver_available() -> bool {
    *DRIVER.get_or_init(tilefish::driver_available)
}

/// Temporarily makes `device`'s already-active primary context current, restoring the prior thread
/// context and releasing the retain count on drop. Returns `Ok(None)` when the device's primary
/// context is inactive (so nothing on that device can be capturing).
struct ScopedPrimaryCtx {
    dev: sys::CUdevice,
    previous: CUcontext,
}

impl ScopedPrimaryCtx {
    fn enter_if_active(py: Python<'_>, device: i32) -> PyResult<Option<Self>> {
        result::init().map_err(|e| driver_err(py, "cuInit", e))?;
        let dev = result::device::get(device).map_err(|e| driver_err(py, "cuDeviceGet", e))?;
        let (mut flags, mut active) = (0u32, 0i32);
        // SAFETY: valid out-pointers for an existing device.
        unsafe { sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active) }
            .result()
            .map_err(|e| driver_err(py, "cuDevicePrimaryCtxGetState", e))?;
        if active == 0 {
            return Ok(None);
        }
        let mut previous: CUcontext = std::ptr::null_mut();
        // SAFETY: `previous` is a valid out-pointer; driver is initialized.
        unsafe { sys::cuCtxGetCurrent(&mut previous) }
            .result()
            .map_err(|e| driver_err(py, "cuCtxGetCurrent", e))?;
        // SAFETY: primary context is active; balanced by `primary_ctx::release` on drop (or error below).
        let pctx = unsafe { result::primary_ctx::retain(dev) }
            .map_err(|e| driver_err(py, "cuDevicePrimaryCtxRetain", e))?;
        // SAFETY: `pctx` is a live retained context; restored to `previous` on drop.
        if let Err(e) = unsafe { result::ctx::set_current(pctx) } {
            // SAFETY: balances `primary_ctx::retain` above.
            let _ = unsafe { result::primary_ctx::release(dev) };
            return Err(driver_err(py, "cuCtxSetCurrent", e));
        }
        Ok(Some(Self { dev, previous }))
    }
}

impl Drop for ScopedPrimaryCtx {
    fn drop(&mut self) {
        // SAFETY: restores the context handle observed on entry before releasing our retain count.
        let _ = unsafe { result::ctx::set_current(self.previous) };
        // SAFETY: balances `primary_ctx::retain` in `enter_if_active`.
        let _ = unsafe { result::primary_ctx::release(self.dev) };
    }
}

/// Query whether a raw `CUstream` handle is currently capturing a CUDA graph.
///
/// The legacy default stream (`0`) cannot capture in CUDA and returns `false` without a driver call.
/// When `device` is given and the calling thread has no current `CUcontext` (`CUDA_ERROR_INVALID_CONTEXT`),
/// temporarily binds that device's active primary context, retries `cuStreamIsCapturing`, and restores the
/// previous thread context without touching any stream.
#[pyfunction]
#[pyo3(signature = (stream_ptr, device=None))]
pub(crate) fn stream_is_capturing(py: Python<'_>, stream_ptr: usize, device: Option<i32>) -> PyResult<bool> {
    if stream_ptr == 0 {
        return Ok(false);
    }
    require_driver(py)?;
    let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    // SAFETY: caller provides a live CUstream handle; `status` is a valid out-pointer.
    match unsafe { sys::cuStreamIsCapturing(stream_ptr as CUstream, &mut status) } {
        sys::CUresult::CUDA_SUCCESS => Ok(status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE),
        sys::CUresult::CUDA_ERROR_INVALID_CONTEXT => {
            let Some(dev_idx) = device else {
                return Err(driver_err(py, "cuStreamIsCapturing", DriverError(sys::CUresult::CUDA_ERROR_INVALID_CONTEXT)));
            };
            let Some(_guard) = ScopedPrimaryCtx::enter_if_active(py, dev_idx)? else {
                return Ok(false);
            };
            // SAFETY: `dev_idx`'s primary context is current on this thread; `status` is a valid out-pointer.
            unsafe { sys::cuStreamIsCapturing(stream_ptr as CUstream, &mut status) }
                .result()
                .map_err(|e| driver_err(py, "cuStreamIsCapturing", e))?;
            Ok(status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        }
        other => Err(driver_err(py, "cuStreamIsCapturing", DriverError(other))),
    }
}

/// Query `(arch, sm_count, name)` for CUDA device `device` via the CUDA driver API, or `None` if
/// no CUDA driver is available or `device` is out of range.
#[pyfunction]
pub(crate) fn device_info(device: i32) -> PyResult<Option<(String, i32, String)>> {
    if device < 0 || !driver_available() {
        return Ok(None);
    }
    if result::init().is_err() {
        return Ok(None);
    }
    let Ok(count) = result::device::get_count() else {
        return Ok(None);
    };
    if device >= count {
        return Ok(None);
    }
    let Ok(dev) = result::device::get(device) else {
        return Ok(None);
    };
    // SAFETY: `dev` is a valid device handle returned by `result::device::get`.
    let Ok(major) = (unsafe {
        result::device::get_attribute(dev, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
    }) else {
        return Ok(None);
    };
    // SAFETY: `dev` is a valid device handle returned by `result::device::get`.
    let Ok(minor) = (unsafe {
        result::device::get_attribute(dev, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
    }) else {
        return Ok(None);
    };
    // SAFETY: `dev` is a valid device handle returned by `result::device::get`.
    let Ok(sm_count) = (unsafe {
        result::device::get_attribute(dev, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    }) else {
        return Ok(None);
    };
    let Ok(name) = result::device::get_name(dev) else {
        return Ok(None);
    };
    Ok(Some((format!("sm_{}", major * 10 + minor), sm_count, name)))
}

/// The version of `libcublasLt` loaded in this process (`120804` for 12.8.4), or `None`.
#[pyfunction]
pub(crate) fn cublaslt_version() -> Option<u64> {
    tilefish::cublaslt_version()
}

/// The version of `libcudnn` loaded in this process (`91002` for 9.10.2), or `None`.
#[pyfunction]
pub(crate) fn cudnn_version() -> Option<u64> {
    tilefish::cudnn_version()
}

/// Promote or open a shared library (e.g. torch's bundled `libcublasLt.so.13` / `libcudnn.so.9`) with
/// `RTLD_NOW | RTLD_GLOBAL` and register its handle in `tilefish`'s dynamic loader so Rust binds to the exact
/// library PyTorch mapped without dual-loading a system copy.
#[pyfunction]
pub(crate) fn preload_cuda_lib(py: Python<'_>, path: &str) -> PyResult<bool> {
    if path.as_bytes().contains(&0) {
        return Err(runtime_err(py, format!("invalid library path {path:?}")));
    }
    Ok(tilefish::preload_cuda_lib(path))
}

/// A CUDA context handle for launching binaries and plans in Python (`primary` or `borrow`).
#[pyclass(name = "NativeContext", module = "tilefish._native", frozen)]
pub(crate) struct NativeContext {
    pub(crate) inner: Arc<Ctx>,
}

#[pymethods]
impl NativeContext {
    /// Retain the primary context of device `device` (the context PyTorch / CUDA runtime uses).
    #[staticmethod]
    fn primary(py: Python<'_>, device: i32) -> PyResult<Self> {
        require_driver(py)?;
        result::init().map_err(|e| driver_err(py, "cuInit", e))?;
        let _keep = KeepCurrent::new(py)?;
        let count = result::device::get_count().map_err(|e| driver_err(py, "cuDeviceGetCount", e))?;
        if device < 0 || device >= count {
            return Err(runtime_err(py, format!("there is no CUDA device {device}: this machine has {count}")));
        }
        let ctx = CudaContext::new(device as usize).map_err(|e| driver_err(py, "cuDevicePrimaryCtxRetain", e))?;
        Ok(Self { inner: Ctx::new(py, ctx)? })
    }

    /// Borrow an existing `CUcontext` pointer (e.g. a green context); tilefish never destroys a lent context.
    #[staticmethod]
    fn borrow(py: Python<'_>, cu_ctx: usize) -> PyResult<Self> {
        if cu_ctx == 0 {
            return Err(runtime_err(py, "CUcontext handle is NULL"));
        }
        require_driver(py)?;
        result::init().map_err(|e| driver_err(py, "cuInit", e))?;
        let _keep = KeepCurrent::new(py)?;
        let raw = cu_ctx as CUcontext;
        // SAFETY: caller guarantees `raw` is a live CUcontext.
        unsafe { result::ctx::set_current(raw) }.map_err(|e| driver_err(py, "cuCtxSetCurrent", e))?;
        let mut device: sys::CUdevice = 0;
        // SAFETY: `device` is a valid out-pointer; `raw` is current.
        unsafe { sys::cuCtxGetDevice(&mut device) }.result().map_err(|e| driver_err(py, "cuCtxGetDevice", e))?;
        let count = result::device::get_count().map_err(|e| driver_err(py, "cuDeviceGetCount", e))?;
        let ordinal = (0..count)
            .find(|&i| result::device::get(i).is_ok_and(|d| d == device))
            .ok_or_else(|| runtime_err(py, "the device of the context is none of this machine's"))?;
        let (mut flags, mut active) = (0u32, 0i32);
        // SAFETY: valid out-pointers for an existing device.
        unsafe { sys::cuDevicePrimaryCtxGetState(device, &mut flags, &mut active) }
            .result()
            .map_err(|e| driver_err(py, "cuDevicePrimaryCtxGetState", e))?;
        let is_primary = active != 0 && {
            // SAFETY: primary context is active; immediately released after pointer comparison.
            let primary = unsafe { result::primary_ctx::retain(device) }
                .map_err(|e| driver_err(py, "cuDevicePrimaryCtxRetain", e))?;
            // SAFETY: balances retain above.
            unsafe { result::primary_ctx::release(device) }
                .map_err(|e| driver_err(py, "cuDevicePrimaryCtxRelease", e))?;
            primary == raw
        };
        let ctx = if is_primary {
            CudaContext::new(ordinal as usize).map_err(|e| driver_err(py, "cuDevicePrimaryCtxRetain", e))?
        } else {
            // SAFETY: caller keeps the lent context alive; leak one Arc clone so cudarc never destroys it.
            let ctx = unsafe { CudaContext::from_raw_context(ordinal as usize, device, raw) }
                .map_err(|e| driver_err(py, "cuDeviceGetAttribute", e))?;
            std::mem::forget(Arc::clone(&ctx));
            ctx
        };
        Ok(Self { inner: Ctx::new(py, ctx)? })
    }

    #[getter]
    fn device(&self) -> i32 {
        self.inner.ctx.ordinal() as i32
    }

    #[getter]
    fn cu_ctx(&self) -> usize {
        self.inner.ctx.cu_ctx() as usize
    }

    #[getter]
    fn arch(&self, py: Python<'_>) -> PyResult<String> {
        let _keep = KeepCurrent::new(py)?;
        let a = Arch::of_context(&self.inner.ctx).map_err(|e| to_py_err(py, e))?;
        Ok(format!("sm_{}", a.capability()))
    }

    /// Eagerly create and retain the shared cuDNN handle for this context.
    fn create_cudnn_handle(&self, py: Python<'_>) -> PyResult<NativeCudnnHandle> {
        let _keep = KeepCurrent::new(py)?;
        let handle = CudnnHandle::new(&self.inner.ctx).map_err(|e| to_py_err(py, e))?;
        Ok(NativeCudnnHandle { _handle: handle, _ctx: Arc::clone(&self.inner) })
    }

    /// Eagerly load (or reuse) and retain the embedded zeroing kernels for this context.
    ///
    /// Intended for primary contexts only (such as `_native_runtime.load_zero_kernels`): retaining
    /// the returned `NativeZeroKernels` on a green context keeps that green context pinned and
    /// prevents `GreenContext::try_destroy` until the handle is dropped.
    ///
    /// Returns `None` when PTX JIT is unavailable so callers fall back to `cuMemsetD8Async`.
    fn try_load_zero_kernels(&self, py: Python<'_>) -> PyResult<Option<NativeZeroKernels>> {
        let _keep = KeepCurrent::new(py)?;
        let loaded = ZeroKernels::try_load(&self.inner.ctx).map_err(|e| to_py_err(py, e))?;
        Ok(loaded.map(|kernels| NativeZeroKernels { kernels, _ctx: Arc::clone(&self.inner) }))
    }

    /// Wait on the host for all work queued in this context (`cuCtxSynchronize`).
    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        let _keep = KeepCurrent::new(py)?;
        self.inner.ctx.synchronize().map_err(|e| driver_err(py, "cuCtxSynchronize", e))
    }
}

/// Keeps a context's shared cuDNN handle alive across convolution loads.
#[pyclass(name = "NativeCudnnHandle", module = "tilefish._native", frozen)]
pub(crate) struct NativeCudnnHandle {
    _handle: CudnnHandle,
    _ctx: Arc<Ctx>,
}

/// Keeps a context's loaded embedded zeroing kernels (and underlying `CUlibrary`/`CUmodule`)
/// alive until released (for example on `tilefish.runtime.clear_caches()`).
#[pyclass(name = "NativeZeroKernels", module = "tilefish._native", frozen, weakref)]
pub(crate) struct NativeZeroKernels {
    // Drop kernels before `_ctx` so `cuLibraryUnload` / `cuModuleUnload` runs while the context is live.
    kernels: Arc<ZeroKernels>,
    _ctx: Arc<Ctx>,
}

#[pymethods]
impl NativeZeroKernels {
    /// Testing-only diagnostic: number of live `Arc<ZeroKernels>` owners sharing this loaded
    /// zeroing-kernel handle.
    #[getter]
    fn _strong_count(&self) -> usize {
        Arc::strong_count(&self.kernels)
    }
}

/// CUDA 12.4+ SM-partitioned green context backed by `tilefish::GreenContext`.
#[pyclass(name = "NativeGreenContext", module = "tilefish._native", frozen)]
pub(crate) struct NativeGreenContext {
    inner: Arc<GreenContext>,
    ctx: Arc<Ctx>,
}

impl NativeGreenContext {
    fn wrap(py: Python<'_>, gctx: GreenContext) -> PyResult<Self> {
        let inner = Arc::new(gctx);
        let ctx = Ctx::new_with_green(py, Arc::clone(inner.context()), Some(Arc::clone(&inner)))?;
        Ok(Self { inner, ctx })
    }
}

#[pymethods]
impl NativeGreenContext {
    /// Split `device` to obtain one green context with at least `min_sm_count` SMs.
    #[staticmethod]
    fn split(py: Python<'_>, device: usize, min_sm_count: u32) -> PyResult<Self> {
        if min_sm_count == 0 {
            return Err(to_py_err(py, Error::Unsupported("a green context requires min_sm_count >= 1".to_owned())));
        }
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let gctx = GreenContext::split(device, min_sm_count).map_err(|e| to_py_err(py, e))?;
        Self::wrap(py, gctx)
    }

    /// Split `device` into `count` disjoint, non-overlapping green contexts of at least `min_sm_count` SMs each.
    #[staticmethod]
    fn split_disjoint(py: Python<'_>, device: usize, count: u32, min_sm_count: u32) -> PyResult<Vec<Self>> {
        if count == 0 {
            return Err(to_py_err(py, Error::Unsupported("split_disjoint requires count >= 1".to_owned())));
        }
        if min_sm_count == 0 {
            return Err(to_py_err(py, Error::Unsupported("a green context requires min_sm_count >= 1".to_owned())));
        }
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let parts = GreenContext::split_disjoint(device, count, min_sm_count).map_err(|e| to_py_err(py, e))?;
        parts.into_iter().map(|g| Self::wrap(py, g)).collect()
    }

    /// Split `device` into one green context of at least `min_sm_count` SMs and an optional disjoint remainder green context.
    #[staticmethod]
    fn split_with_remainder(py: Python<'_>, device: usize, min_sm_count: u32) -> PyResult<(Self, Option<Self>)> {
        if min_sm_count == 0 {
            return Err(to_py_err(py, Error::Unsupported("a green context requires min_sm_count >= 1".to_owned())));
        }
        require_driver(py)?;
        let _keep = KeepCurrent::new(py)?;
        let (primary, rest) = GreenContext::split_with_remainder(device, min_sm_count).map_err(|e| to_py_err(py, e))?;
        let primary = Self::wrap(py, primary)?;
        let rest = match rest {
            Some(g) => Some(Self::wrap(py, g)?),
            None => None,
        };
        Ok((primary, rest))
    }

    #[getter]
    fn context(&self) -> NativeContext {
        NativeContext { inner: Arc::clone(&self.ctx) }
    }

    #[getter]
    fn device(&self) -> usize {
        self.inner.device_ordinal()
    }

    #[getter]
    fn sm_count(&self) -> u32 {
        self.inner.sm_count()
    }

    #[getter]
    fn total_sm_count(&self) -> u32 {
        self.inner.total_sm_count()
    }

    #[getter]
    fn cu_ctx(&self) -> usize {
        self.inner.context().cu_ctx() as usize
    }
}
