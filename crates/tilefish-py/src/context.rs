//! Phase 2 (GPU): CUDA context management, stream borrowing, and PyTorch CUDA library preloading.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use pyo3::prelude::*;
use tilefish::cudarc::driver::sys::{self, CUcontext, CUstream};
use tilefish::cudarc::driver::{CudaContext, CudaStream, DriverError, result};
use tilefish::{Arch, CublasLtHandle, CudnnHandle, Error, GreenContext, ZeroKernels};

use crate::error::{runtime_err, to_py_err};

static DRIVER: OnceLock<bool> = OnceLock::new();

/// Minimum CUDA driver version that provides `cuStreamGetId` (CUDA 12.0: `major * 1000 + minor * 10`).
const STREAM_ID_MIN_DRIVER: i32 = 12000;

static DRIVER_VERSION: OnceLock<i32> = OnceLock::new();

pub(crate) fn require_driver(py: Python<'_>) -> PyResult<()> {
    if *DRIVER.get_or_init(tilefish::driver_available) {
        Ok(())
    } else {
        Err(runtime_err(py, "no NVIDIA CUDA driver is available on this machine"))
    }
}

fn check_driver_version(version: i32, min_version: i32, symbol: &str) -> Result<(), Error> {
    if version < min_version {
        return Err(Error::Unsupported(format!(
            "the CUDA driver of this machine is {}.{}, but {symbol} needs {}.{} or newer: update the driver",
            version / 1000,
            (version % 1000) / 10,
            min_version / 1000,
            (min_version % 1000) / 10,
        )));
    }
    Ok(())
}

/// Refuse drivers older than CUDA 12.0 before calling `cuStreamGetId` (cudarc panics when a
/// dynamically loaded driver symbol is absent). Cached after the first successful query so the
/// hot path makes zero driver calls.
fn require_stream_id_driver(py: Python<'_>) -> PyResult<()> {
    let version = if let Some(&v) = DRIVER_VERSION.get() {
        v
    } else {
        let mut v = 0i32;
        // SAFETY: `v` is a valid out-pointer; `require_driver` confirmed `libcuda` is loaded, and
        // `cuDriverGetVersion` exists in every CUDA driver (callable before `cuInit`).
        unsafe { sys::cuDriverGetVersion(&mut v) }.result().map_err(|e| driver_err(py, "cuDriverGetVersion", e))?;
        *DRIVER_VERSION.get_or_init(|| v)
    };
    check_driver_version(version, STREAM_ID_MIN_DRIVER, "cuStreamGetId").map_err(|e| to_py_err(py, e))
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
        unsafe { sys::cuCtxGetCurrent(&mut previous) }.result().map_err(|e| driver_err(py, "cuCtxGetCurrent", e))?;
        // SAFETY: primary context is active; balanced by `primary_ctx::release` on drop (or error below).
        let pctx =
            unsafe { result::primary_ctx::retain(dev) }.map_err(|e| driver_err(py, "cuDevicePrimaryCtxRetain", e))?;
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
/// The legacy default stream (`0`) cannot capture in CUDA and returns `false` without a driver call, and so
/// does any stream before the driver is initialized in this process (`CUDA_ERROR_NOT_INITIALIZED`: no stream
/// exists yet). When `device` is given and the calling thread has no current `CUcontext`
/// (`CUDA_ERROR_INVALID_CONTEXT`), temporarily binds that device's active primary context, retries
/// `cuStreamIsCapturing`, and restores the previous thread context without touching any stream.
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
        sys::CUresult::CUDA_ERROR_NOT_INITIALIZED => Ok(false),
        sys::CUresult::CUDA_ERROR_INVALID_CONTEXT => {
            let Some(dev_idx) = device else {
                return Err(driver_err(
                    py,
                    "cuStreamIsCapturing",
                    DriverError(sys::CUresult::CUDA_ERROR_INVALID_CONTEXT),
                ));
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

/// The id of the stream a raw `CUstream` handle names (`cuStreamGetId`, CUDA 12.0 and later: unique among the streams
/// of the process and never given to another one, unlike the handle, which the driver hands to the next stream it makes
/// as soon as the stream it named is destroyed, even with work still queued on it). The legacy and per-thread default
/// streams (`0`/`0x1`, `0x2`) answer for the calling thread's current context; note that querying the legacy default
/// stream (`0`/`0x1`) while a blocking stream is capturing a CUDA graph returns `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`
/// and invalidates that capture. When `device` is given and the calling thread has no current `CUcontext`
/// (`CUDA_ERROR_INVALID_CONTEXT`), that device's active primary context is made current for the query alone, as
/// [`stream_is_capturing`] does. The handle must name a live stream.
#[pyfunction]
#[pyo3(signature = (stream_ptr, device=None))]
pub(crate) fn stream_id(py: Python<'_>, stream_ptr: usize, device: Option<i32>) -> PyResult<u64> {
    require_driver(py)?;
    require_stream_id_driver(py)?;
    let mut id: std::ffi::c_ulonglong = 0;
    // SAFETY: caller provides a live CUstream handle; `id` is a valid out-pointer.
    match unsafe { sys::cuStreamGetId(stream_ptr as CUstream, &mut id) } {
        sys::CUresult::CUDA_SUCCESS => Ok(id),
        sys::CUresult::CUDA_ERROR_INVALID_CONTEXT => {
            let invalid = || driver_err(py, "cuStreamGetId", DriverError(sys::CUresult::CUDA_ERROR_INVALID_CONTEXT));
            let Some(dev_idx) = device else {
                return Err(invalid());
            };
            let Some(_guard) = ScopedPrimaryCtx::enter_if_active(py, dev_idx)? else {
                return Err(invalid());
            };
            // SAFETY: caller provides a live CUstream handle; `dev_idx`'s primary context is current on this thread; `id` is a valid out-pointer.
            unsafe { sys::cuStreamGetId(stream_ptr as CUstream, &mut id) }
                .result()
                .map_err(|e| driver_err(py, "cuStreamGetId", e))?;
            Ok(id)
        }
        other => Err(driver_err(py, "cuStreamGetId", DriverError(other))),
    }
}

/// Set the calling thread's stream-capture interaction mode (`cuThreadExchangeStreamCaptureMode`: `0` global, `1`
/// thread-local, `2` relaxed) and return the mode it had, or `None` (nothing set) when no CUDA driver is available or
/// the driver is not initialized in this process (no stream can be capturing then).
#[pyfunction]
pub(crate) fn exchange_stream_capture_mode(py: Python<'_>, mode: u32) -> PyResult<Option<u32>> {
    if !driver_available() {
        return Ok(None);
    }
    let mut value = match mode {
        0 => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
        1 => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        2 => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
        _ => return Err(runtime_err(py, format!("there is no stream-capture mode {mode}"))),
    };
    // SAFETY: `value` is a valid in/out pointer.
    match unsafe { sys::cuThreadExchangeStreamCaptureMode(&mut value) } {
        sys::CUresult::CUDA_SUCCESS => Ok(Some(value as u32)),
        sys::CUresult::CUDA_ERROR_NOT_INITIALIZED => Ok(None),
        other => Err(driver_err(py, "cuThreadExchangeStreamCaptureMode", DriverError(other))),
    }
}

/// Whether the calling thread is capturing a CUDA graph in the `global` or `thread_local` mode: asked with a host query
/// of a new event (`cuEventQuery`, with the thread's mode `THREAD_LOCAL`), which the driver refuses then, and which
/// ends that capture as invalidated. Another thread's capture does not make the query fail. A capture of this thread in
/// the `relaxed` mode is not seen. `false` without a CUDA driver, before the driver is initialized, and on a thread with
/// no current context.
#[pyfunction]
pub(crate) fn this_thread_is_capturing(py: Python<'_>) -> PyResult<bool> {
    if !driver_available() {
        return Ok(false);
    }
    let mut current: CUcontext = std::ptr::null_mut();
    // SAFETY: `current` is a valid out-pointer.
    match unsafe { sys::cuCtxGetCurrent(&mut current) } {
        sys::CUresult::CUDA_SUCCESS if !current.is_null() => {}
        sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_NOT_INITIALIZED => return Ok(false),
        other => return Err(driver_err(py, "cuCtxGetCurrent", DriverError(other))),
    }
    let mut mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
    // SAFETY: `mode` is a valid in/out pointer.
    unsafe { sys::cuThreadExchangeStreamCaptureMode(&mut mode) }
        .result()
        .map_err(|e| driver_err(py, "cuThreadExchangeStreamCaptureMode", e))?;
    let mut event: sys::CUevent = std::ptr::null_mut();
    // SAFETY: `event` is a valid out-pointer; a context is current.
    let created = unsafe { sys::cuEventCreate(&mut event, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
    let queried = if created == sys::CUresult::CUDA_SUCCESS {
        // SAFETY: `event` was just created (never recorded: complete) and is destroyed right after.
        let queried = unsafe { sys::cuEventQuery(event) };
        // SAFETY: as above.
        let _ = unsafe { sys::cuEventDestroy_v2(event) };
        queried
    } else {
        created
    };
    // SAFETY: gives the thread back the mode it had.
    let _ = unsafe { sys::cuThreadExchangeStreamCaptureMode(&mut mode) };
    match queried {
        sys::CUresult::CUDA_SUCCESS => Ok(false),
        sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED | sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {
            Ok(true)
        }
        other => {
            let call = if created == sys::CUresult::CUDA_SUCCESS { "cuEventQuery" } else { "cuEventCreate" };
            Err(driver_err(py, call, DriverError(other)))
        }
    }
}

/// Make the primary context of `device` current on the calling thread when no context is (what the CUDA runtime does
/// at a thread's first call), without touching any stream: `true` when a context is current after the call, `false`
/// (nothing done) when the device's primary context is not active.
#[pyfunction]
pub(crate) fn bind_primary_context(py: Python<'_>, device: i32) -> PyResult<bool> {
    require_driver(py)?;
    result::init().map_err(|e| driver_err(py, "cuInit", e))?;
    let mut current: CUcontext = std::ptr::null_mut();
    // SAFETY: `current` is a valid out-pointer; driver is initialized.
    unsafe { sys::cuCtxGetCurrent(&mut current) }.result().map_err(|e| driver_err(py, "cuCtxGetCurrent", e))?;
    if !current.is_null() {
        return Ok(true);
    }
    let dev = result::device::get(device).map_err(|e| driver_err(py, "cuDeviceGet", e))?;
    let (mut flags, mut active) = (0u32, 0i32);
    // SAFETY: valid out-pointers for an existing device.
    unsafe { sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active) }
        .result()
        .map_err(|e| driver_err(py, "cuDevicePrimaryCtxGetState", e))?;
    if active == 0 {
        return Ok(false);
    }
    // SAFETY: the primary context is active; the retain is given back right after, the context staying alive with the
    // retain that made it active (the CUDA runtime's), as when the runtime binds it to a thread.
    let pctx =
        unsafe { result::primary_ctx::retain(dev) }.map_err(|e| driver_err(py, "cuDevicePrimaryCtxRetain", e))?;
    // SAFETY: `pctx` is a live context.
    let set = unsafe { result::ctx::set_current(pctx) };
    // SAFETY: balances the retain above.
    let _ = unsafe { result::primary_ctx::release(dev) };
    set.map_err(|e| driver_err(py, "cuCtxSetCurrent", e))?;
    Ok(true)
}

/// What [`synchronize_streams`] met.
enum StreamsWait {
    Done,
    /// This stream is capturing a CUDA graph.
    Capturing(usize),
    /// A blocking stream of the context is capturing, so the legacy stream cannot be waited for.
    BlockingCapture,
    Failed(&'static str, DriverError),
}

const CAPTURE_NONE: sys::CUstreamCaptureStatus = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;

/// The legacy default stream's handle (`CU_STREAM_LEGACY`).
const LEGACY_STREAM: usize = 0x1;

fn wait_streams(streams: &[usize]) -> StreamsWait {
    let mut waited = Vec::new();
    let mut legacy = false;
    for &stream in streams {
        if stream <= 0x2 {
            legacy = true; // the legacy stream itself, or a per-thread default stream (of whichever thread)
            continue;
        }
        let mut status = CAPTURE_NONE;
        // SAFETY: `status` is a valid out-pointer; `stream` is a live stream (the caller's contract).
        match unsafe { sys::cuStreamIsCapturing(stream as CUstream, &mut status) } {
            sys::CUresult::CUDA_SUCCESS if status == CAPTURE_NONE => waited.push(stream),
            sys::CUresult::CUDA_SUCCESS => return StreamsWait::Capturing(stream),
            other => return StreamsWait::Failed("cuStreamIsCapturing", DriverError(other)),
        }
    }
    if legacy {
        let mut status = CAPTURE_NONE;
        // SAFETY: as above; asking the legacy stream fails (and only fails) while a blocking stream is capturing.
        match unsafe { sys::cuStreamIsCapturing(LEGACY_STREAM as CUstream, &mut status) } {
            sys::CUresult::CUDA_SUCCESS => {}
            sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_IMPLICIT => return StreamsWait::BlockingCapture,
            other => return StreamsWait::Failed("cuStreamIsCapturing", DriverError(other)),
        }
        waited.push(LEGACY_STREAM);
    }
    for stream in waited {
        // SAFETY: a live stream (or the legacy stream of the current context), not capturing when it was asked.
        if let Err(e) = unsafe { result::stream::synchronize(stream as CUstream) } {
            return StreamsWait::Failed("cuStreamSynchronize", e);
        }
    }
    StreamsWait::Done
}

/// Wait on the host for the work queued on each of `streams` (raw `CUstream` handles of device `device`, whose primary
/// context is made current for the calls), without `cuCtxSynchronize`, which fails while any stream of the context is
/// capturing a CUDA graph, on any thread and in any capture mode, and invalidates that capture.
///
/// Refused (`TilefishRuntimeError`, nothing waited for) when one of `streams` is capturing. The legacy and per-thread
/// default streams (`0`, `1`, `2`) are waited for through the legacy stream, whose `cuStreamSynchronize` waits for every
/// thread's per-thread default stream and every blocking stream of the context; that is refused while a blocking
/// stream of the context is capturing. Every handle must name a live stream: the driver reads the stream a handle
/// points to, and a destroyed one may be freed memory (give the streams of others to [`drain_device`] instead). A
/// capture that begins on a stream between its query and its wait is broken by the wait (a window of microseconds).
/// Nothing is waited for when the device's primary context is not active (nothing ran on it). The GIL is released
/// while the host waits.
#[pyfunction]
pub(crate) fn synchronize_streams(py: Python<'_>, device: i32, streams: Vec<usize>) -> PyResult<()> {
    if streams.is_empty() {
        return Ok(());
    }
    require_driver(py)?;
    let Some(_guard) = ScopedPrimaryCtx::enter_if_active(py, device)? else {
        return Ok(());
    };
    match py.allow_threads(|| wait_streams(&streams)) {
        StreamsWait::Done => Ok(()),
        StreamsWait::Capturing(stream) => Err(runtime_err(
            py,
            format!(
                "stream {stream:#x} of device {device} is capturing a CUDA graph, and what was queued on it cannot be waited for during the \
                 capture (a wait would break it): nothing was released; call it again after the capture ends"
            ),
        )),
        StreamsWait::BlockingCapture => Err(runtime_err(
            py,
            format!(
                "a blocking stream of device {device} is capturing a CUDA graph, and the legacy or per-thread default streams cannot be waited \
                 for during that capture (a wait would break it): nothing was released; call it again after the capture ends"
            ),
        )),
        StreamsWait::Failed(call, e) => Err(driver_err(py, call, e)),
    }
}

/// Wait on the host for all the work queued in the primary context of `device`, on every stream (destroyed ones too),
/// without a handle of any stream and without `cuCtxSynchronize`: a `cuMemFree` of a small allocation does not return
/// before that work has run, and no capture refuses it (or is broken by it) while the calling thread's capture mode is
/// `THREAD_LOCAL`, whatever the capture mode of another thread's capture (measured on the driver; the streams being
/// captured have nothing queued). Nothing is waited for when the device's primary context is not active. Refused
/// (`TilefishRuntimeError`, nothing waited for) when the device has no memory left for those 256 bytes. The GIL is
/// released while the host waits.
#[pyfunction]
pub(crate) fn drain_device(py: Python<'_>, device: i32) -> PyResult<()> {
    require_driver(py)?;
    let Some(_guard) = ScopedPrimaryCtx::enter_if_active(py, device)? else {
        return Ok(());
    };
    let freed = py.allow_threads(|| {
        let mut ptr: sys::CUdeviceptr = 0;
        // SAFETY: `ptr` is a valid out-pointer; the primary context is current.
        unsafe { sys::cuMemAlloc_v2(&mut ptr, 256) }.result().map_err(|e| ("cuMemAlloc", e))?;
        // SAFETY: `ptr` was just allocated in this context and is used by nothing.
        unsafe { sys::cuMemFree_v2(ptr) }.result().map_err(|e| ("cuMemFree", e))
    });
    freed.map_err(|(call, e)| match e.0 {
        sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY => runtime_err(
            py,
            format!(
                "device {device} has no memory left for the 256 bytes that are allocated and freed to wait for the work queued on it (an \
                 ordering=\"stream\" arena is bound to a stream torch did not make, whose handle is not used): nothing was released; free some \
                 device memory (torch.cuda.empty_cache(), say) and call it again"
            ),
        ),
        _ => driver_err(py, call, e),
    })
}

/// Whether a CUDA graph still exists: [`watch_graph`] makes the graph hold a user object (`cuUserObjectCreate`), whose
/// destructor the driver runs once the graph, and every graph exec instantiated from it, is destroyed and their launches
/// have run (measured: at once when nothing is queued, when the capture into the graph fails, or after the last queued
/// replay).
#[pyclass(name = "NativeGraphWatch", module = "tilefish._native", frozen)]
pub(crate) struct NativeGraphWatch {
    alive: Arc<AtomicBool>,
}

#[pymethods]
impl NativeGraphWatch {
    /// `False` once the graph and the execs made from it are destroyed.
    #[getter]
    fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }
}

/// The destructor of the user object of [`watch_graph`] (called by the driver, maybe on a thread of its own, once).
unsafe extern "C" fn graph_released(ptr: *mut c_void) {
    // SAFETY: `ptr` is the `Box<Arc<AtomicBool>>` that `watch_graph` gave the user object, which the driver releases once.
    let alive = unsafe { Box::from_raw(ptr.cast::<Arc<AtomicBool>>()) };
    alive.store(false, Ordering::Release);
}

/// Watch the CUDA graph `graph` (a raw `CUgraph`, such as the one a stream is being captured into, which
/// `cuStreamGetCaptureInfo` gives): see [`NativeGraphWatch`]. The graph takes the only reference to the user object.
#[pyfunction]
pub(crate) fn watch_graph(py: Python<'_>, graph: usize) -> PyResult<NativeGraphWatch> {
    require_driver(py)?;
    let alive = Arc::new(AtomicBool::new(true));
    let data = Box::into_raw(Box::new(Arc::clone(&alive)));
    let mut object: sys::CUuserObject = std::ptr::null_mut();
    let flags = sys::CUuserObject_flags::CU_USER_OBJECT_NO_DESTRUCTOR_SYNC as u32;
    // SAFETY: `object` is a valid out-pointer; `data` is handed to `graph_released` when the object is released.
    let created = unsafe { sys::cuUserObjectCreate(&mut object, data.cast(), Some(graph_released), 1, flags) };
    if created != sys::CUresult::CUDA_SUCCESS {
        // SAFETY: no user object took `data`.
        drop(unsafe { Box::from_raw(data) });
        return Err(driver_err(py, "cuUserObjectCreate", DriverError(created)));
    }
    let moved = sys::CUuserObjectRetain_flags::CU_GRAPH_USER_OBJECT_MOVE as u32;
    // SAFETY: `graph` is a live graph (the caller's contract); the reference of `object` moves into it.
    let retained = unsafe { sys::cuGraphRetainUserObject(graph as sys::CUgraph, object, 1, moved) };
    if retained != sys::CUresult::CUDA_SUCCESS {
        // SAFETY: the reference was not moved: releasing it runs `graph_released`, which frees `data`.
        let _ = unsafe { sys::cuUserObjectRelease(object, 1) };
        return Err(driver_err(py, "cuGraphRetainUserObject", DriverError(retained)));
    }
    Ok(NativeGraphWatch { alive })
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

    /// The cuBLASLt handle the GEMMs of this context share, when one is alive (`None` otherwise: this never makes one).
    /// Holding it keeps the handle alive after the last GEMM is dropped: `cublasLtDestroy` waits for the whole device,
    /// which breaks a CUDA graph that another thread is capturing.
    fn cublaslt_handle(&self) -> Option<NativeCublasLtHandle> {
        CublasLtHandle::existing(&self.inner.ctx)
            .map(|handle| NativeCublasLtHandle { _handle: handle, _ctx: Arc::clone(&self.inner) })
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

/// Keeps a context's shared cuBLASLt handle alive (`NativeContext.cublaslt_handle`).
#[pyclass(name = "NativeCublasLtHandle", module = "tilefish._native", frozen)]
pub(crate) struct NativeCublasLtHandle {
    _handle: CublasLtHandle,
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
