//! Quarantined FFI for CUDA 12 context-independent `CUlibrary` / `CUkernel` loading.
//!
//! All `unsafe` calls for `cuLibraryLoadData`, `cuLibraryUnload`, `cuLibraryGetKernel`, `cuKernelGetParamInfo`,
//! `cuKernelGetAttribute`, `cuKernelSetAttribute`, and `cuKernelGetFunction` live in this module. Sharing a
//! single `CUlibrary` across a device's primary context and all same-device [`crate::GreenContext`] SM partitions
//! avoids repeating cubin module loading per worker while preserving per-context `CUfunction` handles and strict
//! hardware SM-partition isolation.

use std::ffi::{CString, c_void};
use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError, sys};

use crate::error::{Error, Result};

/// Owned handle to a context-independent CUDA 12 `CUlibrary` (`Send + Sync`).
///
/// Unloaded via `cuLibraryUnload` when the last [`LibraryFunction`] (and thus last [`crate::Kernel`]) referencing it
/// is dropped.
pub(crate) struct LoadedLibrary {
    raw: sys::CUlibrary,
}

impl std::fmt::Debug for LoadedLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedLibrary").field("raw", &self.raw).finish()
    }
}

// SAFETY: Per the CUDA 12 Driver API, a `CUlibrary` handle is context-independent and thread-safe to query
// (`cuLibraryGetKernel`, `cuKernelGetParamInfo`, `cuKernelGetAttribute`, `cuKernelSetAttribute`,
// `cuKernelGetFunction`). Unloading happens once in `Drop` when no `Arc<LoadedLibrary>` references remain.
#[allow(unsafe_code)]
unsafe impl Send for LoadedLibrary {}
#[allow(unsafe_code)]
unsafe impl Sync for LoadedLibrary {}

impl Drop for LoadedLibrary {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was returned by `cuLibraryLoadData` and is unloaded once here after every
            // `LibraryFunction` holding an `Arc<LoadedLibrary>` has been dropped; failures are ignored in `Drop`.
            let _ = unsafe { sys::cuLibraryUnload(self.raw) };
        }
    }
}

/// Context-bound `CUfunction` resolved from a shared [`LoadedLibrary`] via `cuKernelGetFunction`.
///
/// Retains an `Arc<LoadedLibrary>` so `cuLibraryUnload` cannot run while the function handle is live.
pub(crate) struct LibraryFunction {
    raw: sys::CUfunction,
    library: Arc<LoadedLibrary>,
}

impl std::fmt::Debug for LibraryFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LibraryFunction").field("raw", &self.raw).field("library", &self.library).finish()
    }
}

// SAFETY: A `CUfunction` resolved via `cuKernelGetFunction` is immutable and safe to send/share across threads
// provided callers bind the owning `CUcontext` before calling driver APIs (`cuFuncLoad`, `cuLaunchKernel`,
// `cuLaunchKernelEx`). `self.library` keeps the underlying `CUlibrary` alive.
#[allow(unsafe_code)]
unsafe impl Send for LibraryFunction {}
#[allow(unsafe_code)]
unsafe impl Sync for LibraryFunction {}

impl LibraryFunction {
    pub(crate) fn cu_function(&self) -> sys::CUfunction {
        self.raw
    }

    pub(crate) fn library(&self) -> &Arc<LoadedLibrary> {
        &self.library
    }
}

impl LoadedLibrary {
    /// Load a verified cubin image into a context-independent `CUlibrary` via `cuLibraryLoadData`.
    #[allow(unsafe_code)]
    pub(crate) fn load_cubin(cubin: &[u8]) -> Result<Arc<Self>> {
        crate::ffi::require_driver(crate::ffi::driver_version()?)?;
        if cubin.is_empty() {
            return Err(Error::Manifest("cannot load an empty cubin into a CUlibrary".to_owned()));
        }
        let mut raw: sys::CUlibrary = std::ptr::null_mut();
        // SAFETY: `raw` is a live local; `cubin.as_ptr()` points to a verified cubin image valid for the duration
        // of `cuLibraryLoadData` (which copies/parses the binary before returning); zero JIT and library options
        // are passed with null option pointers; driver >= 12.4 was verified above.
        unsafe {
            sys::cuLibraryLoadData(
                &mut raw,
                cubin.as_ptr().cast::<c_void>(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        }
        .result()
        .map_err(Error::driver("cuLibraryLoadData"))?;
        Ok(Arc::new(Self { raw }))
    }

    /// Load a PTX source image into a context-independent `CUlibrary` via `cuLibraryLoadData`.
    #[allow(unsafe_code)]
    pub(crate) fn load_ptx(ptx: &str) -> Result<Arc<Self>> {
        crate::ffi::require_driver(crate::ffi::driver_version()?)?;
        if ptx.is_empty() {
            return Err(Error::Manifest("cannot load empty PTX into a CUlibrary".to_owned()));
        }
        let c_ptx = CString::new(ptx).map_err(|_| Error::Unsupported("embedded PTX contains a NUL byte".to_owned()))?;
        let mut raw: sys::CUlibrary = std::ptr::null_mut();
        // SAFETY: `raw` is a live local; `c_ptx.as_ptr()` is a valid NUL-terminated PTX string for the duration of
        // `cuLibraryLoadData` (which compiles/copies before returning); zero options are passed with null pointers;
        // driver >= 12.4 was verified above.
        unsafe {
            sys::cuLibraryLoadData(
                &mut raw,
                c_ptx.as_ptr().cast::<c_void>(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        }
        .result()
        .map_err(Error::driver("cuLibraryLoadData(PTX)"))?;
        Ok(Arc::new(Self { raw }))
    }

    /// Look up the context-independent `CUkernel` for `symbol` inside this library.
    #[allow(unsafe_code)]
    pub(crate) fn get_kernel(&self, symbol: &str) -> Result<sys::CUkernel> {
        let c_symbol =
            CString::new(symbol).map_err(|_| Error::Unsupported(format!("the symbol {symbol:?} has a NUL byte")))?;
        let mut kernel: sys::CUkernel = std::ptr::null_mut();
        // SAFETY: `self.raw` is a live `CUlibrary`, `kernel` is a live local, and `c_symbol` is a valid NUL-terminated string.
        unsafe { sys::cuLibraryGetKernel(&mut kernel, self.raw, c_symbol.as_ptr()) }
            .result()
            .map_err(Error::driver("cuLibraryGetKernel"))?;
        Ok(kernel)
    }

    /// Query `(offset, size)` in bytes for every parameter of `kernel` via `cuKernelGetParamInfo`.
    #[allow(unsafe_code)]
    pub(crate) fn kernel_param_info(kernel: sys::CUkernel) -> Result<Vec<(usize, usize)>> {
        crate::ffi::require_driver(crate::ffi::driver_version()?)?;
        let mut info = Vec::new();
        loop {
            let (mut offset, mut size) = (0usize, 0usize);
            // SAFETY: `kernel` is a live `CUkernel` from a loaded `CUlibrary`; `offset` and `size` are live locals.
            // Passing an index past the last parameter returns `CUDA_ERROR_INVALID_VALUE` (terminating the loop), not UB.
            let status = unsafe { sys::cuKernelGetParamInfo(kernel, info.len(), &mut offset, &mut size) };
            match status {
                sys::CUresult::CUDA_SUCCESS => info.push((offset, size)),
                sys::CUresult::CUDA_ERROR_INVALID_VALUE => return Ok(info),
                other => return Err(Error::driver("cuKernelGetParamInfo")(DriverError(other))),
            }
        }
    }

    /// Query a device-scoped kernel attribute via `cuKernelGetAttribute`.
    #[allow(unsafe_code)]
    pub(crate) fn kernel_attribute(
        kernel: sys::CUkernel,
        attr: sys::CUfunction_attribute,
        dev: sys::CUdevice,
    ) -> Result<i32> {
        let mut value = 0i32;
        // SAFETY: `kernel` is a live `CUkernel`, `dev` is a valid `CUdevice` handle, and `value` is a live local.
        unsafe { sys::cuKernelGetAttribute(&mut value, attr, kernel, dev) }
            .result()
            .map_err(Error::driver("cuKernelGetAttribute"))?;
        Ok(value)
    }

    /// Set a device-scoped kernel attribute (such as `MAX_DYNAMIC_SHARED_SIZE_BYTES`) via `cuKernelSetAttribute`.
    #[allow(unsafe_code)]
    pub(crate) fn set_kernel_attribute(
        kernel: sys::CUkernel,
        attr: sys::CUfunction_attribute,
        val: i32,
        dev: sys::CUdevice,
    ) -> Result<()> {
        // SAFETY: `kernel` is a live `CUkernel` and `dev` is a valid `CUdevice` handle.
        unsafe { sys::cuKernelSetAttribute(attr, val, kernel, dev) }
            .result()
            .map_err(Error::driver("cuKernelSetAttribute"))
    }

    /// Resolve the context-bound `CUfunction` handle for `kernel` in `ctx` via `cuKernelGetFunction`.
    #[allow(unsafe_code)]
    pub(crate) fn kernel_function(
        self: &Arc<Self>,
        ctx: &CudaContext,
        kernel: sys::CUkernel,
    ) -> Result<LibraryFunction> {
        ctx.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
        let mut func: sys::CUfunction = std::ptr::null_mut();
        // SAFETY: `ctx` is current on this thread, `kernel` is a live `CUkernel` belonging to `self`, and `func` is a live local.
        unsafe { sys::cuKernelGetFunction(&mut func, kernel) }
            .result()
            .map_err(Error::driver("cuKernelGetFunction"))?;
        Ok(LibraryFunction { raw: func, library: Arc::clone(self) })
    }
}
