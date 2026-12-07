//! Embedded PTX zeroing kernels for small plan `memset` steps (`docs/en/plan-schema-1.md`, section 7.6).
//!
//! For buffers up to [`ZERO_KERNEL_MAX_BYTES`] (1 MiB), launching a tiny compute kernel avoids the compute-to-memset
//! transition overhead that `cuMemsetD8Async` incurs on small buffers in both CUDA graphs and eager streams, while
//! keeping buffers larger than [`ZERO_KERNEL_MAX_BYTES`] on `cuMemsetD8Async`.
//!
//! The PTX text (`src/zero.ptx`) is identical to Python's `tilefish._zero.ZERO_PTX`, and [`plan_zero`] computes the
//! exact same launch geometry as Python's `tilefish._zero.plan_zero` (held equal by unit tests). On CUDA 12.4+
//! primary and same-device [`crate::GreenContext`] partitions, one context-independent `CUlibrary` is compiled per
//! physical device and shared across contexts, while each context caches its eagerly loaded (`cuFuncLoad`) function
//! handles so launches never trigger lazy loading inside a CUDA graph capture.
//!
//! The zeroing kernels are always launched with plain `cuLaunchKernel` (never programmatic dependent launch), so an
//! upstream kernel to a zeroing step keeps a `DEFAULT` dependency edge and never overlaps an arena reuse boundary.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, result, sys};
use cudarc::nvrtc::Ptx;

use crate::error::{Error, Result};
use crate::ffi;
use crate::ffi::green::DeviceCacheDomain;
use crate::ffi::library::{LibraryFunction, LoadedLibrary};

/// Byte-size ceiling (inclusive) below which a plan `memset` step runs the embedded zeroing kernel instead of
/// `cuMemsetD8Async` (both eager and CUDA graph capture).
pub const ZERO_KERNEL_MAX_BYTES: usize = 1 << 20;

/// Whether a CUDA driver status indicates PTX JIT is unavailable or refused for the embedded zeroing kernel,
/// allowing a safe fallback to `cuMemsetD8Async`.
pub(crate) fn is_ptx_jit_fallback_status(status: sys::CUresult) -> bool {
    matches!(
        status,
        sys::CUresult::CUDA_ERROR_JIT_COMPILATION_DISABLED
            | sys::CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION
            | sys::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU
            | sys::CUresult::CUDA_ERROR_INVALID_PTX
            | sys::CUresult::CUDA_ERROR_JIT_COMPILER_NOT_FOUND
    )
}

/// Whether numeric CUDA driver error code `code` triggers the PTX JIT fallback to `cuMemsetD8Async`.
///
/// Matches Python's `tilefish._zero.is_ptx_jit_fallback_code` exactly (held equal by unit tests).
pub fn is_ptx_jit_fallback_code(code: u32) -> bool {
    code == sys::CUresult::CUDA_ERROR_JIT_COMPILATION_DISABLED as u32
        || code == sys::CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION as u32
        || code == sys::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU as u32
        || code == sys::CUresult::CUDA_ERROR_INVALID_PTX as u32
        || code == sys::CUresult::CUDA_ERROR_JIT_COMPILER_NOT_FOUND as u32
}

pub(crate) fn is_ptx_jit_fallback_error(err: &Error) -> bool {
    matches!(err, Error::Driver { source, .. } if is_ptx_jit_fallback_status(source.0))
}

const ZERO_MAX_BLOCKS: u32 = 4096;
const ZERO_MAX_THREADS: u32 = 256;
const ZERO_WARP_SIZE: u32 = 32;

const ZERO_PTX: &str = include_str!("zero.ptx");
const FN_V4: &str = "tilefish_zero_v4";
const FN_BYTES: &str = "tilefish_zero_bytes";

/// Launch plan for zeroing `bytes` bytes starting at device address `dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroDispatch {
    /// Zero bytes: nothing to enqueue.
    Noop,
    /// Above [`ZERO_KERNEL_MAX_BYTES`]: enqueue `cuMemsetD8Async`.
    Memset,
    /// Up to [`ZERO_KERNEL_MAX_BYTES`]: launch one of the embedded zeroing kernels via `cuLaunchKernel`.
    Kernel {
        /// `true` for `tilefish_zero_v4(dst, nvecs)` (16-byte aligned address and length); `false` for
        /// `tilefish_zero_bytes(dst, nbytes)` (arbitrary alignment and length).
        use_v4: bool,
        /// 1-D grid dimension (`gridDimX`).
        grid_x: u32,
        /// 1-D block dimension (`blockDimX`, always a multiple of 32 in `32..=256`).
        block_x: u32,
        /// Second kernel parameter: 16-byte vector count when `use_v4` is `true`, otherwise byte count.
        count: u64,
    },
}

/// Compute the zeroing dispatch and launch geometry for `bytes` bytes at `dst`.
///
/// Matches Python's `tilefish._zero.plan_zero` exactly.
pub fn plan_zero(dst: u64, bytes: usize) -> ZeroDispatch {
    if bytes == 0 {
        return ZeroDispatch::Noop;
    }
    if bytes > ZERO_KERNEL_MAX_BYTES {
        return ZeroDispatch::Memset;
    }
    let bytes_u64 = bytes as u64;
    let use_v4 = ((dst | bytes_u64) & 15) == 0;
    let nvecs = if use_v4 { bytes_u64 >> 4 } else { bytes_u64.div_ceil(16) };
    let block_x = if nvecs >= u64::from(ZERO_MAX_THREADS) {
        ZERO_MAX_THREADS
    } else {
        (nvecs.div_ceil(u64::from(ZERO_WARP_SIZE)).max(1) as u32) * ZERO_WARP_SIZE
    };
    let grid_x = nvecs.div_ceil(u64::from(block_x)).clamp(1, u64::from(ZERO_MAX_BLOCKS)) as u32;
    let count = if use_v4 { nvecs } else { bytes_u64 };
    ZeroDispatch::Kernel { use_v4, grid_x, block_x, count }
}

enum ZeroFunctions {
    Library { v4: LibraryFunction, bytes: LibraryFunction },
    Module { v4: CudaFunction, bytes: CudaFunction, _module: Arc<CudaModule> },
}

impl std::fmt::Debug for ZeroFunctions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Library { v4, bytes } => f.debug_struct("Library").field("v4", v4).field("bytes", bytes).finish(),
            Self::Module { .. } => f.debug_struct("Module").finish_non_exhaustive(),
        }
    }
}

impl ZeroFunctions {
    fn v4_cu_function(&self) -> sys::CUfunction {
        match self {
            Self::Library { v4, .. } => v4.cu_function(),
            Self::Module { v4, .. } => v4.cu_function(),
        }
    }

    fn bytes_cu_function(&self) -> sys::CUfunction {
        match self {
            Self::Library { bytes, .. } => bytes.cu_function(),
            Self::Module { bytes, .. } => bytes.cu_function(),
        }
    }
}

/// Loaded zeroing kernels for one CUDA context (`Send + Sync`).
///
/// Keeps the underlying `CUlibrary` (shared across same-device primary and [`crate::GreenContext`] contexts) or
/// `CUmodule` (for legacy isolated contexts) and its owning [`CudaContext`] alive; both functions are eagerly
/// loaded via `cuFuncLoad` so launches inside a CUDA graph capture never trigger lazy loading.
#[derive(Debug)]
pub struct ZeroKernels {
    // Functions first so their library/module drops before the owning context.
    functions: ZeroFunctions,
    context: Arc<CudaContext>,
}

enum ZeroCacheEntry<T, C> {
    Loaded(Weak<T>),
    /// PTX JIT failed with a fallback error code for this context (e.g. `CUDA_DISABLE_PTX_JIT=1` with a cold cache).
    /// Holding a `Weak<C>` binds the negative entry to this context's lifetime without blocking `GreenContext::try_destroy`.
    Fallback(Weak<C>),
}

impl<T, C> ZeroCacheEntry<T, C> {
    fn is_live(&self) -> bool {
        match self {
            Self::Loaded(w) => w.strong_count() > 0,
            Self::Fallback(w) => w.strong_count() > 0,
        }
    }
}

enum DeferredZeroHandle {
    Library { _lib: Arc<LoadedLibrary> },
    Module { _module: Arc<CudaModule> },
}

type ZeroLibraryCache = HashMap<i32, Weak<LoadedLibrary>>;
type ZeroKernelCache = HashMap<usize, ZeroCacheEntry<ZeroKernels, CudaContext>>;

static ZERO_LIBRARIES: LazyLock<Mutex<ZeroLibraryCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static ZERO_KERNELS: LazyLock<Mutex<ZeroKernelCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));
/// Partially loaded zeroing libraries/modules whose cleanup is deferred until [`ZeroKernels::unload_deferred`]
/// (outside capture) so failed PTX JIT loads never call `cuLibraryUnload` / `cuModuleUnload` while any stream on
/// this thread is capturing a CUDA graph.
static DEFERRED_ZERO_UNLOADS: LazyLock<Mutex<Vec<DeferredZeroHandle>>> = LazyLock::new(|| Mutex::new(Vec::new()));

fn defer_zero_unload(handle: DeferredZeroHandle) {
    DEFERRED_ZERO_UNLOADS.lock().unwrap_or_else(|p| p.into_inner()).push(handle);
}

fn defer_duplicate_kernels(prev: &Arc<ZeroKernels>, duplicate: Arc<ZeroKernels>) {
    if !prev.shares_library(&duplicate) {
        match &duplicate.functions {
            ZeroFunctions::Library { v4, .. } => {
                defer_zero_unload(DeferredZeroHandle::Library { _lib: Arc::clone(v4.library()) });
            }
            ZeroFunctions::Module { _module, .. } => {
                defer_zero_unload(DeferredZeroHandle::Module { _module: Arc::clone(_module) });
            }
        }
    }
    drop(duplicate);
}

fn try_load_cached<T, C>(
    cache: &Mutex<HashMap<usize, ZeroCacheEntry<T, C>>>,
    ctx_key: usize,
    ctx: &Arc<C>,
    loader: impl FnOnce() -> Result<Arc<T>>,
    defer_duplicate: impl FnOnce(&Arc<T>, Arc<T>),
) -> Result<Option<Arc<T>>> {
    {
        let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
        guard.retain(|_, entry| entry.is_live());
        match guard.get(&ctx_key) {
            Some(ZeroCacheEntry::Loaded(w)) => {
                if let Some(found) = w.upgrade() {
                    return Ok(Some(found));
                }
            }
            Some(ZeroCacheEntry::Fallback(w)) if w.upgrade().is_some() => {
                return Ok(None);
            }
            Some(ZeroCacheEntry::Fallback(_)) | None => {}
        }
    }
    match loader() {
        Ok(loaded) => {
            let existing = {
                let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(ZeroCacheEntry::Loaded(w)) = guard.get(&ctx_key)
                    && let Some(prev) = w.upgrade()
                {
                    Some(prev)
                } else {
                    guard.insert(ctx_key, ZeroCacheEntry::Loaded(Arc::downgrade(&loaded)));
                    None
                }
            };
            match existing {
                Some(prev) => {
                    defer_duplicate(&prev, loaded);
                    Ok(Some(prev))
                }
                None => Ok(Some(loaded)),
            }
        }
        Err(err) if is_ptx_jit_fallback_error(&err) => {
            let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ZeroCacheEntry::Loaded(w)) = guard.get(&ctx_key)
                && let Some(prev) = w.upgrade()
            {
                return Ok(Some(prev));
            }
            guard.insert(ctx_key, ZeroCacheEntry::Fallback(Arc::downgrade(ctx)));
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

impl ZeroKernels {
    fn load_uncached(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let functions = match ffi::green::device_cache_domain(ctx) {
            DeviceCacheDomain::PrimaryVa { device_ordinal } => {
                let (library, created_new) = {
                    let mut libs = ZERO_LIBRARIES.lock().unwrap_or_else(|p| p.into_inner());
                    libs.retain(|_, weak| weak.strong_count() > 0);
                    match libs.get(&device_ordinal).and_then(Weak::upgrade) {
                        Some(found) => (found, false),
                        None => {
                            drop(libs);
                            (LoadedLibrary::load_ptx(ZERO_PTX)?, true)
                        }
                    }
                };
                let res = (|| -> Result<ZeroFunctions> {
                    let k_v4 = library.get_kernel(FN_V4)?;
                    let k_bytes = library.get_kernel(FN_BYTES)?;
                    let v4 = library.kernel_function(ctx, k_v4)?;
                    let bytes = library.kernel_function(ctx, k_bytes)?;
                    ctx.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
                    ffi::plan::load_function(v4.cu_function())?;
                    ffi::plan::load_function(bytes.cu_function())?;
                    Ok(ZeroFunctions::Library { v4, bytes })
                })();
                match res {
                    Ok(funcs) => {
                        if created_new {
                            let mut libs = ZERO_LIBRARIES.lock().unwrap_or_else(|p| p.into_inner());
                            if libs.get(&device_ordinal).and_then(Weak::upgrade).is_none() {
                                libs.insert(device_ordinal, Arc::downgrade(&library));
                            }
                        }
                        funcs
                    }
                    Err(err) => {
                        // Never drop `library` synchronously on failure: calling `cuLibraryUnload` while any
                        // stream on this thread is capturing returns STREAM_CAPTURE_UNSUPPORTED and invalidates
                        // the capture. Retain the handle until `ZeroKernels::unload_deferred()`.
                        defer_zero_unload(DeferredZeroHandle::Library { _lib: library });
                        return Err(err);
                    }
                }
            }
            DeviceCacheDomain::IsolatedContext(_) => {
                let module =
                    ctx.load_module(Ptx::from_src(ZERO_PTX)).map_err(Error::driver("cuModuleLoadData(zero.ptx)"))?;
                let res = (|| -> Result<ZeroFunctions> {
                    let v4 = module.load_function(FN_V4).map_err(Error::driver("cuModuleGetFunction"))?;
                    let bytes = module.load_function(FN_BYTES).map_err(Error::driver("cuModuleGetFunction"))?;
                    ctx.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
                    ffi::plan::load_function(v4.cu_function())?;
                    ffi::plan::load_function(bytes.cu_function())?;
                    Ok(ZeroFunctions::Module { v4, bytes, _module: Arc::clone(&module) })
                })();
                match res {
                    Ok(funcs) => funcs,
                    Err(err) => {
                        defer_zero_unload(DeferredZeroHandle::Module { _module: module });
                        return Err(err);
                    }
                }
            }
        };
        Ok(Arc::new(Self { functions, context: Arc::clone(ctx) }))
    }

    /// Load (or reuse cached) zeroing kernels for `ctx`, eagerly calling `cuFuncLoad` on both entry points.
    ///
    /// Unlike [`Self::try_load`], this returns the underlying driver error when PTX JIT is unavailable.
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let ctx_key = ctx.cu_ctx() as usize;
        {
            let mut cache = ZERO_KERNELS.lock().unwrap_or_else(|p| p.into_inner());
            cache.retain(|_, entry| entry.is_live());
            if let Some(ZeroCacheEntry::Loaded(w)) = cache.get(&ctx_key)
                && let Some(found) = w.upgrade()
            {
                return Ok(found);
            }
        }
        let loaded = Self::load_uncached(ctx)?;
        let existing = {
            let mut cache = ZERO_KERNELS.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ZeroCacheEntry::Loaded(w)) = cache.get(&ctx_key)
                && let Some(prev) = w.upgrade()
            {
                Some(prev)
            } else {
                cache.insert(ctx_key, ZeroCacheEntry::Loaded(Arc::downgrade(&loaded)));
                None
            }
        };
        match existing {
            Some(prev) => {
                defer_duplicate_kernels(&prev, loaded);
                Ok(prev)
            }
            None => Ok(loaded),
        }
    }

    /// Load (or reuse cached) zeroing kernels for `ctx`, returning `Ok(None)` when PTX JIT is unavailable
    /// (for example under `CUDA_DISABLE_PTX_JIT=1` with a cold JIT cache) so plan execution falls back to
    /// `cuMemsetD8Async`.
    ///
    /// If loading fails partway (for example `cuLibraryLoadData` succeeds and `cuLibraryGetKernel` fails with
    /// `CUDA_ERROR_JIT_COMPILATION_DISABLED`), unloading the partially loaded `CUlibrary` / `CUmodule` is deferred
    /// until [`Self::unload_deferred`] (or process teardown) so calling `try_load` on a thread that is actively
    /// capturing a CUDA graph (such as [`crate::LaunchPlan::instantiate_in`] with a shared arena) never invokes
    /// `cuLibraryUnload` / `cuModuleUnload` during capture. A PTX JIT fallback is cached per context so subsequent
    /// instantiations do not retry JIT compilation. The `tilefish` crate has no logging dependency, so callers that
    /// want to observe fallback programmatically can inspect the `Ok(None)` return value (while non-JIT driver errors
    /// such as `CUDA_ERROR_INVALID_CONTEXT` or `CUDA_ERROR_OUT_OF_MEMORY` are always returned as `Err`).
    pub fn try_load(ctx: &Arc<CudaContext>) -> Result<Option<Arc<Self>>> {
        try_load_cached(&ZERO_KERNELS, ctx.cu_ctx() as usize, ctx, || Self::load_uncached(ctx), defer_duplicate_kernels)
    }

    /// Unload any zeroing `CUlibrary` / `CUmodule` handles whose cleanup was deferred on failed PTX JIT loads
    /// (or concurrent load races) so `cuLibraryUnload` / `cuModuleUnload` never runs while a thread is capturing a
    /// CUDA graph.
    ///
    /// Must be called outside any active CUDA graph capture. Returns the number of deferred handles unloaded.
    pub fn unload_deferred() -> usize {
        let handles = {
            let mut guard = DEFERRED_ZERO_UNLOADS.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *guard)
        };
        let count = handles.len();
        drop(handles);
        count
    }

    /// Number of deferred zeroing library/module handles currently awaiting [`Self::unload_deferred`].
    pub fn deferred_unload_count() -> usize {
        DEFERRED_ZERO_UNLOADS.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Whether `self` and `other` share the same underlying loaded `CUlibrary` (or `CUmodule`).
    pub fn shares_library(&self, other: &Self) -> bool {
        match (&self.functions, &other.functions) {
            (ZeroFunctions::Library { v4: a, .. }, ZeroFunctions::Library { v4: b, .. }) => {
                Arc::ptr_eq(a.library(), b.library())
            }
            (ZeroFunctions::Module { _module: a, .. }, ZeroFunctions::Module { _module: b, .. }) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Enqueue zeroing of `bytes` bytes at `dst` on `stream` (a raw `CUstream` of this handle's context).
    ///
    /// Uses the embedded zeroing kernel (plain `cuLaunchKernel`, no PDL attribute) for `0 < bytes <= ZERO_KERNEL_MAX_BYTES`,
    /// `cuMemsetD8Async` for `bytes > ZERO_KERNEL_MAX_BYTES`, and does nothing for `bytes == 0`.
    ///
    /// # Safety
    ///
    /// `stream` must be a live stream belonging to the context this handle was loaded for, and `[dst, dst + bytes)`
    /// must refer to valid writable device memory of that context that stays allocated until the work completes on
    /// `stream` (including every future replay if `stream` is currently capturing a CUDA graph).
    #[allow(unsafe_code)]
    pub unsafe fn launch_raw(&self, stream: sys::CUstream, dst: u64, bytes: usize) -> Result<()> {
        let dispatch = plan_zero(dst, bytes);
        match dispatch {
            ZeroDispatch::Noop => Ok(()),
            ZeroDispatch::Memset => {
                self.context.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
                // SAFETY: caller guarantees `stream` belongs to `self.context` (bound above) and `[dst, dst + bytes)`
                // is valid writable device memory until completion.
                unsafe { result::memset_d8_async(dst, 0, bytes, stream) }.map_err(Error::driver("cuMemsetD8Async"))
            }
            ZeroDispatch::Kernel { use_v4, grid_x, block_x, count } => {
                self.context.bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
                let func = if use_v4 { self.functions.v4_cu_function() } else { self.functions.bytes_cu_function() };
                let call =
                    if use_v4 { "cuLaunchKernel(tilefish_zero_v4)" } else { "cuLaunchKernel(tilefish_zero_bytes)" };
                let mut p_dst = dst;
                let mut p_count = count;
                let mut params: [*mut c_void; 2] =
                    [(&raw mut p_dst).cast::<c_void>(), (&raw mut p_count).cast::<c_void>()];
                // SAFETY: `func` is a live, eagerly loaded (`cuFuncLoad`) `CUfunction` of `self.context` (bound above),
                // taking `(u64, u64)` parameters matching `params`; `grid_x` is in `1..=4096`, `block_x` is in
                // `32..=256`, and `stream` and `[dst, dst + bytes)` satisfy the function's safety contract.
                unsafe { result::launch_kernel(func, (grid_x, 1, 1), (block_x, 1, 1), 0, stream, &mut params) }
                    .map_err(Error::driver(call))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_zero_matches_threshold_alignment_and_geometry() {
        assert_eq!(plan_zero(0x1000, 0), ZeroDispatch::Noop);
        assert_eq!(plan_zero(0x1001, 0), ZeroDispatch::Noop);

        // 16-byte aligned dst and length -> v4 fast path
        assert_eq!(plan_zero(0x1000, 16), ZeroDispatch::Kernel { use_v4: true, grid_x: 1, block_x: 32, count: 1 });
        assert_eq!(plan_zero(0x1000, 512), ZeroDispatch::Kernel { use_v4: true, grid_x: 1, block_x: 32, count: 32 });
        assert_eq!(plan_zero(0x1000, 528), ZeroDispatch::Kernel { use_v4: true, grid_x: 1, block_x: 64, count: 33 });
        assert_eq!(plan_zero(0x1000, 4096), ZeroDispatch::Kernel { use_v4: true, grid_x: 1, block_x: 256, count: 256 });
        assert_eq!(plan_zero(0x1000, 4112), ZeroDispatch::Kernel { use_v4: true, grid_x: 2, block_x: 256, count: 257 });
        assert_eq!(
            plan_zero(0x1000, ZERO_KERNEL_MAX_BYTES),
            ZeroDispatch::Kernel { use_v4: true, grid_x: 256, block_x: 256, count: 65_536 }
        );

        // Unaligned dst or non-multiple-of-16 length -> general byte path
        assert_eq!(plan_zero(0x1001, 1), ZeroDispatch::Kernel { use_v4: false, grid_x: 1, block_x: 32, count: 1 });
        assert_eq!(plan_zero(0x1000, 17), ZeroDispatch::Kernel { use_v4: false, grid_x: 1, block_x: 32, count: 17 });
        assert_eq!(plan_zero(0x1004, 512), ZeroDispatch::Kernel { use_v4: false, grid_x: 1, block_x: 32, count: 512 });
        assert_eq!(
            plan_zero(0x1000, ZERO_KERNEL_MAX_BYTES - 1),
            ZeroDispatch::Kernel {
                use_v4: false,
                grid_x: 256,
                block_x: 256,
                count: (ZERO_KERNEL_MAX_BYTES - 1) as u64,
            }
        );

        // Strictly above 1 MiB -> cuMemsetD8Async
        assert_eq!(plan_zero(0x1000, ZERO_KERNEL_MAX_BYTES + 1), ZeroDispatch::Memset);
        assert_eq!(plan_zero(0x1001, ZERO_KERNEL_MAX_BYTES + 16), ZeroDispatch::Memset);
    }

    #[test]
    fn embedded_ptx_declares_both_entries() {
        assert!(ZERO_PTX.contains(".version 7.0"));
        assert!(ZERO_PTX.contains(".target sm_70"));
        assert!(ZERO_PTX.contains(".visible .entry tilefish_zero_v4("));
        assert!(ZERO_PTX.contains(".visible .entry tilefish_zero_bytes("));
    }

    #[test]
    fn ptx_jit_fallback_predicate_matches_only_jit_errors() {
        let jit_statuses = [
            sys::CUresult::CUDA_ERROR_JIT_COMPILATION_DISABLED,
            sys::CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
            sys::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU,
            sys::CUresult::CUDA_ERROR_INVALID_PTX,
            sys::CUresult::CUDA_ERROR_JIT_COMPILER_NOT_FOUND,
        ];
        for s in jit_statuses {
            assert!(is_ptx_jit_fallback_status(s), "expected fallback for {s:?}");
            assert!(is_ptx_jit_fallback_code(s as u32), "expected code fallback for {s:?}");
            let err = Error::driver("cuLibraryGetKernel")(cudarc::driver::DriverError(s));
            assert!(is_ptx_jit_fallback_error(&err));
        }
        let fatal_statuses = [
            sys::CUresult::CUDA_SUCCESS,
            sys::CUresult::CUDA_ERROR_INVALID_VALUE,
            sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY,
            sys::CUresult::CUDA_ERROR_NOT_INITIALIZED,
            sys::CUresult::CUDA_ERROR_INVALID_CONTEXT,
            sys::CUresult::CUDA_ERROR_UNKNOWN,
        ];
        for s in fatal_statuses {
            assert!(!is_ptx_jit_fallback_status(s), "must not fall back for {s:?}");
            assert!(!is_ptx_jit_fallback_code(s as u32), "must not fall back for code {s:?}");
            let err = Error::driver("cuLibraryGetKernel")(cudarc::driver::DriverError(s));
            assert!(!is_ptx_jit_fallback_error(&err));
        }
        assert!(!is_ptx_jit_fallback_error(&Error::Unsupported("other".to_owned())));
    }

    #[test]
    fn try_load_cached_remembers_jit_fallback_per_context_and_propagates_other_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache: Mutex<HashMap<usize, ZeroCacheEntry<u32, u8>>> = Mutex::new(HashMap::new());
        let ctx_a = Arc::new(1u8);
        let ctx_b = Arc::new(2u8);
        let calls = AtomicUsize::new(0);
        let noop_defer = |_: &Arc<u32>, dup: Arc<u32>| drop(dup);

        // 1. Non-JIT error propagates and is NOT cached as fallback.
        let err = try_load_cached(
            &cache,
            10,
            &ctx_a,
            || {
                calls.fetch_add(1, Ordering::SeqCst);
                Err(Error::driver("cuLibraryLoadData")(cudarc::driver::DriverError(
                    sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY,
                )))
            },
            noop_defer,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Driver { .. }));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // 2. PTX JIT disabled returns Ok(None) and caches fallback for ctx_a (no retry on subsequent calls).
        let r1 = try_load_cached(
            &cache,
            10,
            &ctx_a,
            || {
                calls.fetch_add(1, Ordering::SeqCst);
                Err(Error::driver("cuLibraryGetKernel")(cudarc::driver::DriverError(
                    sys::CUresult::CUDA_ERROR_JIT_COMPILATION_DISABLED,
                )))
            },
            noop_defer,
        )
        .unwrap();
        assert!(r1.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let r2 = try_load_cached(
            &cache,
            10,
            &ctx_a,
            || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(99))
            },
            noop_defer,
        )
        .unwrap();
        assert!(r2.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 2, "must not retry JIT for the same live context");

        // 3. A distinct context still loads independently and caches its Loaded handle.
        let rb = try_load_cached(
            &cache,
            20,
            &ctx_b,
            || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(42))
            },
            noop_defer,
        )
        .unwrap()
        .expect("ctx_b should load");
        assert_eq!(*rb, 42);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // 4. Once ctx_a is dropped, a new context reusing key 10 gets a fresh attempt.
        drop(ctx_a);
        let ctx_a_new = Arc::new(3u8);
        let r3 = try_load_cached(
            &cache,
            10,
            &ctx_a_new,
            || {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(77))
            },
            noop_defer,
        )
        .unwrap()
        .expect("fresh context at recycled key must retry");
        assert_eq!(*r3, 77);
        assert_eq!(calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn try_load_cached_defers_duplicate_handle_on_concurrent_race() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let cache: Mutex<HashMap<usize, ZeroCacheEntry<Tracked, u8>>> = Mutex::new(HashMap::new());
        let ctx = Arc::new(1u8);
        let winner = Arc::new(Tracked(Arc::clone(&drops)));
        let deferred: Mutex<Vec<Arc<Tracked>>> = Mutex::new(Vec::new());

        // Simulate another thread inserting `winner` while `loader` was running.
        let got = try_load_cached(
            &cache,
            10,
            &ctx,
            || {
                cache.lock().unwrap().insert(10, ZeroCacheEntry::Loaded(Arc::downgrade(&winner)));
                Ok(Arc::new(Tracked(Arc::clone(&drops))))
            },
            |_prev, dup| deferred.lock().unwrap().push(dup),
        )
        .unwrap()
        .expect("race winner returned");

        assert!(Arc::ptr_eq(&got, &winner));
        assert_eq!(drops.load(Ordering::SeqCst), 0, "duplicate handle must not drop synchronously");
        assert_eq!(deferred.lock().unwrap().len(), 1);
        deferred.lock().unwrap().clear();
        assert_eq!(drops.load(Ordering::SeqCst), 1, "deferred handle drops only on explicit drain");
    }
}
