//! Quarantined FFI for CUDA 12.4+ Green Contexts (SM partitioning).
//!
//! All `unsafe` calls for green contexts live in this module: splitting a device's SM resource (`cuDeviceGetDevResource`,
//! `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc`), creating and destroying the `CUgreenCtx` (`cuGreenCtxCreate`,
//! `cuGreenCtxDestroy`), and deriving a `CUcontext` (`cuCtxFromGreenCtx`) wrapped in a cudarc [`CudaContext`].

use std::sync::Arc;

use cudarc::driver::{CudaContext, result, sys};

use crate::error::{Error, Result};

/// Owned handle to a `CUgreenCtx` (`Send + Sync`).
pub(crate) struct RawGreenContext {
    raw: sys::CUgreenCtx,
}

impl std::fmt::Debug for RawGreenContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawGreenContext").field("raw", &self.raw).finish()
    }
}

// SAFETY: A CUDA `CUgreenCtx` handle is not bound to an OS thread (like `CUcontext`), and destruction is serialized through ownership of
// `GreenContext` (which destroys it only when no derived `Arc<CudaContext>` references remain).
#[allow(unsafe_code)]
unsafe impl Send for RawGreenContext {}
#[allow(unsafe_code)]
unsafe impl Sync for RawGreenContext {}

/// The result of splitting a device's SMs into a new CUDA green context.
pub(crate) struct GreenSplit {
    pub(crate) context: Arc<CudaContext>,
    pub(crate) raw: RawGreenContext,
    pub(crate) sm_count: u32,
    pub(crate) total_sm_count: u32,
}

/// Partition `device_ordinal` to obtain a green context with at least `min_sm_count` SMs.
#[allow(unsafe_code)]
pub(crate) fn split_sm(device_ordinal: usize, min_sm_count: u32) -> Result<GreenSplit> {
    if min_sm_count == 0 {
        return Err(Error::Unsupported("a green context requires min_sm_count >= 1".to_owned()));
    }
    if !crate::ffi::driver_available() {
        return Err(Error::Unsupported("no NVIDIA CUDA driver is available on this machine".to_owned()));
    }
    crate::ffi::require_driver(crate::ffi::driver_version()?)?;
    result::init().map_err(Error::driver("cuInit"))?;

    let ordinal_i32 = i32::try_from(device_ordinal)
        .map_err(|_| Error::Unsupported(format!("device ordinal {device_ordinal} does not fit an i32")))?;
    let cu_device = result::device::get(ordinal_i32).map_err(Error::driver("cuDeviceGet"))?;

    // SAFETY: `CUdevResource` is a plain C struct; zero-initialization is valid before passing to `cuDeviceGetDevResource`.
    let mut dev_sm: sys::CUdevResource = unsafe { std::mem::zeroed() };
    // SAFETY: `cu_device` is a valid device handle from `cuDeviceGet`; `dev_sm` is a live local; the driver was checked to be >= 12.4.
    unsafe { sys::cuDeviceGetDevResource(cu_device, &mut dev_sm, sys::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM) }
        .result()
        .map_err(Error::driver("cuDeviceGetDevResource"))?;
    // SAFETY: `cuDeviceGetDevResource` with `CU_DEV_RESOURCE_TYPE_SM` populated the `sm` union member.
    let total_sm_count = unsafe { dev_sm.__bindgen_anon_1.sm.smCount };
    if min_sm_count > total_sm_count {
        return Err(Error::Unsupported(format!(
            "requested {min_sm_count} SMs on device {device_ordinal}, which only has {total_sm_count} SMs"
        )));
    }

    // SAFETY: `CUdevResource` is a plain C struct; zero-initialization is valid before `cuDevSmResourceSplitByCount`.
    let mut group: sys::CUdevResource = unsafe { std::mem::zeroed() };
    let mut nb_groups: u32 = 1;
    // SAFETY: `group`, `nb_groups`, and `dev_sm` are live locals; null `remaining`/`remainder` tells the driver to discard the remainder.
    unsafe {
        sys::cuDevSmResourceSplitByCount(&mut group, &mut nb_groups, &dev_sm, std::ptr::null_mut(), 0, min_sm_count)
    }
    .result()
    .map_err(Error::driver("cuDevSmResourceSplitByCount"))?;
    if nb_groups < 1 {
        return Err(Error::Unsupported(format!(
            "cuDevSmResourceSplitByCount produced 0 SM partitions for min_sm_count={min_sm_count} on device {device_ordinal} \
             (total SMs: {total_sm_count})"
        )));
    }
    // SAFETY: `cuDevSmResourceSplitByCount` succeeded with `nb_groups >= 1`, populating `group.sm`.
    let sm_count = unsafe { group.__bindgen_anon_1.sm.smCount };

    let mut desc: sys::CUdevResourceDesc = std::ptr::null_mut();
    // SAFETY: `desc` and `group` are live locals; `nbResources = 1` matches `&mut group`.
    unsafe { sys::cuDevResourceGenerateDesc(&mut desc, &mut group, 1) }
        .result()
        .map_err(Error::driver("cuDevResourceGenerateDesc"))?;

    let mut gctx: sys::CUgreenCtx = std::ptr::null_mut();
    // SAFETY: `gctx` is a live local, `desc` is a valid resource descriptor from `cuDevResourceGenerateDesc`, and `cu_device` is valid.
    unsafe {
        sys::cuGreenCtxCreate(
            &mut gctx,
            desc,
            cu_device,
            sys::CUgreenCtxCreate_flags::CU_GREEN_CTX_DEFAULT_STREAM as u32,
        )
    }
    .result()
    .map_err(Error::driver("cuGreenCtxCreate"))?;

    let mut cu_ctx: sys::CUcontext = std::ptr::null_mut();
    // SAFETY: `cu_ctx` is a live local and `gctx` is a live `CUgreenCtx` created above.
    if let Err(e) = unsafe { sys::cuCtxFromGreenCtx(&mut cu_ctx, gctx) }.result() {
        // SAFETY: `gctx` is a live green context with no external users; clean it up on failure.
        let _ = unsafe { sys::cuGreenCtxDestroy(gctx) };
        return Err(Error::driver("cuCtxFromGreenCtx")(e));
    }

    // SAFETY: `cu_ctx` is a valid CUDA context derived from `gctx` on `cu_device` (`device_ordinal`). `GreenContext` wraps the returned
    // `Arc<CudaContext>` in `ManuallyDrop` so `CudaContext::drop` (which would wrongly call `cuCtxDestroy_v2`) never executes; instead
    // `GreenContext` calls `cuGreenCtxDestroy(gctx)` once no other `Arc` clones exist.
    let context = match unsafe { CudaContext::from_raw_context(device_ordinal, cu_device, cu_ctx) } {
        Ok(ctx) => ctx,
        Err(e) => {
            // SAFETY: `from_raw_context` failed before returning a handle; destroy `gctx` cleanly.
            let _ = unsafe { sys::cuGreenCtxDestroy(gctx) };
            return Err(Error::driver("CudaContext::from_raw_context")(e));
        }
    };

    Ok(GreenSplit { context, raw: RawGreenContext { raw: gctx }, sm_count, total_sm_count })
}

/// Destroy a `CUgreenCtx` once no references to its derived [`CudaContext`] remain.
#[allow(unsafe_code)]
pub(crate) fn destroy(raw: RawGreenContext) -> Result<()> {
    // SAFETY: `raw.raw` is a live `CUgreenCtx` created by `cuGreenCtxCreate`, and the caller (`GreenContext`) has verified that no external
    // `Arc<CudaContext>` clones remain and suppressed `CudaContext::drop` via `ManuallyDrop`.
    unsafe { sys::cuGreenCtxDestroy(raw.raw) }.result().map_err(Error::driver("cuGreenCtxDestroy"))
}
