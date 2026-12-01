//! Quarantined FFI for CUDA 12.4+ Green Contexts (SM partitioning).
//!
//! All `unsafe` calls for green contexts live in this module: splitting a device's SM resource (`cuDeviceGetDevResource`,
//! `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc`), creating and destroying the `CUgreenCtx` (`cuGreenCtxCreate`,
//! `cuGreenCtxDestroy`), and deriving a `CUcontext` (`cuCtxFromGreenCtx`) wrapped in a cudarc [`CudaContext`].

use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, result, sys};

use crate::error::{Error, Result};

/// Process-wide registry mapping each live `CUcontext` derived from a `tilefish::GreenContext` to its CUDA device ordinal.
///
/// Per the CUDA 12.4+ Driver API specification, every green context on device `d` shares the primary context's device virtual address space.
/// Tracking green context handles here lets `contexts_share_va` soundly allow zero-copy sharing of immutable weights (and same-device
/// buffers) between a device's primary context and its green contexts while still refusing legacy isolated `cuCtxCreate` contexts.
fn green_registry() -> &'static Mutex<HashMap<usize, i32>> {
    static REG: OnceLock<Mutex<HashMap<usize, i32>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_green(cu_ctx: usize, device_ordinal: i32) {
    green_registry().lock().unwrap_or_else(|e| e.into_inner()).insert(cu_ctx, device_ordinal);
}

fn unregister_green(cu_ctx: usize) {
    green_registry().lock().unwrap_or_else(|e| e.into_inner()).remove(&cu_ctx);
}

/// Owned handle to a `CUgreenCtx` (`Send + Sync`).
pub(crate) struct RawGreenContext {
    raw: sys::CUgreenCtx,
    cu_ctx: usize,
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
///
/// `context` is wrapped in [`ManuallyDrop`] right here so even a partial-creation rollback cannot accidentally run `CudaContext::drop`
/// (`cuCtxDestroy_v2`).
pub(crate) struct GreenSplit {
    pub(crate) context: ManuallyDrop<Arc<CudaContext>>,
    pub(crate) raw: RawGreenContext,
    pub(crate) sm_count: u32,
    pub(crate) total_sm_count: u32,
}

impl GreenSplit {
    /// Cleanly destroy a newly created split during error rollback (no external `Arc` clones exist yet).
    fn rollback(self) {
        let _ = destroy(self.raw);
        // `self.context` stays inside `ManuallyDrop` so `cuCtxDestroy_v2` never runs.
    }
}

#[allow(unsafe_code)]
fn query_device_sm(device_ordinal: usize) -> Result<(sys::CUdevice, sys::CUdevResource, u32)> {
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
    Ok((cu_device, dev_sm, total_sm_count))
}

#[allow(unsafe_code)]
fn create_from_sm_resource(
    device_ordinal: usize,
    cu_device: sys::CUdevice,
    mut group: sys::CUdevResource,
    total_sm_count: u32,
) -> Result<GreenSplit> {
    // SAFETY: `group` is a valid SM resource produced by `cuDevSmResourceSplitByCount`.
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

    // SAFETY: `cu_ctx` is a valid CUDA context derived from `gctx` on `cu_device` (`device_ordinal`). `GreenContext` keeps the returned
    // `Arc<CudaContext>` inside `ManuallyDrop` so `CudaContext::drop` (which would wrongly call `cuCtxDestroy_v2`) never executes; instead
    // `GreenContext` calls `cuGreenCtxDestroy(gctx)` once no other `Arc` clones exist.
    let context = match unsafe { CudaContext::from_raw_context(device_ordinal, cu_device, cu_ctx) } {
        Ok(ctx) => ManuallyDrop::new(ctx),
        Err(e) => {
            // SAFETY: `from_raw_context` failed before returning a handle; destroy `gctx` cleanly.
            let _ = unsafe { sys::cuGreenCtxDestroy(gctx) };
            return Err(Error::driver("CudaContext::from_raw_context")(e));
        }
    };

    let cu_ctx_key = cu_ctx as usize;
    let ordinal_i32 = i32::try_from(device_ordinal).unwrap_or(0);
    register_green(cu_ctx_key, ordinal_i32);

    Ok(GreenSplit { context, raw: RawGreenContext { raw: gctx, cu_ctx: cu_ctx_key }, sm_count, total_sm_count })
}

/// Partition `device_ordinal` to obtain a green context with at least `min_sm_count` SMs.
#[allow(unsafe_code)]
pub(crate) fn split_sm(device_ordinal: usize, min_sm_count: u32) -> Result<GreenSplit> {
    if min_sm_count == 0 {
        return Err(Error::Unsupported("a green context requires min_sm_count >= 1".to_owned()));
    }
    let (cu_device, dev_sm, total_sm_count) = query_device_sm(device_ordinal)?;
    if min_sm_count > total_sm_count {
        return Err(Error::Unsupported(format!(
            "requested {min_sm_count} SMs on device {device_ordinal}, which only has {total_sm_count} SMs"
        )));
    }

    // SAFETY: `CUdevResource` is a plain C struct; zero-initialization is valid before `cuDevSmResourceSplitByCount`.
    let mut group: sys::CUdevResource = unsafe { std::mem::zeroed() };
    let mut nb_groups: u32 = 1;
    // SAFETY: `group`, `nb_groups`, and `dev_sm` are live locals; null remainder tells the driver to discard remaining SMs.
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
    create_from_sm_resource(device_ordinal, cu_device, group, total_sm_count)
}

/// Partition `device_ordinal` into `count` hardware-isolated, non-overlapping green contexts of at least `min_sm_count` SMs each.
#[allow(unsafe_code)]
pub(crate) fn split_disjoint(device_ordinal: usize, count: u32, min_sm_count: u32) -> Result<Vec<GreenSplit>> {
    if count == 0 {
        return Err(Error::Unsupported("split_disjoint requires count >= 1".to_owned()));
    }
    if min_sm_count == 0 {
        return Err(Error::Unsupported("a green context requires min_sm_count >= 1".to_owned()));
    }
    let (cu_device, dev_sm, total_sm_count) = query_device_sm(device_ordinal)?;
    if u64::from(count).saturating_mul(u64::from(min_sm_count)) > u64::from(total_sm_count) {
        return Err(Error::Unsupported(format!(
            "requested {count} disjoint partitions of {min_sm_count} SMs each on device {device_ordinal}, which only has \
             {total_sm_count} SMs"
        )));
    }

    // SAFETY: `CUdevResource` is a plain C struct; zero-initialization is valid before `cuDevSmResourceSplitByCount`.
    let mut groups: Vec<sys::CUdevResource> = (0..count).map(|_| unsafe { std::mem::zeroed() }).collect();
    let mut nb_groups = count;
    // SAFETY: `groups` has length `count` == `nb_groups`; `dev_sm` is a valid device SM resource; null remainder discards leftover SMs.
    unsafe {
        sys::cuDevSmResourceSplitByCount(
            groups.as_mut_ptr(),
            &mut nb_groups,
            &dev_sm,
            std::ptr::null_mut(),
            0,
            min_sm_count,
        )
    }
    .result()
    .map_err(Error::driver("cuDevSmResourceSplitByCount"))?;
    if nb_groups < count {
        return Err(Error::Unsupported(format!(
            "device {device_ordinal} ({total_sm_count} SMs) can only form {nb_groups} disjoint SM partition(s) of >= {min_sm_count} \
             SMs (requested {count}; CUDA rounds partition sizes to hardware SM granularity)"
        )));
    }

    let mut out = Vec::with_capacity(count as usize);
    for group in groups.into_iter().take(count as usize) {
        match create_from_sm_resource(device_ordinal, cu_device, group, total_sm_count) {
            Ok(split) => out.push(split),
            Err(e) => {
                for created in out {
                    created.rollback();
                }
                return Err(e);
            }
        }
    }
    Ok(out)
}

/// Partition `device_ordinal` into one green context of at least `min_sm_count` SMs and a second disjoint green context holding all
/// remaining SMs (`None` if no SMs remain after rounding up to hardware granularity).
#[allow(unsafe_code)]
pub(crate) fn split_with_remainder(
    device_ordinal: usize,
    min_sm_count: u32,
) -> Result<(GreenSplit, Option<GreenSplit>)> {
    if min_sm_count == 0 {
        return Err(Error::Unsupported("a green context requires min_sm_count >= 1".to_owned()));
    }
    let (cu_device, dev_sm, total_sm_count) = query_device_sm(device_ordinal)?;
    if min_sm_count > total_sm_count {
        return Err(Error::Unsupported(format!(
            "requested {min_sm_count} SMs on device {device_ordinal}, which only has {total_sm_count} SMs"
        )));
    }

    // SAFETY: `CUdevResource` is a plain C struct; zero-initialization is valid before `cuDevSmResourceSplitByCount`.
    let mut group: sys::CUdevResource = unsafe { std::mem::zeroed() };
    // SAFETY: as above.
    let mut remainder: sys::CUdevResource = unsafe { std::mem::zeroed() };
    let mut nb_groups: u32 = 1;
    // SAFETY: `group`, `nb_groups`, `dev_sm`, and `remainder` are live locals.
    unsafe { sys::cuDevSmResourceSplitByCount(&mut group, &mut nb_groups, &dev_sm, &mut remainder, 0, min_sm_count) }
        .result()
        .map_err(Error::driver("cuDevSmResourceSplitByCount"))?;
    if nb_groups < 1 {
        return Err(Error::Unsupported(format!(
            "cuDevSmResourceSplitByCount produced 0 SM partitions for min_sm_count={min_sm_count} on device {device_ordinal} \
             (total SMs: {total_sm_count})"
        )));
    }

    let primary = create_from_sm_resource(device_ordinal, cu_device, group, total_sm_count)?;
    // SAFETY: `cuDevSmResourceSplitByCount` writes `remainder.type_ = CU_DEV_RESOURCE_TYPE_SM` when remaining SMs exist (and
    // `CU_DEV_RESOURCE_TYPE_INVALID` otherwise).
    let rem_sms = if remainder.type_ == sys::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM {
        unsafe { remainder.__bindgen_anon_1.sm.smCount }
    } else {
        0
    };
    if rem_sms == 0 {
        return Ok((primary, None));
    }
    match create_from_sm_resource(device_ordinal, cu_device, remainder, total_sm_count) {
        Ok(rest) => Ok((primary, Some(rest))),
        Err(e) => {
            primary.rollback();
            Err(e)
        }
    }
}

/// Destroy a `CUgreenCtx` once no references to its derived [`CudaContext`] remain.
#[allow(unsafe_code)]
pub(crate) fn destroy(raw: RawGreenContext) -> Result<()> {
    unregister_green(raw.cu_ctx);
    // SAFETY: `raw.raw` is a live `CUgreenCtx` created by `cuGreenCtxCreate`, and the caller (`GreenContext`) has verified that no external
    // `Arc<CudaContext>` clones remain and suppressed `CudaContext::drop` via `ManuallyDrop`.
    unsafe { sys::cuGreenCtxDestroy(raw.raw) }.result().map_err(Error::driver("cuGreenCtxDestroy"))
}

#[allow(unsafe_code)]
fn is_active_primary_context(device_ordinal: i32, ctx: usize) -> bool {
    if !crate::ffi::driver_available() {
        return false;
    }
    let Ok(cu_dev) = result::device::get(device_ordinal) else {
        return false;
    };
    let mut flags = 0u32;
    let mut active = 0i32;
    // SAFETY: `cu_dev` is a valid device handle from `cuDeviceGet`; checking state never activates a dormant primary context.
    if unsafe { sys::cuDevicePrimaryCtxGetState(cu_dev, &mut flags, &mut active) }.result().is_err() || active == 0 {
        return false;
    }
    // SAFETY: `active != 0`, so retaining and immediately releasing cannot create or destroy the primary context.
    let Ok(primary) = (unsafe { result::primary_ctx::retain(cu_dev) }) else {
        return false;
    };
    // SAFETY: Matches the retain immediately above.
    let _ = unsafe { result::primary_ctx::release(cu_dev) };
    primary as usize == ctx
}

fn is_primary_va_context(device_ordinal: i32, ctx: usize) -> bool {
    if green_registry().lock().unwrap_or_else(|e| e.into_inner()).get(&ctx).copied() == Some(device_ordinal) {
        return true;
    }
    is_active_primary_context(device_ordinal, ctx)
}

/// Whether `ctx_a` and `ctx_b` on `device_ordinal` share the same CUDA virtual address space.
///
/// True when `ctx_a == ctx_b`, or when both contexts belong to `device_ordinal`'s primary/green virtual address space (the device's
/// primary context and any `tilefish::GreenContext` created on `device_ordinal`). Legacy isolated `cuCtxCreate` contexts return `false`.
pub(crate) fn contexts_share_va(device_ordinal: i32, ctx_a: usize, ctx_b: usize) -> bool {
    if ctx_a == ctx_b {
        return true;
    }
    is_primary_va_context(device_ordinal, ctx_a) && is_primary_va_context(device_ordinal, ctx_b)
}

/// Cache sharing domain scoped to a physical GPU's primary/green virtual address space.
///
/// Context-independent artifacts (CUDA 12 `CUlibrary` modules and finalized cuDNN execution plans) can be
/// safely shared across a device's primary context and all `tilefish::GreenContext` SM partitions on that
/// same physical GPU, while legacy isolated `cuCtxCreate` contexts remain strictly separated.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum DeviceCacheDomain {
    PrimaryVa { device_ordinal: i32 },
    IsolatedContext(usize),
}

/// Cache sharing domain scoped to both a physical GPU's primary/green virtual address space and its
/// effective SM partition count (`cuCtxGetDevResource(..., CU_DEV_RESOURCE_TYPE_SM)`).
///
/// Partition-sensitive caches (vetted cuBLASLt algorithms and semantic GEMM/convolution canaries) are
/// shared across same-device contexts with identical effective SM counts, while different SM partition
/// sizes (e.g. 32 SMs vs 48 SMs) and legacy isolated `cuCtxCreate` contexts remain strictly separated.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum PartitionCacheDomain {
    PrimaryVa { device_ordinal: i32, effective_sm_count: u64 },
    IsolatedContext(usize),
}

impl PartitionCacheDomain {
    /// Downgrade this partition-scoped domain to its corresponding device-scoped domain.
    #[cfg(test)]
    pub(crate) fn device_domain(self) -> DeviceCacheDomain {
        match self {
            Self::PrimaryVa { device_ordinal, .. } => DeviceCacheDomain::PrimaryVa { device_ordinal },
            Self::IsolatedContext(cu_ctx) => DeviceCacheDomain::IsolatedContext(cu_ctx),
        }
    }
}

/// Query the effective SM count available to `ctx` via `cuCtxGetDevResource(..., CU_DEV_RESOURCE_TYPE_SM)`.
///
/// Returns `Some(sms)` only when CUDA 12.4+ reports an explicit non-zero SM count for `ctx` (exact partition
/// SM counts for `GreenContext`s and the full device SM count for the primary context). Returns `None` when the
/// driver does not support the query or the call fails, so callers conservatively fall back to per-context
/// isolation rather than risking conflating an SM partition with the whole device.
#[allow(unsafe_code)]
pub(crate) fn context_sm_count(ctx: &CudaContext) -> Option<u64> {
    if crate::ffi::driver_version().is_ok_and(|v| crate::ffi::require_driver(v).is_ok()) {
        // SAFETY: `CUdevResource` is a plain C struct; zero-initialization is valid before `cuCtxGetDevResource`.
        let mut res: sys::CUdevResource = unsafe { std::mem::zeroed() };
        // SAFETY: `ctx.cu_ctx()` is a live `CUcontext` owned by `ctx`; `res` is a live local; driver >= 12.4 checked above.
        let status = unsafe {
            sys::cuCtxGetDevResource(ctx.cu_ctx(), &mut res, sys::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM)
        };
        if status == sys::CUresult::CUDA_SUCCESS {
            // SAFETY: `cuCtxGetDevResource` succeeded with `CU_DEV_RESOURCE_TYPE_SM`, populating the `sm` union member.
            let sms = unsafe { res.__bindgen_anon_1.sm.smCount };
            if sms > 0 {
                return Some(u64::from(sms));
            }
        }
    }
    None
}

pub(crate) fn device_cache_domain_for(device_ordinal: i32, cu_ctx: usize) -> DeviceCacheDomain {
    if is_primary_va_context(device_ordinal, cu_ctx) {
        DeviceCacheDomain::PrimaryVa { device_ordinal }
    } else {
        DeviceCacheDomain::IsolatedContext(cu_ctx)
    }
}

/// Resolve the device-level cache sharing domain for `ctx`.
pub(crate) fn device_cache_domain(ctx: &CudaContext) -> DeviceCacheDomain {
    device_cache_domain_for(ctx.ordinal() as i32, ctx.cu_ctx() as usize)
}

pub(crate) fn partition_cache_domain_for(
    device_ordinal: i32,
    cu_ctx: usize,
    effective_sm_count: impl FnOnce() -> Option<u64>,
) -> PartitionCacheDomain {
    if is_primary_va_context(device_ordinal, cu_ctx)
        && let Some(sms) = effective_sm_count().filter(|&n| n > 0)
    {
        PartitionCacheDomain::PrimaryVa { device_ordinal, effective_sm_count: sms }
    } else {
        PartitionCacheDomain::IsolatedContext(cu_ctx)
    }
}

/// Resolve the SM-partition-level cache sharing domain for `ctx`.
///
/// Falls back to [`PartitionCacheDomain::IsolatedContext`] whenever `ctx` is not in the device's primary/green
/// virtual address space or its effective SM count cannot be determined via `cuCtxGetDevResource`.
pub(crate) fn partition_cache_domain(ctx: &CudaContext) -> Result<PartitionCacheDomain> {
    Ok(partition_cache_domain_for(ctx.ordinal() as i32, ctx.cu_ctx() as usize, || context_sm_count(ctx)))
}

#[cfg(test)]
pub(crate) fn register_test_green_ctx(cu_ctx: usize, device_ordinal: i32) {
    register_green(cu_ctx, device_ordinal);
}

#[cfg(test)]
pub(crate) fn unregister_test_green_ctx(cu_ctx: usize) {
    unregister_green(cu_ctx);
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn device_cache_domain_shares_same_device_green_contexts_and_isolates_others() {
        let g0_a = 0xd000_0001usize;
        let g0_b = 0xd000_0002usize;
        let g1_a = 0xd000_0003usize;
        let legacy_a = 0xd000_0004usize;
        let legacy_b = 0xd000_0005usize;

        register_test_green_ctx(g0_a, 0);
        register_test_green_ctx(g0_b, 0);
        register_test_green_ctx(g1_a, 1);

        let d0_a = device_cache_domain_for(0, g0_a);
        let d0_b = device_cache_domain_for(0, g0_b);
        let d1_a = device_cache_domain_for(1, g1_a);
        let iso_a = device_cache_domain_for(0, legacy_a);
        let iso_b = device_cache_domain_for(0, legacy_b);

        // Two GreenContexts on device 0 map to the same PrimaryVa domain.
        assert_eq!(d0_a, DeviceCacheDomain::PrimaryVa { device_ordinal: 0 });
        assert_eq!(d0_a, d0_b);
        // Different device ordinal does NOT collide.
        assert_eq!(d1_a, DeviceCacheDomain::PrimaryVa { device_ordinal: 1 });
        assert_ne!(d0_a, d1_a);
        // Unregistered legacy contexts stay IsolatedContext and never collide with each other or PrimaryVa.
        assert_eq!(iso_a, DeviceCacheDomain::IsolatedContext(legacy_a));
        assert_eq!(iso_b, DeviceCacheDomain::IsolatedContext(legacy_b));
        assert_ne!(iso_a, iso_b);
        assert_ne!(iso_a, d0_a);
        assert_ne!(iso_b, d0_a);

        let mut set = HashSet::new();
        assert!(set.insert(d0_a));
        assert!(!set.insert(d0_b));
        assert!(set.insert(d1_a));
        assert!(set.insert(iso_a));
        assert!(set.insert(iso_b));

        unregister_test_green_ctx(g0_a);
        unregister_test_green_ctx(g0_b);
        unregister_test_green_ctx(g1_a);
        // Once unregistered, they fall back to isolated.
        assert_eq!(device_cache_domain_for(0, g0_a), DeviceCacheDomain::IsolatedContext(g0_a));
    }

    #[test]
    fn partition_cache_domain_shares_same_sm_count_and_separates_different_partitions() {
        let g0_32_a = 0xe000_0001usize;
        let g0_32_b = 0xe000_0002usize;
        let g0_48 = 0xe000_0003usize;
        let g1_32 = 0xe000_0004usize;
        let legacy = 0xe000_0005usize;

        register_test_green_ctx(g0_32_a, 0);
        register_test_green_ctx(g0_32_b, 0);
        register_test_green_ctx(g0_48, 0);
        register_test_green_ctx(g1_32, 1);

        let p0_32_a = partition_cache_domain_for(0, g0_32_a, || Some(32));
        let p0_32_b = partition_cache_domain_for(0, g0_32_b, || Some(32));
        let p0_48 = partition_cache_domain_for(0, g0_48, || Some(48));
        let p1_32 = partition_cache_domain_for(1, g1_32, || Some(32));
        // When effective SM count cannot be queried (None or 0), conservatively isolate the context so
        // asymmetric SM partitions can never collide with each other or with the full device.
        let p0_unknown_a = partition_cache_domain_for(0, g0_32_a, || None);
        let p0_unknown_b = partition_cache_domain_for(0, g0_32_b, || Some(0));
        assert_eq!(p0_unknown_a, PartitionCacheDomain::IsolatedContext(g0_32_a));
        assert_eq!(p0_unknown_b, PartitionCacheDomain::IsolatedContext(g0_32_b));
        assert_ne!(p0_unknown_a, p0_unknown_b);
        assert_ne!(p0_unknown_a, p0_32_a);
        // Isolated legacy context does not even invoke the SM count query closure.
        let p_legacy = partition_cache_domain_for(0, legacy, || {
            panic!("should not be called for isolated context")
        });

        // Same device + same effective_sm_count collide.
        assert_eq!(p0_32_a, PartitionCacheDomain::PrimaryVa { device_ordinal: 0, effective_sm_count: 32 });
        assert_eq!(p0_32_a, p0_32_b);
        // Different effective_sm_count on same device does NOT collide, but downgrades to the same DeviceCacheDomain.
        assert_ne!(p0_32_a, p0_48);
        assert_eq!(p0_32_a.device_domain(), p0_48.device_domain());
        // Different device with same SM count does NOT collide.
        assert_ne!(p0_32_a, p1_32);
        // Legacy isolated context stays isolated.
        assert_eq!(p_legacy, PartitionCacheDomain::IsolatedContext(legacy));
        assert_ne!(p_legacy, p0_32_a);
        assert_eq!(p_legacy.device_domain(), DeviceCacheDomain::IsolatedContext(legacy));

        let mut set = HashSet::new();
        assert!(set.insert(p0_32_a));
        assert!(!set.insert(p0_32_b));
        assert!(set.insert(p0_48));
        assert!(set.insert(p1_32));
        assert!(set.insert(p_legacy));

        unregister_test_green_ctx(g0_32_a);
        unregister_test_green_ctx(g0_32_b);
        unregister_test_green_ctx(g0_48);
        unregister_test_green_ctx(g1_32);
    }
}
