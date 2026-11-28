//! Safe CUDA 12.4+ Green Contexts (hardware SM partitioning).
//!
//! A [`GreenContext`] partitions a GPU's streaming multiprocessors into a dedicated subset using CUDA's green context API
//! (`cuDeviceGetDevResource` -> `cuDevSmResourceSplitByCount` -> `cuGreenCtxCreate` -> `cuCtxFromGreenCtx`), exposing a standard
//! `cudarc` [`CudaContext`] that works directly with [`crate::Manifest::with_sm_partition`], [`crate::LaunchPlan::with_sm_partition`],
//! [`crate::PlanSet::with_sm_partition`], [`crate::WeightArena`], and streams.
//!
//! # Lifecycle
//!
//! `cudarc`'s `CudaContext::drop` destroys non-primary contexts with `cuCtxDestroy_v2`, which is invalid for a context derived from
//! `cuCtxFromGreenCtx` (green contexts must be retired with `cuGreenCtxDestroy`). [`GreenContext`] therefore keeps its `Arc<CudaContext>`
//! inside [`ManuallyDrop`]:
//!
//! * When [`GreenContext::try_destroy`] or [`Drop`] runs and no other clones of `Arc<CudaContext>` remain (`active_refs() == 0`), it calls
//!   `cuGreenCtxDestroy` cleanly without ever invoking `cuCtxDestroy_v2`.
//! * If streams, plans, or allocations still hold clones of `Arc<CudaContext>` when `Drop` runs, the green context is intentionally left
//!   alive (and `ManuallyDrop` keeps the `Arc` strong count >= 1 so their later drops never call `cuCtxDestroy_v2` either). Call
//!   [`GreenContext::try_destroy`] after dropping all streams and plans to verify deterministic cleanup.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};

use crate::error::{Error, Result};
use crate::ffi::green::{self, GreenSplit, RawGreenContext};

/// A CUDA 12.4+ green context backed by a dedicated SM partition (`Send + Sync`).
#[derive(Debug)]
pub struct GreenContext {
    ctx: ManuallyDrop<Arc<CudaContext>>,
    raw: Option<RawGreenContext>,
    device_ordinal: usize,
    sm_count: u32,
    total_sm_count: u32,
}

impl GreenContext {
    fn from_split(device_ordinal: usize, split: GreenSplit) -> Self {
        Self {
            ctx: split.context,
            raw: Some(split.raw),
            device_ordinal,
            sm_count: split.sm_count,
            total_sm_count: split.total_sm_count,
        }
    }

    /// Split `device_ordinal` to create a green context with at least `min_sm_count` SMs.
    ///
    /// CUDA rounds `min_sm_count` up to the architecture's SM partition granularity (for example, 8 SMs on Hopper/Blackwell); inspect the
    /// actual count with [`GreenContext::sm_count`], and pass `Some(u64::from(gctx.sm_count()))` to [`crate::Manifest::with_sm_partition`],
    /// [`crate::LaunchPlan::with_sm_partition`], or [`crate::PlanSet::with_sm_partition`] when running SM-partition-pinned manifests.
    ///
    /// Refused cleanly (without panicking) when `min_sm_count == 0`, when no CUDA driver is present, when the driver is older than 12.4, or
    /// when `min_sm_count` exceeds the device's total SMs.
    pub fn split(device_ordinal: usize, min_sm_count: u32) -> Result<Self> {
        let split = green::split_sm(device_ordinal, min_sm_count)?;
        Ok(Self::from_split(device_ordinal, split))
    }

    /// Split `device_ordinal` into `count` hardware-isolated, non-overlapping green contexts of at least `min_sm_count` SMs each.
    ///
    /// Unlike calling [`GreenContext::split`] multiple times (which draws from the same root SM pool), every context returned here owns a
    /// disjoint set of physical SMs. Refused cleanly when `count == 0`, `min_sm_count == 0`, no driver is present, or the device cannot form
    /// `count` partitions of that size after hardware SM granularity rounding.
    pub fn split_disjoint(device_ordinal: usize, count: u32, min_sm_count: u32) -> Result<Vec<Self>> {
        let splits = green::split_disjoint(device_ordinal, count, min_sm_count)?;
        Ok(splits.into_iter().map(|s| Self::from_split(device_ordinal, s)).collect())
    }

    /// Split `device_ordinal` into one green context with at least `min_sm_count` SMs and a second disjoint green context holding all
    /// remaining SMs (`None` if no SMs remain after rounding up to hardware granularity).
    ///
    /// Useful for co-locating a latency-sensitive workload on a dedicated SM slice while giving another workload the rest of the GPU.
    pub fn split_with_remainder(device_ordinal: usize, min_sm_count: u32) -> Result<(Self, Option<Self>)> {
        let (primary, remainder) = green::split_with_remainder(device_ordinal, min_sm_count)?;
        Ok((Self::from_split(device_ordinal, primary), remainder.map(|r| Self::from_split(device_ordinal, r))))
    }

    /// The `cudarc` [`CudaContext`] derived from this green context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Create a new non-blocking stream in this green context.
    pub fn new_stream(&self) -> Result<Arc<CudaStream>> {
        self.ctx.new_stream().map_err(Error::driver("cuStreamCreate"))
    }

    /// CUDA device ordinal this green context was created on.
    pub fn device_ordinal(&self) -> usize {
        self.device_ordinal
    }

    /// Actual number of SMs assigned to this green context (may exceed the requested `min_sm_count` due to hardware granularity).
    pub fn sm_count(&self) -> u32 {
        self.sm_count
    }

    /// Total number of SMs on the underlying physical device.
    pub fn total_sm_count(&self) -> u32 {
        self.total_sm_count
    }

    /// Number of external `Arc<CudaContext>` references (streams, allocations, modules, plans) still keeping this context alive.
    pub fn active_refs(&self) -> usize {
        Arc::strong_count(&self.ctx).saturating_sub(1)
    }

    /// Deterministically destroy the green context via `cuGreenCtxDestroy` if no external `Arc<CudaContext>` references remain.
    ///
    /// Returns `Err((self, active_refs))` without destroying anything if streams, allocations, or plans still hold clones of
    /// [`GreenContext::context`], allowing the caller to drop them and retry.
    pub fn try_destroy(mut self) -> std::result::Result<Result<()>, (Self, usize)> {
        let active = self.active_refs();
        if active > 0 {
            return Err((self, active));
        }
        match self.raw.take() {
            Some(raw) => Ok(green::destroy(raw)),
            None => Ok(Ok(())),
        }
    }
}

impl Drop for GreenContext {
    fn drop(&mut self) {
        if self.active_refs() == 0
            && let Some(raw) = self.raw.take()
        {
            let _ = green::destroy(raw);
        }
        // Intentionally never drop `self.ctx`: `CudaContext::drop` would call `cuCtxDestroy_v2`, which is invalid for a green-derived
        // context. Leaving `ManuallyDrop` intact also prevents any surviving external `Arc<CudaContext>` clones from ever dropping the
        // strong count to 0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_refuses_zero_sms_without_driver() {
        assert!(matches!(GreenContext::split(0, 0).unwrap_err(), Error::Unsupported(_)));
        assert!(matches!(GreenContext::split_disjoint(0, 0, 8).unwrap_err(), Error::Unsupported(_)));
        assert!(matches!(GreenContext::split_disjoint(0, 2, 0).unwrap_err(), Error::Unsupported(_)));
        assert!(matches!(GreenContext::split_with_remainder(0, 0).unwrap_err(), Error::Unsupported(_)));
    }

    #[test]
    fn split_returns_err_instead_of_panicking_without_driver() {
        if !crate::driver_available() {
            assert!(matches!(GreenContext::split(0, 8).unwrap_err(), Error::Unsupported(_)));
            assert!(matches!(GreenContext::split_disjoint(0, 2, 8).unwrap_err(), Error::Unsupported(_)));
            assert!(matches!(GreenContext::split_with_remainder(0, 8).unwrap_err(), Error::Unsupported(_)));
        }
    }

    #[test]
    fn same_device_green_contexts_share_va_while_foreign_and_cross_device_do_not() {
        let g0_a = 0xfeed_0001usize;
        let g0_b = 0xfeed_0002usize;
        let g1_a = 0xfeed_0003usize;
        let foreign = 0xfeed_0004usize;
        green::register_test_green_ctx(g0_a, 0);
        green::register_test_green_ctx(g0_b, 0);
        green::register_test_green_ctx(g1_a, 1);

        // Identical context always shares VA.
        assert!(green::contexts_share_va(0, foreign, foreign));
        // Two green contexts on the same device share VA space.
        assert!(green::contexts_share_va(0, g0_a, g0_b));
        assert!(green::contexts_share_va(0, g0_b, g0_a));
        // Green contexts on different devices do not share VA space.
        assert!(!green::contexts_share_va(0, g0_a, g1_a));
        assert!(!green::contexts_share_va(1, g0_a, g1_a));
        // Unregistered legacy/foreign context on the same device is refused.
        assert!(!green::contexts_share_va(0, g0_a, foreign));
        assert!(!green::contexts_share_va(0, foreign, g0_a));

        green::unregister_test_green_ctx(g0_a);
        green::unregister_test_green_ctx(g0_b);
        green::unregister_test_green_ctx(g1_a);
        assert!(!green::contexts_share_va(0, g0_a, g0_b));
    }
}
