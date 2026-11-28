//! Safe CUDA 12.4+ Green Contexts (hardware SM partitioning).
//!
//! A [`GreenContext`] partitions a GPU's streaming multiprocessors into a dedicated subset using CUDA's green context API
//! (`cuDeviceGetDevResource` -> `cuDevSmResourceSplitByCount` -> `cuGreenCtxCreate` -> `cuCtxFromGreenCtx`), exposing a standard
//! `cudarc` [`CudaContext`] that works directly with [`crate::Manifest::with_sm_partition`], [`crate::LaunchPlan::instantiate`],
//! [`crate::WeightArena`], and streams.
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
use crate::ffi::green::{self, RawGreenContext};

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
    /// Split `device_ordinal` to create a green context with at least `min_sm_count` SMs.
    ///
    /// CUDA rounds `min_sm_count` up to the architecture's SM partition granularity (for example, 8 SMs on Hopper/Blackwell); inspect the
    /// actual count with [`GreenContext::sm_count`], and pass `Some(gctx.sm_count())` to [`crate::Manifest::with_sm_partition`] when
    /// running SM-partition-pinned manifests.
    ///
    /// Refused cleanly (without panicking) when `min_sm_count == 0`, when no CUDA driver is present, when the driver is older than 12.4, or
    /// when `min_sm_count` exceeds the device's total SMs.
    pub fn split(device_ordinal: usize, min_sm_count: u32) -> Result<Self> {
        let split = green::split_sm(device_ordinal, min_sm_count)?;
        Ok(Self {
            ctx: ManuallyDrop::new(split.context),
            raw: Some(split.raw),
            device_ordinal,
            sm_count: split.sm_count,
            total_sm_count: split.total_sm_count,
        })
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
        let err = GreenContext::split(0, 0).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "unexpected error: {err}");
    }

    #[test]
    fn split_returns_err_instead_of_panicking_without_driver() {
        if !crate::driver_available() {
            let err = GreenContext::split(0, 8).unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)), "unexpected error: {err}");
        }
    }
}
