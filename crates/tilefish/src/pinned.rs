//! Safe page-locked (pinned) host memory with asynchronous prefix H2D / D2H transfers.
//!
//! [`PinnedHostBuffer<T>`] allocates zero-initialized, page-locked host memory with `CU_MEMHOSTALLOC_PORTABLE` (cached for fast CPU reads
//! on D2H and portable across primary and [`crate::GreenContext`] contexts on the same machine), avoiding `cudarc`'s default
//! `CU_MEMHOSTALLOC_WRITECOMBINED` flag which makes CPU readback slow.
//!
//! Unlike `cudarc`'s `CudaStream::memcpy_htod` / `memcpy_dtoh` (which copy the entire pinned slice and panic on length mismatch),
//! [`PinnedHostBuffer`] supports checked prefix transfers (`count <= self.len()`) directly to or from any [`CudaWrite`] / [`CudaRead`]
//! buffer — including [`crate::CapturedPlan::external_mut`] and [`crate::CapturedPlan::external`] — while tracking DMA completion via a
//! CUDA event and synchronizing before host access or drop.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DeviceRepr, PinnedHostSlice, ValidAsZeroBits, sys};

use crate::error::{Error, PreconditionKind, Result};
use crate::ffi;
use crate::memory::{CudaRead, CudaWrite, sealed};

/// Page-locked host buffer of `T` with event-tracked asynchronous prefix H2D / D2H transfers (`Send + Sync`).
#[derive(Debug)]
pub struct PinnedHostBuffer<T: ValidAsZeroBits + DeviceRepr + Copy + Send + Sync> {
    ctx: Arc<CudaContext>,
    len: usize,
    slice: Option<PinnedHostSlice<T>>,
    /// Event recorded after the most recent async H2D or D2H transfer involving this buffer.
    pending: Option<CudaEvent>,
}

impl<T: ValidAsZeroBits + DeviceRepr + Copy + Send + Sync> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        if let Some(ev) = &self.pending {
            let _ = ev.synchronize();
        }
        // `self.slice` drops after this destructor returns, calling `cuMemFreeHost` only once all DMA is complete.
    }
}

impl<T: ValidAsZeroBits + DeviceRepr + Copy + Send + Sync> PinnedHostBuffer<T> {
    /// Allocate `len` zero-initialized elements of cached, portable page-locked host memory (`CU_MEMHOSTALLOC_PORTABLE`).
    ///
    /// Suitable for both host-to-device staging and device-to-host readback, and usable across primary and [`crate::GreenContext`] streams.
    pub fn new(ctx: &Arc<CudaContext>, len: usize) -> Result<Self> {
        Self::with_flags(ctx, len, sys::CU_MEMHOSTALLOC_PORTABLE)
    }

    /// Allocate `len` zero-initialized elements of write-combined, portable page-locked host memory
    /// (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_WRITECOMBINED`).
    ///
    /// Optimized for write-only host-to-device staging; CPU reads from write-combined memory are uncached and slow.
    pub fn new_write_combined(ctx: &Arc<CudaContext>, len: usize) -> Result<Self> {
        Self::with_flags(ctx, len, sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_WRITECOMBINED)
    }

    fn with_flags(ctx: &Arc<CudaContext>, len: usize, flags: u32) -> Result<Self> {
        let slice = ffi::pinned::alloc_zeroed(ctx, len, flags)?;
        Ok(Self { ctx: Arc::clone(ctx), len, slice, pending: None })
    }

    /// Number of elements `T` in this buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer holds zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total capacity of this buffer in bytes (`len * size_of::<T>()`).
    pub fn num_bytes(&self) -> usize {
        self.len.saturating_mul(std::mem::size_of::<T>())
    }

    /// The CUDA context this buffer was allocated in (the memory itself is `CU_MEMHOSTALLOC_PORTABLE`).
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Whether all asynchronous transfers involving this buffer have completed (non-blocking).
    pub fn is_ready(&self) -> bool {
        self.pending.as_ref().is_none_or(CudaEvent::is_complete)
    }

    /// Block the calling thread until the most recent asynchronous transfer on this buffer completes.
    pub fn synchronize(&self) -> Result<()> {
        if let Some(ev) = &self.pending {
            ev.synchronize().map_err(Error::driver("cuEventSynchronize"))?;
        }
        Ok(())
    }

    /// Wait for any pending asynchronous transfer to complete, then return a shared slice of the host buffer.
    pub fn as_slice(&self) -> Result<&[T]> {
        self.synchronize()?;
        match &self.slice {
            Some(slice) => slice.as_slice().map_err(Error::driver("cuEventSynchronize")),
            None => Ok(&[]),
        }
    }

    /// Wait for any pending asynchronous transfer to complete, then return a mutable slice of the host buffer.
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        self.synchronize()?;
        match &mut self.slice {
            Some(slice) => slice.as_mut_slice().map_err(Error::driver("cuEventSynchronize")),
            None => Ok(&mut []),
        }
    }

    /// Enqueue an asynchronous host-to-device copy of the first `count` elements of this buffer into `dst` (any [`CudaWrite`]: a
    /// `CudaSlice` or `CudaViewMut`, such as [`crate::CapturedPlan::external_mut`]) on `stream`.
    ///
    /// Refused (without panicking) when `count > self.len()`, when `count * size_of::<T>()` exceeds `dst`, when `dst` is in another CUDA
    /// context than `stream`, when `stream` or `dst`'s owning stream is the per-thread default stream, or while either stream is capturing
    /// a CUDA graph.
    pub fn copy_to_device<D: CudaWrite>(&mut self, stream: &Arc<CudaStream>, count: usize, dst: &mut D) -> Result<()> {
        let region = sealed::Memory::region(&*dst);
        let bytes = check_transfer::<T>(count, self.len, &region, stream, "copy_to_device")?;
        if bytes == 0 {
            return Ok(());
        }
        self.order_pending_before(stream)?;
        let across = region.owner.cu_stream() != stream.cu_stream();
        if across {
            // Order this H2D write after every earlier use enqueued on `dst`'s owning stream.
            let behind = region.owner.record_event(None).map_err(Error::driver("cuEventRecord"))?;
            stream.wait(&behind).map_err(Error::driver("cuStreamWaitEvent"))?;
        }
        let host = self
            .slice
            .as_ref()
            .expect("bytes > 0 implies non-empty pinned allocation")
            .as_slice()
            .map_err(Error::driver("cuEventSynchronize"))?;
        let guard = dst.sync_write(stream);
        let copied = ffi::pinned::memcpy_htod_async(region.addr, &host[..count], stream);
        drop(guard);
        self.record_after(stream, &region.owner, across, copied)
    }

    /// Copy `src` into the prefix of this pinned buffer (waiting for any prior DMA first), then enqueue an asynchronous host-to-device
    /// transfer into `dst` on `stream`.
    pub fn copy_slice_to_device<D: CudaWrite>(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &[T],
        dst: &mut D,
    ) -> Result<()> {
        let count = src.len();
        if count > self.len {
            return Err(Error::Launch(format!(
                "copy_slice_to_device: slice has {count} elements, exceeding pinned buffer length {}",
                self.len
            )));
        }
        // Pre-validate transfer before mutating or waiting so a bad call fails fast.
        let region = sealed::Memory::region(&*dst);
        let _ = check_transfer::<T>(count, self.len, &region, stream, "copy_slice_to_device")?;
        self.as_mut_slice()?[..count].copy_from_slice(src);
        self.copy_to_device(stream, count, dst)
    }

    /// Enqueue an asynchronous device-to-host copy of `count` elements from `src` (any [`CudaRead`]: a `CudaSlice` or `CudaView`, such as
    /// [`crate::CapturedPlan::external`]) into the prefix of this pinned buffer on `stream`.
    ///
    /// Call [`PinnedHostBuffer::as_slice`] (or [`PinnedHostBuffer::synchronize`]) to read the transferred elements once complete, or use
    /// [`PinnedHostBuffer::copy_from_device_sync`] to enqueue and wait in one call.
    pub fn copy_from_device<S: CudaRead>(&mut self, stream: &Arc<CudaStream>, src: &S, count: usize) -> Result<()> {
        let region = sealed::Memory::region(src);
        let bytes = check_transfer::<T>(count, self.len, &region, stream, "copy_from_device")?;
        if bytes == 0 {
            return Ok(());
        }
        self.order_pending_before(stream)?;
        let across = region.owner.cu_stream() != stream.cu_stream();
        let host = self
            .slice
            .as_mut()
            .expect("bytes > 0 implies non-empty pinned allocation")
            .as_mut_slice()
            .map_err(Error::driver("cuEventSynchronize"))?;
        let guard = src.sync_read(stream);
        let copied = ffi::pinned::memcpy_dtoh_async(&mut host[..count], region.addr, stream);
        drop(guard);
        self.record_after(stream, &region.owner, across, copied)
    }

    /// Enqueue an asynchronous device-to-host copy of `count` elements from `src` into this pinned buffer on `stream`, wait for that
    /// transfer event to complete, and return `&self[..count]`.
    pub fn copy_from_device_sync<S: CudaRead>(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &S,
        count: usize,
    ) -> Result<&[T]> {
        self.copy_from_device(stream, src, count)?;
        Ok(&self.as_slice()?[..count])
    }

    fn order_pending_before(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        if let Some(ev) = &self.pending {
            if ev.context().cu_ctx() == stream.context().cu_ctx() {
                stream.wait(ev).map_err(Error::driver("cuStreamWaitEvent"))?;
            } else {
                // Events belong to the CUDA context that created them: synchronize before switching contexts.
                ev.synchronize().map_err(Error::driver("cuEventSynchronize"))?;
                self.pending = None;
            }
        }
        Ok(())
    }

    fn record_after(
        &mut self,
        stream: &Arc<CudaStream>,
        owner: &Arc<CudaStream>,
        across: bool,
        copied: Result<()>,
    ) -> Result<()> {
        let mut first_error = copied.err();
        let recorded = match &self.pending {
            Some(ev) if ev.context().cu_ctx() == stream.context().cu_ctx() => ev.record(stream),
            _ => {
                stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)).map(|ev| self.pending = Some(ev))
            }
        };
        if let Err(e) = recorded {
            self.pending = None;
            first_error.get_or_insert_with(|| Error::driver("cuEventRecord")(e));
            let _ = stream.synchronize();
            return Err(first_error.expect("just recorded error"));
        }
        if across
            && let Some(ev) = &self.pending
            && let Err(e) = owner.wait(ev)
        {
            first_error.get_or_insert_with(|| Error::driver("cuStreamWaitEvent")(e));
            let _ = stream.synchronize();
        }
        match first_error {
            None => Ok(()),
            Some(e) => Err(e),
        }
    }
}

fn check_transfer<T>(
    count: usize,
    capacity: usize,
    region: &sealed::Region,
    stream: &Arc<CudaStream>,
    op: &str,
) -> Result<u64> {
    if count > capacity {
        return Err(Error::Launch(format!(
            "{op}: requested {count} elements, but pinned host buffer only has capacity {capacity}"
        )));
    }
    if ffi::is_per_thread(stream.cu_stream()) || ffi::is_per_thread(region.owner.cu_stream()) {
        return Err(Error::Launch(format!(
            "{op}: the per-thread default stream (`CU_STREAM_PER_THREAD`) is refused; use `ctx.new_stream()` or `ctx.default_stream()`"
        )));
    }
    let stream_ordinal = stream.context().ordinal() as i32;
    if region.ordinal != stream_ordinal
        || !ffi::green::contexts_share_va(stream_ordinal, stream.context().cu_ctx() as usize, region.context)
    {
        return Err(Error::precondition(
            PreconditionKind::Device,
            None,
            format!("{op}: device buffer belongs to another CUDA context than the transfer stream"),
        ));
    }
    for candidate in [stream.as_ref(), region.owner.as_ref()] {
        let status = candidate.capture_status().map_err(Error::driver("cuStreamIsCapturing"))?;
        if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::Launch(format!(
                "{op}: refused while a stream is capturing a CUDA graph (pinned host memory cannot be captured safely)"
            )));
        }
    }
    let bytes = (count as u64)
        .checked_mul(std::mem::size_of::<T>() as u64)
        .ok_or_else(|| Error::Launch(format!("{op}: transfer size overflows u64")))?;
    if bytes > region.len_bytes {
        return Err(Error::Launch(format!(
            "{op}: transfer needs {bytes} bytes ({count} elements), but device buffer only has {} bytes",
            region.len_bytes
        )));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pinned_host_buffer_is_send_and_sync() {
        assert_send_sync::<PinnedHostBuffer<u8>>();
        assert_send_sync::<PinnedHostBuffer<u16>>();
        assert_send_sync::<PinnedHostBuffer<i32>>();
        assert_send_sync::<PinnedHostBuffer<f32>>();
    }
}
