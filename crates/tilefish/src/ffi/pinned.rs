//! Quarantined FFI for page-locked (pinned) host buffers and asynchronous H2D / D2H transfers.
//!
//! All `unsafe` calls for [`crate::PinnedHostBuffer`] live here: allocating and zero-initializing page-locked host memory with explicit
//! `cuMemHostAlloc` flags (`CU_MEMHOSTALLOC_PORTABLE`, optionally combined with `CU_MEMHOSTALLOC_WRITECOMBINED`) and enqueueing
//! `cuMemcpyHtoDAsync` / `cuMemcpyDtoHAsync` for a caller-checked prefix of elements.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream, DeviceRepr, PinnedHostSlice, ValidAsZeroBits, result};

use crate::error::{Error, Result};

/// Allocate `len` zero-initialized page-locked elements of `T` in `ctx` with `cuMemHostAlloc` `flags`.
///
/// Returns `Ok(None)` when `len == 0` or `size_of::<T>() == 0` (CUDA refuses zero-byte `cuMemHostAlloc`).
#[allow(unsafe_code)]
pub(crate) fn alloc_zeroed<T: ValidAsZeroBits + DeviceRepr>(
    ctx: &Arc<CudaContext>,
    len: usize,
    flags: u32,
) -> Result<Option<PinnedHostSlice<T>>> {
    if len == 0 || std::mem::size_of::<T>() == 0 {
        return Ok(None);
    }
    // SAFETY: `alloc_pinned_with_flags` returns uninitialized page-locked host memory of `len` elements of `T`; we zero every byte via
    // raw pointer immediately below before any `&[T]` or `&mut [T]` reference is ever created (`T: ValidAsZeroBits`).
    let mut slice = unsafe { ctx.alloc_pinned_with_flags::<T>(len, flags) }.map_err(Error::driver("cuMemHostAlloc"))?;
    let ptr = slice.as_mut_ptr().map_err(Error::driver("cuEventSynchronize"))?;
    // SAFETY: `ptr` points to `len` valid, aligned, exclusively-owned elements of `T` allocated above; all-zero bits are valid for `T`.
    unsafe { std::ptr::write_bytes(ptr, 0, len) };
    Ok(Some(slice))
}

/// Enqueue an asynchronous host-to-device transfer (`cuMemcpyHtoDAsync`) from `src` to `dst_addr` on `stream`.
///
/// Called only by `crate::pinned::PinnedHostBuffer::copy_to_device`, which has verified bounds, `stream.context()` match, non-capturing
/// streams, and event ordering on both the pinned buffer and the destination device buffer.
#[allow(unsafe_code)]
pub(crate) fn memcpy_htod_async<T: DeviceRepr>(dst_addr: u64, src: &[T], stream: &CudaStream) -> Result<()> {
    stream.context().bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
    // SAFETY: `crate::pinned::PinnedHostBuffer::copy_to_device` validates that `dst_addr` points to at least `size_of_val(src)` bytes of
    // live writable device memory in `stream.context()` ordered via `CudaWrite::sync_write` and cross-stream waits, and that `src` is
    // page-locked host memory kept alive and unmutated until the event recorded immediately after returns complete.
    unsafe { result::memcpy_htod_async(dst_addr, src, stream.cu_stream()) }.map_err(Error::driver("cuMemcpyHtoDAsync"))
}

/// Enqueue an asynchronous device-to-host transfer (`cuMemcpyDtoHAsync`) from `src_addr` into `dst` on `stream`.
///
/// Called only by `crate::pinned::PinnedHostBuffer::copy_from_device`, which has verified bounds, `stream.context()` match, non-capturing
/// streams, and event ordering on both the source device buffer and the pinned buffer.
#[allow(unsafe_code)]
pub(crate) fn memcpy_dtoh_async<T: DeviceRepr>(dst: &mut [T], src_addr: u64, stream: &CudaStream) -> Result<()> {
    stream.context().bind_to_thread().map_err(Error::driver("cuCtxSetCurrent"))?;
    // SAFETY: `crate::pinned::PinnedHostBuffer::copy_from_device` validates that `src_addr` points to at least `size_of_val(dst)` bytes of
    // live readable device memory in `stream.context()` ordered via `CudaRead::sync_read` and cross-stream waits, and that `dst` is
    // page-locked host memory kept alive and unaccessed by the host until the event recorded immediately after returns complete.
    unsafe { result::memcpy_dtoh_async(dst, src_addr, stream.cu_stream()) }.map_err(Error::driver("cuMemcpyDtoHAsync"))
}
