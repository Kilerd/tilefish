"""Embedded PTX zeroing kernels for small plan ``memset`` steps (``docs/en/plan-schema-1.md``, section 7.6).

For buffers up to :data:`ZERO_KERNEL_MAX_BYTES` (1 MiB), launching a tiny compute kernel avoids the compute-to-memset
transition bubble that ``cuMemsetD8Async`` incurs on small buffers in both CUDA graphs and eager streams, while larger
buffers continue to use ``cuMemsetD8Async``.

:data:`ZERO_PTX` is character-for-character identical to the Rust crate's ``crates/tilefish/src/zero.ptx``, and
:func:`plan_zero` matches Rust's ``tilefish::plan_zero`` (enforced by unit tests). On CUDA 12.4+, a single
context-independent ``CUlibrary`` is compiled per physical device and shared across the primary context and same-device
green contexts; each context caches its eagerly loaded (``cuFuncLoad``) function handles so launches never trigger lazy
loading during CUDA graph capture.

The zeroing kernels always launch via plain ``cuLaunchKernel`` (never programmatic dependent launch), so an upstream
kernel to a zeroing step preserves a ``DEFAULT`` dependency edge and never overlaps an arena reuse boundary.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Any

ZERO_KERNEL_MAX_BYTES = 1 << 20  # 1 MiB (same threshold for eager and CUDA graph capture)
ZERO_MAX_BLOCKS = 4096
ZERO_MAX_THREADS = 256
ZERO_WARP_SIZE = 32


def plan_zero(dst: int, nbytes: int) -> "tuple[str, int, int, int]":
    """Return ``(mode, grid_x, block_x, count)`` matching Rust's ``tilefish::plan_zero``."""
    if nbytes <= 0:
        return ("noop", 0, 0, 0)
    if nbytes > ZERO_KERNEL_MAX_BYTES:
        return ("memset", 0, 0, nbytes)
    use_v4 = ((dst | nbytes) & 15) == 0
    nvecs = (nbytes >> 4) if use_v4 else ((nbytes + 15) >> 4)
    if nvecs >= ZERO_MAX_THREADS:
        block_x = ZERO_MAX_THREADS
    else:
        block_x = max(ZERO_WARP_SIZE, ((nvecs + ZERO_WARP_SIZE - 1) // ZERO_WARP_SIZE) * ZERO_WARP_SIZE)
    grid_x = min(max(1, (nvecs + block_x - 1) // block_x), ZERO_MAX_BLOCKS)
    return ("v4", grid_x, block_x, nvecs) if use_v4 else ("bytes", grid_x, block_x, nbytes)


_lock = threading.Lock()
# device_ordinal -> (CUlibrary, CUkernel_v4, CUkernel_bytes)
_libraries: "dict[int, tuple[Any, Any, Any]]" = {}
# ctx_key (cuCtxGetId or int(ctx)) -> (CUcontext, fn_v4, fn_bytes, owned_CUmodule_or_None)
_ctx_funcs: "dict[int, tuple[Any, Any, Any, Any]]" = {}


def _current_context_and_key(drv: Any) -> "tuple[Any, int, int]":
    from ._cuda import _check
    from .errors import TilefishRuntimeError

    (ctx,) = _check(drv.cuCtxGetCurrent(), "cuCtxGetCurrent")
    if not int(ctx):
        raise TilefishRuntimeError(
            "no CUDA context is current on this thread; touch the device with torch first (for example torch.zeros(1, device='cuda'))"
        )
    (device,) = _check(drv.cuCtxGetDevice(), "cuCtxGetDevice")
    get_id = getattr(drv, "cuCtxGetId", None)
    if get_id is not None:
        (ctx_id,) = _check(get_id(ctx), "cuCtxGetId")
        key = int(ctx_id)
    else:
        key = int(ctx)
    return ctx, key, int(device)


def _load_for_current_context() -> "tuple[Any, Any]":
    """Return eagerly loaded ``(fn_v4, fn_bytes)`` for the thread's current CUDA context."""
    from ._cuda import _check, _driver

    drv = _driver()
    ctx, ctx_key, device_ordinal = _current_context_and_key(drv)
    with _lock:
        found = _ctx_funcs.get(ctx_key)
        if found is not None:
            return found[1], found[2]

        owned_mod = None
        if hasattr(drv, "cuLibraryLoadData") and hasattr(drv, "cuLibraryGetKernel") and hasattr(drv, "cuKernelGetFunction"):
            lib_entry = _libraries.get(device_ordinal)
            if lib_entry is None:
                ptx_bytes = ZERO_PTX.encode("ascii") + b"\x00"
                (lib,) = _check(drv.cuLibraryLoadData(ptx_bytes, [], [], 0, [], [], 0), "cuLibraryLoadData(zero.ptx)")
                try:
                    (k_v4,) = _check(drv.cuLibraryGetKernel(lib, b"tilefish_zero_v4"), "cuLibraryGetKernel(tilefish_zero_v4)")
                    (k_bytes,) = _check(drv.cuLibraryGetKernel(lib, b"tilefish_zero_bytes"), "cuLibraryGetKernel(tilefish_zero_bytes)")
                except BaseException:
                    drv.cuLibraryUnload(lib)
                    raise
                lib_entry = _libraries[device_ordinal] = (lib, k_v4, k_bytes)
            _, k_v4, k_bytes = lib_entry
            (fn_v4,) = _check(drv.cuKernelGetFunction(k_v4), "cuKernelGetFunction(tilefish_zero_v4)")
            (fn_bytes,) = _check(drv.cuKernelGetFunction(k_bytes), "cuKernelGetFunction(tilefish_zero_bytes)")
        else:
            ptx_bytes = ZERO_PTX.encode("ascii") + b"\x00"
            (owned_mod,) = _check(drv.cuModuleLoadData(ptx_bytes), "cuModuleLoadData(zero.ptx)")
            try:
                (fn_v4,) = _check(drv.cuModuleGetFunction(owned_mod, b"tilefish_zero_v4"), "cuModuleGetFunction(tilefish_zero_v4)")
                (fn_bytes,) = _check(drv.cuModuleGetFunction(owned_mod, b"tilefish_zero_bytes"), "cuModuleGetFunction(tilefish_zero_bytes)")
            except BaseException:
                drv.cuModuleUnload(owned_mod)
                raise

        func_load = getattr(drv, "cuFuncLoad", None)
        if func_load is not None:
            try:
                _check(func_load(fn_v4), "cuFuncLoad(tilefish_zero_v4)")
                _check(func_load(fn_bytes), "cuFuncLoad(tilefish_zero_bytes)")
            except BaseException:
                if owned_mod is not None:
                    drv.cuModuleUnload(owned_mod)
                raise

        _ctx_funcs[ctx_key] = (ctx, fn_v4, fn_bytes, owned_mod)
        return fn_v4, fn_bytes


def warm() -> None:
    """Eagerly load and ``cuFuncLoad`` the zeroing kernels in the thread's current CUDA context (outside capture)."""
    _load_for_current_context()


def zero_async(dst: int, nbytes: int, stream: int) -> None:
    """Zero ``nbytes`` bytes at ``dst`` on ``stream`` using the zeroing kernel up to :data:`ZERO_KERNEL_MAX_BYTES`,
    else ``cuMemsetD8Async``."""
    mode, grid_x, block_x, count = plan_zero(dst, nbytes)
    if mode == "noop":
        return
    from ._cuda import _check, _driver

    drv = _driver()
    if mode == "memset":
        _check(drv.cuMemsetD8Async(drv.CUdeviceptr(dst), 0, nbytes, drv.CUstream(stream)), "cuMemsetD8Async")
        return

    fn_v4, fn_bytes = _load_for_current_context()
    fn = fn_v4 if mode == "v4" else fn_bytes
    what = "cuLaunchKernel(tilefish_zero_v4)" if mode == "v4" else "cuLaunchKernel(tilefish_zero_bytes)"
    p_dst = ctypes.c_uint64(dst)
    p_count = ctypes.c_uint64(count)
    slots = (ctypes.c_void_p * 2)(ctypes.addressof(p_dst), ctypes.addressof(p_count))
    _check(
        drv.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, drv.CUstream(stream), ctypes.addressof(slots), 0),
        what,
    )


def unload_all() -> None:
    """Synchronize every live device context that loaded zeroing kernels and unload all cached zeroing libraries/modules."""
    with _lock:
        entries = list(_ctx_funcs.items())
        libs = list(_libraries.items())
    if not entries and not libs:
        return
    from ._cuda import _check, _driver

    drv = _driver()
    # Synchronize the current context if one is active, plus the primary context of every device that loaded a library.
    # Never push raw CUcontext handles recorded for temporary contexts (such as green contexts that may have already been
    # destroyed via cuGreenCtxDestroy, which drains its streams before freeing the context pointer).
    synced_ptrs: "set[int]" = set()
    res_cur = drv.cuCtxGetCurrent()
    cur_err = res_cur[0] if isinstance(res_cur, tuple) else res_cur
    if cur_err == drv.CUresult.CUDA_SUCCESS:
        cur_ctx = res_cur[1]
        if int(cur_ctx):
            _check(drv.cuCtxSynchronize(), "cuCtxSynchronize")
            synced_ptrs.add(int(cur_ctx))

    dev_ordinals: "set[int]" = {dev for dev, _ in libs}
    for dev_ord in sorted(dev_ordinals):
        (dev,) = _check(drv.cuDeviceGet(dev_ord), "cuDeviceGet")
        (pctx,) = _check(drv.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain")
        try:
            if int(pctx) not in synced_ptrs:
                _check(drv.cuCtxPushCurrent(pctx), "cuCtxPushCurrent")
                try:
                    _check(drv.cuCtxSynchronize(), "cuCtxSynchronize")
                finally:
                    drv.cuCtxPopCurrent()
                synced_ptrs.add(int(pctx))
        finally:
            drv.cuDevicePrimaryCtxRelease(dev)

    with _lock:
        for key, (ctx, _, _, mod) in entries:
            if _ctx_funcs.get(key) is not None and _ctx_funcs[key][0] == ctx:
                del _ctx_funcs[key]
            if mod is not None and int(ctx) in synced_ptrs:
                _check(drv.cuCtxPushCurrent(ctx), "cuCtxPushCurrent")
                try:
                    drv.cuModuleUnload(mod)
                finally:
                    drv.cuCtxPopCurrent()
        for dev, entry in libs:
            if _libraries.get(dev) is entry:
                del _libraries[dev]
            drv.cuLibraryUnload(entry[0])


# the crate's src/zero.ptx, character for character (test_plan_memset.py holds them equal)
ZERO_PTX = """// Zeroing kernels for small plan memset steps (docs/en/plan-schema-1.md, section 7.6).
// The same text is in the Python package (tilefish/_zero.py, ZERO_PTX) and in the crate (src/zero.ptx, include_str!): a test holds them
// equal. The driver compiles it for the device it is loaded on (PTX for sm_70 and later), so neither host needs a compiler.
//
// tilefish_zero_v4(dst, nvecs): zeroes nvecs 16-byte vectors starting at 16-byte-aligned dst via st.global.v4.u32 in a grid-stride loop.
// tilefish_zero_bytes(dst, nbytes): zeroes nbytes bytes at arbitrary byte-aligned dst (byte head up to 16-byte alignment, aligned v4.u32
// bulk, and trailing <16-byte tail). Requires blockDim.x >= 32 (always satisfied by the host launch geometry) so threads 0..15 cover head/tail.

.version 7.0
.target sm_70
.address_size 64

.visible .entry tilefish_zero_v4(
\t.param .u64 tilefish_zero_v4_dst,
\t.param .u64 tilefish_zero_v4_nvecs
)
{
\t.reg .pred \t%p<2>;
\t.reg .b32 \t%r<5>;
\t.reg .b64 \t%rd<7>;

\tld.param.u64 \t%rd1, [tilefish_zero_v4_dst];
\tld.param.u64 \t%rd2, [tilefish_zero_v4_nvecs];
\tcvta.to.global.u64 \t%rd1, %rd1;
\tmov.u32 \t%r1, %ctaid.x;
\tmov.u32 \t%r2, %ntid.x;
\tmov.u32 \t%r3, %tid.x;
\tmov.u32 \t%r4, %nctaid.x;
\tmul.wide.u32 \t%rd3, %r1, %r2;
\tcvt.u64.u32 \t%rd4, %r3;
\tadd.u64 \t%rd3, %rd3, %rd4;
\tmul.wide.u32 \t%rd5, %r4, %r2;
$V4_LOOP:
\tsetp.ge.u64 \t%p1, %rd3, %rd2;
\t@%p1 bra \t$V4_DONE;
\tshl.b64 \t%rd6, %rd3, 4;
\tadd.u64 \t%rd6, %rd1, %rd6;
\tst.global.v4.u32 \t[%rd6], {0, 0, 0, 0};
\tadd.u64 \t%rd3, %rd3, %rd5;
\tbra.uni \t$V4_LOOP;
$V4_DONE:
\tret;
}

.visible .entry tilefish_zero_bytes(
\t.param .u64 tilefish_zero_bytes_dst,
\t.param .u64 tilefish_zero_bytes_nbytes
)
{
\t.reg .pred \t%p<4>;
\t.reg .b32 \t%r<5>;
\t.reg .b64 \t%rd<14>;

\tld.param.u64 \t%rd1, [tilefish_zero_bytes_dst];
\tld.param.u64 \t%rd2, [tilefish_zero_bytes_nbytes];
\tcvta.to.global.u64 \t%rd1, %rd1;
\tmov.u32 \t%r1, %ctaid.x;
\tmov.u32 \t%r2, %ntid.x;
\tmov.u32 \t%r3, %tid.x;
\tmov.u32 \t%r4, %nctaid.x;
\tmul.wide.u32 \t%rd3, %r1, %r2;
\tcvt.u64.u32 \t%rd4, %r3;
\tadd.u64 \t%rd3, %rd3, %rd4;
\tmul.wide.u32 \t%rd5, %r4, %r2;
\tand.b64 \t%rd6, %rd1, 15;
\tsub.u64 \t%rd7, 16, %rd6;
\tand.b64 \t%rd7, %rd7, 15;
\tmin.u64 \t%rd7, %rd7, %rd2;
\tsetp.ge.u64 \t%p1, %rd3, %rd7;
\t@%p1 bra \t$BYTES_BULK_PREP;
\tadd.u64 \t%rd8, %rd1, %rd3;
\tst.global.u8 \t[%rd8], 0;
$BYTES_BULK_PREP:
\tadd.u64 \t%rd9, %rd1, %rd7;
\tsub.u64 \t%rd10, %rd2, %rd7;
\tshr.u64 \t%rd11, %rd10, 4;
\tmov.u64 \t%rd12, %rd3;
$BYTES_BULK:
\tsetp.ge.u64 \t%p2, %rd12, %rd11;
\t@%p2 bra \t$BYTES_TAIL_PREP;
\tshl.b64 \t%rd8, %rd12, 4;
\tadd.u64 \t%rd8, %rd9, %rd8;
\tst.global.v4.u32 \t[%rd8], {0, 0, 0, 0};
\tadd.u64 \t%rd12, %rd12, %rd5;
\tbra.uni \t$BYTES_BULK;
$BYTES_TAIL_PREP:
\tand.b64 \t%rd13, %rd10, 15;
\tsetp.ge.u64 \t%p3, %rd3, %rd13;
\t@%p3 bra \t$BYTES_DONE;
\tshl.b64 \t%rd8, %rd11, 4;
\tadd.u64 \t%rd8, %rd9, %rd8;
\tadd.u64 \t%rd8, %rd8, %rd3;
\tst.global.u8 \t[%rd8], 0;
$BYTES_DONE:
\tret;
}
"""
