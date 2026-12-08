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
import logging
import threading
import warnings
from typing import Any

ZERO_KERNEL_MAX_BYTES = 1 << 20  # 1 MiB (same threshold for eager and CUDA graph capture)
ZERO_MAX_BLOCKS = 4096
ZERO_MAX_THREADS = 256
ZERO_WARP_SIZE = 32

# Numeric CUDA Driver API CUresult codes indicating PTX JIT is unavailable or refused.
# Matches Rust's `tilefish::is_ptx_jit_fallback_code` (held equal by unit tests):
#   209 = CUDA_ERROR_NO_BINARY_FOR_GPU
#   218 = CUDA_ERROR_INVALID_PTX
#   221 = CUDA_ERROR_JIT_COMPILER_NOT_FOUND
#   222 = CUDA_ERROR_UNSUPPORTED_PTX_VERSION
#   223 = CUDA_ERROR_JIT_COMPILATION_DISABLED
PTX_JIT_FALLBACK_CODES: "frozenset[int]" = frozenset({209, 218, 221, 222, 223})
_log = logging.getLogger("tilefish.zero")


def is_ptx_jit_fallback_code(code: int) -> bool:
    """Return whether numeric CUDA driver status code ``code`` triggers PTX JIT fallback to ``cuMemsetD8Async``."""
    return int(code) in PTX_JIT_FALLBACK_CODES


class _PtxJitFallbackError(Exception):
    """Internal signal that PTX JIT failed with an expected fallback CUresult code."""

    def __init__(self, what: str, code: int, name: str) -> None:
        super().__init__(what)
        self.what = what
        self.code = code
        self.name = name


def _warn_fallback(what: str, code: int, name: str) -> None:
    """Emit a one-time RuntimeWarning per context when small-memset PTX JIT falls back to cuMemsetD8Async."""
    msg = (
        f"embedded zeroing kernel PTX JIT unavailable during {what} ({name}, code {code}); "
        f"falling back to cuMemsetD8Async for small plan memset steps on this CUDA context"
    )
    try:
        warnings.warn(msg, RuntimeWarning, stacklevel=4)
    except Exception:  # noqa: BLE001 - an "error" filter must not break the cuMemsetD8Async fallback
        try:
            _log.warning("%s", msg)
        except Exception:  # noqa: BLE001
            pass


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
_MISSING = object()
# device_ordinal -> (CUlibrary, CUkernel_v4, CUkernel_bytes)
_libraries: "dict[int, tuple[Any, Any, Any]]" = {}
# ctx_key (cuCtxGetId or int(ctx)) -> (CUcontext, fn_v4, fn_bytes, owned_CUmodule_or_None)
_ctx_funcs: "dict[int, tuple[Any, Any, Any, Any]]" = {}
# ctx_key values where PTX JIT failed with a fallback code (do not retry JIT in this context)
_fallback_ctxs: "set[int]" = set()
# Partially loaded handles whose unload is deferred to unload_all() so failed loads never call
# cuLibraryUnload / cuModuleUnload synchronously while another stream on this thread is capturing.
_deferred_unload_libs: "list[Any]" = []
_deferred_unload_mods: "list[tuple[Any, Any]]" = []
# Lock-free hot-path lookup: ctx_key -> (fn_v4, fn_bytes) or None (PTX JIT fallback).
# Mutated only under _lock; CPython dict.get() reads are atomic.
_ctx_fast: "dict[int, Any]" = {}

_tls = threading.local()
_cuda_mod: Any = None
_cached_drv: Any = None
_drv_ok: Any = None
_drv_ok_tuple: Any = None
_drv_cuCtxGetId: Any = None
_drv_null_ctx: Any = None
_drv_cuLaunchKernel: Any = None
_drv_cuMemsetD8Async: Any = None
_drv_CUstream: Any = None
_drv_CUdeviceptr: Any = None


def _get_cuda_mod() -> Any:
    global _cuda_mod
    if _cuda_mod is None:
        from . import _cuda as _c

        _cuda_mod = _c
    return _cuda_mod


def _bind_driver(drv: Any) -> None:
    global _cached_drv, _drv_ok, _drv_ok_tuple, _drv_cuCtxGetId, _drv_null_ctx
    global _drv_cuLaunchKernel, _drv_cuMemsetD8Async, _drv_CUstream, _drv_CUdeviceptr
    _drv_ok = drv.CUresult.CUDA_SUCCESS
    _drv_ok_tuple = (_drv_ok,)
    _drv_cuCtxGetId = getattr(drv, "cuCtxGetId", None)
    _drv_null_ctx = drv.CUcontext(0) if _drv_cuCtxGetId is not None else None
    _drv_cuLaunchKernel = drv.cuLaunchKernel
    _drv_cuMemsetD8Async = drv.cuMemsetD8Async
    _drv_CUstream = drv.CUstream
    _drv_CUdeviceptr = drv.CUdeviceptr
    _cached_drv = drv


def _init_tls_args() -> "tuple[ctypes.c_uint64, ctypes.c_uint64, Any, int]":
    p_dst = ctypes.c_uint64(0)
    p_count = ctypes.c_uint64(0)
    slots = (ctypes.c_void_p * 2)(ctypes.addressof(p_dst), ctypes.addressof(p_count))
    buf = (p_dst, p_count, slots, ctypes.addressof(slots))
    _tls.args = buf
    return buf


def _check_zero_load(res: Any, what: str) -> Any:
    cuda_mod = _get_cuda_mod()
    err = res[0] if isinstance(res, tuple) else res
    try:
        code = int(err)
    except (TypeError, ValueError):
        code = -1
    if code in PTX_JIT_FALLBACK_CODES:
        name = getattr(err, "name", str(err))
        raise _PtxJitFallbackError(what, code, name)
    return cuda_mod._check(res, what)


def _is_stream_capturing(drv: Any, stream: int) -> bool:
    """Return True if ``stream`` is currently in CUDA graph capture (or implicitly blocked by one)."""
    fn = getattr(drv, "cuStreamIsCapturing", None)
    if fn is None:
        return False
    res = fn(drv.CUstream(stream))
    if not isinstance(res, tuple) or len(res) < 2:
        return False
    if res[0] != drv.CUresult.CUDA_SUCCESS:
        implicit = getattr(drv.CUresult, "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT", None)
        return implicit is not None and res[0] == implicit
    return res[1] != drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE


def _current_context_and_key(drv: Any) -> "tuple[Any, int, int]":
    cuda_mod = _get_cuda_mod()
    from .errors import TilefishRuntimeError

    (ctx,) = cuda_mod._check(drv.cuCtxGetCurrent(), "cuCtxGetCurrent")
    if not int(ctx):
        raise TilefishRuntimeError(
            "no CUDA context is current on this thread; touch the device with torch first (for example torch.zeros(1, device='cuda'))"
        )
    (device,) = cuda_mod._check(drv.cuCtxGetDevice(), "cuCtxGetDevice")
    get_id = getattr(drv, "cuCtxGetId", None)
    if get_id is not None:
        (ctx_id,) = cuda_mod._check(get_id(ctx), "cuCtxGetId")
        key = int(ctx_id)
    else:
        key = int(ctx)
    return ctx, key, int(device)


def _load_for_current_context() -> "tuple[Any, Any] | None":
    """Return eagerly loaded ``(fn_v4, fn_bytes)`` for the thread's current CUDA context, or ``None`` if PTX JIT
    is unavailable for this context (in which case callers fall back to ``cuMemsetD8Async``)."""
    drv = _get_cuda_mod()._driver()
    ctx, ctx_key, device_ordinal = _current_context_and_key(drv)
    fallback_info: "tuple[str, int, str] | None" = None
    with _lock:
        found = _ctx_funcs.get(ctx_key)
        if found is not None:
            pair = (found[1], found[2])
            _ctx_fast[ctx_key] = pair
            return pair
        if ctx_key in _fallback_ctxs:
            _ctx_fast[ctx_key] = None
            return None

        owned_mod = None
        created_lib = None
        try:
            if hasattr(drv, "cuLibraryLoadData") and hasattr(drv, "cuLibraryGetKernel") and hasattr(drv, "cuKernelGetFunction"):
                lib_entry = _libraries.get(device_ordinal)
                if lib_entry is None:
                    ptx_bytes = ZERO_PTX.encode("ascii") + b"\x00"
                    (lib,) = _check_zero_load(drv.cuLibraryLoadData(ptx_bytes, [], [], 0, [], [], 0), "cuLibraryLoadData(zero.ptx)")
                    created_lib = lib
                    (k_v4,) = _check_zero_load(drv.cuLibraryGetKernel(lib, b"tilefish_zero_v4"), "cuLibraryGetKernel(tilefish_zero_v4)")
                    (k_bytes,) = _check_zero_load(drv.cuLibraryGetKernel(lib, b"tilefish_zero_bytes"), "cuLibraryGetKernel(tilefish_zero_bytes)")
                    lib_entry = (lib, k_v4, k_bytes)
                _, k_v4, k_bytes = lib_entry
                (fn_v4,) = _check_zero_load(drv.cuKernelGetFunction(k_v4), "cuKernelGetFunction(tilefish_zero_v4)")
                (fn_bytes,) = _check_zero_load(drv.cuKernelGetFunction(k_bytes), "cuKernelGetFunction(tilefish_zero_bytes)")
            else:
                ptx_bytes = ZERO_PTX.encode("ascii") + b"\x00"
                (owned_mod,) = _check_zero_load(drv.cuModuleLoadData(ptx_bytes), "cuModuleLoadData(zero.ptx)")
                (fn_v4,) = _check_zero_load(drv.cuModuleGetFunction(owned_mod, b"tilefish_zero_v4"), "cuModuleGetFunction(tilefish_zero_v4)")
                (fn_bytes,) = _check_zero_load(drv.cuModuleGetFunction(owned_mod, b"tilefish_zero_bytes"), "cuModuleGetFunction(tilefish_zero_bytes)")

            func_load = getattr(drv, "cuFuncLoad", None)
            if func_load is not None:
                _check_zero_load(func_load(fn_v4), "cuFuncLoad(tilefish_zero_v4)")
                _check_zero_load(func_load(fn_bytes), "cuFuncLoad(tilefish_zero_bytes)")

            if created_lib is not None:
                _libraries[device_ordinal] = lib_entry
        except _PtxJitFallbackError as exc:
            # Defer unloading partially loaded handles until unload_all(): calling cuLibraryUnload /
            # cuModuleUnload synchronously returns STREAM_CAPTURE_UNSUPPORTED and invalidates an active
            # CUDA graph capture on this thread (even when capturing a different stream).
            if created_lib is not None:
                _deferred_unload_libs.append(created_lib)
            if owned_mod is not None:
                _deferred_unload_mods.append((ctx, owned_mod))
            _fallback_ctxs.add(ctx_key)
            _ctx_fast[ctx_key] = None
            fallback_info = (exc.what, exc.code, exc.name)
        except BaseException:
            if created_lib is not None:
                _deferred_unload_libs.append(created_lib)
            if owned_mod is not None:
                _deferred_unload_mods.append((ctx, owned_mod))
            raise
        else:
            pair = (fn_v4, fn_bytes)
            _ctx_funcs[ctx_key] = (ctx, fn_v4, fn_bytes, owned_mod)
            _ctx_fast[ctx_key] = pair
            return pair

    if fallback_info is not None:
        _warn_fallback(*fallback_info)
    return None


def warm() -> None:
    """Eagerly load and ``cuFuncLoad`` the zeroing kernels in the thread's current CUDA context (outside capture).

    If PTX JIT is disabled or fails with a JIT error code, emits a one-time ``RuntimeWarning`` for this context and
    caches a fallback to ``cuMemsetD8Async``.
    """
    _load_for_current_context()


def zero_async(dst: int, nbytes: int, stream: int) -> None:
    """Zero ``nbytes`` bytes at ``dst`` on ``stream`` using the zeroing kernel up to :data:`ZERO_KERNEL_MAX_BYTES`,
    else ``cuMemsetD8Async`` (also used if PTX JIT is unavailable in the current context, or if ``stream`` is
    actively capturing on an unwarmed context so module load/unload never runs during capture)."""
    if nbytes <= 0:
        return
    cuda_mod = _cuda_mod
    if cuda_mod is None:
        cuda_mod = _get_cuda_mod()
    drv = cuda_mod._driver()
    if drv is not _cached_drv:
        _bind_driver(drv)
    if nbytes > ZERO_KERNEL_MAX_BYTES:
        res = _drv_cuMemsetD8Async(_drv_CUdeviceptr(dst), 0, nbytes, _drv_CUstream(stream))
        if res != _drv_ok_tuple and res != _drv_ok:
            cuda_mod._check(res, "cuMemsetD8Async")
        return

    fns = _MISSING
    if _drv_cuCtxGetId is not None:
        res_id = _drv_cuCtxGetId(_drv_null_ctx)
        if res_id[0] == _drv_ok:
            fns = _ctx_fast.get(res_id[1], _MISSING)
    else:
        res_ctx = drv.cuCtxGetCurrent()
        if isinstance(res_ctx, tuple) and res_ctx[0] == _drv_ok and int(res_ctx[1]):
            fns = _ctx_fast.get(int(res_ctx[1]), _MISSING)
    if fns is _MISSING:
        if _is_stream_capturing(drv, stream):
            # Never load or unload CUlibrary/CUmodule inside an active CUDA graph capture:
            # cuLibraryUnload on a PTX JIT failure returns STREAM_CAPTURE_UNSUPPORTED and
            # invalidates the outer capture. Fall back to cuMemsetD8Async directly without caching.
            res = _drv_cuMemsetD8Async(_drv_CUdeviceptr(dst), 0, nbytes, _drv_CUstream(stream))
            if res != _drv_ok_tuple and res != _drv_ok:
                cuda_mod._check(res, "cuMemsetD8Async")
            return
        fns = _load_for_current_context()
    if fns is None:
        res = _drv_cuMemsetD8Async(_drv_CUdeviceptr(dst), 0, nbytes, _drv_CUstream(stream))
        if res != _drv_ok_tuple and res != _drv_ok:
            cuda_mod._check(res, "cuMemsetD8Async")
        return

    use_v4 = ((dst | nbytes) & 15) == 0
    if use_v4:
        nvecs = nbytes >> 4
        count = nvecs
        fn = fns[0]
    else:
        nvecs = (nbytes + 15) >> 4
        count = nbytes
        fn = fns[1]
    if nvecs >= ZERO_MAX_THREADS:
        block_x = ZERO_MAX_THREADS
    else:
        block_x = ((nvecs + 31) >> 5) << 5
        if block_x < ZERO_WARP_SIZE:
            block_x = ZERO_WARP_SIZE
    grid_x = (nvecs + block_x - 1) // block_x
    if grid_x < 1:
        grid_x = 1
    elif grid_x > ZERO_MAX_BLOCKS:
        grid_x = ZERO_MAX_BLOCKS

    try:
        buf = _tls.args
    except AttributeError:
        buf = _init_tls_args()
    buf[0].value = dst
    buf[1].value = count
    res = _drv_cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, _drv_CUstream(stream), buf[3], 0)
    if res != _drv_ok_tuple and res != _drv_ok:
        cuda_mod._check(res, "cuLaunchKernel(tilefish_zero_v4)" if use_v4 else "cuLaunchKernel(tilefish_zero_bytes)")


def _rust_deferred_count() -> int:
    try:
        from . import _native as _nat
    except Exception:  # noqa: BLE001
        return 0
    fn = getattr(_nat, "deferred_zero_unload_count", None)
    if fn is None:
        return 0
    return int(fn())


def _unload_rust_deferred() -> None:
    try:
        from . import _native as _nat
    except Exception:  # noqa: BLE001
        return
    fn = getattr(_nat, "unload_deferred_zero_kernels", None)
    if fn is not None:
        fn()


def unload_all() -> None:
    """Unload all cached and deferred zeroing libraries/modules (outside any active CUDA graph capture on this thread).

    Nothing is waited for: ``cuLibraryUnload`` / ``cuModuleUnload`` do not return before the zeroing launches already queued from what they unload have
    run, and ``cuCtxSynchronize`` would fail while any stream of the context is being captured into a CUDA graph (on any thread, in any capture mode) and
    invalidate that capture. The unloads run with the calling thread's capture mode ``THREAD_LOCAL`` (``_native_runtime.thread_local_capture_mode``)."""
    from . import _native_runtime

    with _native_runtime.thread_local_capture_mode():
        _unload_all()


def _unload_all() -> None:
    rust_deferred = _rust_deferred_count()
    with _lock:
        entries = list(_ctx_funcs.items())
        libs = list(_libraries.items())
        has_deferred = bool(_deferred_unload_libs) or bool(_deferred_unload_mods)
        has_fallback = bool(_fallback_ctxs)
        if not entries and not libs and not has_deferred and not rust_deferred:
            if has_fallback:
                _fallback_ctxs.clear()
                _ctx_fast.clear()
            return
    cuda_mod = _get_cuda_mod()
    drv = cuda_mod._driver()
    # A module is unloaded only from a context known to be alive: the current one, or the primary context of a device that loaded a library. Never
    # push raw CUcontext handles recorded for temporary contexts (such as green contexts that may have already been destroyed via cuGreenCtxDestroy,
    # which drains its streams before freeing the context pointer).
    live_ptrs: "set[int]" = set()
    res_cur = drv.cuCtxGetCurrent()
    cur_err = res_cur[0] if isinstance(res_cur, tuple) else res_cur
    if cur_err == drv.CUresult.CUDA_SUCCESS:
        cur_ctx = res_cur[1]
        if int(cur_ctx):
            live_ptrs.add(int(cur_ctx))

    dev_ordinals: "set[int]" = {dev for dev, _ in libs}
    for dev_ord in sorted(dev_ordinals):
        (dev,) = cuda_mod._check(drv.cuDeviceGet(dev_ord), "cuDeviceGet")
        (pctx,) = cuda_mod._check(drv.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain")
        try:
            live_ptrs.add(int(pctx))
        finally:
            drv.cuDevicePrimaryCtxRelease(dev)

    # The entries are taken under the lock (each by the one call that removes it) and unloaded outside it: an unload blocks until the work queued in
    # the context has run, and a load on another thread waits for the lock.
    mods: "list[tuple[Any, Any]]" = []
    unload_libs: "list[Any]" = []
    with _lock:
        for key, entry in entries:
            if _ctx_funcs.get(key) is entry:
                del _ctx_funcs[key]
                _ctx_fast.pop(key, None)
                ctx, mod = entry[0], entry[3]
                if mod is not None and int(ctx) in live_ptrs:
                    mods.append((ctx, mod))
        for dev, lib_entry in libs:
            if _libraries.get(dev) is lib_entry:
                del _libraries[dev]
                unload_libs.append(lib_entry[0])
        unload_libs.extend(_deferred_unload_libs)
        _deferred_unload_libs.clear()
        mods.extend((ctx, mod) for ctx, mod in _deferred_unload_mods if int(ctx) in live_ptrs)
        _deferred_unload_mods.clear()
        for key in list(_fallback_ctxs):
            _fallback_ctxs.discard(key)
            if _ctx_fast.get(key) is None:
                _ctx_fast.pop(key, None)
    for ctx, mod in mods:
        cuda_mod._check(drv.cuCtxPushCurrent(ctx), "cuCtxPushCurrent")
        try:
            drv.cuModuleUnload(mod)
        finally:
            drv.cuCtxPopCurrent()
    for lib in unload_libs:
        drv.cuLibraryUnload(lib)
    _unload_rust_deferred()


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
