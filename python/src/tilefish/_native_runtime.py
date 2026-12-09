"""Bridge between PyTorch tensors/streams and the Rust `tilefish._native` runtime (Single Source of Truth).

Handles:
1. Preloading PyTorch's already-mapped `libcublasLt.so*` and `libcudnn.so*` with `RTLD_GLOBAL` so `cudarc`
   binds to PyTorch's exact loaded shared library rather than loading a second copy;
2. Per-device `NativeContext`, `NativeKernel`, `NativeGemm`, `NativeConv`, `NativeZeroKernels`, and workspace
   caches (cleared by `clear_caches()`);
3. Zero-copy single-op replay (`replay_kernel`, `replay_gemm`, `replay_conv`) routed through Rust `crates/tilefish`;
4. Zero-copy plan-step replay (`plan_kernel_*`, `plan_gemm_*`, `plan_conv_*`) and direct Rust `NativePlanRun` /
   `NativeSetRun` instantiation (`instantiate_plan`, `instantiate_plan_set`).
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import glob
import importlib.util
import math
import os
import re
import sys
import threading
from typing import Any, Iterator, Mapping, Sequence

from . import _native
from .errors import TilefishRuntimeError

_MAPS = "/proc/self/maps"
_CUBLASLT_RE = re.compile(r"^libcublasLt\.so(\.\d+)*$")
_CUDNN_RE = re.compile(r"^libcudnn\.so(\.\d+)*$")

_DTYPE_BYTES: "dict[str, int]" = {
    "bf16": 2,
    "bfloat16": 2,
    "torch.bfloat16": 2,
    "f16": 2,
    "float16": 2,
    "torch.float16": 2,
    "f32": 4,
    "float32": 4,
    "torch.float32": 4,
    "i32": 4,
    "int32": 4,
    "torch.int32": 4,
    "i64": 8,
    "int64": 8,
    "torch.int64": 8,
    "u8": 1,
    "uint8": 1,
    "torch.uint8": 1,
    "e4m3": 1,
    "float8_e4m3fn": 1,
    "torch.float8_e4m3fn": 1,
    "e5m2": 1,
    "float8_e5m2": 1,
    "torch.float8_e5m2": 1,
}

_MAX_WORKSPACES_PER_KIND = 8

_lock = threading.Lock()
_preloaded: "set[str]" = set()
_contexts: "dict[int, Any]" = {}
_kernels: "dict[tuple[Any, ...], Any]" = {}
_gemms: "dict[tuple[Any, ...], Any]" = {}
_convs: "dict[tuple[Any, ...], Any]" = {}
_zero_kernels: "dict[int, Any]" = {}
_workspaces: "OrderedDict[tuple[Any, ...], Any]" = OrderedDict()
_workspace_mru_key: Any = None
# device -> the cuBLASLt handle its GEMMs share, held for the life of the process once clear_caches saw one (see keep_cublaslt_handles)
_cublaslt_handles: "dict[int, Any]" = {}

_THREAD_LOCAL_CAPTURE_MODE = 1  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL


@contextlib.contextmanager
def thread_local_capture_mode() -> Iterator[None]:
    """Run the block with the calling thread's stream-capture interaction mode set to ``THREAD_LOCAL`` (``cuThreadExchangeStreamCaptureMode``), and
    give the thread its mode back after; refused (:class:`~tilefish.errors.TilefishRuntimeError`, the block not run) while the calling thread itself
    is capturing a CUDA graph in the ``global`` or ``thread_local`` mode (``_native.this_thread_is_capturing``: the driver then ends that capture as
    invalidated, as it does for the waits and unloads the block would make).

    In the default ``GLOBAL`` mode, the calls the driver deems unsafe during a capture (a host wait on a stream or an event, the load or unload of a
    module or library, a free) fail while *another* thread captures a CUDA graph in ``global`` mode, and invalidate that capture; in ``THREAD_LOCAL``
    mode only this thread's own captures restrict them. ``clear_caches`` and ``unload_all`` wait and release under it. Does nothing without a CUDA
    driver, or before the driver is initialized in this process (no stream can be capturing then)."""
    previous = _native.exchange_stream_capture_mode(_THREAD_LOCAL_CAPTURE_MODE) if _native.driver_available() else None
    try:
        if previous is not None and _native.this_thread_is_capturing():
            raise TilefishRuntimeError(
                "the caches are not released while this thread is capturing a CUDA graph (nothing was released; the CUDA driver ends that capture as "
                "invalidated): call it outside the capture"
            )
        yield
    finally:
        if previous is not None:
            _native.exchange_stream_capture_mode(previous)


def synchronize_streams(device_index: int, streams: "Sequence[int]") -> None:
    """Wait on the host for the work queued on each of ``streams`` (raw handles of device ``device_index``; the per-thread default stream ``2`` stands
    for every thread's), without ``cuCtxSynchronize``; refused (:class:`~tilefish.errors.TilefishRuntimeError`, nothing waited for) while one of them,
    or for ``0``/``2`` a blocking stream of the device, is capturing a CUDA graph (``_native.synchronize_streams``). Every handle names a live stream
    (one that is never destroyed: the driver reads what a handle points to); for the streams of others, :func:`drain_device`. Nothing to wait for
    without a CUDA driver."""
    if streams and _native.driver_available():
        _native.synchronize_streams(int(device_index), [int(s) for s in streams])


def drain_device(device_index: int) -> None:
    """Wait on the host for all the work queued on device ``device_index`` (every stream, destroyed ones too), without the handle of any stream and
    without ``cuCtxSynchronize``: a small ``cuMemFree`` does not return before that work has run, and breaks no capture of another thread while the
    calling thread's capture mode is ``THREAD_LOCAL`` (:func:`thread_local_capture_mode`; ``_native.drain_device``). Nothing to wait for without a CUDA
    driver."""
    if _native.driver_available():
        _native.drain_device(int(device_index))


def keep_cublaslt_handles() -> None:
    """Hold, for the life of the process, the cuBLASLt handle that the GEMMs of each cached context share when one is alive: dropping the last GEMM
    of a context would otherwise destroy it, and ``cublasLtDestroy`` waits for the whole device, which fails while any stream of the context is being
    captured (on any thread, in any capture mode) and invalidates that capture. The handle is a few bytes of host state; it is made once per
    context, by the first GEMM loaded in it."""
    with _lock:
        pending = [(dev, ctx) for dev, ctx in _contexts.items() if dev not in _cublaslt_handles]
    for dev, ctx in pending:
        existing = getattr(ctx, "cublaslt_handle", None)
        handle = existing() if existing is not None else None
        if handle is not None:
            with _lock:
                _cublaslt_handles.setdefault(dev, handle)


def wait_for_workspaces() -> "list[tuple[tuple[Any, ...], Any]]":
    """The cached workspaces, once they can be released (for :func:`release_caches`; ``tilefish.runtime.clear_caches`` waits for everything first, so
    that a refusal releases nothing).

    A workspace of a stream is allocated on that stream and used only on it, and PyTorch's caching allocator hands a freed block out again only to an
    allocation on the same stream, which runs after the work queued on it before: as when the LRU evicts one, nothing is waited for, and the stream's
    handle is not used (the stream may have been destroyed since). Every thread's per-thread default stream (``0x2``) is one stream to the allocator,
    so the workspaces of ``0x2`` are released after the work of every thread's ``0x2``, waited for through the legacy stream: refused
    (:class:`~tilefish.errors.TilefishRuntimeError`, nothing waited for) while a blocking stream of the device is capturing a CUDA graph."""
    with _lock:
        ws_items = list(_workspaces.items())
    for dev in sorted({key[0] for key, _ in ws_items if isinstance(key[0], int) and isinstance(key[2], tuple)}):
        synchronize_streams(dev, [2])
    return ws_items


def clear_caches() -> None:
    """Release every cached native handle and workspace, without ``cuCtxSynchronize``.

    ``cuCtxSynchronize`` (``torch.cuda.synchronize``) fails while any stream of the context is being captured into a CUDA graph, on any thread and in
    any capture mode, and invalidates that capture. The workspaces need no wait but those of the per-thread default stream (:func:`wait_for_workspaces`:
    refused, nothing released, while a blocking stream of the device is capturing). The modules of the kernels and the zeroing kernels are not waited
    for beforehand: their unload (``cuModuleUnload`` / ``cuLibraryUnload``, when the last handle drops) does not return before the work already queued
    in the context has run (on every stream, measured; a capture in progress is not broken), so this may block until then. The cuBLASLt handle a context's GEMMs share is kept (:func:`keep_cublaslt_handles`). It all runs with the calling thread's capture
    mode ``THREAD_LOCAL`` (:func:`thread_local_capture_mode`), so that no call made here breaks another thread's capture."""
    with thread_local_capture_mode():
        release_caches(wait_for_workspaces())


def release_caches(ws_items: "list[tuple[tuple[Any, ...], Any]]") -> None:
    """The second half of :func:`clear_caches`, after :func:`wait_for_workspaces` gave ``ws_items``: called with the calling thread's capture mode
    ``THREAD_LOCAL``."""
    global _workspace_mru_key
    keep_cublaslt_handles()
    with _lock:
        dropped_handles: "list[Any]" = [
            *list(_kernels.values()),
            *list(_gemms.values()),
            *list(_convs.values()),
            *list(_zero_kernels.values()),
        ]
        _kernels.clear()
        _gemms.clear()
        _convs.clear()
        _zero_kernels.clear()
        for key, val in ws_items:  # (a workspace of 0x2 cached after the wait stays: what uses it was not waited for)
            if _workspaces.get(key) is val:
                del _workspaces[key]
                dropped_handles.append(val)
                if _workspace_mru_key == key:
                    _workspace_mru_key = None
        dropped_contexts = list(_contexts.values())
        _contexts.clear()
    # Clear snapshot and loop references first so handles drop before contexts.
    ws_items.clear()
    key = None
    val = None
    del dropped_handles
    del dropped_contexts


# -- PyTorch CUDA library preloading -----------------------------------------------------------------------


def _mapped_paths(pattern: "re.Pattern[str]") -> "list[str]":
    """Distinct real paths matching ``pattern`` in ``/proc/self/maps`` (Linux only; empty on macOS/Windows)."""
    try:
        with open(_MAPS, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    found: "set[str]" = set()
    for line in text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        path = parts[5]
        if path.endswith(" (deleted)"):
            path = path[: -len(" (deleted)")]
        if pattern.match(os.path.basename(path)):
            found.add(os.path.realpath(path))
    return sorted(found)


def _version_sort_key(path: str) -> "tuple[tuple[int, ...], str]":
    base = os.path.basename(path)
    return (tuple(int(n) for n in re.findall(r"\d+", base)), base)


def _wheel_lib_path(pkg: str, glob_pat: str, name_re: "re.Pattern[str]") -> "str | None":
    try:
        spec = importlib.util.find_spec(pkg)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for directory in spec.submodule_search_locations:
        candidates = sorted(
            (p for p in glob.glob(os.path.join(directory, glob_pat)) if name_re.match(os.path.basename(p))),
            key=_version_sort_key,
        )
        if candidates:
            return os.path.realpath(candidates[-1])
    return None


def _trigger_torch_cublaslt() -> None:
    try:
        import torch

        if not torch.cuda.is_available():
            return
        a = torch.ones(16, 16, dtype=torch.bfloat16, device="cuda")
        torch.mm(a, a)
        torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        return


def _torch_is_cuda13() -> bool:
    """Return ``True`` when ``torch`` is already imported and reports a CUDA 13 runtime."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
    return isinstance(cuda_ver, str) and cuda_ver.startswith("13")


def _find_cuda_lib(kind: str) -> "str | None":
    if kind == "cublaslt":
        mapped = _mapped_paths(_CUBLASLT_RE)
        if not mapped:
            _trigger_torch_cublaslt()
            mapped = _mapped_paths(_CUBLASLT_RE)
        if len(mapped) > 1:
            raise TilefishRuntimeError(
                f"this process has mapped {len(mapped)} different libcublasLt files ({', '.join(mapped)}); "
                "cuBLASLt is bound to the one torch uses, and which that is cannot be told"
            )
        if mapped:
            return mapped[0]
        pkgs = ("nvidia.cu13.lib", "nvidia.cublas.lib") if _torch_is_cuda13() else ("nvidia.cublas.lib", "nvidia.cu13.lib")
        for pkg in pkgs:
            found = _wheel_lib_path(pkg, "libcublasLt.so*", _CUBLASLT_RE)
            if found is not None:
                return found
        return None
    if kind == "cudnn":
        mapped = _mapped_paths(_CUDNN_RE)
        if not mapped:
            try:
                import torch  # noqa: F401
            except Exception:  # noqa: BLE001
                pass
            mapped = _mapped_paths(_CUDNN_RE)
        if len(mapped) > 1:
            raise TilefishRuntimeError(
                f"this process has mapped {len(mapped)} different libcudnn files ({', '.join(mapped)}); "
                "cuDNN is bound to the one torch uses, and which that is cannot be told"
            )
        if mapped:
            return mapped[0]
        for pkg in ("nvidia.cudnn.lib", "nvidia.cu13.lib"):
            found = _wheel_lib_path(pkg, "libcudnn.so*", _CUDNN_RE)
            if found is not None:
                return found
        return None
    raise ValueError(f"unknown CUDA library kind {kind!r}")


def preload_torch_cuda_libs(*, cublaslt: bool = False, cudnn: bool = False) -> None:
    """Promote PyTorch's loaded `libcublasLt` / `libcudnn` into `RTLD_GLOBAL` before Rust `cudarc` loads them."""
    targets = []
    if cublaslt:
        targets.append("cublaslt")
    if cudnn:
        targets.append("cudnn")
    for kind in targets:
        with _lock:
            if kind in _preloaded:
                continue
        path = _find_cuda_lib(kind)
        if path is not None:
            _native.preload_cuda_lib(path)
        with _lock:
            _preloaded.add(kind)


# -- context & loaded binary caches ------------------------------------------------------------------------


def context_for(device_index: int) -> Any:
    """Return the cached `NativeContext` for CUDA device ``device_index`` (primary context shared with torch)."""
    with _lock:
        ctx = _contexts.get(device_index)
    if ctx is None:
        ctx = _native.NativeContext.primary(device_index)
        with _lock:
            ctx = _contexts.setdefault(device_index, ctx)
    return ctx


def _workspace_stream_key(torch: Any, stream: Any, handle: int, device_index: int) -> "int | tuple[int, int]":
    """The stream part of a cached workspace's key: what tells ``stream`` (raw handle ``handle``) apart from every other stream, for as long as the
    entry lives.

    - The legacy default stream (``0``, and ``CU_STREAM_LEGACY``) and torch's own streams (its pools': an odd ``stream_id``; torch never destroys
      one): the handle, with no driver call.
    - The per-thread default stream (``0x2``): ``(2, thread id)``, though concurrent multi-threaded use of ``0x2`` remains unsafe under PyTorch's
      caching allocator, which pools every thread's ``0x2`` under that one handle (use explicit ``torch.cuda.Stream()``).
    - Any other stream (a ``torch.cuda.ExternalStream``, a raw handle given as ``stream=``): its owner may destroy it while work is still queued on
      it, and the driver then hands its handle to the next stream it makes, so a key by handle would give that stream the workspace the destroyed
      stream's queued launches still use. It is told apart by its id (``cuStreamGetId``: unique among the streams of the process and never reused;
      every CUDA version tilefish supports has it, and a failing query raises), as ``-1 - id``, which no handle equals.

    The stand-ins for torch of CPU tests (no ``torch._C``) keep the handle.
    """
    if handle == 2:
        return (2, threading.get_ident())
    if handle <= 1 or int(getattr(stream, "stream_id", 0)) & 1 or getattr(torch, "_C", None) is None:
        return handle
    return -1 - int(_native.stream_id(handle, device_index))


def _evict_workspace_lru_locked(device_index: int, kind: str) -> "list[Any]":
    """Evict least-recently-used non-PTDS workspace entries for ``(device_index, kind)`` beyond
    :data:`_MAX_WORKSPACES_PER_KIND`.

    Caller must hold :data:`_lock`. Per-thread default stream ``0x2`` entries (tuple stream keys) are
    excluded from LRU eviction: PyTorch's caching allocator pools all threads' ``0x2`` allocations under
    one stream handle, so evicting one thread's ``0x2`` entry could let another thread reuse that memory
    while the first thread's queued work still uses it. Returns evicted tensors so callers drop references
    outside :data:`_lock`.
    """
    matching = [
        k
        for k in _workspaces
        if k[0] == device_index and k[1] == kind and not isinstance(k[2], tuple)
    ]
    overflow = len(matching) - _MAX_WORKSPACES_PER_KIND
    if overflow <= 0:
        return []
    return [_workspaces.pop(k) for k in matching[:overflow]]


def _is_stream_capturing(torch: Any, device_index: int, eff_stream: Any, eff_stream_id: int, cur_stream: Any) -> bool:
    """Return whether ``eff_stream`` is currently capturing a CUDA graph.

    Legacy default stream ``0`` cannot capture and returns ``False`` without a driver call.
    Real PyTorch queries ``_native.stream_is_capturing(eff_stream_id, device_index)`` directly
    (avoiding a slow stream context switch and temporarily pushing ``device_index``'s active primary
    context without touching any stream if the calling thread has no bound CUDA context); mock
    ``torch`` objects used in CPU unit tests never pass synthetic stream handles to the CUDA driver.
    """
    if eff_stream_id == 0:
        return False
    if getattr(torch, "_C", None) is not None:
        return bool(_native.stream_is_capturing(eff_stream_id, device_index))
    is_cur_cap = getattr(torch.cuda, "is_current_stream_capturing", None)
    if is_cur_cap is None:
        return False
    if eff_stream_id != int(cur_stream.cuda_stream):
        with torch.cuda.stream(eff_stream):
            return bool(is_cur_cap())
    return bool(is_cur_cap())


def _workspace_tensor(
    torch: Any,
    device_index: int,
    kind: str,
    nbytes: int,
    *,
    launch_stream: Any = None,
) -> Any:
    """Per-stream 256-byte-aligned `uint8` CUDA workspace of at least ``max(nbytes, 1)`` bytes.

    In eager execution, each CUDA stream caches and grows its own buffer; same-stream FIFO ordering keeps
    reuse, growth, and LRU eviction safe without cross-stream synchronization. A stream torch did not make is
    told apart by its id, not its handle (:func:`_workspace_stream_key`): a stream that gets the handle of one
    destroyed with launches still queued does not get that stream's buffer. Each ``(device, kind)``
    retains at most :data:`_MAX_WORKSPACES_PER_KIND` (8) most-recently-used non-``0x2`` stream entries,
    dropping references to older entries so PyTorch's caching allocator can reclaim their device memory on each
    stream's FIFO timeline. This cap bounds *allocated* memory: evicted buffers return to PyTorch's caching
    allocator (remaining counted in ``torch.cuda.memory_reserved()``), where they are reclaimed automatically
    under in-process memory pressure or released via ``torch.cuda.empty_cache()``; when multiple processes
    share a GPU, call ``torch.cuda.empty_cache()`` or bound the number of streams. Per-thread default stream
    ``0x2`` entries are tracked outside the 8-stream LRU cap and do not participate in LRU eviction (a ``0x2``
    entry is only replaced when it grows or released by :func:`clear_caches`) because PyTorch's caching
    allocator pools all threads' ``0x2`` allocations under one stream handle, so evicting one thread's ``0x2``
    entry could hand its memory to another thread while earlier ``0x2`` work is still in flight. Concurrent
    multi-threaded use of ``0x2`` remains unsafe regardless (callers should give each thread an explicit
    ``torch.cuda.Stream()``).

    While the launching stream is capturing a CUDA graph (``torch.cuda.graph`` / ``torch.cuda.CUDAGraph``),
    the per-stream cache is neither read nor written: a fresh tensor is allocated on that stream from the
    graph's private pool, where it stays reserved for the graph while the graph lives (and isolated from eager
    launches and other graphs). Graphs explicitly sharing one ``graph_pool_handle()`` must not be replayed
    concurrently; bypassing ``torch.cuda.CUDAGraph`` with raw ``cuStreamBeginCapture`` is not supported
    (scratch returns to the allocator right after launch enqueue, so replay writes into freed memory and
    silently produces wrong results).
    """
    global _workspace_mru_key
    want = max(int(nbytes), 1)
    with torch.cuda.device(device_index):
        cur_stream = torch.cuda.current_stream(device_index)
        eff_stream = launch_stream if launch_stream is not None else cur_stream
        eff_stream_id = int(eff_stream.cuda_stream)
        if _is_stream_capturing(torch, device_index, eff_stream, eff_stream_id, cur_stream):
            if eff_stream_id != int(cur_stream.cuda_stream):
                with torch.cuda.stream(eff_stream):
                    return torch.empty(want, dtype=torch.uint8, device=f"cuda:{device_index}")
            return torch.empty(want, dtype=torch.uint8, device=f"cuda:{device_index}")
        is_ptds = eff_stream_id == 2
        key = (device_index, kind, _workspace_stream_key(torch, eff_stream, eff_stream_id, device_index))
        with _lock:
            buf = _workspaces.get(key)
            if buf is not None and not is_ptds and _workspace_mru_key != key:
                _workspaces.move_to_end(key)
                _workspace_mru_key = key
        if buf is None or int(buf.numel()) < want:
            if eff_stream_id != int(cur_stream.cuda_stream):
                with torch.cuda.stream(eff_stream):
                    new_buf = torch.empty(want, dtype=torch.uint8, device=f"cuda:{device_index}")
            else:
                new_buf = torch.empty(want, dtype=torch.uint8, device=f"cuda:{device_index}")
            dropped: "list[Any]" = []
            with _lock:
                cur = _workspaces.get(key)
                if cur is None or int(cur.numel()) < want:
                    if cur is not None:
                        dropped.append(cur)
                    _workspaces[key] = new_buf
                    if not is_ptds:
                        if _workspace_mru_key != key:
                            _workspaces.move_to_end(key)
                            _workspace_mru_key = key
                        dropped.extend(_evict_workspace_lru_locked(device_index, kind))
                    buf = new_buf
                else:
                    if not is_ptds and _workspace_mru_key != key:
                        _workspaces.move_to_end(key)
                        _workspace_mru_key = key
                    buf = cur
                    dropped.append(new_buf)
            dropped.clear()
    return buf


def _buckets_key(buckets: "Mapping[str, int] | None") -> "tuple[tuple[str, int], ...]":
    if not buckets:
        return ()
    return tuple(sorted((str(k), int(v)) for k, v in buckets.items()))


def _native_manifest_for_partition(manifest: Any) -> "tuple[Any, int | None]":
    """Apply the active green-context SM partition (if any) to `manifest.native_manifest()`."""
    from . import _cuda

    sms = _cuda.current_partition()
    nm = manifest.native_manifest()
    if sms is not None:
        nm = nm.with_sm_partition(int(sms))
    return nm, sms


def load_kernel(manifest: Any, op: str, buckets: "Mapping[str, int] | None", arch: str, device_index: int) -> Any:
    """Load (and cache) a verified `NativeKernel` from ``manifest`` on device ``device_index``."""
    nm, sms = _native_manifest_for_partition(manifest)
    bkey = _buckets_key(buckets)
    key = (nm.digest, op, bkey, arch, device_index, bool(manifest.instrumented), sms)
    with _lock:
        nk = _kernels.get(key)
    if nk is None:
        ctx = context_for(device_index)
        nk = nm.kernel(ctx, op, buckets=dict(bkey) or None, arch=arch)
        with _lock:
            nk = _kernels.setdefault(key, nk)
    return nk


def load_gemm(manifest: Any, op: str, buckets: "Mapping[str, int] | None", arch: str, device_index: int) -> Any:
    """Load (and cache) a verified `NativeGemm` from ``manifest`` on device ``device_index``."""
    preload_torch_cuda_libs(cublaslt=True)
    nm, sms = _native_manifest_for_partition(manifest)
    bkey = _buckets_key(buckets)
    key = (nm.digest, op, bkey, arch, device_index, sms)
    with _lock:
        ng = _gemms.get(key)
    if ng is None:
        ctx = context_for(device_index)
        ng = nm.gemm(ctx, op, buckets=dict(bkey) or None, arch=arch)
        with _lock:
            ng = _gemms.setdefault(key, ng)
    return ng


def load_conv(manifest: Any, op: str, buckets: "Mapping[str, int] | None", arch: str, device_index: int) -> Any:
    """Load (and cache) a verified `NativeConv` from ``manifest`` on device ``device_index``."""
    preload_torch_cuda_libs(cudnn=True)
    nm, sms = _native_manifest_for_partition(manifest)
    bkey = _buckets_key(buckets)
    key = (nm.digest, op, bkey, arch, device_index, sms)
    with _lock:
        nc = _convs.get(key)
    if nc is None:
        ctx = context_for(device_index)
        nc = nm.conv(ctx, op, buckets=dict(bkey) or None, arch=arch)
        with _lock:
            nc = _convs.setdefault(key, nc)
    return nc


def load_zero_kernels(device_index: int) -> Any:
    """Load (and retain) Rust's embedded `NativeZeroKernels` for ``device_index`` until :func:`clear_caches`.

    Keeps the underlying `CUlibrary`/`CUmodule` alive across `PlanRunner` and `SharedArena` garbage
    collection so already-captured `torch.cuda.CUDAGraph`s stay valid, matching :data:`_kernels`.
    Returns ``None`` when PTX JIT is unavailable so plan memset steps fall back to ``cuMemsetD8Async``.
    """
    with _lock:
        zk = _zero_kernels.get(device_index)
    if zk is not None:
        return zk
    ctx = context_for(device_index)
    zk = ctx.try_load_zero_kernels()
    if zk is not None:
        with _lock:
            zk = _zero_kernels.setdefault(device_index, zk)
    return zk


def preload_library_entries(
    manifest: Any,
    stems: "Sequence[str]",
    arch: str,
    device_index: int,
    *,
    has_gemm: bool = True,
    has_conv: bool = False,
) -> Any:
    """Pre-warm / batch-vet library entries in Rust when `NativeManifest.preload_library_entries` is available."""
    if not stems:
        return None
    preload_torch_cuda_libs(cublaslt=has_gemm, cudnn=has_conv)
    nm, _ = _native_manifest_for_partition(manifest)
    preload = getattr(nm, "preload_library_entries", None)
    if preload is not None:
        ctx = context_for(device_index)
        return preload(ctx, arch, list(stems))
    return None


# -- zero-copy region dict builder (for raw device addresses / plan arenas) --------------------------------


def tensor_region(
    ptr: int,
    device_index: int,
    dtype: str,
    shape: "Sequence[int]",
    *,
    strides: "Sequence[int] | None" = None,
    offset: int = 0,
    len_bytes: "int | None" = None,
    access: str = "inout",
    owner: Any = None,
) -> "dict[str, Any]":
    """Build a zero-copy tensor descriptor dict accepted by `tilefish._native` (`OwnedTensor::from_py`)."""
    shape_list = [int(s) for s in shape]
    itemsize = _DTYPE_BYTES.get(dtype)
    if itemsize is None:
        raise TilefishRuntimeError(f"unsupported tensor dtype {dtype!r}")
    if len_bytes is None:
        if any(s == 0 for s in shape_list):
            computed = 0
        elif strides is not None:
            span = 1 + sum((s - 1) * int(st) for s, st in zip(shape_list, strides))
            computed = (int(offset) + span) * itemsize
        else:
            computed = (int(offset) + math.prod(shape_list)) * itemsize
        len_bytes = computed
    d: "dict[str, Any]" = {
        "addr": int(ptr),
        "len_bytes": int(len_bytes),
        "device": int(device_index),
        "dtype": dtype,
        "shape": shape_list,
        "offset": int(offset),
        "access": access,
    }
    if strides is not None:
        d["strides"] = [int(st) for st in strides]
    if owner is not None:
        d["owner"] = owner
    return d


def info_to_region(info: Any, device_index: int, *, access: str = "inout") -> "dict[str, Any]":
    """Convert a `tilefish._launch.TensorInfo` (with a live CUDA pointer) to a native region dict."""
    if info.contiguous:
        return {
            "addr": int(info.ptr),
            "len_bytes": int(info.nbytes),
            "device": int(device_index),
            "dtype": info.dtype,
            "shape": list(info.shape),
            "offset": 0,
            "access": access,
        }
    return {
        "addr": int(info.ptr),
        "len_bytes": int(info.nbytes),
        "device": int(device_index),
        "dtype": info.dtype,
        "shape": list(info.shape),
        "strides": list(info.strides),
        "offset": 0,
        "access": access,
    }


# -- single-op replay (called by tilefish.runtime) ---------------------------------------------------------


def _scratch_bytes_for_kernel(torch: Any, built: Any, grid: "Sequence[int]", device_index: int) -> int:
    """Compute the exact global scratch byte size for a single-op kernel launch (mirrors `crates/tilefish/src/plan.rs`)."""
    per_cta = int(built.launch.global_scratch_size)
    if per_cta <= 0:
        return 0
    cluster = built.launch.cluster_dims
    num_ctas = int(cluster[0]) * int(cluster[1]) * int(cluster[2])
    programs = math.prod(int(g) for g in grid)
    if built.spec.persistent:
        from . import _cuda

        part = _cuda.current_partition()
        sms = int(part) if part is not None else int(torch.cuda.get_device_properties(device_index).multi_processor_count)
        max_progs = max(1, sms // max(num_ctas, 1))
        programs = min(programs, max_progs)
    return per_cta * programs * num_ctas


def replay_kernel(
    manifest: Any,
    prep: Any,
    built: Any,
    device_index: int,
    *,
    probes: Any = None,
) -> bool:
    """Execute a single-op kernel replay via Rust `NativeKernel`.

    Returns ``True`` if executed natively, or ``False`` if the caller passed a custom ``probes.buffer`` torch
    tensor (which falls back to `_launch_built` so the caller's pre-allocated buffer is written directly).
    """
    if probes is not None and probes.buffer is not None:
        return False

    import torch

    arch = built.arch
    nk = load_kernel(manifest, prep.spec.op, prep.spec.buckets, arch, device_index)
    names = nk.tensor_names
    given_dict = {a.name: int(prep.scalars[a.name]) for a in prep.spec.args if a.kind == "given"}
    given = given_dict if given_dict else None

    with torch.cuda.device(device_index):
        cur_stream = torch.cuda.current_stream(device_index)
        stream = int(cur_stream.cuda_stream)
        tensors: "list[Any]" = []
        for name in names:
            if name == "global_scratch":
                need = _scratch_bytes_for_kernel(torch, built, prep.grid, device_index)
                tensors.append(_workspace_tensor(torch, device_index, "kernel_scratch", need, launch_stream=cur_stream))
            else:
                tensors.append(prep.tensors[name])
        if probes is not None and built.instrument is not None:
            ctx = context_for(device_index)
            nbytes = nk.probe_bytes(tensors, given=given)
            if nbytes is not None:
                from ._probes import Launch

                pbuf = _native.NativeProbeBuffer(ctx, stream, int(nbytes))
                nk.launch_probed(stream, tensors, pbuf, given=given)
                doc = pbuf.collect()
                launch = Launch.from_json(doc)
                if launch.manifest_digest is None:
                    launch.manifest_digest = manifest.digest
                probes.launches.append(launch)
                return True
        nk.launch(stream, tensors, given=given)
    return True


def replay_gemm(
    manifest: Any,
    spec: Any,
    call_tensors: "Mapping[str, Any]",
    out: Any,
    device_index: int,
) -> None:
    """Execute a pinned cuBLASLt GEMM replay via Rust `NativeGemm`."""
    import torch

    cap = torch.cuda.get_device_capability(device_index)
    arch = f"sm_{cap[0] * 10 + cap[1]}"
    ng = load_gemm(manifest, spec.op, spec.buckets, arch, device_index)
    ws_bytes = max(int(ng.workspace_required), int(ng.workspace_bytes), 1)
    tensors = [call_tensors[p.name] for p in spec.op_params] if hasattr(spec, "op_params") else _gemm_tensor_list(spec, call_tensors, out)
    if tensors[-1] is not out:
        tensors.append(out)
    with torch.cuda.device(device_index):
        cur_stream = torch.cuda.current_stream(device_index)
        ws = _workspace_tensor(torch, device_index, "gemm", ws_bytes, launch_stream=cur_stream)
        tensors.append(ws)
        stream = int(cur_stream.cuda_stream)
        ng.launch(stream, tensors)


def _gemm_tensor_list(spec: Any, call_tensors: "Mapping[str, Any]", out: Any) -> "list[Any]":
    """Order `[a, b, (bias?), (c?), out]` matching `crates/tilefish/src/gemm.rs`."""
    names = [n for n in ("a", "b") if n in call_tensors]
    if len(names) < 2:
        # Fallback to signature order of input tensors
        ordered = [t for t in call_tensors.values()]
        return [*ordered, out]
    out_list = [call_tensors["a"], call_tensors["b"]]
    if getattr(spec, "bias", False):
        out_list.append(call_tensors["bias"])
    if getattr(spec, "beta", 0):
        out_list.append(call_tensors["c"])
    out_list.append(out)
    return out_list


def replay_conv(
    manifest: Any,
    spec: Any,
    call_tensors: "Mapping[str, Any]",
    out: Any,
    device_index: int,
) -> None:
    """Execute a pinned cuDNN forward convolution replay via Rust `NativeConv`."""
    import torch

    cap = torch.cuda.get_device_capability(device_index)
    arch = f"sm_{cap[0] * 10 + cap[1]}"
    nc = load_conv(manifest, spec.op, spec.buckets, arch, device_index)
    ws_bytes = max(int(nc.workspace_required), int(nc.workspace_bytes), 1)
    with torch.cuda.device(device_index):
        cur_stream = torch.cuda.current_stream(device_index)
        ws = _workspace_tensor(torch, device_index, "conv", ws_bytes, launch_stream=cur_stream)
        tensors = [call_tensors["x"], call_tensors["w"], out, ws]
        stream = int(cur_stream.cuda_stream)
        nc.launch(stream, tensors)


# -- plan-step replay helpers (called by tilefish._planrun on TorchBackend) --------------------------------


def plan_gemm_launch(
    ng: Any,
    spec: Any,
    real_infos: "Mapping[str, Any]",
    names: "Sequence[str]",
    workspace_ptr: int,
    workspace_bytes: int,
    stream: int,
    device_index: int,
) -> None:
    """Launch a pinned GEMM step of a plan via Rust `NativeGemm` using arena/external addresses."""
    ws_b = int(workspace_bytes)
    tensors = [info_to_region(real_infos[n], device_index, access="in") for n in names[:-1]]
    tensors.append(info_to_region(real_infos[names[-1]], device_index, access="out"))
    tensors.append(
        {
            "addr": int(workspace_ptr),
            "len_bytes": ws_b,
            "device": int(device_index),
            "dtype": "u8",
            "shape": [ws_b],
            "offset": 0,
            "access": "out",
        }
    )
    ng.launch(stream, tensors)


def plan_conv_launch(
    nc: Any,
    real_infos: "Mapping[str, Any]",
    names: "Sequence[str]",
    workspace_ptr: int,
    workspace_bytes: int,
    stream: int,
    device_index: int,
) -> None:
    """Launch a pinned Conv step of a plan via Rust `NativeConv` using arena/external addresses."""
    ws_b = int(workspace_bytes)
    tensors = [
        info_to_region(real_infos[names[0]], device_index, access="in"),
        info_to_region(real_infos[names[1]], device_index, access="in"),
        info_to_region(real_infos[names[-1]], device_index, access="out"),
        {
            "addr": int(workspace_ptr),
            "len_bytes": ws_b,
            "device": int(device_index),
            "dtype": "u8",
            "shape": [ws_b],
            "offset": 0,
            "access": "out",
        },
    ]
    nc.launch(stream, tensors)


def plan_kernel_launch(
    nk: Any,
    real_infos: "Mapping[str, Any]",
    given: "Mapping[str, int] | None",
    workspace_ptr: "int | None",
    workspace_bytes: int,
    stream: int,
    device_index: int,
    *,
    tensor_names: "Sequence[str] | None" = None,
) -> None:
    """Launch a kernel step of a plan via Rust `NativeKernel` using arena/external addresses."""
    names = nk.tensor_names if tensor_names is None else tensor_names
    tensors = []
    for name in names:
        if name == "global_scratch":
            assert workspace_ptr is not None
            tensors.append(
                {
                    "addr": int(workspace_ptr),
                    "len_bytes": int(workspace_bytes),
                    "device": int(device_index),
                    "dtype": "u8",
                    "shape": [int(workspace_bytes)],
                    "offset": 0,
                    "access": "out",
                }
            )
        else:
            tensors.append(info_to_region(real_infos[name], device_index, access="inout"))
    nk.launch(stream, tensors, given=dict(given) if given else None)


# -- direct Rust PlanRun / SetRun instantiation helpers ----------------------------------------------------


def instantiate_plan(
    plan: Any,
    *,
    device_index: int = 0,
    buckets: "Mapping[str, int] | None" = None,
    probed: bool = False,
) -> Any:
    """Instantiate an exported `Plan` directly as a Rust `NativePlanRun` (zero Python step-loop overhead)."""
    import torch

    preload_torch_cuda_libs(cublaslt=True, cudnn=True)
    native_plan = plan.native_plan()
    if native_plan is None:
        raise TilefishRuntimeError(f"plan '{plan.name}' has no verified native handle (export or load it from disk first)")
    ctx = context_for(device_index)
    with torch.cuda.device(device_index):
        stream = int(torch.cuda.current_stream(device_index).cuda_stream)
        return native_plan.instantiate(ctx, stream, buckets=buckets, probed=probed)


def instantiate_plan_set(
    plan_set: Any,
    names: "Sequence[str]",
    *,
    device_index: int = 0,
) -> Any:
    """Instantiate an exported `PlanSet` directly as a Rust `NativeSetRun` sharing one Rust arena."""
    import torch

    preload_torch_cuda_libs(cublaslt=True, cudnn=True)
    native_set = plan_set.native_plan_set()
    ctx = context_for(device_index)
    with torch.cuda.device(device_index):
        stream = int(torch.cuda.current_stream(device_index).cuda_stream)
        return native_set.instantiate(ctx, stream, list(names))


# -- public runtime diagnostics ----------------------------------------------------------------------------


def runtime_info(device: Any = None, arch: "int | str | None" = None) -> "dict[str, Any]":
    """Return a JSON-serializable summary of tilefish runtime versions, toolchain resolution, and CUDA device info.

    Always calls :func:`preload_torch_cuda_libs` before querying cuBLASLt/cuDNN versions so inspecting runtime info
    never dual-loads a second copy of ``libcublasLt`` or ``libcudnn``. Works cleanly on CPU-only machines (no CUDA
    driver, no torch, no triton), reporting ``cuda_driver_available=False`` and ``device=None``.
    """
    from . import __version__, _build, _lock, _plan, _ptxas, runtime
    from .errors import TilefishBuildError

    torch_mod = sys.modules.get("torch")
    torch_cuda = None
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_cuda = torch_mod
        except Exception:  # noqa: BLE001
            torch_cuda = None

    if device is None:
        dev_idx = int(torch_cuda.cuda.current_device()) if torch_cuda is not None else 0
    else:
        resolved = runtime._resolve_cuda_device_index(device, torch_cuda)
        assert resolved is not None
        dev_idx = resolved

    driver_avail = bool(_native.driver_available())
    dev_info: "dict[str, Any] | None" = None
    if driver_avail:
        raw_info = _native.device_info(dev_idx)
        if raw_info is not None:
            dev_arch, sm_count, dev_name = raw_info
            dev_info = {
                "index": int(dev_idx),
                "arch": str(dev_arch),
                "sm_count": int(sm_count) if sm_count is not None else None,
                "name": str(dev_name) if dev_name is not None else None,
            }

    try:
        preload_torch_cuda_libs(cublaslt=True, cudnn=True)
    except TilefishRuntimeError:
        pass
    cublaslt_ver = _native.cublaslt_version()
    cudnn_ver = _native.cudnn_version()

    resolved_arch: "int | str | None" = arch
    if resolved_arch is None and dev_info is not None:
        resolved_arch = dev_info["arch"]
    ptxas_path = _ptxas.resolve_ptxas(resolved_arch)
    ptxas_ver: "str | None" = None
    if ptxas_path:
        try:
            ptxas_ver = _build._ptxas_version(str(ptxas_path))
        except TilefishBuildError:
            ptxas_ver = None

    return {
        "tilefish_version": str(__version__),
        "cuda_driver_available": driver_avail,
        "cublaslt_version": int(cublaslt_ver) if cublaslt_ver is not None else None,
        "cudnn_version": int(cudnn_ver) if cudnn_ver is not None else None,
        "ptxas_path": str(ptxas_path) if ptxas_path else None,
        "ptxas_version": ptxas_ver,
        "device": dev_info,
        "manifest_schema": int(_build.MANIFEST_SCHEMA),
        "plan_schema": str(_plan.PLAN_SCHEMA),
        "plan_set_schema": str(_plan.PLAN_SET_SCHEMA),
        "lock_schema": str(_lock.LOCK_SCHEMA),
        "compiler_recipe": int(_lock.COMPILER_RECIPE),
    }
