"""Memset steps of a launch plan (``tilefish.zeros_like``), on a real GPU.

``gpu_kernels_plans.zero_and_add`` zeroes the buffer of its returned accumulator and updates it in place twice (``(0 + x) + x``), zeroes the caller's
``InOut`` tensor before it updates it (one memset of its bytes), and returns an ``i32`` tensor of zeros. The caller's tensors are filled with NaN or
garbage first, so a missing memset shows. Plan replay, plan jit and the reference mode give the same bytes; small memsets (up to
``ZERO_KERNEL_MAX_BYTES``, 1 MiB) launch the embedded zeroing kernel (captured as kernel nodes), while buffers larger than 1 MiB use
``cuMemsetD8Async`` (captured as memset nodes).
"""

import ctypes
import gc
import os
import subprocess
import sys
import weakref
from collections import Counter

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
drv = pytest.importorskip("cuda.bindings.driver")

import gpu_kernels_plans as k  # noqa: E402
from gpu_util import randn, same_bytes  # noqa: E402

import tilefish  # noqa: E402
from tilefish import Tensor, _cuda, _native_runtime, _zero, f32, runtime  # noqa: E402

F32, I32 = torch.float32, torch.int32


def _graph_node_counts(graph: "torch.cuda.CUDAGraph") -> Counter:
    cu_graph = drv.CUgraph(graph.raw_cuda_graph())
    _, num_nodes = _cuda._check(drv.cuGraphGetNodes(cu_graph, 0), "cuGraphGetNodes(count)")
    nodes, num_nodes = _cuda._check(drv.cuGraphGetNodes(cu_graph, num_nodes), "cuGraphGetNodes")
    counts: Counter = Counter()
    for node in nodes:
        (ntype,) = _cuda._check(drv.cuGraphNodeGetType(node), "cuGraphNodeGetType")
        counts[ntype.name.replace("CU_GRAPH_NODE_TYPE_", "")] += 1
    return counts


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    directory = tmp_path_factory.mktemp("memset")
    return directory, runtime.export(k.zero_and_add, directory)


def garbage(shape, dtype):
    """A tensor whose bytes are a NaN's (not zero, whatever the dtype: f32 and i32 are both four bytes)."""
    return torch.full(shape, float("nan"), dtype=F32, device="cuda").view(dtype)


@pytest.mark.parametrize("rs", [8, 24])
def test_the_memsets_zero_the_callers_tensors_in_every_mode(exported, rs):
    directory, plan = exported
    assert [s["kind"] for s in plan.steps(Rs=rs)] == ["memset", "kernel", "kernel", "memset", "kernel", "memset"]
    x = randn((rs, 64), F32, seed=rs)
    for mode, extra in (("replay", {"plan": directory, "pin": plan.digest}), ("jit", {})):
        state = garbage((rs, 64), F32)
        acc, zeros = garbage((rs, 64), F32), garbage((rs, 64), I32)
        tilefish.run(k.zero_and_add, x, state, outputs=(acc, zeros), mode=mode, **extra)
        assert same_bytes(acc, x + x) and same_bytes(state, x) and same_bytes(zeros, torch.zeros((rs, 64), dtype=I32, device="cuda")), mode
    state = garbage((rs, 64), F32)
    acc, zeros = tilefish.run(k.zero_and_add, x, state, mode="reference")
    assert same_bytes(acc, x + x) and same_bytes(state, x) and not zeros.any()


def test_the_memsets_capture_and_zero_again_at_every_replay(exported):
    directory, plan = exported
    opts = {"mode": "replay", "plan": directory, "pin": plan.digest}
    x = randn((24, 64), F32, seed=7)
    state = garbage((24, 64), F32)
    acc, zeros = garbage((24, 64), F32), garbage((24, 64), I32)
    cap = tilefish.capture(k.zero_and_add, x, state, outputs=(acc, zeros), **opts)
    for seed in (8, 9):
        x.copy_(randn((24, 64), F32, seed=seed))
        for t in (state, acc):
            t.fill_(float("nan"))
        zeros.fill_(-1)
        cap.replay()
        torch.cuda.synchronize()
        assert same_bytes(acc, x + x) and same_bytes(state, x) and not zeros.any()
    runtime.prepare(k.zero_and_add, **opts)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tilefish.run(k.zero_and_add, x, state, outputs=(acc, zeros), **opts)
    for t in (state, acc):
        t.fill_(float("nan"))
    zeros.fill_(-1)
    g.replay()
    torch.cuda.synchronize()
    assert same_bytes(acc, x + x) and same_bytes(state, x) and not zeros.any()


def test_memset_async_unaligned_offsets_and_sizes_with_sentinels():
    """Both aligned v4 and arbitrary-alignment byte zeroing paths respect exact bounds without underflow or overflow."""
    torch.zeros(1, device="cuda")
    s = torch.cuda.Stream()
    st = int(s.cuda_stream)
    limit = _zero.ZERO_KERNEL_MAX_BYTES
    buf = torch.empty(limit + 4096, dtype=torch.uint8, device="cuda")
    base = int(buf.data_ptr())
    sentinel = 0xA5

    small_sizes = (0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 512, 4096, 4097, 65537)
    for off in (0, 1, 2, 3, 4, 7, 8, 15, 16, 31):
        guard_lo = 64 + off
        for n in small_sizes:
            span = guard_lo + n + 64
            sub = buf[:span]
            sub.fill_(sentinel)
            s.wait_stream(torch.cuda.current_stream())
            _cuda.memset_async(base + guard_lo, n, st)
            s.synchronize()
            cpu = sub.cpu()
            assert (cpu[:guard_lo] == sentinel).all(), f"underflow off={off} n={n}"
            if n > 0:
                assert (cpu[guard_lo : guard_lo + n] == 0).all(), f"unzeroed off={off} n={n}"
            assert (cpu[guard_lo + n :] == sentinel).all(), f"overflow off={off} n={n}"

    # Boundary sizes around ZERO_KERNEL_MAX_BYTES (1 MiB): aligned, unaligned, and just above threshold
    for off, n in ((0, limit), (1, limit - 1), (3, limit), (0, limit + 1), (0, limit + 16)):
        guard_lo = 64 + off
        span = guard_lo + n + 64
        sub = buf[:span]
        sub.fill_(sentinel)
        s.wait_stream(torch.cuda.current_stream())
        _cuda.memset_async(base + guard_lo, n, st)
        s.synchronize()
        cpu = sub.cpu()
        assert (cpu[:guard_lo] == sentinel).all(), f"boundary underflow off={off} n={n}"
        assert (cpu[guard_lo : guard_lo + n] == 0).all(), f"boundary unzeroed off={off} n={n}"
        assert (cpu[guard_lo + n :] == sentinel).all(), f"boundary overflow off={off} n={n}"


def test_graph_node_type_is_kernel_up_to_threshold_and_memset_above(tmp_path):
    """Capture emits KERNEL nodes for 0 < nbytes <= 1 MiB and MEMSET nodes for nbytes > 1 MiB."""
    torch.zeros(1, device="cuda")
    _cuda.warm_zero()
    limit = _zero.ZERO_KERNEL_MAX_BYTES
    buf = torch.empty(limit + 4096, dtype=torch.uint8, device="cuda")
    base = int(buf.data_ptr())
    s = torch.cuda.Stream()

    for nbytes, off, expect_kind in (
        (512, 0, "KERNEL"),
        (513, 1, "KERNEL"),
        (limit, 0, "KERNEL"),
        (limit + 16, 0, "MEMSET"),
    ):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=s):
            _cuda.memset_async(base + off, nbytes, int(s.cuda_stream))
        counts = _graph_node_counts(g)
        assert counts == Counter({expect_kind: 1}), f"nbytes={nbytes}, off={off}: {counts}"
        buf[: off + nbytes + 64].fill_(0x5A)
        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        assert (buf[off : off + nbytes] == 0).all().item()
        assert (buf[off + nbytes : off + nbytes + 64] == 0x5A).all().item()

    # Plan-level check: small zeros_like -> KERNEL node (0 MEMSET); > 1 MiB zeros_like -> MEMSET node
    @tilefish.graph
    def small_only(x: Tensor[16, 64, f32]):
        return tilefish.zeros_like(x)

    @tilefish.graph
    def large_only(x: Tensor[512, 1024, f32]):
        return tilefish.zeros_like(x)

    p_small = runtime.export(small_only, tmp_path / "small")
    p_large = runtime.export(large_only, tmp_path / "large")
    xs = torch.empty((16, 64), dtype=F32, device="cuda")
    os_ = garbage((16, 64), F32)
    xl = torch.empty((512, 1024), dtype=F32, device="cuda")
    ol = garbage((512, 1024), F32)

    runtime.prepare(small_only, mode="replay", plan=tmp_path / "small", pin=p_small.digest)
    runtime.prepare(large_only, mode="replay", plan=tmp_path / "large", pin=p_large.digest)

    g_small = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g_small, stream=s):
        tilefish.run(small_only, xs, outputs=os_, mode="replay", plan=tmp_path / "small", pin=p_small.digest)
    c_small = _graph_node_counts(g_small)
    assert c_small.get("KERNEL", 0) == 1 and c_small.get("MEMSET", 0) == 0, c_small
    os_.fill_(float("nan"))
    with torch.cuda.stream(s):
        g_small.replay()
    s.synchronize()
    assert not os_.any().item()

    g_large = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g_large, stream=s):
        tilefish.run(large_only, xl, outputs=ol, mode="replay", plan=tmp_path / "large", pin=p_large.digest)
    c_large = _graph_node_counts(g_large)
    assert c_large.get("MEMSET", 0) == 1 and c_large.get("KERNEL", 0) == 0, c_large
    ol.fill_(float("nan"))
    with torch.cuda.stream(s):
        g_large.replay()
    s.synchronize()
    assert not ol.any().item()


def test_small_memset_plan_captures_cleanly_under_lazy_loading(tmp_path):
    """Under CUDA_MODULE_LOADING=LAZY, prepare() eagerly cuFuncLoad-s the zeroing kernel so capture without any eager run succeeds."""
    @tilefish.graph
    def zero_buf(x: Tensor[8, 64, f32]):
        return tilefish.zeros_like(x)

    pdir = tmp_path / "p"
    p = runtime.export(zero_buf, pdir)
    runtime.clear_caches()
    runtime.prepare(zero_buf, mode="replay", plan=pdir, pin=p.digest)

    drv = _cuda._driver()
    _ctx, ctx_key, dev = _zero._current_context_and_key(drv)
    assert ctx_key in _zero._ctx_funcs
    _cached_ctx, fn_v4, fn_bytes, _mod = _zero._ctx_funcs[ctx_key]
    is_loaded = getattr(drv, "cuFuncIsLoaded", None)
    if is_loaded is not None:
        loaded_state = drv.CUfunctionLoadingState.CU_FUNCTION_LOADING_STATE_LOADED
        (state_v4,) = _cuda._check(is_loaded(fn_v4), "cuFuncIsLoaded(v4)")
        (state_bytes,) = _cuda._check(is_loaded(fn_bytes), "cuFuncIsLoaded(bytes)")
        assert state_v4 == loaded_state
        assert state_bytes == loaded_state

    x = torch.empty((8, 64), dtype=torch.float32, device="cuda")
    out = torch.full((8, 64), float("nan"), dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        tilefish.run(zero_buf, x, outputs=out, mode="replay", plan=pdir, pin=p.digest)
    out.fill_(float("nan"))
    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert not out.any().item()

    # Also verify in a fresh process with CUDA_MODULE_LOADING=LAZY explicitly set,
    # unless the GPU is in Exclusive_Process compute mode (where the parent pytest
    # process already holds the sole context on this device).
    (mode,) = _cuda._check(
        drv.cuDeviceGetAttribute(drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev),
        "cuDeviceGetAttribute(COMPUTE_MODE)",
    )
    if int(mode) == int(drv.CUcomputemode.CU_COMPUTEMODE_EXCLUSIVE_PROCESS):
        return

    code = """
import pathlib, tempfile, torch, tilefish
from tilefish import Tensor, f32, runtime

@tilefish.graph
def zero_buf(x: Tensor[8, 64, f32]):
    return tilefish.zeros_like(x)

with tempfile.TemporaryDirectory() as tmp:
    pdir = pathlib.Path(tmp) / "p"
    p = runtime.export(zero_buf, pdir)
    runtime.clear_caches()
    runtime.prepare(zero_buf, mode="replay", plan=pdir, pin=p.digest)
    x = torch.empty((8, 64), dtype=torch.float32, device="cuda")
    out = torch.full((8, 64), float("nan"), dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    # Capture immediately after prepare() with zero prior eager launches of the zeroing kernel.
    with torch.cuda.graph(g, stream=s):
        tilefish.run(zero_buf, x, outputs=out, mode="replay", plan=pdir, pin=p.digest)
    out.fill_(float("nan"))
    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert not out.any().item()
print("LAZY_CAPTURE_OK")
"""
    env = dict(os.environ)
    env["CUDA_MODULE_LOADING"] = "LAZY"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "LAZY_CAPTURE_OK" in proc.stdout


def test_clear_caches_unloads_and_reloads_zero_kernels(exported):
    """clear_caches() unloads zeroing libraries/functions cleanly and subsequent runs/captures reload them."""
    directory, plan = exported
    opts = {"mode": "replay", "plan": directory, "pin": plan.digest}
    x = randn((8, 64), F32, seed=11)
    state = garbage((8, 64), F32)
    acc, zeros = garbage((8, 64), F32), garbage((8, 64), I32)

    tilefish.run(k.zero_and_add, x, state, outputs=(acc, zeros), **opts)
    torch.cuda.synchronize()
    assert _zero._ctx_funcs
    assert _native_runtime._zero_kernels
    runtime.clear_caches()
    assert not _zero._ctx_funcs and not _zero._libraries
    assert not _native_runtime._zero_kernels

    runtime.prepare(k.zero_and_add, **opts)
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        tilefish.run(k.zero_and_add, x, state, outputs=(acc, zeros), **opts)
    for t in (state, acc):
        t.fill_(float("nan"))
    zeros.fill_(-1)
    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert same_bytes(acc, x + x) and same_bytes(state, x) and not zeros.any().item()


def test_zero_kernels_share_library_across_green_contexts():
    """Primary context and a same-device green context share one CUlibrary while caching distinct per-context functions."""
    if not hasattr(drv, "cuGreenCtxCreate"):
        pytest.skip("driver binding lacks cuGreenCtxCreate")
    torch.zeros(1, device="cuda")
    (dev,) = _cuda._check(drv.cuDeviceGet(0), "cuDeviceGet")
    res_sm = drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    if res_sm[0] != drv.CUresult.CUDA_SUCCESS:
        pytest.skip(f"device does not support SM green-context splitting: {res_sm[0]}")
    dev_res = res_sm[1]
    split_res = drv.cuDevSmResourceSplitByCount(1, dev_res, 0, 8)
    if split_res[0] != drv.CUresult.CUDA_SUCCESS:
        pytest.skip(f"cuDevSmResourceSplitByCount unsupported on this GPU: {split_res[0]}")
    parts = split_res[1]
    (desc,) = _cuda._check(drv.cuDevResourceGenerateDesc([parts[0]], 1), "cuDevResourceGenerateDesc")
    (gctx,) = _cuda._check(
        drv.cuGreenCtxCreate(desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM), "cuGreenCtxCreate"
    )
    try:
        runtime.clear_caches()
        buf = torch.full((1024,), 0x5A, dtype=torch.uint8, device="cuda")
        s = torch.cuda.Stream()
        _cuda.memset_async(int(buf.data_ptr()), 512, int(s.cuda_stream))
        s.synchronize()
        assert (buf[:512] == 0).all().item() and (buf[512:] == 0x5A).all().item()
        assert len(_zero._libraries) == 1
        primary_lib = _zero._libraries[0][0]
        primary_ctx_count = len(_zero._ctx_funcs)

        (ctx_from_g,) = _cuda._check(drv.cuCtxFromGreenCtx(gctx), "cuCtxFromGreenCtx")
        _cuda._check(drv.cuCtxPushCurrent(ctx_from_g), "cuCtxPushCurrent(green)")
        try:
            (gs,) = _cuda._check(drv.cuGreenCtxStreamCreate(gctx, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0), "cuGreenCtxStreamCreate")
            try:
                buf.fill_(0x5A)
                _cuda.memset_async(int(buf.data_ptr()) + 3, 509, int(gs))
                _cuda._check(drv.cuStreamSynchronize(gs), "cuStreamSynchronize(green)")
                assert (buf[:3] == 0x5A).all().item()
                assert (buf[3:512] == 0).all().item()
                assert (buf[512:] == 0x5A).all().item()
                assert len(_zero._libraries) == 1 and _zero._libraries[0][0] is primary_lib
                assert len(_zero._ctx_funcs) == primary_ctx_count + 1
            finally:
                drv.cuStreamDestroy(gs)
        finally:
            drv.cuCtxPopCurrent()
    finally:
        drv.cuGreenCtxDestroy(gctx)
    # unload_all must succeed cleanly even after the temporary green context has been destroyed
    _cuda.unload_all()
    assert not _zero._ctx_funcs and not _zero._libraries


def test_zero_kernel_pdl_graph_edges():
    """On sm_90+: PDL -> zero keeps a DEFAULT edge (no early launch over reused arena), while zero -> PDL emits PROGRAMMATIC."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("programmatic dependent launch requires sm_90 or newer")
    torch.zeros(1, device="cuda")
    _cuda.warm_zero()

    pdl_ptx = (
        b".version 8.0\n.target sm_90\n.address_size 64\n"
        b".visible .entry test_pdl_consumer(.param .u64 p_in, .param .u64 p_out) {\n"
        b"  .reg .b32 %r<3>; .reg .b64 %rd<5>;\n"
        b"  ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_out];\n"
        b"  cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n"
        b"  griddepcontrol.wait;\n"
        b"  mov.u32 %r1, %tid.x; cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;\n"
        b"  add.u64 %rd4, %rd1, %rd3; ld.global.u32 %r2, [%rd4]; add.u32 %r2, %r2, 7;\n"
        b"  add.u64 %rd4, %rd2, %rd3; st.global.u32 [%rd4], %r2; ret;\n"
        b"}\n\x00"
    )
    (mod,) = _cuda._check(drv.cuModuleLoadData(pdl_ptx), "cuModuleLoadData(pdl)")
    try:
        (fn_pdl,) = _cuda._check(drv.cuModuleGetFunction(mod, b"test_pdl_consumer"), "cuModuleGetFunction")
        if hasattr(drv, "cuFuncLoad"):
            _cuda._check(drv.cuFuncLoad(fn_pdl), "cuFuncLoad(pdl)")

        def launch_pdl(a: int, b: int, st: int) -> None:
            p0, p1 = ctypes.c_uint64(a), ctypes.c_uint64(b)
            slots = (ctypes.c_void_p * 2)(ctypes.addressof(p0), ctypes.addressof(p1))
            cfg = drv.CUlaunchConfig()
            cfg.gridDimX = cfg.gridDimY = cfg.gridDimZ = 1
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 32, 1, 1
            cfg.sharedMemBytes = 0
            cfg.hStream = drv.CUstream(st)
            attr = drv.CUlaunchAttribute()
            attr.id = drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
            _cuda._check(drv.cuLaunchKernelEx(cfg, fn_pdl, ctypes.addressof(slots), 0), "cuLaunchKernelEx")

        def capture_edge_types(fn) -> list[int]:
            s = torch.cuda.Stream()
            cu_s = drv.CUstream(int(s.cuda_stream))
            _cuda._check(drv.cuStreamBeginCapture(cu_s, drv.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "begin")
            try:
                fn(int(s.cuda_stream))
            finally:
                (cu_g,) = _cuda._check(drv.cuStreamEndCapture(cu_s), "end")
            try:
                get_edges = getattr(drv, "cuGraphGetEdges_v2", None) or drv.cuGraphGetEdges
                _, _, _, cnt = _cuda._check(get_edges(cu_g, 0), "cuGraphGetEdges(count)")
                _, _, edata, cnt = _cuda._check(get_edges(cu_g, cnt), "cuGraphGetEdges")
                return [int(edata[i].type) for i in range(cnt)]
            finally:
                drv.cuGraphDestroy(cu_g)

        buf = torch.empty(512, dtype=torch.uint8, device="cuda")
        out = torch.empty(512, dtype=torch.uint8, device="cuda")
        # Upstream PDL -> zeroing kernel must stay DEFAULT (0)
        assert capture_edge_types(lambda st: (launch_pdl(int(buf.data_ptr()), int(out.data_ptr()), st), _cuda.memset_async(int(buf.data_ptr()), 512, st))) == [0]
        # Zeroing kernel -> downstream PDL gets PROGRAMMATIC (1)
        assert capture_edge_types(lambda st: (_cuda.memset_async(int(buf.data_ptr()), 512, st), launch_pdl(int(buf.data_ptr()), int(out.data_ptr()), st))) == [1]

        # Functional replay check
        s = torch.cuda.Stream()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _cuda.memset_async(int(buf.data_ptr()), 512, int(s.cuda_stream))
            launch_pdl(int(buf.data_ptr()), int(out.data_ptr()), int(s.cuda_stream))
        buf.fill_(0x5A)
        out.fill_(0x5A)
        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        assert (out.view(torch.int32)[:32] == 7).all().item()
    finally:
        drv.cuModuleUnload(mod)


def test_plan_small_memset_pdl_edges_with_launch_pdl_steps(tmp_path):
    """End-to-end sm_90+ plan with launch_pdl=True steps around tilefish.zeros_like:
    small memset (<= 1 MiB) becomes a KERNEL node so upstream PDL -> zero stays DEFAULT while
    zero -> downstream PDL forms a PROGRAMMATIC edge; large memset (> 1 MiB) stays a MEMSET node
    with DEFAULT edges on both sides."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("programmatic dependent launch requires sm_90 or newer")

    import launch_kernels as lk

    @tilefish.graph
    def pdl_small_memset_pdl(x: Tensor[1024, f32]):
        y = lk.pdl_scale(x)
        z = tilefish.zeros_like(y)
        out = lk.pdl_scale(z)
        return y, out

    @tilefish.graph
    def pdl_large_memset_pdl(x: Tensor[512 * 1024, f32]):
        y = lk.pdl_scale(x)
        z = tilefish.zeros_like(y)
        out = lk.pdl_scale(z)
        return y, out

    def capture_step_chain(stream: "torch.cuda.Stream", fn) -> tuple[list[str], list[tuple[str, str, int, int, int]]]:
        cu_s = drv.CUstream(int(stream.cuda_stream))
        _cuda._check(
            drv.cuStreamBeginCapture(cu_s, drv.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
            "cuStreamBeginCapture",
        )
        try:
            with torch.cuda.stream(stream):
                fn()
        finally:
            (cu_g,) = _cuda._check(drv.cuStreamEndCapture(cu_s), "cuStreamEndCapture")
        try:
            get_edges = getattr(drv, "cuGraphGetEdges_v2", None) or drv.cuGraphGetEdges
            _, _, _, cnt = _cuda._check(get_edges(cu_g, 0), "cuGraphGetEdges(count)")
            froms, tos, edata, cnt = _cuda._check(get_edges(cu_g, cnt), "cuGraphGetEdges")
            node_type: dict[int, str] = {}
            step_edges: dict[int, tuple[int, int, int, int]] = {}
            in_deg: dict[int, int] = {}
            for i in range(cnt):
                u, v = froms[i], tos[i]
                uid, vid = int(u), int(v)
                for node, nid in ((u, uid), (v, vid)):
                    if nid not in node_type:
                        (nt,) = _cuda._check(drv.cuGraphNodeGetType(node), "cuGraphNodeGetType")
                        node_type[nid] = nt.name.replace("CU_GRAPH_NODE_TYPE_", "")
                if node_type[uid] in ("KERNEL", "MEMSET") and node_type[vid] in ("KERNEL", "MEMSET"):
                    d = edata[i]
                    step_edges[uid] = (vid, int(d.from_port), int(d.to_port), int(d.type))
                    in_deg[vid] = in_deg.get(vid, 0) + 1
                    in_deg.setdefault(uid, 0)
            roots = [nid for nid, deg in in_deg.items() if deg == 0]
            assert len(roots) == 1, f"expected single linear step chain, got roots={roots} types={node_type}"
            cur = roots[0]
            kinds = [node_type[cur]]
            chain: list[tuple[str, str, int, int, int]] = []
            while cur in step_edges:
                nxt, fp, tp, dt = step_edges[cur]
                chain.append((node_type[cur], node_type[nxt], fp, tp, dt))
                kinds.append(node_type[nxt])
                cur = nxt
            return kinds, chain
        finally:
            drv.cuGraphDestroy(cu_g)

    default_dep = int(drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
    prog_dep = int(drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC)
    default_port = int(drv.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT)
    prog_port = int(drv.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC)

    # 1. Small memset (4 KiB <= 1 MiB): KERNEL -> KERNEL (DEFAULT), KERNEL -> KERNEL (PROGRAMMATIC)
    small_dir = tmp_path / "pdl_small_memset"
    small_plan = runtime.export(pdl_small_memset_pdl, small_dir)
    assert [st["kind"] for st in small_plan.doc["buckets"][0]["steps"]] == ["kernel", "memset", "kernel"]

    x_small = randn((1024,), F32, seed=21)
    want_y_small = x_small * 2.0 + 1.0
    want_out_small = torch.ones_like(x_small)

    jit_y, jit_out = tilefish.run(pdl_small_memset_pdl, x_small)
    assert same_bytes(jit_y, want_y_small) and same_bytes(jit_out, want_out_small)

    runtime.prepare(pdl_small_memset_pdl, mode="replay", plan=small_dir, pin=small_plan.digest)
    y_small = torch.full_like(x_small, float("nan"))
    out_small = torch.full_like(x_small, float("nan"))
    s = torch.cuda.Stream()
    kinds, chain = capture_step_chain(
        s,
        lambda: tilefish.run(
            pdl_small_memset_pdl, x_small, mode="replay", plan=small_dir, pin=small_plan.digest, outputs=(y_small, out_small)
        ),
    )
    assert kinds == ["KERNEL", "KERNEL", "KERNEL"]
    assert chain == [
        ("KERNEL", "KERNEL", default_port, default_port, default_dep),
        ("KERNEL", "KERNEL", prog_port, default_port, prog_dep),
    ], f"unexpected small-memset PDL plan edges: {chain}"

    # Verify host-owned tilefish.capture and caller-owned torch.cuda.graph replay produce exact bytes
    cap = tilefish.capture(
        pdl_small_memset_pdl, x_small, mode="replay", plan=small_dir, pin=small_plan.digest, outputs=(y_small, out_small)
    )
    y_small.fill_(float("nan"))
    out_small.fill_(float("nan"))
    cap.replay()
    torch.cuda.synchronize()
    assert same_bytes(y_small, want_y_small) and same_bytes(out_small, want_out_small)

    g_small = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_small, stream=s):
        tilefish.run(
            pdl_small_memset_pdl, x_small, mode="replay", plan=small_dir, pin=small_plan.digest, outputs=(y_small, out_small)
        )
    y_small.fill_(float("nan"))
    out_small.fill_(float("nan"))
    with torch.cuda.stream(s):
        g_small.replay()
    s.synchronize()
    assert same_bytes(y_small, want_y_small) and same_bytes(out_small, want_out_small)

    # 2. Large memset (2 MiB > 1 MiB): KERNEL -> MEMSET (DEFAULT), MEMSET -> KERNEL (DEFAULT)
    large_dir = tmp_path / "pdl_large_memset"
    large_plan = runtime.export(pdl_large_memset_pdl, large_dir)
    assert [st["kind"] for st in large_plan.doc["buckets"][0]["steps"]] == ["kernel", "memset", "kernel"]

    x_large = randn((512 * 1024,), F32, seed=22)
    want_y_large = x_large * 2.0 + 1.0
    want_out_large = torch.ones_like(x_large)
    runtime.prepare(pdl_large_memset_pdl, mode="replay", plan=large_dir, pin=large_plan.digest)
    y_large = torch.full_like(x_large, float("nan"))
    out_large = torch.full_like(x_large, float("nan"))
    kinds_l, chain_l = capture_step_chain(
        s,
        lambda: tilefish.run(
            pdl_large_memset_pdl, x_large, mode="replay", plan=large_dir, pin=large_plan.digest, outputs=(y_large, out_large)
        ),
    )
    assert kinds_l == ["KERNEL", "MEMSET", "KERNEL"]
    assert chain_l == [
        ("KERNEL", "MEMSET", default_port, default_port, default_dep),
        ("MEMSET", "KERNEL", default_port, default_port, default_dep),
    ], f"unexpected large-memset PDL plan edges: {chain_l}"

    g_large = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_large, stream=s):
        tilefish.run(
            pdl_large_memset_pdl, x_large, mode="replay", plan=large_dir, pin=large_plan.digest, outputs=(y_large, out_large)
        )
    y_large.fill_(float("nan"))
    out_large.fill_(float("nan"))
    with torch.cuda.stream(s):
        g_large.replay()
    s.synchronize()
    assert same_bytes(y_large, want_y_large) and same_bytes(out_large, want_out_large)


def test_small_memset_falls_back_to_cuMemsetD8Async_when_ptx_jit_disabled(tmp_path):
    """With CUDA_DISABLE_PTX_JIT=1 and a cold JIT cache, a small-memset plan falls back cleanly to
    cuMemsetD8Async (captured as a MEMSET node), remembers the fallback per context, and still zeroes."""
    drv_mod = _cuda._driver()
    torch.zeros(1, device="cuda")
    _ctx, _ctx_key, dev = _zero._current_context_and_key(drv_mod)
    (mode,) = _cuda._check(
        drv_mod.cuDeviceGetAttribute(drv_mod.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev),
        "cuDeviceGetAttribute(COMPUTE_MODE)",
    )
    if int(mode) == int(drv_mod.CUcomputemode.CU_COMPUTEMODE_EXCLUSIVE_PROCESS):
        pytest.skip("GPU is in Exclusive_Process compute mode; subprocess cannot share device")

    cache_dir = tmp_path / "empty_jit_cache"
    cache_dir.mkdir()
    code = """
import pathlib, tempfile, warnings
from collections import Counter
import torch, tilefish
from cuda.bindings import driver as drv
from tilefish import Tensor, _cuda, _zero, f32, runtime

@tilefish.graph
def zero_buf(x: Tensor[8, 64, f32]):
    return tilefish.zeros_like(x)

def node_counts(graph):
    cu_g = drv.CUgraph(graph.raw_cuda_graph())
    _, n = _cuda._check(drv.cuGraphGetNodes(cu_g, 0), "cuGraphGetNodes(count)")
    nodes, _ = _cuda._check(drv.cuGraphGetNodes(cu_g, n), "cuGraphGetNodes")
    return Counter(
        _cuda._check(drv.cuGraphNodeGetType(nd), "cuGraphNodeGetType")[0].name.replace("CU_GRAPH_NODE_TYPE_", "")
        for nd in nodes
    )

with tempfile.TemporaryDirectory() as tmp:
    pdir = pathlib.Path(tmp) / "p"
    p = runtime.export(zero_buf, pdir)
    runtime.clear_caches()

    # 1. First prepare emits exactly one RuntimeWarning for this context and records fallback.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runtime.prepare(zero_buf, mode="replay", plan=pdir, pin=p.digest)
        zero_warns = [w for w in caught if issubclass(w.category, RuntimeWarning) and "cuMemsetD8Async" in str(w.message)]
        assert len(zero_warns) == 1, f"expected 1 RuntimeWarning, got {zero_warns}"
        assert "223" in str(zero_warns[0].message) or "JIT_COMPILATION_DISABLED" in str(zero_warns[0].message)

        _ctx, ctx_key, _dev = _zero._current_context_and_key(_cuda._driver())
        assert ctx_key in _zero._fallback_ctxs, f"expected fallback ctx, got {_zero._fallback_ctxs}"
        assert not _zero._libraries, f"expected empty zero libraries, got {_zero._libraries}"

        # Eager replay zeroes correctly with no repeat warning.
        x = torch.empty((8, 64), dtype=torch.float32, device="cuda")
        out = torch.full((8, 64), float("nan"), dtype=torch.float32, device="cuda")
        tilefish.run(zero_buf, x, outputs=out, mode="replay", plan=pdir, pin=p.digest)
        torch.cuda.synchronize()
        assert not out.any().item()
        zero_warns_after = [w for w in caught if issubclass(w.category, RuntimeWarning) and "cuMemsetD8Async" in str(w.message)]
        assert len(zero_warns_after) == 1, "must not re-warn on subsequent runs in the same context"

    # 2. CUDA graph capture after prepare falls back to a MEMSET node (0 KERNEL nodes) and zeroes on replay.
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g, stream=s):
        tilefish.run(zero_buf, x, outputs=out, mode="replay", plan=pdir, pin=p.digest)
    counts = node_counts(g)
    assert counts["MEMSET"] == 1 and counts["KERNEL"] == 0, f"expected MEMSET fallback node, got {counts}"
    out.fill_(float("nan"))
    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert not out.any().item()

    # 3. First small memset on an unwarmed context INSIDE an active capture (global & thread_local)
    #    must not invalidate the outer capture and must replay with exact sentinel boundaries.
    for cap_mode in ("global", "thread_local"):
        _zero.unload_all()
        assert not _zero._fallback_ctxs and not _zero._ctx_fast and not _zero._libraries and not _zero._deferred_unload_libs
        buf = torch.full((4096,), 0x5A, dtype=torch.uint8, device="cuda")
        cs = torch.cuda.Stream()
        cg = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(cg, stream=cs, capture_error_mode=cap_mode):
            _cuda.memset_async(int(buf.data_ptr()) + 3, 1000, int(cs.cuda_stream))
        cc = node_counts(cg)
        assert cc == Counter({"MEMSET": 1}), f"{cap_mode}: expected single MEMSET node, got {cc}"
        buf.fill_(0x5A)
        torch.cuda.synchronize()
        with torch.cuda.stream(cs):
            cg.replay()
        cs.synchronize()
        assert (buf[:3] == 0x5A).all().item()
        assert (buf[3:1003] == 0).all().item()
        assert (buf[1003:] == 0x5A).all().item()

    # 4. Capturing on stream A while triggering first PTX JIT fallback on a DIFFERENT non-capturing stream B
    #    (unwarmed context, global & thread_local) must NOT invalidate stream A's capture: partial CUlibrary
    #    unload is deferred until unload_all().
    for cap_mode in ("thread_local", "global"):
        _zero.unload_all()
        assert not _zero._fallback_ctxs and not _zero._ctx_fast and not _zero._libraries and not _zero._deferred_unload_libs
        buf_a = torch.full((4096,), 0x5A, dtype=torch.uint8, device="cuda")
        buf_b = torch.full((4096,), 0x5A, dtype=torch.uint8, device="cuda")
        cap_s = torch.cuda.Stream()
        other_s = torch.cuda.Stream()
        cg = torch.cuda.CUDAGraph(keep_graph=True)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with torch.cuda.graph(cg, stream=cap_s, capture_error_mode=cap_mode):
                _cuda.memset_async(int(buf_a.data_ptr()) + 3, 1000, int(cap_s.cuda_stream))
                _cuda.memset_async(int(buf_b.data_ptr()) + 5, 1000, int(other_s.cuda_stream))
        assert node_counts(cg) == Counter({"MEMSET": 1})
        assert len(_zero._deferred_unload_libs) == 1
        assert len(_zero._fallback_ctxs) == 1
        other_s.synchronize()
        assert (buf_b[:5] == 0x5A).all().item()
        assert (buf_b[5:1005] == 0).all().item()
        assert (buf_b[1005:] == 0x5A).all().item()
        buf_a.fill_(0x5A)
        torch.cuda.synchronize()
        with torch.cuda.stream(cap_s):
            cg.replay()
        cap_s.synchronize()
        assert (buf_a[:3] == 0x5A).all().item()
        assert (buf_a[3:1003] == 0).all().item()
        assert (buf_a[1003:] == 0x5A).all().item()
        _zero.unload_all()
        assert not _zero._deferred_unload_libs and not _zero._fallback_ctxs and not _zero._ctx_fast
print("NO_JIT_FALLBACK_OK")
"""
    env = dict(os.environ)
    env["CUDA_DISABLE_PTX_JIT"] = "1"
    env["CUDA_CACHE_DISABLE"] = "1"
    env["CUDA_CACHE_PATH"] = str(cache_dir)
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "NO_JIT_FALLBACK_OK" in proc.stdout


def test_native_executor_first_try_load_in_capture_and_unload_all_guard(tmp_path):
    """Verify NativePlanExecutor's ZeroKernels integration on real CUDA hardware:
    1. When Python caches are empty and only Rust holds deferred zero handles (from NativePlanExecutor under
       CUDA_DISABLE_PTX_JIT=1), calling _zero.unload_all() during capture raises TilefishRuntimeError without
       losing the Rust deferred handles, and succeeds once capture ends.
    2. NativePlanExecutor's first prepare_bucket() (calling ZeroKernels::try_load on an unwarmed context)
       inside an active CUDA graph capture (thread_local & global) never invalidates capture, both with PTX JIT
       disabled (capturing a MEMSET node) and with PTX JIT enabled (capturing a KERNEL node)."""
    drv_mod = _cuda._driver()
    torch.zeros(1, device="cuda")
    _ctx, _ctx_key, dev = _zero._current_context_and_key(drv_mod)
    (mode,) = _cuda._check(
        drv_mod.cuDeviceGetAttribute(drv_mod.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev),
        "cuDeviceGetAttribute(COMPUTE_MODE)",
    )
    if int(mode) == int(drv_mod.CUcomputemode.CU_COMPUTEMODE_EXCLUSIVE_PROCESS):
        pytest.skip("GPU is in Exclusive_Process compute mode; subprocess cannot share device")

    # Export one small-memset plan once for all child subprocesses.
    @tilefish.graph
    def zero_small_native(x: Tensor[8, 64, f32]):
        return tilefish.zeros_like(x)

    pdir = tmp_path / "plan_native_zero"
    plan_info = runtime.export(zero_small_native, pdir)

    common = f"""
import pathlib
from collections import Counter
import torch, tilefish
from cuda.bindings import driver as drv
from tilefish import TilefishRuntimeError, _cuda, _native, _native_runtime, _zero

PLAN_DIR = pathlib.Path({str(pdir)!r})
DIGEST = {plan_info.digest!r}

def node_counts(graph):
    cu_g = drv.CUgraph(graph.raw_cuda_graph())
    _, n = _cuda._check(drv.cuGraphGetNodes(cu_g, 0), "cuGraphGetNodes(count)")
    nodes, _ = _cuda._check(drv.cuGraphGetNodes(cu_g, n), "cuGraphGetNodes")
    return Counter(
        _cuda._check(drv.cuGraphNodeGetType(nd), "cuGraphNodeGetType")[0].name.replace("CU_GRAPH_NODE_TYPE_", "")
        for nd in nodes
    )
"""

    # Subprocess 1: Rust-only deferred handle guard during capture (Python caches completely empty).
    code_guard = (
        common
        + """
torch.zeros(1, device="cuda")
lp = _native.NativeLaunchPlan.load(str(PLAN_DIR), pin=DIGEST)
ctx = _native_runtime.context_for(0)
ex = _native.NativePlanExecutor(lp, ctx, None, False)
ex.prepare_bucket(0)
assert not _zero._ctx_funcs and not _zero._libraries and not _zero._deferred_unload_libs
assert _native.deferred_zero_unload_count() == 1

s = torch.cuda.Stream()
raw_s = drv.CUstream(int(s.cuda_stream))
_cuda._check(
    drv.cuStreamBeginCapture(raw_s, drv.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
    "cuStreamBeginCapture",
)
raised = False
try:
    _zero.unload_all()
except TilefishRuntimeError:
    raised = True
finally:
    drv.cuStreamEndCapture(raw_s)
assert raised, "unload_all must raise during capture when Rust has deferred zero handles"
assert _native.deferred_zero_unload_count() == 1, "Rust deferred handle must survive failed unload_all in capture"

torch.cuda.synchronize()
_zero.unload_all()
assert _native.deferred_zero_unload_count() == 0
print("RUST_DEFERRED_GUARD_OK")
"""
    )
    cache1 = tmp_path / "cache_guard"
    cache1.mkdir()
    env_nojit = dict(os.environ)
    env_nojit["CUDA_DISABLE_PTX_JIT"] = "1"
    env_nojit["CUDA_CACHE_DISABLE"] = "1"
    env_nojit["CUDA_CACHE_PATH"] = str(cache1)
    p1 = subprocess.run([sys.executable, "-c", code_guard], env=env_nojit, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, f"stdout:\n{p1.stdout}\nstderr:\n{p1.stderr}"
    assert "RUST_DEFERRED_GUARD_OK" in p1.stdout

    # Subprocesses 2..5: NativePlanExecutor first prepare_bucket (ZeroKernels::try_load) inside capture
    # for both (thread_local, global) and both (JIT disabled -> MEMSET, JIT enabled -> KERNEL).
    for no_jit, want_node in ((True, "MEMSET"), (False, "KERNEL")):
        for cap_mode in ("thread_local", "global"):
            code_cap = (
                common
                + f"""
torch.zeros(1, device="cuda")
lp = _native.NativeLaunchPlan.load(str(PLAN_DIR), pin=DIGEST)
ctx = _native_runtime.context_for(0)
ex = _native.NativePlanExecutor(lp, ctx, None, False)
x = torch.empty((8, 64), dtype=torch.float32, device="cuda")
out = torch.full((8, 64), float("nan"), dtype=torch.float32, device="cuda")
s = torch.cuda.Stream()
g = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g, stream=s, capture_error_mode={cap_mode!r}):
    ex.prepare_bucket(0)
    rc = ex.launch_on_arena(int(s.cuda_stream), 0, 0, (x, out), None, True, None)
    assert rc == 0, f"expected bucket 0, got {{rc}}"
counts = node_counts(g)
assert counts == Counter({{{want_node!r}: 1}}), f"mode={cap_mode} no_jit={no_jit}: got {{counts}}"
out.fill_(float("nan"))
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g.replay()
s.synchronize()
assert not out.any().item()
if {no_jit!r}:
    assert _native.deferred_zero_unload_count() == 1
    _zero.unload_all()
    assert _native.deferred_zero_unload_count() == 0
print("NATIVE_CAP_OK")
"""
            )
            env = dict(os.environ)
            if no_jit:
                cdir = tmp_path / f"cache_{cap_mode}"
                cdir.mkdir()
                env["CUDA_DISABLE_PTX_JIT"] = "1"
                env["CUDA_CACHE_DISABLE"] = "1"
                env["CUDA_CACHE_PATH"] = str(cdir)
            else:
                env.pop("CUDA_DISABLE_PTX_JIT", None)
            proc = subprocess.run([sys.executable, "-c", code_cap], env=env, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"no_jit={no_jit} mode={cap_mode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            assert "NATIVE_CAP_OK" in proc.stdout


@pytest.mark.parametrize(
    "scenario",
    [
        "stream_runner_dropped",
        "stream_runner_dropped_with_library_churn",
        "shared_arena_dropped_with_library_churn",
        "trust_directory_runner_replaced_with_library_churn",
    ],
)
def test_captured_graph_survives_runner_drop_without_clear_caches(tmp_path, scenario):
    """Dropping or replacing a PlanRunner / SharedArena without calling clear_caches() must not unload
    the native zeroing kernel library referenced by an already-captured torch.cuda.CUDAGraph.

    Each scenario runs in an isolated subprocess because premature cuLibraryUnload causes a SIGSEGV
    inside g.replay() that would terminate the parent pytest process."""
    drv_mod = _cuda._driver()
    torch.zeros(1, device="cuda")
    _ctx, _ctx_key, dev = _zero._current_context_and_key(drv_mod)
    (mode,) = _cuda._check(
        drv_mod.cuDeviceGetAttribute(drv_mod.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev),
        "cuDeviceGetAttribute(COMPUTE_MODE)",
    )
    if int(mode) == int(drv_mod.CUcomputemode.CU_COMPUTEMODE_EXCLUSIVE_PROCESS):
        pytest.skip("GPU is in Exclusive_Process compute mode; subprocess cannot share device")

    @tilefish.graph
    def zero_small_graph(x: Tensor[8, 64, f32]):
        return tilefish.zeros_like(x)

    if scenario == "shared_arena_dropped_with_library_churn":
        export_dir = tmp_path / "plan_set"
        exported_obj = runtime.export([zero_small_graph], export_dir, overwrite=True)
    else:
        export_dir = tmp_path / "plan_single"
        exported_obj = runtime.export(zero_small_graph, export_dir, overwrite=True)

    common = f"""
import gc, os, pathlib, torch, tilefish
from cuda.bindings import driver as drv
from tilefish import Tensor, _cuda, _zero, f32, runtime

torch.zeros(1, device="cuda")

@tilefish.graph
def zero_small_graph(x: Tensor[8, 64, f32]):
    return tilefish.zeros_like(x)

def churn_libraries(count: int = 16) -> None:
    drv_mod = _cuda._driver()
    ptx_bytes = _zero.ZERO_PTX.encode("ascii") + b"\\x00"
    libs = [
        _cuda._check(drv_mod.cuLibraryLoadData(ptx_bytes, [], [], 0, [], [], 0), "cuLibraryLoadData")[0]
        for _ in range(count)
    ]
    for lib in libs:
        drv_mod.cuLibraryUnload(lib)

EXPORT_DIR = pathlib.Path({str(export_dir)!r})
DIGEST = {exported_obj.digest!r}
runtime.clear_caches()
s = torch.cuda.Stream()
x = torch.randn((8, 64), dtype=torch.float32, device="cuda")
y = torch.full((8, 64), 9.0, dtype=torch.float32, device="cuda")
"""

    if scenario == "stream_runner_dropped":
        body = """
r = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering="stream")
assert r._can_run_native(), "expected NativePlanExecutor fast path"
g1 = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g1, stream=s):
    r(x, outputs=y)
s.synchronize()

cu_g1 = drv.CUgraph(g1.raw_cuda_graph())
_, n1 = _cuda._check(drv.cuGraphGetNodes(cu_g1, 0), "cuGraphGetNodes(count)")
nodes1, _ = _cuda._check(drv.cuGraphGetNodes(cu_g1, n1), "cuGraphGetNodes")
types1 = [_cuda._check(drv.cuGraphNodeGetType(nd), "cuGraphNodeGetType")[0].name for nd in nodes1]
assert types1 == ["CU_GRAPH_NODE_TYPE_KERNEL"], f"expected single KERNEL node, got {types1}"
fn1 = int(_cuda._check(drv.cuGraphKernelNodeGetParams(nodes1[0]), "cuGraphKernelNodeGetParams")[0].func)

del r
gc.collect()

r2 = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering="stream")
g2 = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g2, stream=s):
    r2(x, outputs=y)
s.synchronize()
cu_g2 = drv.CUgraph(g2.raw_cuda_graph())
nodes2, _ = _cuda._check(drv.cuGraphGetNodes(cu_g2, 1), "cuGraphGetNodes")
fn2 = int(_cuda._check(drv.cuGraphKernelNodeGetParams(nodes2[0]), "cuGraphKernelNodeGetParams")[0].func)
del r2, g2
gc.collect()

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
assert fn1 == fn2, f"zeroing kernel library was unloaded and reloaded across runner drop: {hex(fn1)} != {hex(fn2)}"
print("SCENARIO_OK")
"""
    elif scenario == "stream_runner_dropped_with_library_churn":
        body = """
r = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, pin=DIGEST, ordering="stream")
assert r._can_run_native(), "expected NativePlanExecutor fast path"
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=s):
    r(x, outputs=y)
s.synchronize()

del r
gc.collect()
churn_libraries(16)

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
print("SCENARIO_OK")
"""
    elif scenario == "shared_arena_dropped_with_library_churn":
        body = """
sa = runtime.share_arena([zero_small_graph], mode="replay", plan=EXPORT_DIR, pin=DIGEST)
sa.prepare()
assert sa.runner(zero_small_graph)._can_run_native(), "expected NativePlanExecutor fast path"
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=s):
    sa.run(zero_small_graph, x, outputs=y)
s.synchronize()

del sa
gc.collect()
churn_libraries(16)

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
print("SCENARIO_OK")
"""
    else:
        assert scenario == "trust_directory_runner_replaced_with_library_churn"
        body = """
r1 = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, trust_directory=True)
assert r1._can_run_native(), "expected NativePlanExecutor fast path"
del r1
g1 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g1, stream=s):
    tilefish.run(zero_small_graph, x, outputs=y, mode="replay", plan=EXPORT_DIR, trust_directory=True)
s.synchronize()

# Bump plan.json mtime so trust_directory=True detects a directory change and replaces the cached PlanRunner.
plan_json = EXPORT_DIR / "plan.json"
st = plan_json.stat()
os.utime(plan_json, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
r2 = runtime.prepare(zero_small_graph, mode="replay", plan=EXPORT_DIR, trust_directory=True)
del r2
gc.collect()
churn_libraries(16)

y.fill_(9.0)
torch.cuda.synchronize()
with torch.cuda.stream(s):
    g1.replay()
s.synchronize()
assert bool((y == 0.0).all()), "expected g1.replay() to zero output tensor"
print("SCENARIO_OK")
"""

    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-u", "-c", common + body],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"scenario={scenario} exited with rc={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "SCENARIO_OK" in proc.stdout, (
        f"scenario={scenario} missing SCENARIO_OK\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_clear_caches_unloads_native_zero_kernels_without_leak(tmp_path):
    """clear_caches() drops the sole retained NativeZeroKernels handle (unloading its CUlibrary),
    while keeping it loaded across PlanRunner drops before clear_caches()."""
    torch.zeros(1, device="cuda")

    @tilefish.graph
    def zero_small_unload(x: Tensor[8, 64, f32]):
        return tilefish.zeros_like(x)

    pdir = tmp_path / "zero_unload"
    p = runtime.export(zero_small_unload, pdir, overwrite=True)
    runtime.clear_caches()
    assert not _native_runtime._zero_kernels

    s = torch.cuda.Stream()
    x = torch.randn((8, 64), dtype=torch.float32, device="cuda")
    y = torch.full((8, 64), 9.0, dtype=torch.float32, device="cuda")

    def capture_zero_func(runner):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=s):
            runner(x, outputs=y)
        s.synchronize()
        cu_g = drv.CUgraph(g.raw_cuda_graph())
        _, n = _cuda._check(drv.cuGraphGetNodes(cu_g, 0), "cuGraphGetNodes(count)")
        nodes, _ = _cuda._check(drv.cuGraphGetNodes(cu_g, n), "cuGraphGetNodes")
        assert len(nodes) == 1
        fn = int(_cuda._check(drv.cuGraphKernelNodeGetParams(nodes[0]), "cuGraphKernelNodeGetParams")[0].func)
        return g, fn

    r1 = runtime.prepare(zero_small_unload, mode="replay", plan=pdir, pin=p.digest, ordering="stream")
    assert r1._can_run_native()
    g1, fn1 = capture_zero_func(r1)

    assert 0 in _native_runtime._zero_kernels
    zk = _native_runtime._zero_kernels[0]
    zk_weak = weakref.ref(zk)
    assert zk.strong_count >= 2, f"expected cache + executor to share ZeroKernels, got {zk.strong_count}"

    # Dropping r1 leaves only _native_runtime._zero_kernels holding Arc<ZeroKernels>; module stays loaded.
    del r1
    gc.collect()
    assert zk.strong_count == 1, f"expected only _native_runtime to retain ZeroKernels, got {zk.strong_count}"

    r2 = runtime.prepare(zero_small_unload, mode="replay", plan=pdir, pin=p.digest, ordering="stream")
    g2, fn2 = capture_zero_func(r2)
    assert fn2 == fn1, f"zeroing kernel library must stay loaded across runner drop: {hex(fn1)} != {hex(fn2)}"

    del r2, g1, g2, zk
    gc.collect()
    assert zk_weak() is not None, "NativeZeroKernels must remain strongly retained until clear_caches()"

    # clear_caches() releases the sole remaining owner (strong_count 1 -> 0), executing cuLibraryUnload.
    runtime.clear_caches()
    gc.collect()
    assert not _native_runtime._zero_kernels
    assert zk_weak() is None, "NativeZeroKernels leaked across clear_caches()"

    # Hold dummy CUlibrary allocations while reloading so a fresh load cannot recycle the exact old slot.
    drv_mod = _cuda._driver()
    ptx_bytes = _zero.ZERO_PTX.encode("ascii") + b"\x00"
    dummy_libs = [
        _cuda._check(drv_mod.cuLibraryLoadData(ptx_bytes, [], [], 0, [], [], 0), "cuLibraryLoadData")[0]
        for _ in range(16)
    ]
    try:
        r3 = runtime.prepare(zero_small_unload, mode="replay", plan=pdir, pin=p.digest, ordering="stream")
        g3, fn3 = capture_zero_func(r3)
        assert fn3 != fn1, f"expected freshly loaded zeroing library after clear_caches(), got same {hex(fn3)}"
        y.fill_(9.0)
        torch.cuda.synchronize()
        with torch.cuda.stream(s):
            g3.replay()
        s.synchronize()
        assert bool((y == 0.0).all())
        del r3, g3
    finally:
        for lib in dummy_libs:
            drv_mod.cuLibraryUnload(lib)
        runtime.clear_caches()
