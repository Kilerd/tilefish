"""GPU end-to-end tests for programmatic dependent launch (``launch_pdl=True`` on ``sm_90+``).

Verifies:
* Triton, prebuilt PTX, cluster + PDL, and CuTe DSL externs emit ``CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`` edges during stream capture in both
  Python ``jit`` and Rust-backed ``replay``, as well as after non-tilefish kernels (``torch.add``) and inside ``tilefish.capture`` plans.
* Outputs with ``launch_pdl=True`` and ``launch_pdl=False`` are bit-for-bit identical.
* Real hardware overlap and memory visibility: a delayed producer (``nanosleep``) firing ``griddepcontrol.launch_dependents`` overlaps with a
  ``launch_pdl=True`` consumer calling ``griddepcontrol.wait`` (``cons_start < prod_end``) while reading exact data, and a consumer with
  ``launch_pdl=True`` + ``griddepcontrol.wait`` degrades safely after a plain producer without ``launch_dependents``.

No ``from __future__ import annotations`` here: tilefish evaluates annotations at declaration.
"""

import importlib
import importlib.util
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
drv = pytest.importorskip("cuda.bindings.driver")

if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9:  # pragma: no cover - PDL needs sm_90+
    pytest.skip("programmatic dependent launch requires sm_90 or newer", allow_module_level=True)

import triton.language as tl  # noqa: E402

import launch_kernels as lk  # noqa: E402
from gpu_util import randn, same_bytes  # noqa: E402

import tilefish  # noqa: E402
from tilefish import Dim, Out, Tensor, TilefishBuildError, TilefishDeclarationError, const, f32, runtime  # noqa: E402
from tilefish import _cuda  # noqa: E402

F32 = torch.float32
CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
ARCH = f"sm_{CAP[0] * 10 + CAP[1]}"

N = Dim("N")


def _check(res, what):
    return _cuda._check(res, what)


def _capture_graph_edges(stream, fn):
    """Capture ``fn()`` on ``stream`` (a ``torch.cuda.Stream``) and return ``[(from_port, to_port, edge_type), ...]``."""
    s = drv.CUstream(stream.cuda_stream)
    _check(drv.cuStreamBeginCapture(s, drv.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture")
    try:
        with torch.cuda.stream(stream):
            fn()
    finally:
        (graph,) = _check(drv.cuStreamEndCapture(s), "cuStreamEndCapture")
    try:
        get_edges = getattr(drv, "cuGraphGetEdges_v2", None) or drv.cuGraphGetEdges
        _, _, _, count = _check(get_edges(graph, 0), "cuGraphGetEdges")
        if not count:
            return []
        froms, tos, edge_data, count = _check(get_edges(graph, count), "cuGraphGetEdges")
        return [(int(d.from_port), int(d.to_port), int(d.type)) for d in list(edge_data)[:count]]
    finally:
        drv.cuGraphDestroy(graph)


@triton.jit
def _plain_scale_k(x, y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x + offs, mask=m)
    tl.store(y + offs, v * 2.0 + 1.0, mask=m)


@tilefish.extern(
    triton=_plain_scale_k, num_warps=4, launch_pdl=False, grid=lambda N, BLOCK: (tilefish.cdiv(N, BLOCK),),
    reference=lambda x: x * 2 + 1,
)  # fmt: skip
def plain_scale(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N, BLOCK: const = 1024): ...


# -- Triton & Cluster PDL (jit, replay, torch.add predecessor, tilefish.capture plan) ----------------------------------------------------


def test_triton_and_cluster_pdl_edges_and_byte_identity(tmp_path):
    manifest = runtime.export([plain_scale, lk.pdl_scale, lk.cluster_pdl_scale], tmp_path)
    doc = json.loads((tmp_path / "manifest.json").read_text())
    by_stem = {e["stem"]: e for e in doc["kernels"]}
    assert by_stem["plain_scale"]["launch"]["launch_pdl"] is False
    assert "launch_pdl" not in by_stem["plain_scale"]["options"]
    assert by_stem["pdl_scale"]["launch"]["launch_pdl"] is True
    assert by_stem["pdl_scale"]["options"]["launch_pdl"] is True
    assert by_stem["cluster_pdl_scale"]["launch"]["launch_pdl"] is True
    assert by_stem["cluster_pdl_scale"]["launch"]["num_ctas"] == 2

    x = randn((16384,), F32, seed=7)
    y_plain_jit = tilefish.run(plain_scale, x)
    y_pdl_jit = tilefish.run(lk.pdl_scale, x)
    y_pdl_replay = tilefish.run(lk.pdl_scale, x, mode="replay", manifest=tmp_path, pin=manifest.digest)
    y_cluster_jit = tilefish.run(lk.cluster_pdl_scale, x)
    y_cluster_replay = tilefish.run(lk.cluster_pdl_scale, x, mode="replay", manifest=tmp_path, pin=manifest.digest)

    assert same_bytes(y_plain_jit, y_pdl_jit)
    assert same_bytes(y_plain_jit, y_pdl_replay)
    assert same_bytes(y_plain_jit, y_cluster_jit)
    assert same_bytes(y_plain_jit, y_cluster_replay)

    # Pre-warm before stream capture
    stream = torch.cuda.Stream()
    mid = torch.empty_like(x)
    out = torch.empty_like(x)
    with torch.cuda.stream(stream):
        tilefish.run(plain_scale, x, outputs=(mid,))
        tilefish.run(lk.pdl_scale, mid, outputs=(out,))
        tilefish.run(lk.pdl_scale, mid, outputs=(out,), mode="replay", manifest=tmp_path, pin=manifest.digest)
        tilefish.run(lk.cluster_pdl_scale, mid, outputs=(out,))
        tilefish.run(lk.cluster_pdl_scale, mid, outputs=(out,), mode="replay", manifest=tmp_path, pin=manifest.digest)
    stream.synchronize()

    prog_edge = (
        int(drv.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC),
        int(drv.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT),
        int(drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC),
    )
    default_edge = (0, 0, 0)

    # plain -> plain: DEFAULT edge
    edges_off = _capture_graph_edges(stream, lambda: (
        tilefish.run(plain_scale, x, outputs=(mid,)),
        tilefish.run(plain_scale, mid, outputs=(out,)),
    ))
    assert edges_off == [default_edge]

    # plain -> pdl (jit & replay): PROGRAMMATIC edge
    for kw in ({}, {"mode": "replay", "manifest": tmp_path, "pin": manifest.digest}):
        edges_on = _capture_graph_edges(stream, lambda kw=kw: (
            tilefish.run(plain_scale, x, outputs=(mid,), **kw),
            tilefish.run(lk.pdl_scale, mid, outputs=(out,), **kw),
        ))
        assert edges_on == [prog_edge], f"pdl_scale ({kw}): {edges_on}"

        edges_cluster = _capture_graph_edges(stream, lambda kw=kw: (
            tilefish.run(plain_scale, x, outputs=(mid,), **kw),
            tilefish.run(lk.cluster_pdl_scale, mid, outputs=(out,), **kw),
        ))
        assert edges_cluster == [prog_edge], f"cluster_pdl_scale ({kw}): {edges_cluster}"

        # non-tilefish upstream (torch.add) -> tilefish PDL: PROGRAMMATIC edge
        edges_torch = _capture_graph_edges(stream, lambda kw=kw: (
            torch.add(x, 1.0, out=mid),
            tilefish.run(lk.pdl_scale, mid, outputs=(out,), **kw),
        ))
        assert edges_torch == [prog_edge], f"torch.add -> pdl_scale ({kw}): {edges_torch}"


def test_pdl_two_step_plan_and_tilefish_capture(tmp_path):
    plan_dir = tmp_path / "pdl_plan"
    plan_res = runtime.export(lk.pdl_plan, plan_dir)
    x = randn((1000,), F32, seed=11)
    want = (x * 2.0 + 1.0) * 2.0 + 1.0
    jit = tilefish.run(lk.pdl_plan, x)
    replay = tilefish.run(lk.pdl_plan, x, mode="replay", plan=plan_dir, pin=plan_res.digest)
    assert same_bytes(jit, want) and same_bytes(replay, want)

    out = torch.empty_like(want)
    cap = tilefish.capture(lk.pdl_plan, x, mode="replay", plan=plan_dir, pin=plan_res.digest, outputs=out)
    cap.replay()
    torch.cuda.synchronize()
    assert same_bytes(out, want)

    # Capturing the 2-step plan into a CUDA graph preserves the internal PROGRAMMATIC edge between step 0 and step 1.
    runtime.prepare(lk.pdl_plan, mode="replay", plan=plan_dir, pin=plan_res.digest)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        tilefish.run(lk.pdl_plan, x, mode="replay", plan=plan_dir, pin=plan_res.digest, outputs=out)
    stream.synchronize()
    edges = _capture_graph_edges(
        stream, lambda: tilefish.run(lk.pdl_plan, x, mode="replay", plan=plan_dir, pin=plan_res.digest, outputs=out)
    )
    prog_edge = (
        int(drv.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC),
        int(drv.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT),
        int(drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC),
    )
    assert prog_edge in edges, f"expected PROGRAMMATIC edge inside 2-step pdl_plan, got {edges}"


# -- Prebuilt PTX PDL (jit and replay) ---------------------------------------------------------------------------------------------------


PTX_SCALE_PDL = """\
.version 8.0
.target sm_90
.address_size 64

.visible .entry pdl_scale_ptx(
    .param .u64 x_ptr,
    .param .u64 y_ptr,
    .param .u32 n_elem
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [y_ptr];
    ld.param.u32 %r1, [n_elem];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra DONE;

    mul.wide.s32 %rd3, %r5, 4;
    add.s64 %rd4, %rd1, %rd3;
    add.s64 %rd5, %rd2, %rd3;
    griddepcontrol.wait;
    ld.global.f32 %f1, [%rd4];
    fma.rn.f32 %f2, %f1, 0f40000000, 0f3f800000;
    st.global.f32 [%rd5], %f2;
    griddepcontrol.launch_dependents;
DONE:
    ret;
}
"""


def test_prebuilt_ptx_pdl_edges_and_byte_identity(tmp_path):
    ptx_path = tmp_path / "pdl_scale.ptx"
    ptx_path.write_text(PTX_SCALE_PDL)

    @tilefish.extern(ptx=ptx_path, symbol="pdl_scale_ptx", block=(256,), launch_pdl=False, grid=lambda N: (tilefish.cdiv(N, 256),))
    def ptx_off(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    @tilefish.extern(ptx=ptx_path, symbol="pdl_scale_ptx", block=(256,), launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
    def ptx_on(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    manifest = runtime.export([ptx_off, ptx_on], tmp_path / "m")
    x = randn((4096,), F32, seed=19)
    y_off = tilefish.run(ptx_off, x)
    y_on_jit = tilefish.run(ptx_on, x)
    y_on_rep = tilefish.run(ptx_on, x, mode="replay", manifest=tmp_path / "m", pin=manifest.digest)
    assert same_bytes(y_off, x * 2.0 + 1.0)
    assert same_bytes(y_off, y_on_jit)
    assert same_bytes(y_off, y_on_rep)

    stream = torch.cuda.Stream()
    mid = torch.empty_like(x)
    out = torch.empty_like(x)
    with torch.cuda.stream(stream):
        tilefish.run(ptx_off, x, outputs=(mid,))
        tilefish.run(ptx_on, mid, outputs=(out,))
        tilefish.run(ptx_on, mid, outputs=(out,), mode="replay", manifest=tmp_path / "m", pin=manifest.digest)
    stream.synchronize()

    prog_edge = (1, 0, 1)
    for kw in ({}, {"mode": "replay", "manifest": tmp_path / "m", "pin": manifest.digest}):
        edges = _capture_graph_edges(stream, lambda kw=kw: (
            tilefish.run(ptx_off, x, outputs=(mid,), **kw),
            tilefish.run(ptx_on, mid, outputs=(out,), **kw),
        ))
        assert edges == [prog_edge], f"ptx_on ({kw}): {edges}"


# -- Hardware overlap and visibility (delayed producer + gdc_wait consumer) --------------------------------------------------------------


PTX_DELAYED_PRODUCER = """\
.version 8.0
.target sm_90
.address_size 64

.visible .entry delayed_producer_pdl(
    .param .u64 buf_ptr,
    .param .u64 ts_ptr
)
{
    .reg .b64 %rd<5>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [buf_ptr];
    ld.param.u64 %rd2, [ts_ptr];
    mov.u64 %rd3, %globaltimer;
    st.global.u64 [%rd2], %rd3;
    griddepcontrol.launch_dependents;
    nanosleep.u32 1000000;
    nanosleep.u32 1000000;
    nanosleep.u32 1000000;
    nanosleep.u32 1000000;
    nanosleep.u32 1000000;
    mov.f32 %f1, 0f42280000;
    st.global.f32 [%rd1], %f1;
    mov.u64 %rd4, %globaltimer;
    st.global.u64 [%rd2+8], %rd4;
    ret;
}

.visible .entry delayed_producer_plain(
    .param .u64 buf_ptr,
    .param .u64 ts_ptr
)
{
    .reg .b64 %rd<5>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [buf_ptr];
    ld.param.u64 %rd2, [ts_ptr];
    mov.u64 %rd3, %globaltimer;
    st.global.u64 [%rd2], %rd3;
    nanosleep.u32 250000;
    mov.f32 %f1, 0f42280000;
    st.global.f32 [%rd1], %f1;
    mov.u64 %rd4, %globaltimer;
    st.global.u64 [%rd2+8], %rd4;
    ret;
}

.visible .entry wait_consumer(
    .param .u64 buf_ptr,
    .param .u64 out_ptr,
    .param .u64 ts_ptr
)
{
    .reg .b64 %rd<6>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [buf_ptr];
    ld.param.u64 %rd2, [out_ptr];
    ld.param.u64 %rd3, [ts_ptr];
    mov.u64 %rd4, %globaltimer;
    st.global.u64 [%rd3], %rd4;
    griddepcontrol.wait;
    ld.global.f32 %f1, [%rd1];
    st.global.f32 [%rd2], %f1;
    mov.u64 %rd5, %globaltimer;
    st.global.u64 [%rd3+8], %rd5;
    ret;
}
"""


def test_pdl_hardware_overlap_and_safe_degradation(tmp_path):
    ptx_path = tmp_path / "overlap.ptx"
    ptx_path.write_text(PTX_DELAYED_PRODUCER)

    @tilefish.extern(ptx=ptx_path, symbol="delayed_producer_pdl", block=(1,), grid=(1,))
    def prod_pdl(buf: Out[Tensor[1, f32]], ts: Out[Tensor[2, tilefish.i64]]): ...

    @tilefish.extern(ptx=ptx_path, symbol="delayed_producer_plain", block=(1,), grid=(1,))
    def prod_plain(buf: Out[Tensor[1, f32]], ts: Out[Tensor[2, tilefish.i64]]): ...

    @tilefish.extern(ptx=ptx_path, symbol="wait_consumer", block=(1,), launch_pdl=True, grid=(1,))
    def cons_wait(buf: Tensor[1, f32], out: Out[Tensor[1, f32]], ts: Out[Tensor[2, tilefish.i64]]): ...

    m_dir = tmp_path / "overlap_m"
    manifest = runtime.export([prod_pdl, prod_plain, cons_wait], m_dir)

    buf = torch.zeros(1, dtype=F32, device="cuda")
    out = torch.zeros(1, dtype=F32, device="cuda")
    ts_p = torch.zeros(2, dtype=torch.int64, device="cuda")
    ts_c = torch.zeros(2, dtype=torch.int64, device="cuda")

    # 1. Early launch_dependents + launch_pdl=True + griddepcontrol.wait: real hardware overlap AND exact value 42.0
    for mode_kw in ({}, {"mode": "replay", "manifest": m_dir, "pin": manifest.digest}):
        # Warm up compilation/loading before measuring eager overlap so host compile time does not sit between the two launches.
        tilefish.run(prod_pdl, outputs=(buf, ts_p), **mode_kw)
        tilefish.run(cons_wait, buf, outputs=(out, ts_c), **mode_kw)
        torch.cuda.synchronize()

        overlaps = 0
        for _ in range(4):
            buf.zero_()
            out.zero_()
            tilefish.run(prod_pdl, outputs=(buf, ts_p), **mode_kw)
            tilefish.run(cons_wait, buf, outputs=(out, ts_c), **mode_kw)
            torch.cuda.synchronize()
            assert float(out.item()) == 42.0
            prod_end = int(ts_p[1].item())
            cons_start = int(ts_c[0].item())
            if cons_start < prod_end:
                overlaps += 1
        assert overlaps >= 2, f"expected hardware overlap (cons_start < prod_end) in eager ({mode_kw}), got {overlaps}/4"

    # Also verify overlap inside a captured CUDA graph
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        tilefish.run(prod_pdl, outputs=(buf, ts_p), mode="replay", manifest=m_dir, pin=manifest.digest)
        tilefish.run(cons_wait, buf, outputs=(out, ts_c), mode="replay", manifest=m_dir, pin=manifest.digest)
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        tilefish.run(prod_pdl, outputs=(buf, ts_p), mode="replay", manifest=m_dir, pin=manifest.digest)
        tilefish.run(cons_wait, buf, outputs=(out, ts_c), mode="replay", manifest=m_dir, pin=manifest.digest)
    graph_overlaps = 0
    for _ in range(4):
        buf.zero_()
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert float(out.item()) == 42.0
        if int(ts_c[0].item()) < int(ts_p[1].item()):
            graph_overlaps += 1
    assert graph_overlaps >= 2, f"expected hardware overlap in CUDA graph, got {graph_overlaps}/4"

    # 2. Plain producer (no launch_dependents) + launch_pdl=True consumer with gdc_wait: safe degradation
    for _ in range(4):
        buf.zero_()
        out.zero_()
        tilefish.run(prod_plain, outputs=(buf, ts_p), mode="replay", manifest=m_dir, pin=manifest.digest)
        tilefish.run(cons_wait, buf, outputs=(out, ts_c), mode="replay", manifest=m_dir, pin=manifest.digest)
        torch.cuda.synchronize()
        assert float(out.item()) == 42.0


# -- CuTe DSL PDL detection and execution ------------------------------------------------------------------------------------------------


CUTE_PDL_MODULE = """\
import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda


@cute.kernel
def scale_kernel(x: cute.Tensor, y: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    idx = bidx * bdim + tidx
    cute.arch.griddepcontrol_wait()
    if idx < x.shape[0]:
        y[idx] = x[idx] * 2.0 + 1.0
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def launch_no_pdl(x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
    scale_kernel(x, y).launch(grid=[x.shape[0] // 128, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=False)


@cute.jit
def launch_with_pdl(x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
    scale_kernel(x, y).launch(grid=[x.shape[0] // 128, 1, 1], block=[128, 1, 1], stream=stream, use_pdl=True)
"""


def test_cute_dsl_pdl_detection_edges_and_replay(tmp_path, monkeypatch):
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("nvidia-cutlass-dsl not installed")

    mod_path = tmp_path / "cute_pdl_fixture.py"
    mod_path.write_text(CUTE_PDL_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("cute_pdl_fixture")
    try:
        @tilefish.extern(cute=mod.launch_no_pdl)
        def cute_off(x: Tensor[1024, f32], y: Out[Tensor[1024, f32]]): ...

        @tilefish.extern(cute=mod.launch_with_pdl)
        def cute_on(x: Tensor[1024, f32], y: Out[Tensor[1024, f32]]): ...

        out_dir = tmp_path / "cute_m"
        manifest = runtime.export([cute_off, cute_on], out_dir)
        doc = json.loads((out_dir / "manifest.json").read_text())
        by_stem = {e["stem"]: e for e in doc["kernels"]}
        assert by_stem["cute_off"]["launch"]["launch_pdl"] is False
        assert by_stem["cute_on"]["launch"]["launch_pdl"] is True

        x = randn((1024,), F32, seed=23)
        want = x * 2.0 + 1.0
        y_off = tilefish.run(cute_off, x)
        y_on_jit = tilefish.run(cute_on, x)
        y_on_rep = tilefish.run(cute_on, x, mode="replay", manifest=out_dir, pin=manifest.digest)
        assert same_bytes(y_off, want)
        assert same_bytes(y_on_jit, want)
        assert same_bytes(y_on_rep, want)

        stream = torch.cuda.Stream()
        mid = torch.empty_like(x)
        out = torch.empty_like(x)
        with torch.cuda.stream(stream):
            torch.add(x, 1.0, out=mid)
            tilefish.run(cute_off, mid, outputs=(out,), mode="replay", manifest=out_dir, pin=manifest.digest)
            tilefish.run(cute_on, mid, outputs=(out,), mode="replay", manifest=out_dir, pin=manifest.digest)
        stream.synchronize()

        edges_off = _capture_graph_edges(stream, lambda: (
            torch.add(x, 1.0, out=mid),
            tilefish.run(cute_off, mid, outputs=(out,), mode="replay", manifest=out_dir, pin=manifest.digest),
        ))
        edges_on = _capture_graph_edges(stream, lambda: (
            torch.add(x, 1.0, out=mid),
            tilefish.run(cute_on, mid, outputs=(out,), mode="replay", manifest=out_dir, pin=manifest.digest),
        ))
        assert edges_off == [(0, 0, 0)]
        assert edges_on == [(1, 0, 1)]
    finally:
        sys.modules.pop("cute_pdl_fixture", None)


def test_cute_pdl_sentinel_survives_context_recreation():
    """Destroying and recreating a CUDA context gives a new ``cuCtxGetId`` and loads a live sentinel handle."""
    from tilefish import _cute

    # Ensure primary context is initialized first so CUDA device 0 is ready.
    _ = torch.zeros(1, device="cuda")
    (orig_ctx,) = _check(drv.cuCtxGetCurrent(), "cuCtxGetCurrent")
    (dev,) = _check(drv.cuDeviceGet(0), "cuDeviceGet")

    def _create_ctx():
        # cuda-python 13 uses cuCtxCreate(CUctxCreateParams(), flags, dev); 12.x uses cuCtxCreate(flags, dev).
        params_cls = getattr(drv, "CUctxCreateParams", None)
        if params_cls is not None:
            try:
                return _check(drv.cuCtxCreate(params_cls(), 0, dev), "cuCtxCreate")[0]
            except TypeError:
                pass
        return _check(drv.cuCtxCreate(0, dev), "cuCtxCreate")[0]

    ctx1 = _create_ctx()
    ctx2 = None
    stream2 = None
    try:
        (id1,) = _check(drv.cuCtxGetId(ctx1), "cuCtxGetId")
        fn1 = _cute._sentinel_function(drv, "ctx_recreate_1")
        assert (int(ctx1), int(id1)) in _cute._sentinels
        _check(drv.cuCtxPopCurrent(), "cuCtxPopCurrent")
        _check(drv.cuCtxDestroy(ctx1), "cuCtxDestroy")
        ctx1 = None

        ctx2 = _create_ctx()
        (id2,) = _check(drv.cuCtxGetId(ctx2), "cuCtxGetId")
        assert int(id2) != int(id1)
        fn2 = _cute._sentinel_function(drv, "ctx_recreate_2")
        assert (int(ctx2), int(id2)) in _cute._sentinels
        assert int(fn2) != 0

        # Prove the sentinel handle for ctx2 is live by capturing a 1-node launch on a stream in ctx2.
        (stream2,) = _check(drv.cuStreamCreate(0), "cuStreamCreate")
        _check(drv.cuStreamBeginCapture(stream2, drv.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED), "cuStreamBeginCapture")
        _check(drv.cuLaunchKernel(fn2, 1, 1, 1, 1, 1, 1, 0, stream2, 0, 0), "cuLaunchKernel(_tf_pdl_sentinel)")
        (graph,) = _check(drv.cuStreamEndCapture(stream2), "cuStreamEndCapture")
        try:
            _, count = _check(drv.cuGraphGetNodes(graph, 0), "cuGraphGetNodes")
            assert count == 1
        finally:
            drv.cuGraphDestroy(graph)
        # Keep fn1 referenced to verify it was cached distinctly from fn2.
        assert int(fn1) != 0
    finally:
        if stream2 is not None:
            drv.cuStreamDestroy(stream2)
        if ctx2 is not None:
            drv.cuCtxPopCurrent()
            drv.cuCtxDestroy(ctx2)
        if ctx1 is not None:
            drv.cuCtxPopCurrent()
            drv.cuCtxDestroy(ctx1)
        _check(drv.cuCtxSetCurrent(orig_ctx), "cuCtxSetCurrent")


def test_cute_capture_launch_exception_destroys_graph_on_gpu(monkeypatch):
    """When ``run()`` raises during stream capture on a real GPU, the returned graph is destroyed once and capture ends cleanly."""
    from tilefish import _cute

    destroyed = []
    real_drv = drv

    class _DrvProxy:
        def __getattr__(self, name):
            return getattr(real_drv, name)

        def cuGraphDestroy(self, graph):
            res = real_drv.cuGraphDestroy(graph)
            destroyed.append((int(graph), res[0]))
            return res

    proxy = _DrvProxy()
    monkeypatch.setattr(_cute, "_driver", lambda: proxy)

    stream = torch.cuda.Stream()
    s = real_drv.CUstream(stream.cuda_stream)

    # 1. Normal host exception during valid capture: graph destroyed once, stream left idle, clear error.
    def boom():
        raise RuntimeError("gpu host boom")

    with pytest.raises(TilefishBuildError, match=r"could not be called: RuntimeError: gpu host boom"):
        _cute.capture_launch(boom, stream.cuda_stream, "gpu_exc_op", host_ref="test:boom")

    assert len(destroyed) == 1
    assert destroyed[0][0] != 0 and destroyed[0][1] == real_drv.CUresult.CUDA_SUCCESS
    (cap_status,) = _check(real_drv.cuStreamIsCapturing(s), "cuStreamIsCapturing")
    assert cap_status == real_drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE

    # 2. Host function invalidates capture then raises: no cuGraphDestroy, original error preserved, stream left idle.
    destroyed.clear()

    def invalidate_and_boom():
        # Calling cuStreamSynchronize on the capturing stream invalidates its capture in RELAXED mode.
        real_drv.cuStreamSynchronize(s)
        raise RuntimeError("after invalidate")

    with pytest.raises(TilefishBuildError, match=r"could not be called: RuntimeError: after invalidate"):
        _cute.capture_launch(invalidate_and_boom, stream.cuda_stream, "gpu_inv_op", host_ref="test:invalidate")

    assert destroyed == []
    (cap_status,) = _check(real_drv.cuStreamIsCapturing(s), "cuStreamIsCapturing")
    assert cap_status == real_drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE


def test_cute_pdl_disable_ptx_jit_subprocess(tmp_path):
    """Under ``CUDA_DISABLE_PTX_JIT=1`` on ``sm_90+``, sentinel probing raises a clear ``TilefishBuildError`` while ``probe_pdl=False`` succeeds."""
    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("nvidia-cutlass-dsl not installed")

    mod_path = tmp_path / "cute_nojit_fixture.py"
    mod_path.write_text(CUTE_PDL_MODULE)

    script = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
import cuda.bindings.driver as cuda_driver
import torch
import tilefish
from tilefish import Out, Tensor, TilefishBuildError, f32, runtime, _cute
from tilefish.aot import compile_specs
import cute_nojit_fixture as mod

@tilefish.extern(cute=mod.launch_no_pdl)
def cute_off(x: Tensor[1024, f32], y: Out[Tensor[1024, f32]]): ...

# 1. Default sm_90+ build requires PTX sentinel -> clear actionable TilefishBuildError (not host-call error)
try:
    runtime.export([cute_off], {str(tmp_path / "out_fail")!r})
except TilefishBuildError as e:
    msg = str(e)
    assert "PTX JIT" in msg and "CUDA_DISABLE_PTX_JIT" in msg, f"unexpected error: {{msg}}"
    assert "could not be called" not in msg, f"mislabeled error: {{msg}}"
else:
    raise AssertionError("expected TilefishBuildError under CUDA_DISABLE_PTX_JIT=1 on sm_90+")

# 2. Explicit non-PDL capture path (probe_pdl=False) skips sentinel loading and succeeds with 0 PTX JIT
(spec,) = compile_specs(cute_off)
compiled, tensors, stream = _cute.compile_kernel(spec, cute_off.binary, torch.cuda.current_device())
args = _cute._host_args(cute_off.binary, tensors, spec.stem)
def call():
    compiled(*_cute._runtime_args(compiled, [*args, cuda_driver.CUstream(stream.cuda_stream)]))
cap = _cute.capture_launch(call, stream.cuda_stream, spec.stem, probe_pdl=False, host_ref=cute_off.binary.ref)
assert cap.pdl is False
assert cap.grid == (8, 1, 1) and cap.block == (128, 1, 1)
print("NOJIT_OK")
"""
    env = dict(os.environ)
    env["CUDA_DISABLE_PTX_JIT"] = "1"
    env["CUDA_CACHE_DISABLE"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "NOJIT_OK" in proc.stdout


# -- PDL + global scratch (device-side TMA descriptors) refused; non-PDL control stays clean ---------------------------------------------


@triton.jit
def _scratch_prod_k(x, y, n_rows, BM: tl.constexpr, SPIN: tl.constexpr):
    dx = tl.make_tensor_descriptor(x, shape=[n_rows, 64], strides=[64, 1], block_shape=[BM, 64])
    dy = tl.make_tensor_descriptor(y, shape=[n_rows, 64], strides=[64, 1], block_shape=[BM, 64])
    row = tl.program_id(0) * BM
    tl.extra.cuda.gdc_launch_dependents()
    t = row
    for _ in range(SPIN):
        t = tl.inline_asm_elementwise("nanosleep.u32 20000; mov.b32 $0, $1;", "=r,r", [t], dtype=tl.int32, is_pure=False, pack=1)
    dy.store([row + t * 0, 0], dx.load([row + t * 0, 0]) * 2.0)


@triton.jit
def _scratch_cons_k(x, y, n_rows, BM: tl.constexpr):
    dx = tl.make_tensor_descriptor(x, shape=[n_rows, 64], strides=[64, 1], block_shape=[BM, 64])
    dy = tl.make_tensor_descriptor(y, shape=[n_rows, 64], strides=[64, 1], block_shape=[BM, 64])
    tl.extra.cuda.gdc_wait()
    row = tl.program_id(0) * BM
    dy.store([row, 0], dx.load([row, 0]) * 3.0)


M_SCRATCH = Dim("M_scratch")
M_SCRATCH_B = Dim("M_scratch_b", buckets=[512])


@tilefish.extern(triton=_scratch_prod_k, num_warps=4, grid=lambda M_scratch, BM: (tilefish.cdiv(M_scratch, BM),), global_scratch=256)
def scratch_prod(x: Tensor[M_SCRATCH, 64, f32], y: Out[Tensor[M_SCRATCH, 64, f32]], n_rows: M_SCRATCH, BM: const = 64, SPIN: const = 100): ...


@tilefish.extern(
    triton=_scratch_cons_k, num_warps=4, grid=lambda M_scratch, BM: (tilefish.cdiv(M_scratch, BM),), global_scratch=256, launch_pdl=False
)
def scratch_cons_nopdl(x: Tensor[M_SCRATCH, 64, f32], y: Out[Tensor[M_SCRATCH, 64, f32]], n_rows: M_SCRATCH, BM: const = 64): ...


@tilefish.extern(triton=_scratch_cons_k, num_warps=4, grid=lambda M_scratch, BM: (tilefish.cdiv(M_scratch, BM),), launch_pdl=True)
def scratch_cons_implicit_pdl(x: Tensor[M_SCRATCH, 64, f32], y: Out[Tensor[M_SCRATCH, 64, f32]], n_rows: M_SCRATCH, BM: const = 64): ...


@tilefish.extern(triton=_scratch_prod_k, num_warps=4, grid=lambda M_scratch_b, BM: (tilefish.cdiv(M_scratch_b, BM),), global_scratch=256)
def scratch_prod_b(x: Tensor[M_SCRATCH_B, 64, f32], y: Out[Tensor[M_SCRATCH_B, 64, f32]], n_rows: M_SCRATCH_B, BM: const = 64, SPIN: const = 100): ...


@tilefish.extern(
    triton=_scratch_cons_k, num_warps=4, grid=lambda M_scratch_b, BM: (tilefish.cdiv(M_scratch_b, BM),), global_scratch=256, launch_pdl=False
)
def scratch_cons_nopdl_b(x: Tensor[M_SCRATCH_B, 64, f32], y: Out[Tensor[M_SCRATCH_B, 64, f32]], n_rows: M_SCRATCH_B, BM: const = 64): ...


@tilefish.graph
def scratch_chain_nopdl(x: Tensor[M_SCRATCH_B, 64, f32]):
    return scratch_cons_nopdl_b(scratch_prod_b(x))


def test_pdl_global_scratch_refused_and_non_pdl_control_clean(tmp_path):
    # 1. Explicit launch_pdl=True + global_scratch=256 is refused at declaration
    with pytest.raises(TilefishDeclarationError, match="global_scratch=256"):

        @tilefish.extern(
            triton=_scratch_cons_k, num_warps=4, grid=lambda M_scratch, BM: (tilefish.cdiv(M_scratch, BM),), global_scratch=256, launch_pdl=True
        )
        def _bad_pdl_scratch(x: Tensor[M_SCRATCH, 64, f32], y: Out[Tensor[M_SCRATCH, 64, f32]], n_rows: M_SCRATCH, BM: const = 64): ...

    # 2. Implicit global scratch (tl.make_tensor_descriptor without global_scratch=) with launch_pdl=True is refused at build
    with pytest.raises(TilefishBuildError, match="cannot be combined with launch_pdl=True"):
        runtime.export([scratch_cons_implicit_pdl], tmp_path / "m_bad")

    # 3. Control: launch_pdl=False + global_scratch=256 runs cleanly in jit, replay, and a 2-step plan (0/20 byte errors)
    m_dir = tmp_path / "m_ok"
    manifest = runtime.export([scratch_prod, scratch_cons_nopdl], m_dir)
    for kw in ({}, {"mode": "replay", "manifest": m_dir, "pin": manifest.digest}):
        for it in range(21):
            xa = randn((512, 64), F32, seed=100 + it)
            xb = randn((512, 64), F32, seed=200 + it) + 100.0
            ya = torch.zeros_like(xa)
            yb = torch.zeros_like(xb)
            torch.cuda.synchronize()
            tilefish.run(scratch_prod, xa, outputs=(ya,), **kw)
            tilefish.run(scratch_cons_nopdl, xb, outputs=(yb,), **kw)
            torch.cuda.synchronize()
            if it > 0:
                assert same_bytes(ya, xa * 2.0), f"prod corrupted at iter {it} ({kw})"
                assert same_bytes(yb, xb * 3.0), f"cons corrupted at iter {it} ({kw})"

    plan_dir = tmp_path / "plan_ok"
    plan_res = runtime.export(scratch_chain_nopdl, plan_dir)
    for kw in ({}, {"mode": "replay", "plan": plan_dir, "pin": plan_res.digest}):
        for it in range(21):
            x = randn((512, 64), F32, seed=300 + it)
            y = tilefish.run(scratch_chain_nopdl, x, **kw)
            torch.cuda.synchronize()
            if it > 0:
                assert same_bytes(y, x * 6.0), f"plan corrupted at iter {it} ({kw})"
