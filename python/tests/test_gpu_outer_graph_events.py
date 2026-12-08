"""GPU tests for ``ordering='stream'``: zero external event nodes under outer ``torch.cuda.graph`` capture.

Verifies on CUDA hardware:
1. ``cuGraphGetNodes`` + ``cuGraphNodeGetType`` confirms 0 ``WAIT_EVENT`` and 0 ``EVENT_RECORD`` nodes
   for both ``share_arena(..., ordering='stream')`` and ``prepare(..., ordering='stream')`` over 10
   consecutive plan invocations in one outer ``torch.cuda.graph``, while default ``ordering='event'``
   emits 10+10 external event nodes.
2. 100 consecutive replays of the 10-layer graph are bit-identical to ``mode='jit'``.
3. Eager single-stream ``ordering='stream'`` makes 0 ``_cuda.wait_event`` and 0 ``_cuda.record_event`` calls.
4. Switching streams or threads on an ``ordering='stream'`` arena raises ``TilefishRuntimeError`` immediately.
"""

import threading
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
cuda_drv = pytest.importorskip("cuda.bindings.driver")

import triton.language as tl  # noqa: E402

import launch_kernels as lk  # noqa: E402
import plan_model as pm  # noqa: E402
import tilefish  # noqa: E402
from tilefish import Dim, Out, Tensor, TilefishRuntimeError, _cuda, _planrun, const, f32, runtime  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

_N_PDL = Dim("N")


@triton.jit
def _plain_scale_edge_k(x, y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x + offs, mask=m)
    tl.store(y + offs, v * 2.0 + 1.0, mask=m)


@tilefish.extern(
    triton=_plain_scale_edge_k,
    num_warps=4,
    launch_pdl=False,
    grid=lambda N, BLOCK: (tilefish.cdiv(N, BLOCK),),
    reference=lambda x: x * 2 + 1,
)
def _plain_scale_edge(x: Tensor[_N_PDL, f32], y: Out[Tensor[_N_PDL, f32]], n: _N_PDL, BLOCK: const = 1024): ...


@tilefish.graph
def _plain_two_step(x: Tensor[lk.Nb, f32]):
    return _plain_scale_edge(_plain_scale_edge(x))


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def graph_node_counts(graph: torch.cuda.CUDAGraph) -> Counter:
    cu_graph = cuda_drv.CUgraph(graph.raw_cuda_graph())
    err, _, num_nodes = cuda_drv.cuGraphGetNodes(cu_graph, 0)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    err, nodes, _ = cuda_drv.cuGraphGetNodes(cu_graph, num_nodes)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    counts: Counter = Counter()
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        assert err_t == cuda_drv.CUresult.CUDA_SUCCESS
        counts[ntype.name.replace("CU_GRAPH_NODE_TYPE_", "")] += 1
    return counts


def graph_chain_with_edges(graph: torch.cuda.CUDAGraph):
    """Return linear-chain ``(node_types, edges)`` via ``cuGraphGetEdges_v2`` (or ``cuGraphGetEdges`` on cuda-python 13).

    Each edge tuple is ``(src_type, dst_type, from_port, to_port, dep_type)``.
    """
    cu_graph = cuda_drv.CUgraph(graph.raw_cuda_graph())
    err, _, num_nodes = cuda_drv.cuGraphGetNodes(cu_graph, 0)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    err, nodes, _ = cuda_drv.cuGraphGetNodes(cu_graph, num_nodes)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    node_types = {}
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        assert err_t == cuda_drv.CUresult.CUDA_SUCCESS
        node_types[int(node)] = ntype.name.replace("CU_GRAPH_NODE_TYPE_", "")

    get_edges = getattr(cuda_drv, "cuGraphGetEdges_v2", None) or cuda_drv.cuGraphGetEdges
    res0 = get_edges(cu_graph, 0)
    assert res0[0] == cuda_drv.CUresult.CUDA_SUCCESS
    assert len(res0) == 5, f"expected edge-data binding (5-tuple), got {len(res0)}"
    num_edges = int(res0[4])
    res = get_edges(cu_graph, num_edges)
    assert res[0] == cuda_drv.CUresult.CUDA_SUCCESS
    froms, tos, edge_data = list(res[1])[:num_edges], list(res[2])[:num_edges], list(res[3])[:num_edges]

    succ: dict[int, list[tuple[int, int, int, int]]] = {nid: [] for nid in node_types}
    indeg: dict[int, int] = {nid: 0 for nid in node_types}
    for f, t, d in zip(froms, tos, edge_data):
        fi, ti = int(f), int(t)
        succ[fi].append((ti, int(d.from_port), int(d.to_port), int(d.type)))
        indeg[ti] += 1

    roots = [nid for nid, deg in indeg.items() if deg == 0]
    assert len(roots) == 1, f"expected single linear chain root, got {len(roots)}"
    order: list[int] = []
    edges_ordered: list[tuple[str, str, int, int, int]] = []
    cur = roots[0]
    while True:
        order.append(cur)
        outs = succ[cur]
        if not outs:
            break
        assert len(outs) == 1, f"expected linear chain, got fan-out {len(outs)} at {node_types[cur]}"
        nxt, fp, tp, et = outs[0]
        edges_ordered.append((node_types[cur], node_types[nxt], fp, tp, et))
        cur = nxt
    assert len(order) == num_nodes
    return [node_types[nid] for nid in order], edges_ordered


@pytest.fixture(scope="module")
def exported_block(tmp_path_factory):
    d = tmp_path_factory.mktemp("block_stream_ord")
    p = runtime.export(pm.block, d)
    yield d, p
    _planrun.clear_caches()


@pytest.fixture(scope="module")
def weights():
    return pm.weights()


def test_outer_graph_has_zero_external_event_nodes_under_stream_ordering(exported_block, weights):
    directory, p = exported_block
    n_layers = 10
    m = 64
    n_t = torch.tensor(32, dtype=torch.int32, device="cuda")
    w_tuple = tuple(weights[k] for k in pm.WEIGHT_NAMES)
    xs = [pm.activations(m, seed=100 + i) for i in range(n_layers)]
    refs = [tilefish.run(pm.block, x, n_t, *w_tuple, mode="jit") for x in xs]
    torch.cuda.synchronize()

    # 1. Default ordering="event" emits 10 WAIT_EVENT + 10 EVENT_RECORD external nodes
    sa_event = runtime.share_arena([pm.block], mode="replay", plan=directory, pin=p.digest, ordering="event")
    sa_event.prepare()
    outs_event = [torch.empty_like(r) for r in refs]
    s_ev = torch.cuda.Stream()
    s_ev.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_ev):
        sa_event.run(pm.block, xs[0], n_t, *w_tuple, outputs=outs_event[0])
    s_ev.synchronize()
    g_event = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g_event, stream=s_ev):
        for x, out in zip(xs, outs_event):
            sa_event.run(pm.block, x, n_t, *w_tuple, outputs=out)
    counts_ev = graph_node_counts(g_event)
    assert counts_ev["WAIT_EVENT"] == n_layers
    assert counts_ev["EVENT_RECORD"] == n_layers

    # 2. share_arena(..., ordering="stream") emits 0 WAIT_EVENT and 0 EVENT_RECORD nodes
    sa_stream = runtime.share_arena([pm.block], mode="replay", plan=directory, pin=p.digest, ordering="stream")
    sa_stream.prepare()
    outs_sa = [torch.empty_like(r) for r in refs]
    s_st = torch.cuda.Stream()
    s_st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_st):
        sa_stream.run(pm.block, xs[0], n_t, *w_tuple, outputs=outs_sa[0])
    s_st.synchronize()
    g_sa = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g_sa, stream=s_st):
        for x, out in zip(xs, outs_sa):
            sa_stream.run(pm.block, x, n_t, *w_tuple, outputs=out)
    counts_sa = graph_node_counts(g_sa)
    assert counts_sa.get("WAIT_EVENT", 0) == 0
    assert counts_sa.get("EVENT_RECORD", 0) == 0
    assert sum(counts_sa.values()) == sum(counts_ev.values()) - 2 * n_layers

    # 3. prepare(..., ordering="stream") also emits 0 WAIT_EVENT and 0 EVENT_RECORD nodes
    runner = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest, ordering="stream")
    outs_pr = [torch.empty_like(r) for r in refs]
    s_pr = torch.cuda.Stream()
    s_pr.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_pr):
        runner(xs[0], n_t, *w_tuple, outputs=outs_pr[0])
    s_pr.synchronize()
    g_pr = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g_pr, stream=s_pr):
        for x, out in zip(xs, outs_pr):
            runner(x, n_t, *w_tuple, outputs=out)
    counts_pr = graph_node_counts(g_pr)
    assert counts_pr.get("WAIT_EVENT", 0) == 0
    assert counts_pr.get("EVENT_RECORD", 0) == 0
    assert sum(counts_pr.values()) == sum(counts_sa.values())

    # 4. 100 consecutive replays of both stream-ordered graphs are bit-identical
    for o in outs_sa + outs_pr:
        o.zero_()
    with torch.cuda.stream(s_st):
        for _ in range(100):
            g_sa.replay()
    with torch.cuda.stream(s_pr):
        for _ in range(100):
            g_pr.replay()
    s_st.synchronize()
    s_pr.synchronize()
    for i in range(n_layers):
        assert same_bytes(outs_sa[i], refs[i]), f"share_arena stream mismatch at layer {i}"
        assert same_bytes(outs_pr[i], refs[i]), f"prepare stream mismatch at layer {i}"


def test_stream_ordering_gpu_zero_eager_events_and_enforces_stream_and_thread(exported_block, weights, monkeypatch):
    directory, p = exported_block
    m = 64
    w_tuple = tuple(weights[k] for k in pm.WEIGHT_NAMES)
    x = pm.activations(m, seed=7)
    n_t = torch.tensor(19, dtype=torch.int32, device="cuda")
    ref = tilefish.run(pm.block, x, n_t, *w_tuple, mode="jit")
    torch.cuda.synchronize()

    sa = runtime.share_arena([pm.block], mode="replay", plan=directory, pin=p.digest, name="gpu_ord_check", ordering="stream")
    sa.prepare()

    events = {"wait": 0, "record": 0}
    orig_wait, orig_record = _cuda.wait_event, _cuda.record_event

    def count_wait(*a, **kw):
        events["wait"] += 1
        return orig_wait(*a, **kw)

    def count_record(*a, **kw):
        events["record"] += 1
        return orig_record(*a, **kw)

    monkeypatch.setattr(_cuda, "wait_event", count_wait)
    monkeypatch.setattr(_cuda, "record_event", count_record)

    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    out = torch.empty_like(ref)
    with torch.cuda.stream(s1):
        sa.run(pm.block, x, n_t, *w_tuple, outputs=out)
        sa.run(pm.block, x, n_t, *w_tuple, outputs=out)
    s1.synchronize()
    assert events == {"wait": 0, "record": 0}
    assert same_bytes(out, ref)

    # Cross-stream call raises immediately and leaves sentinel untouched
    sentinel = torch.full_like(ref, 1.0)
    kept = sentinel.clone()
    with torch.cuda.stream(s2):
        with pytest.raises(TilefishRuntimeError, match="bound to stream"):
            sa.run(pm.block, x, n_t, *w_tuple, outputs=sentinel)
    s2.synchronize()
    assert same_bytes(sentinel, kept)

    # Cross-thread call (even on same stream s1!) raises immediately and leaves sentinel untouched
    caught = []

    def other():
        try:
            with torch.cuda.stream(s1):
                sa.run(pm.block, x, n_t, *w_tuple, outputs=sentinel)
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    t = threading.Thread(target=other)
    t.start()
    t.join()
    s1.synchronize()
    assert len(caught) == 1 and isinstance(caught[0], TilefishRuntimeError) and "bound to thread" in str(caught[0])
    assert same_bytes(sentinel, kept)


def test_stream_ordering_clear_caches_waits_for_per_thread_default_stream(exported_block, weights):
    """Cross-thread regression test: an ``ordering='stream'`` arena bound on the per-thread default
    stream (0x2) on thread A must not be freed by ``clear_caches()`` from thread B while thread A's
    queued work is still running."""
    directory, p = exported_block
    m = 64
    w_tuple = tuple(weights[k] for k in pm.WEIGHT_NAMES)
    n_t = torch.tensor(19, dtype=torch.int32, device="cuda")
    xs = [pm.activations(m, seed=50 + i) for i in range(6)]
    refs = [tilefish.run(pm.block, x, n_t, *w_tuple, mode="jit") for x in xs]
    torch.cuda.synchronize()

    # Warm a cached pool segment so freeing the arena returns its block immediately without driver sync.
    pool_warm = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    del pool_warm

    sa = runtime.share_arena([pm.block], mode="replay", plan=directory, pin=p.digest, name="ptds_clear", ordering="stream")
    sa.prepare()
    arena = sa._runners["block"].arena_of(0)
    assert arena is not None
    nbytes, aptr = arena.nbytes, arena.ptr
    del arena

    outs = [torch.empty_like(r) for r in refs]
    queued = threading.Event()
    done = threading.Event()
    info = {}

    def thread_a():
        ptds = torch.cuda.ExternalStream(2)
        with torch.cuda.stream(ptds):
            torch.cuda._sleep(int(8e8))
            for x, out in zip(xs, outs):
                sa.run(pm.block, x, n_t, *w_tuple, outputs=out)
            a_ref = sa._runners["block"].arena_of(0)
            info["bound"] = a_ref.bound_stream if a_ref is not None else None
            ev = torch.cuda.Event()
            ev.record()
            info["ev"] = ev
            queued.set()
            done.wait()
            torch.cuda.current_stream().synchronize()

    ta = threading.Thread(target=thread_a)
    ta.start()
    queued.wait()
    assert info["bound"] == 2

    # Thread B calls `_planrun.clear_caches()` while thread A's per-thread stream still has work queued.
    _planrun.clear_caches()
    assert info["ev"].query(), "clear_caches() returned before thread A's per-thread default stream finished"

    # Allocate from the freed arena pool and write 0xAB on a non-blocking stream; thread A must not overwrite it.
    blk = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    err, h = cuda_drv.cuStreamCreate(cuda_drv.CUstream_flags.CU_STREAM_NON_BLOCKING.value)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    try:
        (err,) = cuda_drv.cuMemsetD8Async(blk.data_ptr(), 0xAB, nbytes, h)
        assert err == cuda_drv.CUresult.CUDA_SUCCESS
        (err,) = cuda_drv.cuStreamSynchronize(h)
        assert err == cuda_drv.CUresult.CUDA_SUCCESS
    finally:
        cuda_drv.cuStreamDestroy(h)

    done.set()
    ta.join()
    torch.cuda.synchronize()

    assert bool((blk == 0xAB).all()), f"freed arena address {aptr:#x} was overwritten by thread A after clear_caches()"
    for i, (out, ref) in enumerate(zip(outs, refs)):
        assert same_bytes(out, ref), f"thread A output {i} mismatched reference"


def test_stream_ordering_cross_plan_and_torch_pdl_edges(tmp_path):
    """On sm_90+, verify via ``cuGraphGetEdges_v2`` that ``ordering='stream'`` enables a
    ``CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`` edge across adjacent plan boundaries and from an
    adjacent non-tilefish kernel (``torch.mul``) into a PDL plan, whereas default ``ordering='event'``
    inserts event nodes with ``DEFAULT`` boundary edges."""
    if torch.cuda.get_device_capability()[0] < 9:  # pragma: no cover - PDL needs sm_90+
        pytest.skip("programmatic dependent launch requires sm_90 or newer")

    # Export a 2-plan set: both plans have an arena intermediate (arena_bytes > 0) and 0 memset steps;
    # `lk.pdl_plan` launches `lk.pdl_scale` (launch_pdl=True, gdc_wait() before any global memory access, no global_scratch).
    ps_dir = tmp_path / "pdl_cross_plan"
    ps = runtime.export([_plain_two_step, lk.pdl_plan], ps_dir)
    assert tilefish.plan(_plain_two_step).arena_bytes > 0
    assert tilefish.plan(lk.pdl_plan).arena_bytes > 0

    g_rng = torch.Generator(device="cuda").manual_seed(31)
    x = torch.randn((1000,), dtype=torch.float32, device="cuda", generator=g_rng)
    mid_ref = (x * 2.0 + 1.0) * 2.0 + 1.0
    out_ref = (mid_ref * 2.0 + 1.0) * 2.0 + 1.0
    torch_mul_ref = ((x * 3.0) * 2.0 + 1.0) * 2.0 + 1.0
    plan_then_torch_ref = mid_ref + 5.0

    prog_type = int(cuda_drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC)
    def_type = int(cuda_drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_DEFAULT)
    prog_port = int(cuda_drv.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC)
    def_port = int(cuda_drv.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT)

    def _capture_and_replay(stream, body, out_tensor, expected):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g, stream=stream):
            body()
        out_tensor.zero_()
        with torch.cuda.stream(stream):
            for _ in range(10):
                g.replay()
        stream.synchronize()
        assert same_bytes(out_tensor, expected)
        return graph_chain_with_edges(g)

    # 1. Cross-plan boundary: _plain_two_step -> pdl_plan on shared ordering="stream" arena
    sa_stream = runtime.share_arena(
        [_plain_two_step, lk.pdl_plan], mode="replay", plan=ps_dir, pin=ps.digest, name="pdl_st", ordering="stream"
    )
    sa_stream.prepare()
    mid = torch.empty_like(x)
    out = torch.empty_like(x)
    s_st = torch.cuda.Stream()
    s_st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_st):
        torch.mul(x, 3.0, out=mid)
        torch.add(mid, 5.0, out=out)
        sa_stream.run(_plain_two_step, x, outputs=mid)
        sa_stream.run(lk.pdl_plan, mid, outputs=out)
    s_st.synchronize()

    nodes_st, edges_st = _capture_and_replay(
        s_st,
        lambda: (sa_stream.run(_plain_two_step, x, outputs=mid), sa_stream.run(lk.pdl_plan, mid, outputs=out)),
        out,
        out_ref,
    )
    assert nodes_st == ["KERNEL", "KERNEL", "KERNEL", "KERNEL"]
    assert edges_st == [
        ("KERNEL", "KERNEL", def_port, def_port, def_type),
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),  # cross-plan boundary: _plain_two_step -> pdl_plan
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),  # intra-pdl_plan
    ]

    # 2. Same cross-plan sequence under default ordering="event": event nodes break the boundary to DEFAULT
    sa_event = runtime.share_arena(
        [_plain_two_step, lk.pdl_plan], mode="replay", plan=ps_dir, pin=ps.digest, name="pdl_ev", ordering="event"
    )
    sa_event.prepare()
    s_ev = torch.cuda.Stream()
    s_ev.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_ev):
        sa_event.run(_plain_two_step, x, outputs=mid)
        sa_event.run(lk.pdl_plan, mid, outputs=out)
    s_ev.synchronize()

    nodes_ev, edges_ev = _capture_and_replay(
        s_ev,
        lambda: (sa_event.run(_plain_two_step, x, outputs=mid), sa_event.run(lk.pdl_plan, mid, outputs=out)),
        out,
        out_ref,
    )
    assert nodes_ev == ["WAIT_EVENT", "KERNEL", "KERNEL", "EVENT_RECORD", "WAIT_EVENT", "KERNEL", "KERNEL", "EVENT_RECORD"]
    assert edges_ev == [
        ("WAIT_EVENT", "KERNEL", def_port, def_port, def_type),
        ("KERNEL", "KERNEL", def_port, def_port, def_type),
        ("KERNEL", "EVENT_RECORD", def_port, def_port, def_type),
        ("EVENT_RECORD", "WAIT_EVENT", def_port, def_port, def_type),
        ("WAIT_EVENT", "KERNEL", def_port, def_port, def_type),  # event node blocks PROGRAMMATIC across plan boundary
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),  # intra-pdl_plan only
        ("KERNEL", "EVENT_RECORD", def_port, def_port, def_type),
    ]

    # 3. Consecutive PDL plans (pdl_plan -> pdl_plan) sharing one ordering="stream" arena
    nodes_pp, edges_pp = _capture_and_replay(
        s_st,
        lambda: (sa_stream.run(lk.pdl_plan, x, outputs=mid), sa_stream.run(lk.pdl_plan, mid, outputs=out)),
        out,
        out_ref,
    )
    assert nodes_pp == ["KERNEL", "KERNEL", "KERNEL", "KERNEL"]
    assert edges_pp == [
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),  # cross-plan boundary: pdl_plan -> pdl_plan
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),
    ]

    # 4. Non-tilefish kernel (torch.mul) -> PDL plan: PROGRAMMATIC under ordering="stream", DEFAULT + event under ordering="event"
    nodes_t2p_st, edges_t2p_st = _capture_and_replay(
        s_st,
        lambda: (torch.mul(x, 3.0, out=mid), sa_stream.run(lk.pdl_plan, mid, outputs=out)),
        out,
        torch_mul_ref,
    )
    assert nodes_t2p_st == ["KERNEL", "KERNEL", "KERNEL"]
    assert edges_t2p_st == [
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),  # torch.mul -> pdl_plan
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),
    ]

    nodes_t2p_ev, edges_t2p_ev = _capture_and_replay(
        s_ev,
        lambda: (torch.mul(x, 3.0, out=mid), sa_event.run(lk.pdl_plan, mid, outputs=out)),
        out,
        torch_mul_ref,
    )
    assert nodes_t2p_ev == ["KERNEL", "WAIT_EVENT", "KERNEL", "KERNEL", "EVENT_RECORD"]
    assert edges_t2p_ev == [
        ("KERNEL", "WAIT_EVENT", def_port, def_port, def_type),
        ("WAIT_EVENT", "KERNEL", def_port, def_port, def_type),  # event node blocks PROGRAMMATIC from torch.mul
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),
        ("KERNEL", "EVENT_RECORD", def_port, def_port, def_type),
    ]

    # 5. PDL plan -> non-tilefish kernel (torch.add): direct DEFAULT kernel edge (0 events) under stream vs EVENT_RECORD under event
    nodes_p2t_st, edges_p2t_st = _capture_and_replay(
        s_st,
        lambda: (sa_stream.run(lk.pdl_plan, x, outputs=mid), torch.add(mid, 5.0, out=out)),
        out,
        plan_then_torch_ref,
    )
    assert nodes_p2t_st == ["KERNEL", "KERNEL", "KERNEL"]
    assert edges_p2t_st == [
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),
        ("KERNEL", "KERNEL", def_port, def_port, def_type),  # direct pdl_plan -> torch.add, 0 event nodes
    ]

    nodes_p2t_ev, edges_p2t_ev = _capture_and_replay(
        s_ev,
        lambda: (sa_event.run(lk.pdl_plan, x, outputs=mid), torch.add(mid, 5.0, out=out)),
        out,
        plan_then_torch_ref,
    )
    assert nodes_p2t_ev == ["WAIT_EVENT", "KERNEL", "KERNEL", "EVENT_RECORD", "KERNEL"]
    assert edges_p2t_ev == [
        ("WAIT_EVENT", "KERNEL", def_port, def_port, def_type),
        ("KERNEL", "KERNEL", prog_port, def_port, prog_type),
        ("KERNEL", "EVENT_RECORD", def_port, def_port, def_type),
        ("EVENT_RECORD", "KERNEL", def_port, def_port, def_type),
    ]


def test_prepare_named_arena_allows_second_stream_without_clear_caches(exported_block, weights):
    """`prepare(..., ordering='stream', name=...)` creates an independent stream-ordered arena so a
    graph already bound on the default stream can run and capture on another stream; the unnamed
    runner's stream-mismatch error hints at `name=` and `clear_caches()`. `name=` also works with
    `ordering='event'`."""
    directory, p = exported_block
    m = 64
    w_tuple = tuple(weights[k] for k in pm.WEIGHT_NAMES)
    x = pm.activations(m, seed=91)
    n_t = torch.tensor(19, dtype=torch.int32, device="cuda")
    ref = tilefish.run(pm.block, x, n_t, *w_tuple, mode="jit")
    torch.cuda.synchronize()

    runtime.clear_caches()

    # 1. Bind the default unnamed ordering="stream" arena on the default stream.
    r_default = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest, ordering="stream")
    out_def = torch.empty_like(ref)
    r_default(x, n_t, *w_tuple, outputs=out_def)
    torch.cuda.synchronize()
    assert same_bytes(out_def, ref)

    # 2. Using the unnamed arena on another stream fails with actionable hints (name= and clear_caches()).
    s_other = torch.cuda.Stream()
    out_fail = torch.empty_like(ref)
    with torch.cuda.stream(s_other):
        with pytest.raises(TilefishRuntimeError, match=r"prepare\(\.\.\., name=\.\.\.\).*clear_caches\(\)"):
            r_default(x, n_t, *w_tuple, outputs=out_fail)

    # 3. Passing name= creates a distinct ordering="stream" arena that runs and captures cleanly on s_other.
    r_named = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest, ordering="stream", name="graph_stream")
    assert r_named.name == "graph_stream"
    assert r_named.arena_of(0) is not r_default.arena_of(0)
    out_named = torch.empty_like(ref)
    with torch.cuda.stream(s_other):
        r_named(x, n_t, *w_tuple, outputs=out_named)
    s_other.synchronize()
    assert same_bytes(out_named, ref)

    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g, stream=s_other):
        r_named(x, n_t, *w_tuple, outputs=out_named)
    counts = graph_node_counts(g)
    assert counts.get("WAIT_EVENT", 0) == 0 and counts.get("EVENT_RECORD", 0) == 0
    out_named.zero_()
    with torch.cuda.stream(s_other):
        g.replay()
    s_other.synchronize()
    assert same_bytes(out_named, ref)
    del g

    # 4. Same name reuses the same arena; ordering="event" also accepts name= and isolates from unnamed/stream.
    r_named_again = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest, ordering="stream", name="graph_stream")
    assert r_named_again.arena_of(0) is r_named.arena_of(0)
    r_ev_def = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest, ordering="event")
    r_ev_named = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest, ordering="event", name="graph_stream")
    assert r_ev_named.arena_of(0) is not r_ev_def.arena_of(0)
    assert r_ev_named.arena_of(0) is not r_named.arena_of(0)
    out_ev = torch.empty_like(ref)
    r_ev_named(x, n_t, *w_tuple, outputs=out_ev)
    torch.cuda.synchronize()
    assert same_bytes(out_ev, ref)
