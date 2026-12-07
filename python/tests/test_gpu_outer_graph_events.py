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
pytest.importorskip("triton")
cuda_drv = pytest.importorskip("cuda.bindings.driver")

import plan_model as pm  # noqa: E402
import tilefish  # noqa: E402
from tilefish import TilefishRuntimeError, _cuda, _planrun, runtime  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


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
