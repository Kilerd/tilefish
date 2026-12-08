"""GPU tests: ``clear_caches()`` and ``unload_all()`` while another thread captures a CUDA graph.

Whatever the capture mode of the other thread (``global``, ``thread_local`` or ``relaxed``), the call either succeeds or raises
:class:`~tilefish.TilefishRuntimeError` having released nothing, and the other thread's capture stays valid: its graph ends and replays correctly.
Nothing a queued launch may still use is released before that launch has run.
"""

import subprocess
import sys
import textwrap
import threading
import time
import traceback

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
drv = pytest.importorskip("cuda.bindings.driver")

import conv_kernels as ck  # noqa: E402
import gpu_kernels_plans as kp  # noqa: E402
import launch_kernels as lk  # noqa: E402
import plan_model as pm  # noqa: E402
from gpu_util import randn, same_bytes  # noqa: E402

import tilefish  # noqa: E402
from tilefish import TilefishRuntimeError, _cuda, _native, _native_runtime, _planrun, _zero, runtime  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

MODES = ["global", "thread_local", "relaxed"]
F32 = torch.float32


@tilefish.graph
def tripled_plus_one(x: tilefish.Tensor[kp.Rs, 64, tilefish.f32]) -> tilefish.Tensor[kp.Rs, 64, tilefish.f32]:
    """A plan with an intermediate in its arena, no memset and no library call."""
    return kp.plus_one(kp.tripled(x))


class OtherThreadCapture:
    """A ``torch.cuda.graph`` that another thread captures in ``mode`` on a stream of its own (a blocking ``cuStreamCreate(0)`` stream when
    ``blocking``) and holds open until the ``with`` block ends; ``body`` (called inside the capture) may enqueue more and returns ``(reset, check)``,
    called before and after the replay. ``result`` is ``"replayed"`` when the capture ended and the replay was right, else what went wrong."""

    def __init__(self, mode: str, *, blocking: bool = False, body=None) -> None:
        self.mode = mode
        self.body = body
        self.x = torch.arange(1 << 16, dtype=F32, device="cuda")
        self.y = torch.empty_like(self.x)
        self.raw = None
        if blocking:
            err, raw = drv.cuStreamCreate(0)
            assert err == drv.CUresult.CUDA_SUCCESS
            self.raw = raw
            self.stream = torch.cuda.ExternalStream(int(raw))
        else:
            self.stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        self.started = threading.Event()
        self._finish = threading.Event()
        self.result: "str | None" = None
        self.thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=self.stream, capture_error_mode=self.mode):
                torch.mul(self.x, 2.0, out=self.y)
                reset, check = self.body() if self.body is not None else (None, None)
                self.started.set()
                self._finish.wait(120)
                torch.add(self.y, 1.0, out=self.y)
            torch.cuda.synchronize()
            self.y.zero_()
            if reset is not None:
                reset()
            with torch.cuda.stream(self.stream):
                graph.replay()
            torch.cuda.synchronize()
            right = torch.equal(self.y, self.x * 2.0 + 1.0) and (check is None or check())
            self.result = "replayed" if right else "replayed wrong"
        except Exception as e:  # noqa: BLE001 - reported through result
            self.result = f"{type(e).__name__}: {e}"
            self.started.set()

    def __enter__(self) -> "OtherThreadCapture":
        self.thread.start()
        assert self.started.wait(120)
        assert self.result is None, self.result
        return self

    def __exit__(self, *exc) -> None:
        self._finish.set()
        self.thread.join(120)
        if self.raw is not None:
            torch.cuda.synchronize()
            drv.cuStreamDestroy(self.raw)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("clear_capture")
    scratch = runtime.export(lk.desc_scale, d / "scratch")
    gemm = runtime.export(pm.gemm_o, d / "gemm")
    memset = runtime.export(kp.zero_and_add, d / "memset")
    conv = runtime.export(ck.conv_k7_dil, d / "conv")
    chain = runtime.export(tripled_plus_one, d / "chain")
    yield {
        "scratch": (d / "scratch", scratch.digest),
        "gemm": (d / "gemm", gemm.digest),
        "memset": (d / "memset", memset.digest),
        "conv": (d / "conv", conv.digest),
        "chain": (d / "chain", chain.digest),
    }
    runtime.clear_caches()


def warm(built) -> None:
    """Fill every cache ``clear_caches`` releases, on a torch stream, and check the results: a kernel with a global scratch (its workspace and
    ``NativeKernel``), a cuBLASLt GEMM (its workspace, ``NativeGemm`` and the context's cuBLASLt handle), a cuDNN convolution (``NativeConv`` and the
    context's cuDNN handle), a plan with memsets (its arena, executor and the zeroing kernels) and a kernel launched by ``mode="jit"`` (a module
    loaded by Python)."""
    s = torch.cuda.Stream()
    x = randn((1000, 64), F32, seed=1)
    a = randn((64, pm.D_MODEL), torch.bfloat16, seed=2)
    w = randn((pm.D_MODEL, pm.D_MODEL), torch.bfloat16, seed=3)
    xm = randn((8, 64), F32, seed=4)
    state = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    acc = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    zeros = torch.full((8, 64), -1, dtype=torch.int32, device="cuda")
    cx = ck.operands(ck.conv_k7_dil, {"T": 646})
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        d, pin = built["scratch"]
        y_scratch = runtime.prepare_op(lk.desc_scale, manifest=d, pin=pin)(x)
        d, pin = built["gemm"]
        y_gemm = tilefish.run(pm.gemm_o, a, w, mode="replay", manifest=d, pin=pin)
        d, pin = built["conv"]
        y_conv = tilefish.run(ck.conv_k7_dil, *cx, mode="replay", manifest=d, pin=pin)
        d, pin = built["memset"]
        tilefish.run(kp.zero_and_add, xm, state, outputs=(acc, zeros), mode="replay", plan=d, pin=pin)
        y_jit = tilefish.run(lk.desc_scale, x, mode="jit")
    s.synchronize()
    assert torch.equal(y_scratch, x * 2.0) and torch.equal(y_jit, x * 2.0)
    torch.testing.assert_close(y_gemm, tilefish.run(pm.gemm_o, a, w, mode="jit"), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y_conv, tilefish.run(ck.conv_k7_dil, *cx, mode="jit"), rtol=1e-2, atol=1e-2)
    assert same_bytes(acc, xm + xm) and same_bytes(state, xm) and not zeros.any().item()


def cached() -> dict:
    """What the caches hold (by identity), read without any CUDA call."""
    return {
        "workspaces": dict(_native_runtime._workspaces),
        "kernels": dict(_native_runtime._kernels),
        "gemms": dict(_native_runtime._gemms),
        "convs": dict(_native_runtime._convs),
        "zero_kernels": dict(_native_runtime._zero_kernels),
        "modules": dict(_cuda._loaded),
        "zero_functions": dict(_zero._ctx_funcs),
        "arenas": dict(_planrun.torch_backend().arena_registry()),
    }


def same_cache(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(a[k].keys() == b[k].keys() and all(a[k][i] is b[k][i] for i in a[k]) for k in a)


@pytest.mark.parametrize("mode", MODES)
def test_clear_caches_while_another_thread_captures_keeps_that_capture_valid(built, mode):
    """Every cache filled: ``clear_caches`` neither breaks nor waits on the capture of another thread (the whole-device synchronize it made fails
    while any stream of the context is capturing, in every capture mode, and invalidates that capture)."""
    runtime.clear_caches()
    warm(built)
    assert all(cached()[k] for k in ("workspaces", "kernels", "gemms", "convs", "zero_kernels", "modules", "zero_functions", "arenas"))
    with OtherThreadCapture(mode) as cap:
        runtime.clear_caches()
        after = cached()
    assert cap.result == "replayed", cap.result
    assert not any(after.values()), {k: len(v) for k, v in after.items()}
    warm(built)  # everything is built, loaded and run again


@pytest.mark.parametrize("mode", MODES)
def test_unload_all_while_another_thread_captures_keeps_that_capture_valid(built, mode):
    """``unload_all`` (the modules Python loaded and the zeroing kernels) leaves another thread's capture valid."""
    runtime.clear_caches()
    warm(built)
    assert _cuda._loaded and _zero._ctx_funcs
    with OtherThreadCapture(mode) as cap:
        _cuda.unload_all()
        left = (dict(_cuda._loaded), dict(_zero._ctx_funcs), dict(_zero._libraries))
    assert cap.result == "replayed", cap.result
    assert left == ({}, {}, {})
    warm(built)


@pytest.mark.parametrize("mode", MODES)
def test_clear_caches_refuses_while_another_thread_captures_a_plan_and_releases_nothing(built, mode):
    """A plan run captured in a graph that another thread has not ended yet: the graph holds the plan's binaries (and the address of its arena, when
    it has one), so releasing them would make that graph replay unloaded code (or into freed memory); ``clear_caches`` refuses and releases nothing,
    the capture ends and replays right, and a later call frees it."""
    runtime.clear_caches()
    warm(built)
    d, pin = built["memset"]
    runner = runtime.prepare(kp.zero_and_add, mode="replay", plan=d, pin=pin)
    xm = randn((8, 64), F32, seed=5)
    state = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    acc = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    zeros = torch.full((8, 64), -1, dtype=torch.int32, device="cuda")
    runner(xm, state, outputs=(acc, zeros))
    torch.cuda.synchronize()

    def body():
        runner(xm, state, outputs=(acc, zeros))

        def reset():
            for t in (state, acc):
                t.fill_(float("nan"))
            zeros.fill_(-1)

        def check():
            return same_bytes(acc, xm + xm) and same_bytes(state, xm) and not zeros.any().item()

        return reset, check

    with OtherThreadCapture(mode, body=body) as cap:
        before = cached()
        with pytest.raises(TilefishRuntimeError, match="captur"):
            runtime.clear_caches()
        assert same_cache(cached(), before)
    assert cap.result == "replayed", cap.result
    runtime.clear_caches()
    assert not _planrun.torch_backend().arena_registry()


@pytest.mark.parametrize("mode", MODES)
def test_clear_caches_with_per_thread_stream_workspaces_refuses_while_a_blocking_stream_captures(built, mode):
    """The workspace a thread used on its per-thread default stream (0x2) is waited for through the legacy stream, which a capturing blocking stream
    refuses: ``clear_caches`` raises and releases nothing, the capture stays valid; with no blocking stream capturing it waits and frees."""
    runtime.clear_caches()
    d, pin = built["scratch"]
    runner = runtime.prepare_op(lk.desc_scale, manifest=d, pin=pin)
    x = randn((1000, 64), F32, seed=6)
    outs = {}

    def on_ptds():
        outs["y"] = runner(x, stream=2)
        torch.cuda.ExternalStream(2).synchronize()

    t = threading.Thread(target=on_ptds)
    t.start()
    t.join()
    assert torch.equal(outs["y"], x * 2.0)
    assert any(isinstance(k[2], tuple) for k in _native_runtime._workspaces)

    with OtherThreadCapture(mode, blocking=True) as cap:
        before = cached()
        with pytest.raises(TilefishRuntimeError, match="blocking stream"):
            runtime.clear_caches()
        assert same_cache(cached(), before)
    assert cap.result == "replayed", cap.result

    with OtherThreadCapture(mode) as cap:
        runtime.clear_caches()
        assert not _native_runtime._workspaces
    assert cap.result == "replayed", cap.result


def test_clear_caches_waits_for_queued_launches_before_it_releases_and_unloads(built):
    """Launches still queued behind a second of work (a kernel with a scratch on a stream with a cached workspace, a plan with memsets, a GEMM): the
    workspaces, the arena and the modules are released only after they ran, and every result is right."""
    runtime.clear_caches()
    warm(built)
    s = torch.cuda.Stream()
    x = randn((1000, 64), F32, seed=7)
    a = randn((64, pm.D_MODEL), torch.bfloat16, seed=8)
    w = randn((pm.D_MODEL, pm.D_MODEL), torch.bfloat16, seed=9)
    ref_gemm = tilefish.run(pm.gemm_o, a, w, mode="jit")
    xm = randn((8, 64), F32, seed=10)
    state = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    acc = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    zeros = torch.full((8, 64), -1, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    done = torch.cuda.Event()
    with torch.cuda.stream(s):
        torch.cuda._sleep(int(2e9))
        d, pin = built["scratch"]
        y = runtime.prepare_op(lk.desc_scale, manifest=d, pin=pin)(x)
        d, pin = built["gemm"]
        y_gemm = tilefish.run(pm.gemm_o, a, w, mode="replay", manifest=d, pin=pin)
        d, pin = built["memset"]
        tilefish.run(kp.zero_and_add, xm, state, outputs=(acc, zeros), mode="replay", plan=d, pin=pin)
        done.record(s)
    assert not done.query()
    runtime.clear_caches()
    assert done.query(), "clear_caches returned before the launches queued on the stream of a cached workspace ran"
    torch.cuda.synchronize()
    assert torch.equal(y, x * 2.0)
    torch.testing.assert_close(y_gemm, ref_gemm, rtol=1e-2, atol=1e-2)
    assert same_bytes(acc, xm + xm) and same_bytes(state, xm) and not zeros.any().item()


@pytest.mark.parametrize("mode", ["thread_local", "relaxed"])  # (under a global capture, torch itself refuses a new thread's first allocation)
def test_a_new_thread_captures_a_plan_while_a_blocking_stream_captures(built, mode):
    """A new thread's first call of a plan binds the device's context without asking any stream whether it captures: its current stream is the
    legacy default stream, which cannot be asked while another thread captures a blocking stream (the query fails). Its ``tilefish.capture`` (on a
    stream of its own) succeeds, the other capture stays valid, and the captured plan replays right."""
    d, pin = built["memset"]
    xm = randn((8, 64), F32, seed=11)
    state = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    acc = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    zeros = torch.full((8, 64), -1, dtype=torch.int32, device="cuda")
    tilefish.run(kp.zero_and_add, xm, xm.clone(), mode="replay", plan=d, pin=pin)  # loads the executor and allocates the arena on this thread
    torch.cuda.synchronize()
    out = {}

    def new_thread():  # nothing on the legacy stream: it cannot be used while a blocking stream captures
        try:
            out["captured"] = tilefish.capture(kp.zero_and_add, xm, state, mode="replay", plan=d, pin=pin, outputs=(acc, zeros))
        except Exception:  # noqa: BLE001
            out["error"] = traceback.format_exc()

    with OtherThreadCapture(mode, blocking=True) as cap:
        t = threading.Thread(target=new_thread)
        t.start()
        t.join(120)
    assert cap.result == "replayed", cap.result
    assert "captured" in out, out.get("error")
    for tensor in (state, acc):
        tensor.fill_(float("nan"))
    zeros.fill_(-1)
    out["captured"].replay()
    torch.cuda.synchronize()
    assert same_bytes(acc, xm + xm) and same_bytes(state, xm) and not zeros.any().item()


def released_graphs(timeout: float = 5.0) -> bool:
    """Whether every graph watched for ``clear_caches`` (a capture on a stream torch did not make) is destroyed, waiting up to ``timeout`` seconds
    for the driver to run the destructor of its user object."""
    deadline = time.monotonic() + timeout
    while any(w is not None and w.alive for _, _, w in _cuda._open_captures.values()):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


@pytest.mark.parametrize("on", ["torch", "external"])
@pytest.mark.parametrize("mode", MODES)
def test_clear_caches_refuses_while_another_thread_captures_a_jit_launch_and_releases_nothing(built, mode, on):
    """A launch of a module loaded by Python (``mode="jit"``) captured in a graph that another thread has not ended: the graph holds the module, and
    unloading it would make the end of that capture fail (a crash in the instantiation). ``clear_caches`` and ``unload_all`` refuse and release
    nothing, the capture ends and replays right, and a later call releases; for a capture on an ``ExternalStream`` (destroyed after it), once the
    graph is destroyed."""
    runtime.clear_caches()
    warm(built)
    x = randn((1000, 64), F32, seed=12)
    box = {}

    def body():
        box["y"] = tilefish.run(lk.desc_scale, x, mode="jit")

        def reset():
            box["y"].fill_(float("nan"))

        return reset, lambda: torch.equal(box["y"], x * 2.0)

    with OtherThreadCapture(mode, blocking=on == "external", body=body) as cap:
        before = cached()
        with pytest.raises(TilefishRuntimeError, match="still in progress" if on == "torch" else "a stream torch did not make"):
            runtime.clear_caches()
        with pytest.raises(TilefishRuntimeError, match="captur"):
            _cuda.unload_all()
        assert same_cache(cached(), before)
    assert cap.result == "replayed", cap.result
    assert released_graphs()
    runtime.clear_caches()
    assert not _cuda._loaded and not _cuda._open_captures


NON_BLOCKING = 1  # CU_STREAM_NON_BLOCKING


def raw_stream() -> "tuple[object, object]":
    err, raw = drv.cuStreamCreate(NON_BLOCKING)
    assert err == drv.CUresult.CUDA_SUCCESS
    return raw, torch.cuda.ExternalStream(int(raw))


def churn() -> None:
    """Make and destroy many streams (and move torch's blocks), so that the handle of a destroyed stream names freed memory or another stream."""
    raws = [raw_stream()[0] for _ in range(64)]
    for raw in raws:
        drv.cuStreamDestroy(raw)
    junk = [torch.empty(1 << 20, device="cuda") for _ in range(16)]
    del junk


def test_clear_caches_after_the_stream_a_plan_was_captured_on_is_destroyed(built):
    """A plan captured with ``torch.cuda.graph`` on an ``ExternalStream``, which is destroyed once the capture ended (and many streams made and
    destroyed since): that stream is never asked. While the graph exists, ``clear_caches`` refuses and releases nothing (the graph replays right on
    another stream); once it is deleted, ``clear_caches`` frees."""
    runtime.clear_caches()
    d, pin = built["memset"]
    runner = runtime.prepare(kp.zero_and_add, mode="replay", plan=d, pin=pin)
    xm = randn((8, 64), F32, seed=13)
    state = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    runner(xm, xm.clone())
    torch.cuda.synchronize()
    raw, s = raw_stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        acc, zeros = runner(xm, state)
    torch.cuda.synchronize()
    drv.cuStreamDestroy(raw)
    churn()

    before = cached()
    with pytest.raises(TilefishRuntimeError, match="a stream torch did not make.*still exists"):
        runtime.clear_caches()
    assert same_cache(cached(), before)
    for tensor in (state, acc):
        tensor.fill_(float("nan"))
    zeros.fill_(-1)
    with torch.cuda.stream(torch.cuda.Stream()):
        g.replay()
    torch.cuda.synchronize()
    assert same_bytes(acc, xm + xm) and same_bytes(state, xm) and not zeros.any().item()

    del g
    assert released_graphs()
    runtime.clear_caches()
    assert not _planrun.torch_backend().arena_registry() and not _cuda._open_captures


@pytest.mark.parametrize("case", ["queued", "done"])
def test_clear_caches_after_the_bound_stream_of_a_stream_ordered_arena_is_destroyed(built, case):
    """An ``ordering="stream"`` arena bound to an ``ExternalStream`` that is destroyed before ``clear_caches`` (``queued``: with a second of runs
    still queued on it, and a new stream made at once, which the driver may give the same handle; ``done``: after its work, and many streams made and
    destroyed since). Its handle is never used: ``clear_caches`` waits for all the work queued on the device, then frees the arena; every queued run
    is right, and blocks allocated on that stream's pool after it are not written by a run."""
    runtime.clear_caches()
    d, pin = built["memset"]
    runner = runtime.prepare(kp.zero_and_add, mode="replay", plan=d, pin=pin, ordering="stream", name=f"destroyed_{case}")
    xm = randn((8, 64), F32, seed=14)
    big = randn((8, 64), F32, seed=15)
    raw, s = raw_stream()
    with torch.cuda.stream(s):
        acc, _ = runner(xm, xm.clone())  # binds the arena to s, and allocates it on s
    s.synchronize()
    assert torch.equal(acc, xm + xm)
    arena = runner.arena_of(0)
    assert arena.bound_stream == int(raw) and not arena.bound_owned
    nbytes = int(arena.nbytes)
    results = []
    done = torch.cuda.Event()
    if case == "queued":
        with torch.cuda.stream(s):
            torch.cuda._sleep(int(2e9))
            results = [runner(big, big.clone()) for _ in range(50)]
            done.record(s)
    drv.cuStreamDestroy(raw)
    raw2, s2 = raw_stream()
    if case == "done":
        churn()
    else:
        assert not done.query()

    runtime.clear_caches()
    if case == "queued":
        assert done.query(), "clear_caches returned before the runs queued on the destroyed stream ran"
    assert not _planrun.torch_backend().arena_registry()
    del arena
    thieves = []
    with torch.cuda.stream(s2):  # (the pool of the destroyed stream's handle, when the driver gave it again)
        for _ in range(8):
            t = torch.empty(max(nbytes, 1), dtype=torch.uint8, device="cuda")
            t.fill_(0x7E)
            thieves.append(t)
    torch.cuda.synchronize()
    assert all(bool((t == 0x7E).all()) for t in thieves)
    assert all(torch.equal(a, big + big) for a, _ in results)
    del thieves
    torch.cuda.synchronize()
    drv.cuStreamDestroy(raw2)


def test_clear_caches_waits_for_the_runs_queued_on_a_destroyed_bound_stream_when_nothing_else_waits(built):
    """An ``ordering="stream"`` arena allocated by ``prepare`` (on the default stream) and bound to an ``ExternalStream``, destroyed with a second of
    runs still queued on it. The plan has no memset or library call, and its executors are kept alive here, so no module is unloaded by
    ``clear_caches`` (an unload waits for all the work queued in the context, which would hide a missing wait): the wait for all the work queued on the
    device (``drain_device``) is what keeps the arena, which goes back to the default stream's pool, from being handed out under those runs."""
    runtime.clear_caches()
    d, pin = built["chain"]
    runner = runtime.prepare(tripled_plus_one, mode="replay", plan=d, pin=pin, ordering="stream", name="drain_only")
    xm = randn((8, 64), F32, seed=16)
    big = randn((8, 64), F32, seed=17)
    raw, s = raw_stream()
    with torch.cuda.stream(s):
        y = runner(xm)  # binds the arena to s
    s.synchronize()
    torch.testing.assert_close(y, xm * 3.0 + 1.0)
    arena = runner.arena_of(0)
    assert arena.nbytes and not arena.bound_owned
    nbytes = int(arena.nbytes)
    del arena
    done = torch.cuda.Event()
    with torch.cuda.stream(s):
        torch.cuda._sleep(int(2e9))
        results = [runner(big) for _ in range(50)]
        done.record(s)
    drv.cuStreamDestroy(raw)
    assert not done.query()
    executors = dict(runner._executors)  # (their modules stay loaded through clear_caches)

    runtime.clear_caches()
    assert done.query(), "clear_caches returned before the runs queued on the destroyed stream ran"
    del executors
    thieves = []
    for _ in range(8):  # on the default stream, whose pool the arena went back to
        t = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        t.fill_(0x7E)
        thieves.append(t)
    torch.cuda.synchronize()
    assert all(bool((t == 0x7E).all()) for t in thieves)
    for r in results:
        torch.testing.assert_close(r, big * 3.0 + 1.0)


def test_stream_is_capturing_before_the_driver_is_initialized_is_false():
    """Before ``cuInit`` no stream can be capturing: the query answers ``False`` (with or without a device) instead of failing."""
    code = textwrap.dedent(
        """
        from tilefish import _native
        print(_native.stream_is_capturing(2, 0), _native.stream_is_capturing(2))
        """
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.split() == ["False", "False"]


_DEFERRED_ONLY = textwrap.dedent(
    """
    import json, sys, threading, warnings
    import torch
    from cuda.bindings import driver as drv
    from tilefish import _native, _native_runtime, _zero

    warnings.simplefilter("ignore", RuntimeWarning)
    plan_dir, pin, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    torch.zeros(1, device="cuda")
    lp = _native.NativeLaunchPlan.load(plan_dir, pin=pin)
    ex = _native.NativePlanExecutor(lp, _native_runtime.context_for(0), None, False)
    ex.prepare_bucket(0)  # with PTX JIT off, the zeroing library loads partway: its unload is deferred
    out = {"deferred_before": _native.deferred_zero_unload_count(), "python_state": [len(_zero._libraries), len(_zero._ctx_funcs), len(_zero._deferred_unload_libs)]}
    x = torch.arange(1 << 16, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    started, finish = threading.Event(), threading.Event()

    def capturer():
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        try:
            with torch.cuda.graph(g, stream=s, capture_error_mode=mode):
                torch.mul(x, 2.0, out=y)
                started.set()
                finish.wait(60)
                torch.add(y, 1.0, out=y)
            torch.cuda.synchronize()
            y.zero_()
            g.replay()
            torch.cuda.synchronize()
            out["capture"] = "replayed" if torch.equal(y, x * 2 + 1) else "replayed wrong"
        except Exception as e:
            out["capture"] = f"{type(e).__name__}: {e}"
            started.set()

    def caller():  # a thread with no current context
        out["caller_context"] = int(drv.cuCtxGetCurrent()[1])
        try:
            _zero.unload_all()
            out["unload_all"] = "ok"
        except Exception as e:
            out["unload_all"] = f"{type(e).__name__}: {e}"

    t1 = threading.Thread(target=capturer)
    t1.start()
    started.wait(60)
    t2 = threading.Thread(target=caller)
    t2.start()
    t2.join(60)
    out["deferred_after"] = _native.deferred_zero_unload_count()
    finish.set()
    t1.join(60)
    print("RESULT " + json.dumps(out))
    """
)


@pytest.mark.parametrize("mode", MODES)
def test_unload_all_from_a_thread_without_a_context_keeps_another_threads_capture_valid(tmp_path, mode):
    """Only deferred Rust zeroing handles to unload (PTX JIT off), called from a thread with no current context: they are unloaded and the other
    thread's capture stays valid."""
    import json
    import os

    @tilefish.graph
    def zero_only(x: tilefish.Tensor[16, 64, tilefish.f32]):
        return tilefish.zeros_like(x)

    p = runtime.export(zero_only, tmp_path / "zero_only")
    env = dict(os.environ, CUDA_DISABLE_PTX_JIT="1", CUDA_CACHE_DISABLE="1", CUDA_CACHE_PATH=str(tmp_path / "jit_cache"))
    proc = subprocess.run(
        [sys.executable, "-c", _DEFERRED_ONLY, str(tmp_path / "zero_only"), p.digest, mode], capture_output=True, text=True, timeout=300, env=env
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, (proc.returncode, proc.stderr[-3000:])
    out = json.loads(lines[-1][len("RESULT ") :])
    assert out["deferred_before"] >= 1 and out["python_state"] == [0, 0, 0], out
    assert out["caller_context"] == 0, out
    assert out["unload_all"] == "ok" and out["deferred_after"] == 0, out
    assert out["capture"] == "replayed", out
