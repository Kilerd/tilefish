"""GPU tests: ``clear_caches()`` and ``unload_all()`` while another thread captures a CUDA graph.

Whatever the capture mode of the other thread (``global``, ``thread_local`` or ``relaxed``), the call either succeeds or raises
:class:`~tilefish.TilefishRuntimeError` having released nothing, and the other thread's capture stays valid: its graph ends and replays correctly.
Nothing a queued launch may still use is released before that launch has run.
"""

import subprocess
import sys
import textwrap
import threading
import traceback

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
drv = pytest.importorskip("cuda.bindings.driver")

import gpu_kernels_plans as kp  # noqa: E402
import launch_kernels as lk  # noqa: E402
import plan_model as pm  # noqa: E402
from gpu_util import randn, same_bytes  # noqa: E402

import tilefish  # noqa: E402
from tilefish import TilefishRuntimeError, _cuda, _native, _native_runtime, _planrun, _zero, runtime  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

MODES = ["global", "thread_local", "relaxed"]
F32 = torch.float32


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
    yield {"scratch": (d / "scratch", scratch.digest), "gemm": (d / "gemm", gemm.digest), "memset": (d / "memset", memset.digest)}
    runtime.clear_caches()


def warm(built) -> None:
    """Fill every cache ``clear_caches`` releases, on a torch stream, and check the results: a kernel with a global scratch (its workspace and
    ``NativeKernel``), a cuBLASLt GEMM (its workspace, ``NativeGemm`` and the context's cuBLASLt handle), a plan with memsets (its arena, executor and
    the zeroing kernels) and a kernel launched by ``mode="jit"`` (a module loaded by Python)."""
    s = torch.cuda.Stream()
    x = randn((1000, 64), F32, seed=1)
    a = randn((64, pm.D_MODEL), torch.bfloat16, seed=2)
    w = randn((pm.D_MODEL, pm.D_MODEL), torch.bfloat16, seed=3)
    xm = randn((8, 64), F32, seed=4)
    state = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    acc = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
    zeros = torch.full((8, 64), -1, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        d, pin = built["scratch"]
        y_scratch = runtime.prepare_op(lk.desc_scale, manifest=d, pin=pin)(x)
        d, pin = built["gemm"]
        y_gemm = tilefish.run(pm.gemm_o, a, w, mode="replay", manifest=d, pin=pin)
        d, pin = built["memset"]
        tilefish.run(kp.zero_and_add, xm, state, outputs=(acc, zeros), mode="replay", plan=d, pin=pin)
        y_jit = tilefish.run(lk.desc_scale, x, mode="jit")
    s.synchronize()
    assert torch.equal(y_scratch, x * 2.0) and torch.equal(y_jit, x * 2.0)
    torch.testing.assert_close(y_gemm, tilefish.run(pm.gemm_o, a, w, mode="jit"), rtol=1e-2, atol=1e-2)
    assert same_bytes(acc, xm + xm) and same_bytes(state, xm) and not zeros.any().item()


def cached() -> dict:
    """What the caches hold (by identity), read without any CUDA call."""
    return {
        "workspaces": dict(_native_runtime._workspaces),
        "kernels": dict(_native_runtime._kernels),
        "gemms": dict(_native_runtime._gemms),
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
    assert all(cached()[k] for k in ("workspaces", "kernels", "gemms", "zero_kernels", "modules", "zero_functions", "arenas"))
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


@pytest.mark.parametrize("stream", ["per_thread", "torch"])
@pytest.mark.parametrize("mode", ["thread_local", "relaxed"])  # (under a global capture, torch itself refuses a new thread's first allocation)
def test_a_plan_run_on_a_new_thread_while_a_blocking_stream_captures(built, mode, stream):
    """A new thread's first run of a plan binds the device's context without asking any stream whether it captures (a stream query can fail while
    another thread captures a blocking stream); the run is right and the capture stays valid."""
    d, pin = built["memset"]
    runner = runtime.prepare(kp.zero_and_add, mode="replay", plan=d, pin=pin)
    xm = randn((8, 64), F32, seed=11)
    runner(xm, xm.clone())  # loads the executor and allocates the arena on this thread
    twice = xm + xm
    torch.cuda.synchronize()
    out = {}

    def new_thread():  # every CUDA call of this thread is on `on`: the legacy stream cannot be used while a blocking stream captures
        try:
            on = torch.cuda.ExternalStream(2) if stream == "per_thread" else torch.cuda.Stream()
            with torch.cuda.stream(on):
                state = torch.full((8, 64), float("nan"), dtype=F32, device="cuda")
                acc, zeros = runner(xm, state)
                out["ok"] = torch.equal(acc, twice) and torch.equal(state, xm) and not zeros.any().item()
        except Exception:  # noqa: BLE001
            out["error"] = traceback.format_exc()

    with OtherThreadCapture(mode, blocking=True) as cap:
        t = threading.Thread(target=new_thread)
        t.start()
        t.join(120)
    assert cap.result == "replayed", cap.result
    assert out.get("ok") is True, out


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
