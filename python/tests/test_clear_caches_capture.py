"""CPU tests (fakes, no GPU): what ``clear_caches`` and a plan runner on a new thread ask of the CUDA driver, so that neither breaks a CUDA graph that
another thread is capturing (``test_gpu_clear_caches_capture.py`` runs the same on a GPU)."""

import contextlib
import threading
from types import SimpleNamespace

import pytest

from tilefish import TilefishRuntimeError, _cuda, _native, _native_runtime, _planrun, _zero, runtime


class FakeCuda:
    """The ``torch.cuda`` a :class:`~tilefish._planrun.TorchBackend` sees: counts the queries of the current stream."""

    def __init__(self) -> None:
        self.queries = 0

    @contextlib.contextmanager
    def device(self, index):
        yield

    def is_current_stream_capturing(self):
        self.queries += 1
        return False


def torch_backend(monkeypatch, cuda: FakeCuda) -> _planrun.TorchBackend:
    monkeypatch.setattr(runtime, "_torch", lambda: SimpleNamespace(cuda=cuda, _C=SimpleNamespace()))
    return _planrun.TorchBackend()


def test_a_new_thread_binds_the_primary_context_of_the_device_without_asking_a_stream(monkeypatch):
    """A thread's first run on a device makes the device's primary context current, as the CUDA runtime does on a thread's first call, without asking
    its current stream whether it captures (on a new thread that is the legacy stream, which cannot be asked while another thread captures a blocking
    stream); once per thread and device."""
    cuda = FakeCuda()
    bound: list[int] = []
    active = [True]

    def bind_primary_context(index):
        bound.append(index)
        return active[0]

    monkeypatch.setattr(_native, "driver_available", lambda: True)
    monkeypatch.setattr(_native, "bind_primary_context", bind_primary_context, raising=False)
    be = torch_backend(monkeypatch, cuda)

    be._ensure_thread_context(3)
    be._ensure_thread_context(3)
    assert bound == [3] and cuda.queries == 0
    t = threading.Thread(target=be._ensure_thread_context, args=(3,))
    t.start()
    t.join()
    assert bound == [3, 3] and cuda.queries == 0

    # a device whose primary context is not active (nothing can be capturing on it): torch makes it, as before
    active[0] = False
    be._ensure_thread_context(1)
    assert bound == [3, 3, 1] and cuda.queries == 1


def test_the_capture_query_of_a_plan_run_names_the_device(monkeypatch):
    """The query is given the device, so on a thread with no current context it binds that device's primary context for the query alone (and the
    legacy stream, which cannot capture, is not asked)."""
    calls: list[tuple] = []

    def stream_is_capturing(*args):
        calls.append(args)
        return False

    monkeypatch.setattr(_native, "stream_is_capturing", stream_is_capturing)
    be = torch_backend(monkeypatch, FakeCuda())
    assert be.capturing_stream(0x1234, 3) is False
    assert be.capturing_stream(0, 3) is False
    assert calls == [(0x1234, 3)]


def test_clear_caches_runs_with_the_threads_capture_mode_thread_local_and_restores_it(monkeypatch):
    """``clear_caches`` waits and unloads with the calling thread's stream-capture mode set to ``THREAD_LOCAL`` (in the default ``GLOBAL`` mode those
    calls fail while another thread captures in ``global`` mode, and invalidate that capture), and gives the thread its mode back after."""
    mode = [0]
    seen: list[int] = []

    def exchange(new):
        old, mode[0] = mode[0], new
        seen.append(new)
        return old

    monkeypatch.setattr(_native, "driver_available", lambda: True)
    monkeypatch.setattr(_native, "exchange_stream_capture_mode", exchange, raising=False)
    monkeypatch.setattr(_native, "this_thread_is_capturing", lambda: False, raising=False)
    monkeypatch.setattr(_planrun, "_torch_backend", [])
    monkeypatch.setattr(_native_runtime, "_contexts", {})
    during: list[int] = []
    monkeypatch.setattr(_cuda, "unload_modules", lambda modules: during.append(mode[0]))

    runtime.clear_caches()
    assert seen and seen[0] == 1  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
    assert during == [1]
    assert mode[0] == 0


def test_clear_caches_refuses_on_a_thread_that_is_capturing_and_releases_nothing(monkeypatch):
    """On the thread that is capturing a CUDA graph itself, the waits and unloads would be refused by the driver (which ends that capture as
    invalidated, as the device synchronization did before): ``clear_caches`` and ``unload_all`` raise before they wait for or release anything, and
    give the thread its capture mode back."""
    mode = [0]

    def exchange(new):
        old, mode[0] = mode[0], new
        return old

    def forbidden(*args):
        raise AssertionError("nothing is waited for or released")

    monkeypatch.setattr(_native, "driver_available", lambda: True)
    monkeypatch.setattr(_native, "exchange_stream_capture_mode", exchange, raising=False)
    monkeypatch.setattr(_native, "this_thread_is_capturing", lambda: True, raising=False)
    monkeypatch.setattr(_planrun, "wait_for_arenas", forbidden)
    monkeypatch.setattr(_native_runtime, "wait_for_workspaces", forbidden)
    monkeypatch.setattr(_cuda, "_driver", forbidden)
    for call in (runtime.clear_caches, _planrun.clear_caches, _native_runtime.clear_caches, _cuda.unload_all, _zero.unload_all):
        with pytest.raises(TilefishRuntimeError, match="while this thread is capturing a CUDA graph"):
            call()
        assert mode[0] == 0


def test_a_capture_is_refused_until_its_stream_says_it_ended_or_its_graph_is_destroyed():
    """``_cuda.refuse_open_captures``: a capture on a stream torch made is asked by its stream (in progress while the stream still takes part in
    it); one on any other stream is never asked (the stream may have been destroyed), and counts as in progress until its graph is destroyed. Ended
    captures are forgotten; a new capture on a stream replaces the one before it; a capture is noted once (its graph watched once)."""
    now = {0x10: 5}
    watches: list[SimpleNamespace] = []

    def watch():
        watches.append(SimpleNamespace(alive=True))
        return watches[-1]

    _cuda.note_capture(5, 0x10, 0, lambda: now.get(0x10))
    _cuda.note_capture(5, 0x10, 0, lambda: pytest.fail("a capture is noted once"))
    with pytest.raises(TilefishRuntimeError, match="on device 0 is still in progress \\(stream 0x10\\)"):
        _cuda.refuse_open_captures()
    now[0x10] = 6  # the stream now takes part in another capture, which launched nothing of tilefish
    _cuda.refuse_open_captures()
    assert _cuda._open_captures == {}

    _cuda.note_capture(7, 0x20, 1, None, watch)
    _cuda.note_capture(7, 0x20, 1, None, watch)
    assert len(watches) == 1
    with pytest.raises(TilefishRuntimeError, match="stream 0x20 of device 1, a stream torch did not make.*still exists.*nothing was released"):
        _cuda.refuse_open_captures()
    watches[0].alive = False
    _cuda.refuse_open_captures()
    assert _cuda._open_captures == {}

    _cuda.note_capture(8, 0x30, 0, None, watch)
    _cuda.note_capture(9, 0x30, 0, lambda: None)  # the handle names another stream now: the capture of the one before ended
    assert list(_cuda._open_captures) == [(9, 0x30)]


class FakeTorchStreams:
    """The ``torch`` that ``runtime._launch_stream`` sees: one current stream."""

    def __init__(self, cuda_stream: int, stream_id: int) -> None:
        current = SimpleNamespace(cuda_stream=cuda_stream, stream_id=stream_id)
        self.cuda = SimpleNamespace(current_stream=lambda index: current, device=lambda index: contextlib.nullcontext())


@pytest.mark.parametrize("stream_id", [3, 0x7000])
def test_a_captured_launch_of_a_module_loaded_by_python_is_noted_before_it_loads(monkeypatch, stream_id):
    """``mode="jit"`` (and a replay that falls back to Python's loading): a launch that a CUDA graph capture takes is noted for ``clear_caches`` and
    ``unload_all`` before its module is loaded. Torch's own streams (odd stream id) are asked later by their handle; an ``ExternalStream`` (its id is
    its even handle) is not, its capture's graph is watched instead. A launch on a stream that is not capturing notes nothing."""
    capturing = {0x7000: True}
    monkeypatch.setattr(runtime, "_stream_is_capturing", lambda stream, index: capturing.get(stream, False))
    monkeypatch.setattr(_cuda, "capture_id", lambda stream: 41 if capturing.get(stream) else None)
    watched: list[int] = []
    monkeypatch.setattr(_cuda, "watch_capture", lambda stream: watched.append(stream) or SimpleNamespace(alive=True))

    assert runtime._launch_stream(FakeTorchStreams(0x7000, stream_id), 0) == 0x7000
    ((key, (device, ask, watch)),) = _cuda._open_captures.items()
    assert key == (41, 0x7000) and device == 0
    if stream_id & 1:
        assert ask() == 41 and watch is None and watched == []
    else:
        assert ask is None and watch.alive and watched == [0x7000]
    with pytest.raises(TilefishRuntimeError, match="captur"):
        _cuda.refuse_open_captures()

    _cuda._open_captures.clear()
    capturing[0x7000] = False
    assert runtime._launch_stream(FakeTorchStreams(0x7000, stream_id), 0) == 0x7000
    assert runtime._launch_stream(FakeTorchStreams(1, 1), 0) == 1  # (the legacy stream: not asked)
    assert _cuda._open_captures == {}


class FakeUnloadDriver:
    """A driver whose unloads check that no lock of tilefish's module caches is held (an unload blocks until the work queued in the context has
    run)."""

    def __init__(self) -> None:
        self.log: list[tuple] = []
        self.CUresult = SimpleNamespace(CUDA_SUCCESS=0)

    def _unlocked(self, what, handle):
        assert not _cuda._lock.locked() and not _zero._lock.locked(), f"{what} under a lock"
        self.log.append((what, handle))
        return (0,)

    def cuCtxPushCurrent(self, ctx):
        return (0,)

    def cuCtxPopCurrent(self):
        return (0, None)

    def cuCtxGetCurrent(self):
        return (0, 100)

    def cuDeviceGet(self, ordinal):
        return (0, ordinal)

    def cuDevicePrimaryCtxRetain(self, dev):
        return (0, 100)

    def cuDevicePrimaryCtxRelease(self, dev):
        return (0,)

    def cuModuleUnload(self, module):
        return self._unlocked("cuModuleUnload", module)

    def cuLibraryUnload(self, lib):
        return self._unlocked("cuLibraryUnload", lib)


def test_unload_all_refuses_while_a_noted_capture_is_in_progress_then_unloads_outside_the_locks(monkeypatch):
    """``_cuda.unload_all`` asks the captures noted first, and unloads nothing while one is in progress; then it takes the entries under the locks and
    unloads them outside (another thread's load or ``sm_count`` does not wait for the work queued on the device)."""
    mode = [0]

    def exchange(new):
        old, mode[0] = mode[0], new
        return old

    monkeypatch.setattr(_native, "driver_available", lambda: True)
    monkeypatch.setattr(_native, "exchange_stream_capture_mode", exchange, raising=False)
    monkeypatch.setattr(_native, "this_thread_is_capturing", lambda: False, raising=False)
    monkeypatch.setattr(_zero, "_rust_deferred_count", lambda: 0)
    monkeypatch.setattr(_zero, "_unload_rust_deferred", lambda: None)
    drv = FakeUnloadDriver()
    monkeypatch.setattr(_cuda, "_driver", lambda: drv)
    monkeypatch.setattr(_cuda, "_loaded", {("a", 0): SimpleNamespace(module="mod_a", context=100)})
    monkeypatch.setattr(_zero, "_ctx_funcs", {7: (100, "fn_v4", "fn_bytes", "zero_mod")})
    monkeypatch.setattr(_zero, "_ctx_fast", {7: ("fn_v4", "fn_bytes")})
    monkeypatch.setattr(_zero, "_libraries", {0: ("zero_lib", "k_v4", "k_bytes")})

    in_progress = [True]
    _cuda.note_capture(3, 0x40, 0, lambda: 3 if in_progress[0] else None)
    with pytest.raises(TilefishRuntimeError, match="still in progress"):
        _cuda.unload_all()
    assert drv.log == [] and _cuda._loaded and _zero._ctx_funcs and mode[0] == 0

    in_progress[0] = False
    _cuda.unload_all()
    assert sorted(drv.log) == [("cuLibraryUnload", "zero_lib"), ("cuModuleUnload", "mod_a"), ("cuModuleUnload", "zero_mod")]
    assert _cuda._loaded == {} and _zero._ctx_funcs == {} and _zero._libraries == {} and mode[0] == 0


def test_a_capture_whose_graph_cannot_be_watched_is_not_noted():
    """A capture on a stream torch did not make that has failed between its id and its graph being asked (the stream no longer captures: no graph of it
    will be instantiated) is not noted: noted with nothing to watch, it would refuse every ``clear_caches`` after it."""
    _cuda.note_capture(7, 0x50, 0, None, lambda: None)
    assert _cuda._open_captures == {}
    _cuda.refuse_open_captures()


def test_clear_caches_refuses_a_capture_noted_while_it_waits_having_released_nothing(monkeypatch):
    """A capture that launches a module loaded by Python may begin on another thread after ``clear_caches`` first asked the captures (``wait_for_arenas``)
    and while it waits: the modules are taken (``_cuda.take_modules``) after every wait and before the first release, asking the captures again, so
    ``clear_caches`` refuses with nothing released (no build, runner, arena, native handle or module)."""
    mode = [0]

    def exchange(new):
        old, mode[0] = mode[0], new
        return old

    def forbidden(*args):
        raise AssertionError("nothing is released")

    monkeypatch.setattr(_native, "driver_available", lambda: True)
    monkeypatch.setattr(_native, "exchange_stream_capture_mode", exchange, raising=False)
    monkeypatch.setattr(_native, "this_thread_is_capturing", lambda: False, raising=False)
    monkeypatch.setattr(_planrun, "_torch_backend", [])
    module = SimpleNamespace(module="mod", context=100)
    monkeypatch.setattr(_cuda, "_loaded", {("k", 0): module})
    monkeypatch.setattr(runtime, "_builds", {"b": 1})
    monkeypatch.setattr(_planrun, "release_caches", forbidden)
    monkeypatch.setattr(_native_runtime, "release_caches", forbidden)
    monkeypatch.setattr(_cuda, "unload_modules", forbidden)
    waited = _native_runtime.wait_for_workspaces

    def capture_begins_meanwhile():
        _cuda.note_capture(11, 0x60, 0, lambda: 11)  # (another thread's jit launch, captured)
        return waited()

    monkeypatch.setattr(_native_runtime, "wait_for_workspaces", capture_begins_meanwhile)
    with pytest.raises(TilefishRuntimeError, match="still in progress \\(stream 0x60\\).*nothing was released"):
        runtime.clear_caches()
    assert _cuda._loaded == {("k", 0): module} and runtime._builds == {"b": 1} and mode[0] == 0


def test_take_modules_asks_again_when_a_capture_is_noted_between_its_question_and_its_lock(monkeypatch):
    """A launch that a capture takes notes the capture, then loads: a capture noted after ``take_modules`` asked the captures but before it takes the
    modules under the lock may use one of them, so it asks again (and refuses), taking nothing."""
    asked = _cuda.refuse_open_captures
    calls = [0]

    def ask_then_a_capture_is_noted():
        asked()
        calls[0] += 1
        if calls[0] == 1:
            _cuda.note_capture(12, 0x70, 0, lambda: 12)

    monkeypatch.setattr(_cuda, "refuse_open_captures", ask_then_a_capture_is_noted)
    module = SimpleNamespace(module="mod", context=100)
    monkeypatch.setattr(_cuda, "_loaded", {("k", 0): module})
    with pytest.raises(TilefishRuntimeError, match="still in progress \\(stream 0x70\\)"):
        _cuda.take_modules()
    assert calls[0] == 1 and _cuda._loaded == {("k", 0): module}


def test_the_drain_of_a_device_is_the_drivers(monkeypatch):
    """``TorchBackend.drain_device`` waits for the work queued on the device with ``_native.drain_device`` (none without a CUDA driver)."""
    drained: list[int] = []
    monkeypatch.setattr(_native, "drain_device", drained.append, raising=False)
    be = torch_backend(monkeypatch, FakeCuda())
    monkeypatch.setattr(_native, "driver_available", lambda: True)
    be.drain_device(2)
    monkeypatch.setattr(_native, "driver_available", lambda: False)
    be.drain_device(3)
    assert drained == [2]
