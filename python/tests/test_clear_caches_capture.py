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
    monkeypatch.setattr(_cuda, "unload_all", lambda: during.append(mode[0]))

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
