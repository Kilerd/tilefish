"""CPU tests for ``ordering='stream'`` on ``PlanRunner``, ``SharedArena``, ``share_arena``, and ``prepare``.

Covers:
1. Default ``ordering='event'`` is unchanged; invalid ordering strings are refused.
2. Under ``ordering='stream'``, both eager and captured runs emit 0 ``wait_event`` and 0 ``record_event`` calls.
3. First execution binds the arena's stream and host thread; switching stream or thread raises ``TilefishRuntimeError``
   before enqueuing any steps.
4. Intra-capture stream fork is refused under ``ordering='stream'``.
5. Arena isolation: ``ordering='stream'`` and ``ordering='event'`` on the same plan do not collide in the arena registry.
6. Multi-plan ``SharedArena(..., ordering='stream')`` shares one arena with zero events and enforces single-stream/thread
   across plans.
7. ``clear_caches()`` waits for the bound stream (not the device) before freeing a stream-ordered arena; a refused wait frees nothing.
"""

import threading

import plan_model as pm
import pytest

import tilefish
from tilefish import TilefishRuntimeError, _planrun, runtime
from test_planrun import FakeBackend, FakeProvider, Weights
from test_shared_arena import Tensors, pipeline


def _make_runner(ordering: str = "stream", backend=None):
    be = backend or FakeBackend()
    plan = tilefish.plan(pm.block)
    return _planrun.PlanRunner(plan, FakeProvider(), be, ordering=ordering), be


def test_invalid_ordering_is_refused():
    be = FakeBackend()
    plan = tilefish.plan(pm.block)
    for bad in ("none", "fast", "", 123, None):
        with pytest.raises(TilefishRuntimeError, match="ordering= must be 'event' or 'stream'"):
            _planrun.PlanRunner(plan, FakeProvider(), be, ordering=bad)  # type: ignore[arg-type]
        with pytest.raises(TilefishRuntimeError, match="ordering= must be 'event' or 'stream'"):
            runtime.share_arena([pm.block], ordering=bad)  # type: ignore[arg-type]
        with pytest.raises(TilefishRuntimeError, match="ordering= must be 'event' or 'stream'"):
            runtime.prepare(pm.block, ordering=bad)  # type: ignore[arg-type]


def test_stream_ordering_emits_zero_events_eager_and_captured():
    r, be = _make_runner(ordering="stream")
    assert r.ordering == "stream"
    r.prepare(0)
    be.log.clear()

    w = Weights(64)
    be.current = 11
    out = r(*w.args())
    assert out.shape == (64, pm.D_MODEL)
    assert [e for e in be.log if e[0] in ("wait", "record", "event")] == []

    # Same stream under outer graph capture: still 0 wait/record event nodes
    be.capture = True
    be.capture_ident = 42
    be.log.clear()
    out2 = r(*w.args())
    assert out2.shape == (64, pm.D_MODEL)
    assert [e for e in be.log if e[0] in ("wait", "record", "event")] == []
    assert len(be.launches()) > 0
    be.capture = False

    # Compare with default ordering="event": still emits wait and record under capture
    r_ev, be_ev = _make_runner(ordering="event")
    assert r_ev.ordering == "event"
    r_ev.prepare(0)
    be_ev.current = 11
    be_ev.capture = True
    be_ev.capture_ident = 43
    be_ev.log.clear()
    r_ev(*w.args())
    assert ("wait", "event1", 11, True) in be_ev.log
    assert ("record", "event1", 11, True) in be_ev.log


def test_stream_ordering_refuses_stream_switch_and_intra_capture_fork():
    r, be = _make_runner(ordering="stream")
    r.prepare(0)
    w = Weights(64)

    be.current = 17
    r(*w.args())

    # Switching stream on same thread is immediately refused with 0 launches
    be.current = 18
    be.log.clear()
    with pytest.raises(TilefishRuntimeError, match="bound to stream 0x11.*called on stream 0x12"):
        r(*w.args())
    assert be.launches() == []

    # Forked stream inside outer capture is immediately refused too
    be.capture = True
    be.capture_ident = 99
    be.current = 17
    r(*w.args())  # same bound stream succeeds
    be.current = 19
    be.log.clear()
    with pytest.raises(TilefishRuntimeError, match="bound to stream 0x11.*called on stream 0x13"):
        r(*w.args())
    assert be.launches() == []
    be.capture = False


def test_stream_ordering_refuses_second_thread():
    r, be = _make_runner(ordering="stream")
    r.prepare(0)
    w = Weights(64)

    be.current = 21
    r(*w.args())

    caught = []

    def other():
        try:
            r(*w.args())
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    be.log.clear()
    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert len(caught) == 1
    assert isinstance(caught[0], TilefishRuntimeError)
    assert "bound to thread" in str(caught[0])
    assert be.launches() == []


def test_stream_and_event_arenas_are_isolated_on_same_backend():
    be = FakeBackend()
    r_ev, _ = _make_runner(ordering="event", backend=be)
    r_st, _ = _make_runner(ordering="stream", backend=be)
    r_ev.prepare(0)
    r_st.prepare(0)
    a_ev = r_ev.arena_of(0)
    a_st = r_st.arena_of(0)
    assert a_ev is not None and a_st is not None
    assert a_ev is not a_st
    assert a_ev.ordering == "event" and a_ev.event is not None
    assert a_st.ordering == "stream" and a_st.event is None


def test_shared_arena_stream_ordering_across_multiple_plans():
    be = FakeBackend()
    runners = [_planrun.PlanRunner(tilefish.plan(g), FakeProvider(), be) for g in pm.STAGES]
    sa_event = _planrun.SharedArena(runners, ordering="event")
    sa_stream = _planrun.SharedArena(runners, ordering="stream")
    assert sa_stream.ordering == "stream"
    assert sa_event.key != sa_stream.key
    assert "ordering='stream'" in repr(sa_stream)
    assert "ordering=" not in repr(sa_event)

    sa_stream.prepare(0)
    be.current = 31
    be.log.clear()
    t = Tensors(64)
    pipeline(sa_stream, t)
    assert [e for e in be.log if e[0] in ("wait", "record", "event")] == []

    # Switching stream on any second plan of the shared arena is refused immediately
    be.current = 32
    be.log.clear()
    with pytest.raises(TilefishRuntimeError, match="bound to stream 0x1f.*called on stream 0x20"):
        sa_stream.run(pm.stage_mix, t.make((64, pm.D_MODEL)), t.x, *t.weights(pm.stage_mix))
    assert be.launches() == []


def test_clear_caches_waits_for_the_bound_stream_of_a_stream_ordered_arena(monkeypatch):
    """Only the stream the arena is bound to is waited for (a wait on the whole device breaks a CUDA graph another thread is capturing)."""
    be = FakeBackend()
    monkeypatch.setattr(_planrun, "_torch_backend", [be])
    r, _ = _make_runner(ordering="stream", backend=be)
    r.prepare(0)
    be.current = 55
    r(*Weights(64).args())
    be.log.clear()

    _planrun.clear_caches()
    assert [e for e in be.log if e[0].startswith("sync")] == [("sync_streams", 0, (55,))]
    assert r.arena_of(0) is None


def test_clear_caches_releases_nothing_when_the_bound_stream_cannot_be_waited_for(monkeypatch):
    """A refused wait (the bound stream is capturing) frees no arena and resets no runner; the next call, once it can wait, frees it."""
    be = FakeBackend()
    monkeypatch.setattr(_planrun, "_torch_backend", [be])
    r, _ = _make_runner(ordering="stream", backend=be)
    r.prepare(0)
    be.current = 55
    r(*Weights(64).args())
    arena = r.arena_of(0)

    capturing = [True]
    wait = be.synchronize_streams

    def refuse(index, streams):
        if capturing[0]:
            raise TilefishRuntimeError(f"stream {streams[0]:#x} of device {index} is capturing a CUDA graph")
        return wait(index, streams)

    monkeypatch.setattr(be, "synchronize_streams", refuse)
    with pytest.raises(TilefishRuntimeError, match="capturing"):
        _planrun.clear_caches()
    assert r.arena_of(0) is arena and arena in be.arena_registry().values()

    capturing[0] = False
    _planrun.clear_caches()
    assert r.arena_of(0) is None


def test_clear_caches_drains_the_device_for_an_arena_bound_to_a_stream_torch_did_not_make(monkeypatch):
    """A stream torch did not make (an ``ExternalStream``) may have been destroyed, and then its handle may name freed memory: the arena bound to it
    is freed after all the work queued on its device has run (``drain_device``, once per device), without the stream's handle."""
    be = FakeBackend()
    monkeypatch.setattr(_planrun, "_torch_backend", [be])
    a, _ = _make_runner(ordering="stream", backend=be)
    b = _planrun.PlanRunner(tilefish.plan(pm.block), FakeProvider(), be, ordering="stream", name="other")
    a.prepare(0)
    b.prepare(0)
    be.external.update({55, 56})
    be.current = 55
    a(*Weights(64).args())
    be.current = 56
    b(*Weights(64).args())
    assert not a.arena_of(0).bound_owned and not b.arena_of(0).bound_owned
    be.log.clear()

    _planrun.clear_caches()
    assert [e for e in be.log if e[0].startswith(("sync", "drain"))] == [("drain_device", 0)]
    assert a.arena_of(0) is None and b.arena_of(0) is None and not be.arena_registry()


def test_failed_first_call_does_not_bind_stream_ordered_arena():
    r, be = _make_runner(ordering="stream")
    r.prepare(0)
    w = Weights(64)

    # Bad first call (wrong x shape) on stream 101 fails before launch and does not bind the arena
    be.current = 101
    bad_args = (w.make((7, pm.D_MODEL)), *w.args()[1:])
    with pytest.raises(Exception):
        r(*bad_args)
    arena = r.arena_of(0)
    assert arena is not None and arena.bound_stream is None and arena.bound_thread is None

    # First valid call on stream 202 succeeds and binds to stream 202
    be.current = 202
    r(*w.args())
    assert arena.bound_stream == 202
    assert arena.bound_thread == threading.get_ident()


def test_prepare_and_plan_runner_name_isolates_arenas_and_errors_hint_name_and_clear_caches(monkeypatch):
    be = FakeBackend()
    plan = tilefish.plan(pm.block)

    # Invalid name= is refused on PlanRunner and prepare().
    for bad in ("", 123, b"x", True):
        with pytest.raises(TilefishRuntimeError, match="name= of an arena is a non-empty string"):
            _planrun.PlanRunner(plan, FakeProvider(), be, ordering="stream", name=bad)  # type: ignore[arg-type]
        with pytest.raises(TilefishRuntimeError, match="name= of an arena is a non-empty string"):
            runtime.prepare(pm.block, ordering="stream", name=bad)  # type: ignore[arg-type]

    # Passing both arena= and name= to PlanRunner is refused.
    with pytest.raises(TilefishRuntimeError, match="cannot take both arena= and name="):
        _planrun.PlanRunner(plan, FakeProvider(), be, arena=("k", _planrun._plan.carried_layout([plan._doc])), name="x")

    # Separate names allocate independent stream-ordered arenas with independent stream bindings.
    r_default = _planrun.PlanRunner(plan, FakeProvider(), be, ordering="stream")
    r_lane_a = _planrun.PlanRunner(plan, FakeProvider(), be, ordering="stream", name="lane_a")
    r_lane_a2 = _planrun.PlanRunner(plan, FakeProvider(), be, ordering="stream", name="lane_a")
    r_lane_b = _planrun.PlanRunner(plan, FakeProvider(), be, ordering="stream", name="lane_b")
    assert r_default.name is None and r_lane_a.name == "lane_a" and r_lane_b.name == "lane_b"
    assert r_lane_a._arena_key == r_lane_a2._arena_key
    assert len({r_default._arena_key, r_lane_a._arena_key, r_lane_b._arena_key}) == 3

    for r in (r_default, r_lane_a, r_lane_b):
        r.prepare(0)
    assert r_lane_a.arena_of(0) is r_lane_a2.arena_of(0)
    assert len({id(r.arena_of(0)) for r in (r_default, r_lane_a, r_lane_b)}) == 3

    w = Weights(64)
    be.current = 0
    r_default(*w.args())
    # Calling unnamed runner on a different stream fails with hints for name= and clear_caches().
    be.current = 44
    with pytest.raises(TilefishRuntimeError, match=r"prepare\(\.\.\., name=\.\.\.\).*clear_caches\(\)"):
        r_default(*w.args())
    # Named runner on stream 44 succeeds independently; another named runner on stream 55 succeeds too.
    r_lane_a(*w.args())
    be.current = 55
    r_lane_b(*w.args())
    assert r_default.arena_of(0).bound_stream == 0
    assert r_lane_a.arena_of(0).bound_stream == 44
    assert r_lane_b.arena_of(0).bound_stream == 55

    # Thread-mismatch error also hints name= and clear_caches().
    caught = []

    def other():
        try:
            be.current = 44
            r_lane_a(*w.args())
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert len(caught) == 1 and isinstance(caught[0], TilefishRuntimeError)
    assert "prepare(..., name=...)" in str(caught[0]) and "clear_caches()" in str(caught[0])

    # name= is also allowed for ordering="event" (same rule as share_arena) and isolated from ordering="stream".
    r_ev_default = _planrun.PlanRunner(plan, FakeProvider(), be, ordering="event")
    r_ev_a = _planrun.PlanRunner(plan, FakeProvider(), be, ordering="event", name="lane_a")
    r_ev_b = _planrun.PlanRunner(plan, FakeProvider(), be, ordering="event", name="lane_b")
    for r in (r_ev_default, r_ev_a, r_ev_b):
        r.prepare(0)
    assert r_ev_default._arena_key == plan.layout_key
    assert len({r_ev_default._arena_key, r_ev_a._arena_key, r_ev_b._arena_key, r_lane_a._arena_key}) == 4
    assert len({id(r.arena_of(0)) for r in (r_ev_default, r_ev_a, r_ev_b, r_lane_a)}) == 4
    assert r_ev_a.arena_of(0).event is not None and r_ev_b.arena_of(0).event is not None
    assert r_ev_a.arena_of(0).event is not r_ev_b.arena_of(0).event

    # Verify runtime.prepare(..., name=...) threads name= through to PlanRunner (with stubbed torch/runner).
    stub_base = _planrun.PlanRunner(plan, FakeProvider(), be)
    monkeypatch.setattr(_planrun, "_jit_runner", lambda *a, **kw: stub_base)
    monkeypatch.setattr(runtime, "_torch", lambda: type("_T", (), {"cuda": type("_C", (), {"current_device": staticmethod(lambda: 0)})})())
    p_def = runtime.prepare(pm.block, ordering="event")
    assert p_def is stub_base  # default ordering="event", name=None returns cached base unchanged
    p_ev_named = runtime.prepare(pm.block, ordering="event", name="ev_prep")
    p_st_named = runtime.prepare(pm.block, ordering="stream", name="st_prep")
    assert p_ev_named.name == "ev_prep" and p_ev_named.ordering == "event"
    assert p_st_named.name == "st_prep" and p_st_named.ordering == "stream"
    assert p_ev_named.arena_of(0) is not stub_base.arena_of(0)
    assert p_st_named.arena_of(0) is not p_ev_named.arena_of(0)
