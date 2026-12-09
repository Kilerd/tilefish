"""GPU tests: a stream's cached workspace is never handed to another stream that the driver gave the same handle.

A raw stream (made with ``cuStreamCreate``, given as ``stream=<int>`` or wrapped in ``torch.cuda.ExternalStream``) may be destroyed while launches are
still queued on it, and the driver hands its handle to the next stream it makes (measured: on the very next ``cuStreamCreate``, with the work still
queued). A workspace cached by stream handle then went to the new stream while the destroyed stream's queued launches still used it: two streams that
run at the same time shared one scratch buffer, and their results came out wrong without an error.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
drv = pytest.importorskip("cuda.bindings.driver")

import conv_kernels as ck  # noqa: E402
import launch_kernels as lk  # noqa: E402
import plan_model as pm  # noqa: E402
from gpu_util import randn  # noqa: E402

import tilefish  # noqa: E402
from tilefish import _native_runtime, runtime  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

NON_BLOCKING = 1  # CU_STREAM_NON_BLOCKING
F32 = torch.float32


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("stream_identity")
    scratch = runtime.export(lk.desc_scale, d / "scratch")
    gemm = runtime.export(pm.gemm_o, d / "gemm")
    conv = runtime.export(ck.conv_k7_dil, d / "conv")
    yield {
        "scratch": (d / "scratch", scratch.digest),
        "gemm": (d / "gemm", gemm.digest),
        "conv": (d / "conv", conv.digest),
    }
    runtime.clear_caches()


def raw_stream() -> int:
    err, raw = drv.cuStreamCreate(NON_BLOCKING)
    assert err == drv.CUresult.CUDA_SUCCESS
    return int(raw)


def stream_with_handle(handle: int) -> "int | None":
    """A new stream that the driver gave ``handle`` (that of a stream just destroyed), or ``None`` when 512 new streams did not get it; the streams
    made meanwhile are destroyed."""
    made = []
    try:
        for _ in range(512):
            raw = raw_stream()
            if raw == handle:
                return raw
            made.append(raw)
    finally:
        for raw in made:
            drv.cuStreamDestroy(drv.CUstream(raw))
    return None


def _reset_workspace_cache() -> None:
    """Clear the cached workspaces and reset the MRU key together."""
    with _native_runtime._lock:
        _native_runtime._workspaces.clear()
        _native_runtime._workspace_mru_key = None


def workspaces(kind: str) -> dict:
    """The cached workspaces of ``kind``, by identity of the tensor."""
    return {id(t): t for k, t in _native_runtime._workspaces.items() if k[1] == kind}


@pytest.mark.parametrize("api", ["runner_int", "runner_external", "run", "gemm", "conv"])
def test_a_stream_given_a_destroyed_streams_handle_does_not_get_its_workspace(built, api):
    """A raw stream runs four launches behind a second of work, and is destroyed with them queued; the next stream made gets its handle, and its four
    launches start when that work ends, at the same time as the queued ones. Its launches get a workspace of their own (not the one the destroyed
    stream's queued launches use), and every result is right. ``api``: an ``OpRunner`` given ``stream=<int>``, the same runner on an
    ``ExternalStream``, ``tilefish.run(mode="replay")`` (a kernel's scratch), a pinned cuBLASLt GEMM, and a pinned cuDNN convolution."""
    runtime.clear_caches()
    if api == "gemm":
        d, pin = built["gemm"]
        kind = "gemm"
        x = randn((64, pm.D_MODEL), torch.bfloat16, seed=1)
        x2 = randn((64, pm.D_MODEL), torch.bfloat16, seed=2)
        w = randn((pm.D_MODEL, pm.D_MODEL), torch.bfloat16, seed=3)
        ref = tilefish.run(pm.gemm_o, x, w, mode="replay", manifest=d, pin=pin)
        ref2 = tilefish.run(pm.gemm_o, x2, w, mode="replay", manifest=d, pin=pin)

        def launch(inp, raw, stream):
            with torch.cuda.stream(stream):
                return tilefish.run(pm.gemm_o, inp, w, mode="replay", manifest=d, pin=pin)

    elif api == "conv":
        d, pin = built["conv"]
        kind = "conv"
        x, w = ck.operands(ck.conv_k7_dil, {"T": 64}, seed=1)
        x2, _ = ck.operands(ck.conv_k7_dil, {"T": 64}, seed=3)
        ref = tilefish.run(ck.conv_k7_dil, x, w, mode="replay", manifest=d, pin=pin)
        ref2 = tilefish.run(ck.conv_k7_dil, x2, w, mode="replay", manifest=d, pin=pin)

        def launch(inp, raw, stream):
            with torch.cuda.stream(stream):
                return tilefish.run(ck.conv_k7_dil, inp, w, mode="replay", manifest=d, pin=pin)

    else:
        d, pin = built["scratch"]
        kind = "kernel_scratch"
        x = randn((64 * 256, 64), F32, seed=1)
        x2 = randn((64 * 256, 64), F32, seed=2) + 3.0
        ref, ref2 = x * 2.0, x2 * 2.0
        runner = runtime.prepare_op(lk.desc_scale, manifest=d, pin=pin)

        def launch(inp, raw, stream):
            with torch.cuda.stream(stream):
                out = torch.full_like(inp, float("nan"))
            if api == "runner_int":
                return runner(inp, outputs=out, stream=raw)
            with torch.cuda.stream(stream):
                if api == "runner_external":
                    return runner(inp, outputs=out)
                return tilefish.run(lk.desc_scale, inp, mode="replay", manifest=d, pin=pin, outputs=out)

    warm = torch.cuda.Stream()
    for attempt in range(4):  # (the driver does not always hand the handle out again soon enough: then once more, from an empty cache)
        torch.cuda.synchronize()
        _reset_workspace_cache()
        launch(x, int(warm.cuda_stream), warm)  # (what a first call does once, outside the timed part)
        torch.cuda.synchronize()
        before = workspaces(kind)  # (the warm-up run's own)
        old = raw_stream()
        s_old = torch.cuda.ExternalStream(old)
        opened = torch.cuda.Event()
        done = torch.cuda.Event()
        with torch.cuda.stream(s_old):
            torch.cuda._sleep(int(2e9) * (attempt + 1))
            opened.record(s_old)
        outs = [launch(x, old, s_old) for _ in range(4)]
        done.record(s_old)
        used_by_old = {k: t for k, t in workspaces(kind).items() if k not in before}
        assert len(used_by_old) == 1
        drv.cuStreamDestroy(drv.CUstream(old))
        new = stream_with_handle(old)
        if new is not None and not done.query():
            s_new = torch.cuda.ExternalStream(new)
            s_new.wait_event(opened)  # (its launches start when the work the queued ones wait for ends)
            outs_new = [launch(x2, new, s_new) for _ in range(4)]
            if not done.query():
                used_by_new = {k: t for k, t in workspaces(kind).items() if k not in used_by_old and k not in before}
                break
        torch.cuda.synchronize()
        if new is not None:
            drv.cuStreamDestroy(drv.CUstream(new))
    else:
        pytest.skip("the driver did not hand out the handle of the destroyed stream again while its launches were queued")

    torch.cuda.synchronize()
    drv.cuStreamDestroy(drv.CUstream(new))

    assert used_by_new, "the new stream got the workspace the destroyed stream's queued launches still used"
    old_ws = next(iter(used_by_old.values()))
    for t in used_by_new.values():
        lo, hi = t.data_ptr(), t.data_ptr() + t.numel()
        assert hi <= old_ws.data_ptr() or old_ws.data_ptr() + old_ws.numel() <= lo
    bad = sum(not torch.equal(o, ref) for o in outs) + sum(not torch.equal(o, ref2) for o in outs_new)
    assert bad == 0, f"{bad} of 8 results wrong"
