"""Cold-start performance & lazy capture tests for multi-layer, multi-bucket plans.

Covers:
1. PlanRunner entry deduplication across layers and buckets (28-layer x 11-bucket transformer),
   plus active `_ir.frontend_scope()` during `_bucket()`, `capture()`, and `WeightedRun.capture()`.
2. Skipping duplicate Python GPU canaries in `mode='replay'` (`use_native=True`) while keeping
   all manifest/spec metadata checks intact.
3. Semantic canary deduplication in `_matmul._canaries_passed` and `_conv._canaries_passed`
   (isomorphic stems share one canary; differing problem/pin/sm/seed/digest do not).
4. `WeightedRun` (`bind_weights`) caching validated weight metadata once across bucket captures
   and reusing a single capture stream per device.
5. `lazy=True` capture: upfront validation, immediate `.outputs` / `.bucket` / `set_devscalar()`,
   deferred single-capture on first `.replay()` (including concurrent threads), and refusal after
   `clear_caches()` or inside an active CUDA graph capture.
6. `@pytest.mark.gpu` integration test verifying bit-exactness of multi-layer multi-bucket
   `bind_weights + capture` for both `lazy=False` and `lazy=True` against eager execution.
"""

import contextlib
import pathlib
import threading
from types import SimpleNamespace

import plan_fakes
import pytest
from fake_torch import FakeTensor
from test_planrun import FakeBackend, FakeProvider

import tilefish
from tilefish import (
    DevScalar,
    Dim,
    Tensor,
    TilefishManifestError,
    TilefishPreconditionError,
    TilefishRuntimeError,
    _conv,
    _cublaslt,
    _cudnn,
    _ir,
    _library,
    _matmul,
    _native_runtime,
    _plan,
    _planrun,
    bf16,
    f32,
    i32,
)
from tilefish._planrun import PlanRunner, ReplayProvider, TorchBackend, weighted

M11 = Dim("M11", buckets=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
H = 256
FFN = 1024


@tilefish.kernel
def _scale_norm(x: Tensor[M11, H, bf16], w: Tensor[H, bf16]) -> Tensor[M11, H, bf16]:
    return x * w


@tilefish.kernel
def _res_add(a: Tensor[M11, H, bf16], b: Tensor[M11, H, bf16]) -> Tensor[M11, H, bf16]:
    return a + b


@tilefish.kernel
def _gated_act(a: Tensor[M11, FFN, bf16], b: Tensor[M11, FFN, bf16]) -> Tensor[M11, FFN, bf16]:
    return (tilefish.silu(a.to(f32)) * b.to(f32)).to(bf16)


@tilefish.library(impl="cublaslt.gemm")
def _proj_h(x: Tensor[M11, H, bf16], w: Tensor[H, H, bf16]) -> Tensor[M11, H, bf16]: ...


@tilefish.library(impl="cublaslt.gemm")
def _proj_up(x: Tensor[M11, H, bf16], w: Tensor[FFN, H, bf16]) -> Tensor[M11, FFN, bf16]: ...


@tilefish.library(impl="cublaslt.gemm")
def _proj_down(x: Tensor[M11, FFN, bf16], w: Tensor[H, FFN, bf16]) -> Tensor[M11, H, bf16]: ...


def _make_transformer_graph(n_layers: int = 28):
    weight_names = []
    params = ["x: Tensor[M11, H, bf16]"]
    for i in range(n_layers):
        for suffix, shape in (
            ("ln1", "Tensor[H, bf16]"),
            ("wq", "Tensor[H, H, bf16]"),
            ("wk", "Tensor[H, H, bf16]"),
            ("wo", "Tensor[H, H, bf16]"),
            ("ln2", "Tensor[H, bf16]"),
            ("wgate", "Tensor[FFN, H, bf16]"),
            ("wup", "Tensor[FFN, H, bf16]"),
            ("wdown", "Tensor[H, FFN, bf16]"),
        ):
            name = f"l{i}_{suffix}"
            weight_names.append(name)
            params.append(f"{name}: {shape}")
    body = ["    h = x"]
    for i in range(n_layers):
        body.append(f"    n1 = _scale_norm(h, l{i}_ln1)")
        body.append(f"    q = _proj_h(n1, l{i}_wq)")
        body.append(f"    k = _proj_h(n1, l{i}_wk)")
        body.append(f"    o = _proj_h(_res_add(q, k), l{i}_wo)")
        body.append("    h = _res_add(h, o)")
        body.append(f"    n2 = _scale_norm(h, l{i}_ln2)")
        body.append(f"    g = _proj_up(n2, l{i}_wgate)")
        body.append(f"    u = _proj_up(n2, l{i}_wup)")
        body.append(f"    d = _proj_down(_gated_act(g, u), l{i}_wdown)")
        body.append("    h = _res_add(h, d)")
    body.append("    return h")
    src = (
        f"@tilefish.graph(inputs=('x',), weights={tuple(weight_names)!r})\n"
        f"def multi_layer_{n_layers}({', '.join(params)}):\n"
        + "\n".join(body)
    )
    ns = dict(globals())
    exec(src, ns)  # noqa: S102 - synthetic test graph builder
    return ns[f"multi_layer_{n_layers}"]


TRANSFORMER_28 = _make_transformer_graph(28)


def _fake_weights_for(plan, base=1 << 36):
    weights = {}
    addr = base
    for b in plan._doc["buffers"]:
        if b["role"] == "weight":
            weights[b["name"]] = FakeTensor(tuple(b["shape"]), b["dtype"], addr)
            addr += 1 << 24
    return weights, addr


def test_28_layer_11_bucket_entry_dedup_and_frontend_scope(tmp_path):
    """A 28-layer x 11-bucket plan resolves/loads each unique kernel and library entry ONCE across all layers and buckets."""
    p = tilefish.plan(TRANSFORMER_28, reuse=True)
    exported = plan_fakes.export(p, tmp_path / "exp")
    loaded = _plan.load_plan(tmp_path / "exp", TRANSFORMER_28, pin=exported.digest)

    frontend_active_in_kernel = []

    class CountingProvider(FakeProvider):
        def __init__(self):
            self.kernel_stems = []
            self.pin_stems = []

        def kernel(self, callee, spec, index):
            frontend_active_in_kernel.append(getattr(_ir._scope, "table", None) is not None)
            self.kernel_stems.append(spec.stem)
            return super().kernel(callee, spec, index)

        def pin(self, spec, index):
            self.pin_stems.append(spec.stem)
            return super().pin(spec, index)

    prov = CountingProvider()
    be = FakeBackend()
    runner = PlanRunner(loaded, prov, be)
    w_tensors, addr = _fake_weights_for(loaded)
    wr = weighted(runner, w_tensors)

    caps = []
    for bv in loaded.buckets():
        x = FakeTensor((bv["M11"], H), "bf16", addr)
        addr += 1 << 24
        caps.append(wr.capture(x))

    # 3 unique kernel stems across 28 layers x 11 buckets (NOT 1,848!)
    assert len(prov.kernel_stems) == 3
    assert set(prov.kernel_stems) == {"_scale_norm", "_res_add", "_gated_act"}
    # _ir.frontend_scope() must be active whenever provider.kernel runs inside capture/_bucket
    assert frontend_active_in_kernel == [True, True, True]
    # 3 library ops x 11 buckets = 33 unique library stems (NOT 1,848!)
    assert len(prov.pin_stems) == 33
    assert len(set(prov.pin_stems)) == 33
    # Backend loads each unique kernel entry once across all 11 buckets
    assert len([e for e in be.log if e[0] == "load"]) == 3
    assert len(caps) == 11 and all(c.captured for c in caps)

    # clear_caches() / _reset() clears the entry cache so a subsequent bucket build reloads cleanly
    runner._reset()
    runner._bucket({"M11": 32}, 0)
    assert len(prov.kernel_stems) == 6
    assert len(prov.pin_stems) == 36


def test_native_replay_skips_duplicate_python_gpu_canary_while_keeping_metadata_checks(tmp_path, monkeypatch):
    """In mode='replay' with TorchBackend (use_native=True), PlanRunner passes canary=False to provider.pin so Python
    does not run a second GPU canary on top of Rust NativeManifest.gemm/conv, while still performing all manifest checks."""
    Rb = Dim("Rb", buckets=[32])

    @tilefish.library(impl="cublaslt.matmul", epilogue="bias")
    def mm_bias(a: Tensor[Rb, 64, bf16], b: Tensor[64, 64, bf16], bias: Tensor[64, bf16]) -> Tensor[Rb, 64, bf16]: ...

    @tilefish.graph(inputs=("a",), weights=("b", "bias"))
    def g_mm(a: Tensor[Rb, 64, bf16], b: Tensor[64, 64, bf16], bias: Tensor[64, bf16]):
        return mm_bias(a, b, bias)

    p = tilefish.plan(g_mm)
    spec = _library.library_specs(mm_bias)[0]
    verification = {
        "formula": "acc + bias",
        "accumulator": "f32-form",
        "operand_sets": 2,
        "elements": 2 * spec.m * spec.n,
        "differ": 0,
        "max_ulp": 0,
    }
    canary = {"seed": 1, "out_digest": "a" * 32}
    built_lib = _library.BuiltLibrary(spec, "sm_103", plan_fakes.FAKE_ALGO, plan_fakes.FAKE_CUBLASLT, plan_fakes.FAKE_SM_COUNT, "measured-exact", verification, canary)
    exported = _planrun.write_export(p, [], [built_lib], tmp_path / "mm", plan_fakes.ARCH, False)

    python_canaries = []
    native_gemm_loads = []

    monkeypatch.setattr(_cublaslt, "version", lambda: plan_fakes.FAKE_CUBLASLT)
    monkeypatch.setattr(_library, "sm_count", lambda index: plan_fakes.FAKE_SM_COUNT)
    monkeypatch.setattr(_library, "_device_index", lambda index: 0 if index is None else int(index))
    monkeypatch.setattr(_matmul, "check_canary", lambda b, index: python_canaries.append(b.stem))
    monkeypatch.setattr(tilefish.runtime, "_torch", lambda: SimpleNamespace())
    monkeypatch.setattr(tilefish.runtime, "_capability", lambda torch, idx: plan_fakes.ARCH)
    monkeypatch.setattr(_native_runtime, "preload_library_entries", lambda *a, **kw: None)
    monkeypatch.setattr(
        _native_runtime,
        "load_gemm",
        lambda manifest, op, buckets, arch, index: native_gemm_loads.append((op, dict(buckets), arch, index)) or SimpleNamespace(name="ng"),
    )

    class StubTorchBackend(TorchBackend):
        def __init__(self):
            self.torch = SimpleNamespace()

        def capability(self, index):
            return plan_fakes.ARCH

        def capturing(self, index):
            return False

    runner = PlanRunner(exported, ReplayProvider(exported.manifest, pinned=True), StubTorchBackend())
    runner._bucket({"Rb": 32}, 0)

    assert python_canaries == [], "Python GPU canary must be skipped when Rust native handles loading"
    assert native_gemm_loads == [("mm_bias", {"Rb": 32}, "sm_103", 0)]

    # Metadata checks (e.g., cuBLASLt version mismatch) must STILL fail even with canary=False!
    monkeypatch.setattr(_cublaslt, "version", lambda: plan_fakes.FAKE_CUBLASLT + 1)
    runner._reset()
    with pytest.raises(TilefishManifestError, match="cuBLASLt"):
        runner._bucket({"Rb": 32}, 0)


def test_semantic_canary_dedup_matmul(monkeypatch):
    """Two isomorphic cublaslt.matmul specs with different stems share a single Python canary run,
    while any semantic difference (shape, dtype, epilogue, beta, algo, sm_count, seed, digest) triggers a new run."""
    Rb = Dim("Rb", buckets=[32, 64])

    @tilefish.library(impl="cublaslt.matmul", epilogue="bias")
    def mm_layer0(a: Tensor[Rb, 64, bf16], b: Tensor[64, 64, bf16], bias: Tensor[64, bf16]) -> Tensor[Rb, 64, bf16]: ...

    @tilefish.library(impl="cublaslt.matmul", epilogue="bias")
    def mm_layer1(a: Tensor[Rb, 64, bf16], b: Tensor[64, 64, bf16], bias: Tensor[64, bf16]) -> Tensor[Rb, 64, bf16]: ...

    @tilefish.library(impl="cublaslt.matmul", epilogue="relu_bias")
    def mm_relu(a: Tensor[Rb, 64, bf16], b: Tensor[64, 64, bf16], bias: Tensor[64, bf16]) -> Tensor[Rb, 64, bf16]: ...

    @tilefish.library(impl="cublaslt.matmul", epilogue="bias", beta=1)
    def mm_beta1(
        a: Tensor[Rb, 64, bf16], b: Tensor[64, 64, bf16], bias: Tensor[64, bf16], c: Tensor[Rb, 64, bf16]
    ) -> Tensor[Rb, 64, bf16]: ...

    monkeypatch.setattr(_matmul, "_canaries_passed", set())
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            device=lambda idx: contextlib.nullcontext(),
            is_current_stream_capturing=lambda: False,
        )
    )
    monkeypatch.setattr(_matmul, "_torch", lambda: fake_torch)
    calls = []
    monkeypatch.setattr(_matmul, "canary_digest", lambda spec, algo, seed, idx: calls.append(spec.stem) or "d" * 32)

    ver = {"kind": "sampled", "samples": 1, "max_ulp": 0, "differ": 0, "formula": "acc + bias"}
    canary = {"seed": 1, "out_digest": "d" * 32}

    def make_built(spec, *, algo=plan_fakes.FAKE_ALGO, sms=148, ver_num=120804, c=None):
        return _library.BuiltLibrary(spec, "sm_103", algo, ver_num, sms, "measured-exact", ver, canary if c is None else c)

    s0_32, s0_64 = _library.library_specs(mm_layer0)
    s1_32, _ = _library.library_specs(mm_layer1)
    s_relu_32, _ = _library.library_specs(mm_relu)
    s_beta_32, _ = _library.library_specs(mm_beta1)

    _matmul.check_canary(make_built(s0_32), 0)
    assert len(calls) == 1
    # Different stem, identical semantics -> deduplicated!
    _matmul.check_canary(make_built(s1_32), 0)
    assert len(calls) == 1
    # Different shape (M=64) -> runs again
    _matmul.check_canary(make_built(s0_64), 0)
    assert len(calls) == 2
    # Different epilogue -> runs again
    _matmul.check_canary(make_built(s_relu_32), 0)
    assert len(calls) == 3
    # Different beta -> runs again
    _matmul.check_canary(make_built(s_beta_32), 0)
    assert len(calls) == 4
    # Different algo -> runs again
    _matmul.check_canary(make_built(s0_32, algo="cd" * 64), 0)
    assert len(calls) == 5
    # Different sm_count -> runs again
    _matmul.check_canary(make_built(s0_32, sms=74), 0)
    assert len(calls) == 6
    # Different seed -> runs again
    _matmul.check_canary(make_built(s0_32, c={"seed": 2, "out_digest": "d" * 32}), 0)
    assert len(calls) == 7
    # Different expected digest -> runs again (and fails on mismatch!)
    with pytest.raises(TilefishManifestError, match="canary"):
        _matmul.check_canary(make_built(s0_32, c={"seed": 1, "out_digest": "0" * 32}), 0)
    assert len(calls) == 8


def test_semantic_canary_dedup_conv(monkeypatch):
    """Two isomorphic cudnn.conv_fwd specs with different stems share a single Python canary run,
    while differing shape/pin/sm_count/workspace/seed/digest do not."""
    T = Dim("T", buckets=[16, 32])

    @tilefish.library(impl="cudnn.conv_fwd", padding=1)
    def conv_layer0(x: Tensor[1, 16, T, bf16], w: Tensor[16, 16, 3, bf16]) -> Tensor[1, 16, T, bf16]: ...

    @tilefish.library(impl="cudnn.conv_fwd", padding=1)
    def conv_layer1(x: Tensor[1, 16, T, bf16], w: Tensor[16, 16, 3, bf16]) -> Tensor[1, 16, T, bf16]: ...

    monkeypatch.setattr(_conv, "_canaries_passed", set())
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            device=lambda idx: contextlib.nullcontext(),
            is_current_stream_capturing=lambda: False,
        )
    )
    monkeypatch.setattr(_cudnn, "_torch", lambda: fake_torch)
    calls = []
    monkeypatch.setattr(_conv, "canary_digest", lambda spec, pin, seed, idx: calls.append(spec.stem) or "e" * 32)

    pin1 = _cudnn.LegacyPin(algo=0)
    pin2 = _cudnn.LegacyPin(algo=1)
    canary = {"seed": 1, "y_digest": "e" * 32}

    c0_16, c0_32 = _conv.conv_specs(conv_layer0)
    c1_16, _ = _conv.conv_specs(conv_layer1)

    _conv.check_canary(_conv.BuiltConv(c0_16, "sm_103", pin1, 91002, 148, canary), 0)
    assert len(calls) == 1
    # Different stem, identical semantics -> deduplicated!
    _conv.check_canary(_conv.BuiltConv(c1_16, "sm_103", pin1, 91002, 148, canary), 0)
    assert len(calls) == 1
    # Different shape (T=32) -> runs again
    _conv.check_canary(_conv.BuiltConv(c0_32, "sm_103", pin1, 91002, 148, canary), 0)
    assert len(calls) == 2
    # Different pin -> runs again
    _conv.check_canary(_conv.BuiltConv(c0_16, "sm_103", pin2, 91002, 148, canary), 0)
    assert len(calls) == 3
    # Different sm_count -> runs again
    _conv.check_canary(_conv.BuiltConv(c0_16, "sm_103", pin1, 91002, 74, canary), 0)
    assert len(calls) == 4
    # Different seed -> runs again
    _conv.check_canary(_conv.BuiltConv(c0_16, "sm_103", pin1, 91002, 148, {"seed": 2, "y_digest": "e" * 32}), 0)
    assert len(calls) == 5
    # Different digest -> runs again and raises on mismatch
    with pytest.raises(TilefishManifestError, match="canary"):
        _conv.check_canary(_conv.BuiltConv(c0_16, "sm_103", pin1, 91002, 148, {"seed": 1, "y_digest": "0" * 32}), 0)
    assert len(calls) == 6


def test_weighted_run_validates_weights_once_across_multiple_bucket_captures(monkeypatch):
    """Bound weights are validated once in bind_weights/weighted() and NOT re-validated across 11 bucket captures."""
    p = tilefish.plan(TRANSFORMER_28, reuse=True)
    be = FakeBackend()
    runner = PlanRunner(p, FakeProvider(), be)
    w_tensors, addr = _fake_weights_for(p)

    orig_tensor_info = _planrun.tensor_info
    checked_names = []

    def counting_tensor_info(name, t):
        checked_names.append(name)
        return orig_tensor_info(name, t)

    monkeypatch.setattr(_planrun, "tensor_info", counting_tensor_info)

    wr = weighted(runner, w_tensors)
    assert len(checked_names) == len(w_tensors)  # 224 weights checked once at bind_weights
    checked_names.clear()

    for bv in p.buckets():
        x = FakeTensor((bv["M11"], H), "bf16", addr)
        addr += 1 << 24
        wr.capture(x)

    # Only the dynamic input 'x' is validated on each of the 11 bucket captures (NOT the 224 weights!)
    assert checked_names == ["x"] * 11

    # Invalid dynamic input (wrong device) is still caught!
    bad_x = FakeTensor((32, H), "bf16", addr)
    bad_x.device = "cuda:1"
    with pytest.raises(TilefishPreconditionError, match="different devices"):
        wr.capture(bad_x)


def test_capture_stream_reused_across_buckets():
    """PlanRunner reuses a single non-default capture stream per device across bucket captures when stream=None."""

    class StreamTrackingBackend(FakeBackend):
        def __init__(self):
            super().__init__()
            self.created_streams = []
            self.captured_streams = []

        def new_capture_stream(self, index):
            s = SimpleNamespace(index=index, ident=len(self.created_streams) + 100)
            self.created_streams.append(s)
            return s

        def capture_graph(self, index, stream, enqueue):
            self.captured_streams.append(stream)
            return super().capture_graph(index, stream.ident if stream is not None else None, enqueue)

    p = tilefish.plan(TRANSFORMER_28, reuse=True)
    be = StreamTrackingBackend()
    runner = PlanRunner(p, FakeProvider(), be)
    w_tensors, addr = _fake_weights_for(p)
    wr = weighted(runner, w_tensors)

    for bv in p.buckets():
        x = FakeTensor((bv["M11"], H), "bf16", addr)
        addr += 1 << 24
        wr.capture(x)

    assert len(be.created_streams) == 1
    assert len(be.captured_streams) == 11
    assert all(s is be.created_streams[0] for s in be.captured_streams)


def test_lazy_capture_defers_work_exposes_outputs_and_is_thread_safe():
    """lazy=True validates upfront, exposes outputs & devscalars immediately, captures once on first replay (thread-safely), and replays thereafter."""
    Rb = Dim("Rb", buckets=[8, 16])

    @tilefish.kernel
    def add_scaled(x: Tensor[Rb, 64, f32], w: Tensor[64, f32], n: DevScalar[i32]) -> Tensor[Rb, 64, f32]:
        return x * w

    @tilefish.graph(inputs=("x",), weights=("w",))
    def g_lazy(x: Tensor[Rb, 64, f32], w: Tensor[64, f32], n: DevScalar[i32]):
        return add_scaled(x, w, n)

    p = tilefish.plan(g_lazy)
    be = FakeBackend()
    kernel_calls = []

    class TrackingProvider(FakeProvider):
        def kernel(self, callee, spec, index):
            kernel_calls.append(spec.stem)
            return super().kernel(callee, spec, index)

    runner = PlanRunner(p, TrackingProvider(), be)
    w = FakeTensor((64,), "f32", 1 << 36)
    x8 = FakeTensor((8, 64), "f32", 2 << 36)
    x16 = FakeTensor((16, 64), "f32", 3 << 36)
    wr = weighted(runner, {"w": w})

    # Non-bool lazy= is refused
    with pytest.raises(TilefishRuntimeError, match="lazy= is True or False"):
        wr.capture(x8, devscalars={"n": 1}, lazy="yes")  # type: ignore[arg-type]

    # Upfront validation still catches bad bucket and overlapping output before returning!
    with pytest.raises(TilefishPreconditionError, match="not one of the buckets"):
        wr.capture(FakeTensor((12, 64), "f32", 4 << 36), devscalars={"n": 1}, lazy=True)
    with pytest.raises(TilefishPreconditionError, match="overlaps"):
        wr.capture(x8, devscalars={"n": 1}, outputs=x8, lazy=True)

    cap8 = wr.capture(x8, devscalars={"n": 1}, lazy=True)
    cap16 = wr.capture(x16, devscalars={"n": 2}, lazy=True)

    # Immediate outputs & bucket availability, ZERO graph captures or binary loads yet!
    assert not cap8.captured and not cap16.captured
    assert cap8.bucket == {"Rb": 8} and cap16.bucket == {"Rb": 16}
    assert cap8.outputs.shape == (8, 64) and cap16.outputs.shape == (16, 64)
    assert be.graphs == 0 and kernel_calls == []
    assert not be.launches()

    # set_devscalar works BEFORE the first replay
    cap8.set_devscalar("n", 7)

    # First replay triggers capture once and replays using the updated devscalar
    cap8.replay()
    assert cap8.captured and not cap16.captured
    assert be.graphs == 1 and len(kernel_calls) == 1
    assert any(e == ("devscalar", 0, 7, False) for e in be.log)
    assert sum(1 for e in be.log if e[0] == "graph") == 1
    # Output pointer written by the captured graph matches the upfront cap8.outputs pointer!
    capture_launch = be.launches()[0]
    assert capture_launch[3][3] == ("pointer", cap8.outputs.data_ptr())

    # Second replay does NOT re-capture
    cap8.replay()
    assert be.graphs == 1
    assert sum(1 for e in be.log if e[0] == "graph") == 2

    # Concurrent first replay of cap16 from multiple threads captures EXACTLY ONCE!
    barrier = threading.Barrier(4)
    errors = []

    def worker():
        try:
            barrier.wait(timeout=5)
            cap16.replay()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert errors == []
    assert cap16.captured
    assert be.graphs == 2  # cap8 once + cap16 once (never double-captured!)
    assert sum(1 for e in be.log if e[0] == "graph" and e[1] == "graph2") == 4

    # Refused inside an active CUDA graph capture even when not yet materialized
    cap8_unmat = wr.capture(x8, devscalars={"n": 1}, lazy=True)
    be.capture = True
    with pytest.raises(TilefishRuntimeError, match="not replayed while the stream captures"):
        cap8_unmat.replay()
    be.capture = False
    assert not cap8_unmat.captured and be.graphs == 2

    # Refused after clear_caches() even before materialization
    _planrun.clear_caches()
    with pytest.raises(TilefishRuntimeError, match="clear_caches"):
        cap8_unmat.replay()
    assert not cap8_unmat.captured and be.graphs == 2


def test_lazy_capture_validates_taps_upfront_and_captures_them_on_first_replay():
    """taps= passed to lazy=True capture is validated upfront (unknown buffer, overlap) and copied during deferred capture."""
    Rb = Dim("Rb", buckets=[8])

    @tilefish.kernel
    def k_add1(x: Tensor[Rb, 64, f32], w: Tensor[64, f32]) -> Tensor[Rb, 64, f32]:
        return x + w

    @tilefish.graph(inputs=("x",), weights=("w",))
    def g_tap(x: Tensor[Rb, 64, f32], w: Tensor[64, f32]):
        mid = k_add1(x, w)
        return k_add1(mid, w)

    p = tilefish.plan(g_tap)
    be = FakeBackend()
    runner = PlanRunner(p, FakeProvider(), be)
    w = FakeTensor((64,), "f32", 1 << 36)
    x = FakeTensor((8, 64), "f32", 2 << 36)
    tap_buf = FakeTensor((8, 64), "f32", 3 << 36)
    wr = weighted(runner, {"w": w})

    with pytest.raises(TilefishRuntimeError, match="taps= names 'no_such_buf'"):
        wr.capture(x, taps={"no_such_buf": tap_buf}, lazy=True)
    with pytest.raises(TilefishPreconditionError, match="overlaps"):
        wr.capture(x, taps={"t0": x}, lazy=True)

    cap = wr.capture(x, taps={"t0": tap_buf}, lazy=True)
    assert not cap.captured and be.graphs == 0
    cap.replay()
    assert cap.captured and be.graphs == 1
    assert any(e[0] == "copy" and e[1] == tap_buf.data_ptr() for e in be.log)


def test_load_plan_preserves_staleness_detection_and_reuses_resolved_steps(tmp_path):
    """load_plan still refuses a stale graph while skipping redundant self-validation and populating resolved steps for PlanRunner."""
    Rb = Dim("Rb", buckets=[8, 16])

    @tilefish.kernel
    def k_v1(x: Tensor[Rb, 64, f32], w: Tensor[64, f32]) -> Tensor[Rb, 64, f32]:
        return x * w

    @tilefish.kernel
    def k_v2(x: Tensor[Rb, 64, f32], w: Tensor[64, f32]) -> Tensor[Rb, 64, f32]:
        return x + w

    @tilefish.graph(name="stale_check", inputs=("x",), weights=("w",))
    def g_v1(x: Tensor[Rb, 64, f32], w: Tensor[64, f32]):
        return k_v1(x, w)

    @tilefish.graph(name="stale_check", inputs=("x",), weights=("w",))
    def g_v2(x: Tensor[Rb, 64, f32], w: Tensor[64, f32]):
        return k_v2(x, w)

    exp_dir = tmp_path / "stale_exp"
    exported = plan_fakes.export(tilefish.plan(g_v1), exp_dir)
    loaded = _plan.load_plan(exp_dir, g_v1, pin=exported.digest)
    assert loaded._resolved, "load_plan must carry pre-resolved step bounds for PlanRunner"
    with pytest.raises(TilefishManifestError, match="stale|first difference"):
        _plan.load_plan(exp_dir, g_v2, pin=exported.digest)


@pytest.mark.gpu
def test_gpu_multi_layer_multi_bucket_bind_weights_capture_eager_and_lazy(tmp_path):
    """GPU integration: exported multi-layer, multi-bucket graph with bind_weights + capture (lazy=False & lazy=True)
    produces bit-exact outputs vs eager replay."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    B = Dim("B", buckets=[16, 32, 64])

    @tilefish.kernel
    def scale_k(x: Tensor[B, 64, bf16], w: Tensor[64, bf16]) -> Tensor[B, 64, bf16]:
        return x * w

    @tilefish.kernel
    def add_k(a: Tensor[B, 64, bf16], b: Tensor[B, 64, bf16]) -> Tensor[B, 64, bf16]:
        return a + b

    @tilefish.library(impl="cublaslt.gemm")
    def proj_k(x: Tensor[B, 64, bf16], w: Tensor[64, 64, bf16]) -> Tensor[B, 64, bf16]: ...

    @tilefish.graph(inputs=("x",), weights=("ln0", "w0", "ln1", "w1", "ln2", "w2", "ln3", "w3"))
    def mini_stack(
        x: Tensor[B, 64, bf16],
        ln0: Tensor[64, bf16],
        w0: Tensor[64, 64, bf16],
        ln1: Tensor[64, bf16],
        w1: Tensor[64, 64, bf16],
        ln2: Tensor[64, bf16],
        w2: Tensor[64, 64, bf16],
        ln3: Tensor[64, bf16],
        w3: Tensor[64, 64, bf16],
    ):
        h = add_k(x, proj_k(scale_k(x, ln0), w0))
        h = add_k(h, proj_k(scale_k(h, ln1), w1))
        h = add_k(h, proj_k(scale_k(h, ln2), w2))
        h = add_k(h, proj_k(scale_k(h, ln3), w3))
        return h

    exp_dir = pathlib.Path(tmp_path) / "mini_stack"
    exported = tilefish.runtime.export(mini_stack, exp_dir, reuse=True)

    g = torch.Generator(device="cuda").manual_seed(42)
    weights = {}
    for i in range(4):
        weights[f"ln{i}"] = torch.randn(64, dtype=torch.bfloat16, device="cuda", generator=g) * 0.1
        weights[f"w{i}"] = torch.randn(64, 64, dtype=torch.bfloat16, device="cuda", generator=g) * 0.1

    wr = tilefish.runtime.bind_weights(mini_stack, weights, mode="replay", plan=exp_dir, pin=exported.digest)

    for b in (16, 32, 64):
        x = torch.randn(b, 64, dtype=torch.bfloat16, device="cuda", generator=g)
        eager = wr.run(x)

        cap_eager = wr.capture(x, lazy=False)
        assert cap_eager.captured
        cap_eager.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_eager.outputs, eager)

        cap_lazy = wr.capture(x, lazy=True)
        assert not cap_lazy.captured
        assert cap_lazy.outputs.shape == (b, 64)
        cap_lazy.replay()
        assert cap_lazy.captured
        torch.cuda.synchronize()
        assert torch.equal(cap_lazy.outputs, eager)

        # Mutate input in place and replay again to confirm replay uses the captured graph
        x.copy_(torch.randn(b, 64, dtype=torch.bfloat16, device="cuda", generator=g))
        eager2 = wr.run(x)
        cap_lazy.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_lazy.outputs, eager2)
