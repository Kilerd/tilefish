"""GPU tests for PlanRunner native eager fast path (`NativePlanExecutor`, `prepare()` runner, pinned cache)."""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("cuda.bindings.driver")

import plan_model as pm  # noqa: E402
import tilefish  # noqa: E402
from tilefish import TilefishPreconditionError, TilefishRuntimeError, TilefishTypeError, _planrun, runtime  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.fixture(scope="module")
def exported_block(tmp_path_factory):
    d = tmp_path_factory.mktemp("block_eager")
    p = runtime.export(pm.block, d)
    yield d, p
    _planrun.clear_caches()


@pytest.fixture(scope="module")
def weights():
    return pm.weights()


def _args_of(m: int, n_val, weights_dict, seed: int = 11):
    x = pm.activations(m, seed=seed)
    return (x, n_val, *(weights_dict[k] for k in pm.WEIGHT_NAMES))


def test_prepare_returns_callable_runner_and_matches_jit_across_buckets(exported_block, weights):
    directory, p = exported_block
    _planrun.clear_caches()

    runner = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest)
    assert isinstance(runner, _planrun.PlanRunner)
    assert callable(runner)

    for m in pm.BUCKETS:
        args = _args_of(m, m // 2, weights, seed=m)
        ref = tilefish.run(pm.block, *args, mode="jit")

        # Auto-allocated output via callable runner
        y_auto = runner(*args)
        torch.cuda.synchronize()
        assert same_bytes(y_auto, ref)

        # Pre-allocated single output tensor
        y_pre = torch.empty_like(ref)
        ret = runner(*args, outputs=y_pre)
        torch.cuda.synchronize()
        assert ret is y_pre
        assert same_bytes(y_pre, ref)

        # Dict outputs mapping and list outputs
        y_dict = torch.empty_like(ref)
        assert runner(*args, outputs={"out0": y_dict}) is y_dict
        torch.cuda.synchronize()
        assert same_bytes(y_dict, ref)

        y_list = torch.empty_like(ref)
        assert runner(*args, outputs=[y_list]) is y_list
        torch.cuda.synchronize()
        assert same_bytes(y_list, ref)

        # Keyword arguments + CPU/CUDA DevScalar tensors
        n_cpu = torch.tensor(m // 2, dtype=torch.int32)
        n_cuda = torch.tensor([m // 2], dtype=torch.int32, device="cuda")
        y_cpu_ds = runner(args[0], n_cpu, *args[2:])
        y_cuda_ds = runner(args[0], n_cuda, *args[2:])
        torch.cuda.synchronize()
        assert same_bytes(y_cpu_ds, ref)
        assert same_bytes(y_cuda_ds, ref)


def test_pinned_tilefish_run_zero_scandir_after_warmup_and_bit_identical(exported_block, weights, monkeypatch):
    directory, p = exported_block
    _planrun.clear_caches()

    args = _args_of(64, 37, weights, seed=5)
    expected = tilefish.run(pm.block, *args, mode="jit")
    out = torch.empty_like(expected)

    # First call loads & verifies
    assert tilefish.run(pm.block, *args, mode="replay", plan=directory, pin=p.digest, outputs=out) is out
    torch.cuda.synchronize()
    assert same_bytes(out, expected)

    scandir_calls = 0
    real_scandir = os.scandir

    def counting_scandir(path):
        nonlocal scandir_calls
        scandir_calls += 1
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", counting_scandir)
    out.zero_()
    assert tilefish.run(pm.block, *args, mode="replay", plan=directory, pin=p.digest, outputs=out) is out
    torch.cuda.synchronize()
    assert scandir_calls == 0
    assert same_bytes(out, expected)


def test_native_executor_preconditions_fail_closed(exported_block, weights):
    directory, p = exported_block
    runner = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest)

    args = list(_args_of(64, 32, weights, seed=9))
    sentinel = torch.full((64, pm.D_MODEL), 1.0, dtype=torch.bfloat16, device="cuda")
    kept = sentinel.clone()

    # Wrong bucket
    with pytest.raises(TilefishPreconditionError, match="not one of the buckets") as e:
        runner(*_args_of(48, 32, weights))
    assert e.value.kind == "bucket"

    # Wrong dtype
    bad_dtype = list(args)
    bad_dtype[0] = args[0].float()
    with pytest.raises(TilefishPreconditionError) as e:
        runner(*bad_dtype, outputs=sentinel)
    assert e.value.kind == "dtype"

    # Non-contiguous input
    bad_nc = list(args)
    bad_nc[0] = args[0].t().contiguous().t()
    with pytest.raises(TilefishPreconditionError) as e:
        runner(*bad_nc, outputs=sentinel)
    assert e.value.kind == "contiguous"

    # Negated view
    bad_neg = list(args)
    bad_neg[0] = torch.neg(args[0])
    # torch.neg materializes; make a lazy negated view via complex or check _neg_view if available
    if hasattr(args[0], "_neg_view"):
        bad_neg[0] = args[0]._neg_view()
        with pytest.raises(TilefishTypeError, match="negated view"):
            runner(*bad_neg, outputs=sentinel)

    # Freed / zero-resized storage
    empty_storage = torch.empty((64, pm.D_MODEL), dtype=torch.bfloat16, device="cuda")
    empty_storage.untyped_storage().resize_(0)
    bad_freed = list(args)
    bad_freed[0] = empty_storage
    with pytest.raises(TilefishTypeError, match="data pointer is 0"):
        runner(*bad_freed, outputs=sentinel)

    # Non-integer float for i32 devscalar
    with pytest.raises(TilefishPreconditionError, match=r"the device scalar 'n' is 3.7, which is not an integer that fits i32"):
        runner(args[0], 3.7, *args[2:], outputs=sentinel)

    # Unaligned weight (step precondition) launches nothing
    big = torch.empty(pm.D_FF * pm.D_MODEL + 8, dtype=torch.bfloat16, device="cuda")
    shifted = big[1 : 1 + pm.D_FF * pm.D_MODEL].view(pm.D_FF, pm.D_MODEL)
    shifted.copy_(weights["w_up"])
    bad_align = list(args)
    bad_align[2 + pm.WEIGHT_NAMES.index("w_up")] = shifted
    with pytest.raises(TilefishPreconditionError, match="not aligned to 16 bytes") as e:
        runner(*bad_align, outputs=sentinel)
    assert e.value.kind == "pointer_alignment"

    # Output aliases input
    with pytest.raises(TilefishPreconditionError, match="overlaps"):
        runner(*args, outputs=args[0])

    torch.cuda.synchronize()
    assert same_bytes(sentinel, kept)


def test_prepared_runner_captures_in_cuda_graph(exported_block, weights):
    directory, p = exported_block
    runner = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest)

    n_t = torch.tensor(41, dtype=torch.int32, device="cuda")
    args = _args_of(64, n_t, weights, seed=13)
    expected = runner(*args)
    torch.cuda.synchronize()

    out = torch.empty_like(expected)
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        # Host devscalar refused under capture
        with pytest.raises(TilefishRuntimeError, match="host value"):
            g_bad = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_bad, stream=s):
                runner(args[0], 41, *args[2:], outputs=out)
        with torch.cuda.graph(g, stream=s):
            runner(*args, outputs=out)
    out.zero_()
    with torch.cuda.stream(s):
        g.replay()
    s.synchronize()
    assert same_bytes(out, expected)


def test_native_executor_refuses_shrunk_storage_input_and_output(exported_block, weights):
    directory, p = exported_block
    runner = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest)

    good = list(_args_of(64, 32, weights, seed=17))
    ref = runner(*good)
    torch.cuda.synchronize()

    # 1. Shrunk non-zero storage on an input tensor must be refused by both native and Python paths.
    shrunk_x = torch.empty((64, pm.D_MODEL), dtype=torch.bfloat16, device="cuda")
    shrunk_x.untyped_storage().resize_(64)
    bad_in = [shrunk_x, *good[1:]]
    for extra_kw in ({}, {"taps": {}}):
        with pytest.raises(TilefishTypeError, match="storage"):
            runner(*bad_in, **extra_kw)

    # 2. Shrunk non-zero storage on an output tensor must be refused with zero neighbor overwrites.
    for extra_kw in ({"taps": {}}, {}):
        fill = [torch.full((256,), 7.0, dtype=torch.bfloat16, device="cuda") for _ in range(512)]
        shrunk_out = torch.empty_like(ref)
        shrunk_out.untyped_storage().resize_(512)
        sentinels = [torch.full((256,), 7.0, dtype=torch.bfloat16, device="cuda") for _ in range(256)]
        others = fill + sentinels
        torch.cuda.synchronize()

        with pytest.raises(TilefishTypeError, match="storage"):
            runner(*good, outputs=shrunk_out, **extra_kw)
        torch.cuda.synchronize()
        assert all(bool((s == 7.0).all()) for s in others)

    # 3. Shrunk non-zero storage on a device-scalar tensor must also be refused.
    shrunk_n = torch.tensor(32, dtype=torch.int32, device="cuda")
    shrunk_n.untyped_storage().resize_(2)
    bad_ds = [good[0], shrunk_n, *good[2:]]
    for extra_kw in ({}, {"taps": {}}):
        with pytest.raises(TilefishTypeError, match="storage"):
            runner(*bad_ds, **extra_kw)


def test_native_vs_python_error_type_and_kind_parity(exported_block, weights):
    directory, p = exported_block
    runner = runtime.prepare(pm.block, mode="replay", plan=directory, pin=p.digest)

    good = list(_args_of(64, 32, weights, seed=23))
    ref = runner(*good)
    torch.cuda.synchronize()

    def mod(idx, val):
        a = list(good)
        a[idx] = val
        return a

    def iw(name: str) -> int:
        return 2 + pm.WEIGHT_NAMES.index(name)

    shrunk = torch.empty((64, pm.D_MODEL), dtype=torch.bfloat16, device="cuda")
    shrunk.untyped_storage().resize_(64)
    freed = torch.empty((64, pm.D_MODEL), dtype=torch.bfloat16, device="cuda")
    freed.untyped_storage().resize_(0)
    big = torch.empty(pm.D_FF * pm.D_MODEL + 8, dtype=torch.bfloat16, device="cuda")
    unal = big[1 : 1 + pm.D_FF * pm.D_MODEL].view(pm.D_FF, pm.D_MODEL)
    all_cpu = [good[0].cpu(), good[1], *(t.cpu() for t in good[2:])]

    cases = {
        "bucket M=48": (_args_of(48, 32, weights), {}),
        "dtype x f32": (mod(0, good[0].float()), {}),
        "dtype x f64": (mod(0, good[0].double()), {}),
        "rank x 1-D": (mod(0, good[0].reshape(-1)), {}),
        "non-contiguous x": (mod(0, good[0].t().contiguous().t()), {}),
        "static dim w_ln1 D+1": (mod(iw("w_ln1"), torch.ones(pm.D_MODEL + 1, dtype=torch.bfloat16, device="cuda")), {}),
        "static dim w_ln1 D+1 explicit outputs": (
            mod(iw("w_ln1"), torch.ones(pm.D_MODEL + 1, dtype=torch.bfloat16, device="cuda")),
            {"outputs": torch.empty_like(ref)},
        ),
        "cpu x": (mod(0, good[0].cpu()), {}),
        "cpu weight w_ln1": (mod(iw("w_ln1"), good[iw("w_ln1")].cpu()), {}),
        "all cpu": (all_cpu, {}),
        "list as weight": (mod(iw("w_o"), [1, 2, 3]), {}),
        "freed x": (mod(0, freed), {}),
        "storage shrunk x": (mod(0, shrunk), {}),
        "unaligned w_up": (mod(iw("w_up"), unal), {}),
        "n=3.7": (mod(1, 3.7), {}),
        "n=2**31": (mod(1, 2**31), {}),
        "n=True": (mod(1, True), {}),
        "n cuda int64": (mod(1, torch.tensor(5, device="cuda")), {}),
        "n cuda shape (2,)": (mod(1, torch.tensor([5, 6], dtype=torch.int32, device="cuda")), {}),
        "n cpu int64": (mod(1, torch.tensor(5)), {}),
        "missing arg": (good[:-1], {}),
        "extra kwarg": (good, {"bogus": 1}),
        "outputs wrong shape": (good, {"outputs": torch.empty((32, pm.D_MODEL), dtype=torch.bfloat16, device="cuda")}),
        "outputs wrong static dim": (good, {"outputs": torch.empty((64, pm.D_MODEL + 1), dtype=torch.bfloat16, device="cuda")}),
        "outputs wrong rank": (good, {"outputs": torch.empty((64 * pm.D_MODEL,), dtype=torch.bfloat16, device="cuda")}),
        "outputs wrong dtype": (good, {"outputs": torch.empty((64, pm.D_MODEL), dtype=torch.float32, device="cuda")}),
        "outputs wrong dtype f64": (good, {"outputs": torch.empty((64, pm.D_MODEL), dtype=torch.float64, device="cuda")}),
        "outputs 2 items": (good, {"outputs": [torch.empty_like(ref), torch.empty_like(ref)]}),
        "outputs non-contig": (good, {"outputs": torch.empty((pm.D_MODEL, 64), dtype=torch.bfloat16, device="cuda").t()}),
        "outputs aliases x": (good, {"outputs": good[0]}),
        "outputs aliases weight w_o": (good, {"outputs": weights["w_o"][:64]}),
        "outputs bad name": (good, {"outputs": {"nope": torch.empty_like(ref)}}),
    }
    if hasattr(good[0], "_neg_view"):
        cases["neg view x"] = (mod(0, good[0]._neg_view()), {})

    def outcome(fn):
        try:
            fn()
            torch.cuda.synchronize()
            return ("OK", None)
        except Exception as e:
            return (type(e), getattr(e, "kind", None))

    for name, (a, kw) in cases.items():
        nat = outcome(lambda: runner(*a, **kw))
        py = outcome(lambda: runner(*a, taps={}, **kw))
        assert nat[0] != "OK", f"{name}: expected refusal on native path"
        assert nat == py, f"{name}: native={nat} != python={py}"
