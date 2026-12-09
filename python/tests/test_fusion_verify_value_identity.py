"""Tests for traced Value identity handling in fusion verification and ops.

No ``from __future__ import annotations`` here: tilefish evaluates annotations at declaration.
"""

import epilogue_graphs as eg
import pytest
from test_fusion_verify_dedup import _FakeTorch, _fake_outputs

import tilefish
from tilefish import DevScalar, Dim, Tensor, TilefishTypeError, bf16, f32, i32, runtime
from tilefish import _fusion
from tilefish.trace import TraceContext


@pytest.fixture
def fake_verify_env(monkeypatch):
    """Lightweight fake torch and runtime for CPU fusion verification tests."""
    ft = _FakeTorch()
    calls = []

    def fake_run(op, *args, **kwargs):
        calls.append(op.name)
        return _fake_outputs(ft, op, args, kwargs, tag=b"ok")

    monkeypatch.setattr(runtime, "_torch", lambda: ft)
    monkeypatch.setattr(runtime, "_capability", lambda torch, dev: 120)
    monkeypatch.setattr(runtime, "run", fake_run)
    return {"torch": ft, "calls": calls}


def test_value_eq_bool_hash_semantics():
    """Value.__eq__ emits a bool_ mask node, Value.__bool__ raises (preventing silent True), and __hash__ is identity."""
    M, N = Dim("MV"), Dim("NV")
    ctx = TraceContext("value_semantics", "graph")
    a = ctx.new_value(Tensor[M, N, f32], name="a")
    b = ctx.new_value(Tensor[M, N, f32], name="b")
    c = ctx.new_value(Tensor[M, N, bf16], name="c")

    # Same dtype: == returns a bool_ mask Value and emits an 'eq' node, but bool() raises instead of returning True.
    nodes_before = len(ctx.nodes)
    mask = a == b
    assert mask.dtype == tilefish.bool_
    assert len(ctx.nodes) == nodes_before + 1
    assert ctx.nodes[-1].op == "eq"
    with pytest.raises(TilefishTypeError, match="truth value of the traced tensor"):
        bool(mask)

    # list.index on same-dtype Values still raises (never silently picks index 0), after mutating ctx.nodes.
    nodes_before = len(ctx.nodes)
    with pytest.raises(TilefishTypeError, match="truth value of the traced tensor"):
        [a, b].index(b)
    assert len(ctx.nodes) == nodes_before + 1

    # Different dtype: == raises no implicit promotion before emitting any node.
    nodes_before = len(ctx.nodes)
    with pytest.raises(TilefishTypeError, match="no implicit promotion"):
        _ = a == c
    assert len(ctx.nodes) == nodes_before

    # Hashing is identity-based, so dict/set lookup does not emit nodes or invoke Value.__eq__.
    assert tilefish.Value.__hash__ is object.__hash__
    nodes_before = len(ctx.nodes)
    seen = {a, b, c}
    mapping = {a: 0, b: 1, c: 2}
    other = ctx.new_value(Tensor[M, N, f32], name="other")
    assert a in seen and b in seen and c in seen and other not in seen
    assert mapping[a] == 0 and mapping[b] == 1 and mapping[c] == 2 and other not in mapping
    assert len(ctx.nodes) == nodes_before


def test_verify_hooked_mixed_dtype_main_not_first_output(fake_verify_env):
    """Hooked epilogue verification succeeds when h.main is not r.outputs[0] and an earlier output has a different dtype."""
    graphs = eg.build(eg.standins(), prefix="vi_epi")
    g = graphs["add_norm_f32"]["fused"]
    f = _fusion.fused(g)
    assert len(f.hooked) == 1
    h = f.hooked[0]
    r = h.region
    assert len(r.outputs) == 2
    assert h.main is r.outputs[1]
    assert r.outputs[0].dtype != h.main.dtype

    ctx = r.outputs[0].ctx
    nodes_before = len(ctx.nodes)
    combos = tilefish.plan(g).buckets()
    res = _fusion.verify(g, combos, seeds=(0, 1))
    assert res[r.index] == {"runs": 2 * len(combos), "buckets": len(combos), "seeds": 2, "against": "U(P)"}
    assert len(ctx.nodes) == nodes_before

    # Accumulator mode of the same graph also verifies without mutating the trace.
    g_acc = graphs["add_norm_f32"]["acc"]
    f_acc = _fusion.fused(g_acc)
    assert len(f_acc.hooked) == 1
    ctx_acc = f_acc.hooked[0].region.outputs[0].ctx
    nodes_acc_before = len(ctx_acc.nodes)
    combos_acc = tilefish.plan(g_acc).buckets()
    res_acc = _fusion.verify(g_acc, combos_acc, seeds=(0,))
    assert res_acc[f_acc.hooked[0].region.index]["against"] == "U(R_acc(P))"
    assert len(ctx_acc.nodes) == nodes_acc_before


def test_verify_hooked_same_dtype_main_not_first_output_no_trace_mutation(fake_verify_env):
    """Hooked epilogue verification succeeds without emitting stray eq nodes when an earlier output has the same dtype as h.main."""
    T = Dim("TVS", buckets=[64, 128])
    H = Dim("HVS", 128)
    D = Dim("DVS", 128)
    gemm = eg.standin_gemm("vi_same_dtype_gemm", split=1, BN=128)

    @tilefish.graph
    def same_dtype_side_first(x: Tensor[T, H, bf16], w: Tensor[D, H, bf16]):
        y = gemm(x, w)
        row_max = tilefish.max(y.to(f32), axis=-1, keepdims=True).to(bf16)
        out = (y.to(f32) + row_max.to(f32)).to(bf16)
        return out, row_max

    f = _fusion.fused(same_dtype_side_first)
    assert len(f.hooked) == 1
    h = f.hooked[0]
    r = h.region
    assert len(r.outputs) == 2
    assert h.main is r.outputs[1]
    assert r.outputs[0].dtype == h.main.dtype

    ctx = r.outputs[0].ctx
    nodes_before = len(ctx.nodes)
    combos = tilefish.plan(same_dtype_side_first).buckets()
    res = _fusion.verify(same_dtype_side_first, combos, seeds=(0, 1))
    assert res[r.index] == {"runs": 2 * len(combos), "buckets": len(combos), "seeds": 2, "against": "U(P)"}
    assert len(ctx.nodes) == nodes_before


def test_verify_plain_out_of_order_unfused_steps_with_shared_kernel(fake_verify_env):
    """Plain region verification pops pending steps by index so out-of-order steps sharing a KernelOp never compare Values with ==."""
    R = Dim("ROO", buckets=[16])
    D = Dim("DOO", 32)

    @tilefish.graph
    def ooo_where(x: Tensor[R, D, f32], n: DevScalar[i32]):
        lim = tilefish.load(n)
        m1 = tilefish.iota(x, 0) < lim
        m2 = tilefish.iota(x, 0) < lim
        y = tilefish.where(m2, x, 0.0)
        z = tilefish.where(m1, y, 0.0)
        return z

    f = _fusion.fused(ooo_where)
    assert len(f.fused_regions) == 1
    r = f.fused_regions[0]
    steps = _fusion._unfused_region(f, r)
    assert len(steps) == 2
    # Group {m1, z} (min index 0) appears before {m2, y} (min index 1), and both share the same cached synthetic KernelOp.
    assert steps[0][0] is steps[1][0]
    assert any(v is steps[1][2][0] for v in steps[0][1])

    ctx = r.outputs[0].ctx
    nodes_before = len(ctx.nodes)
    combos = tilefish.plan(ooo_where).buckets()
    res = _fusion.verify(ooo_where, combos, seeds=(0,))
    assert res[r.index] == {"runs": 1, "buckets": 1, "seeds": 1}
    assert len(ctx.nodes) == nodes_before


def test_verify_hooked_out_of_order_unfused_steps_with_shared_kernel(fake_verify_env):
    """Hooked epilogue verification pops pending steps by index so out-of-order steps sharing a KernelOp never compare Values with ==."""
    T = Dim("TOO", buckets=[64])
    H = Dim("HOO", 128)
    D = Dim("DOOH", 128)
    gemm = eg.standin_gemm("vi_ooo_gemm", split=1, BN=128)

    @tilefish.graph
    def ooo_hooked(x: Tensor[T, H, bf16], w: Tensor[D, H, bf16], n: DevScalar[i32]):
        y = gemm(x, w)
        lim = tilefish.load(n)
        m1 = tilefish.iota(y, 0) < lim
        m2 = tilefish.iota(y, 0) < lim
        t1 = tilefish.where(m2, y, 0.0)
        t2 = tilefish.where(m1, t1, 0.0)
        return t2

    f = _fusion.fused(ooo_hooked)
    assert len(f.hooked) == 1
    h = f.hooked[0]
    r = h.region
    steps = _fusion._unfused_region(f, r)
    assert len(steps) == 2
    assert steps[0][0] is steps[1][0]
    assert any(v is steps[1][2][0] for v in steps[0][1])

    ctx = r.outputs[0].ctx
    nodes_before = len(ctx.nodes)
    combos = tilefish.plan(ooo_hooked).buckets()
    res = _fusion.verify(ooo_hooked, combos, seeds=(0,))
    assert res[r.index] == {"runs": 1, "buckets": 1, "seeds": 1, "against": "U(P)"}
    assert len(ctx.nodes) == nodes_before


def test_ops_indexing_store_and_options_reject_value_without_calling_value_eq():
    """Indexing, slicing, storing, and option validation with a traced Value raise their own errors without invoking Value.__eq__."""
    M, N = Dim("MI"), Dim("NI")
    ctx = TraceContext("ops_value_checks", "kernel")
    x = ctx.new_value(Tensor[M, N, f32], name="x", access="in", is_param=True)
    out = ctx.new_value(Tensor[M, N, f32], name="out", access="inout", is_param=True)
    idx = ctx.new_value(Tensor[M, i32], name="idx", access="in", is_param=True)
    nodes_before = len(ctx.nodes)

    with pytest.raises(TilefishTypeError, match="indexing .* an index must be a python int"):
        _ = x[idx]
    with pytest.raises(TilefishTypeError, match="indexing .* an index must be a python int"):
        _ = x[idx, ...]
    with pytest.raises(TilefishTypeError, match="indexing .* only integers"):
        _ = x[idx:]
    with pytest.raises(TilefishTypeError, match="store into 'out'"):
        out[:idx] = x
    with pytest.raises(TilefishTypeError, match="iota: dtype must be i32 or i64"):
        tilefish.iota(x, dtype=idx)
    with pytest.raises(TilefishTypeError, match="argmax: dtype must be i32 or i64"):
        x.argmax(-1, dtype=idx)
    with pytest.raises(TilefishTypeError, match="to: nan must be 'canonical' or 'preserve'"):
        x.to(bf16, nan=idx)
    with pytest.raises(TilefishTypeError, match="to: rounding must be one of"):
        x.to(i32, rounding=idx)
    with pytest.raises(TilefishTypeError, match="gather_rows: oob must be"):
        tilefish.gather_rows(x, idx, oob=idx)

    assert len(ctx.nodes) == nodes_before


def test_ops_invalid_non_value_arguments_preserve_error_messages():
    """Non-Value invalid arguments to indexing, store, and option checks preserve their original error messages."""
    M, N = Dim("MNV"), Dim("NNV")
    ctx = TraceContext("ops_non_value_checks", "kernel")
    x = ctx.new_value(Tensor[M, N, f32], name="x", access="in", is_param=True)
    out = ctx.new_value(Tensor[M, N, f32], name="out", access="inout", is_param=True)
    idx = ctx.new_value(Tensor[M, i32], name="idx", access="in", is_param=True)
    nodes_before = len(ctx.nodes)

    # Indexing: non-full slices, multiple ellipses, and non-integer indices.
    for bad_slice in (slice(0, None), slice(None, 1), slice(None, None, 1)):
        with pytest.raises(TilefishTypeError, match=r"indexing %x: only integers, ':' and '\.\.\.' are indices"):
            _ = x[bad_slice]
    with pytest.raises(TilefishTypeError, match=r"indexing: at most one \.\.\. is allowed"):
        _ = x[..., ...]
    for bad_idx in (True, "0", 1.5):
        with pytest.raises(TilefishTypeError, match=r"indexing %x: an index must be a python int, ':' or '\.\.\.', got"):
            _ = x[bad_idx]

    # Store: non-full slices and non-slice indices.
    for bad_key in (slice(0, None), slice(None, 1), slice(None, None, 1), 0):
        with pytest.raises(TilefishTypeError, match=r"store into 'out': only whole-tensor assignment"):
            out[bad_key] = x

    # Option checks: non-DType scalars/strings and out-of-set values.
    for bad_dt in ("i32", 32, True, f32):
        with pytest.raises(TilefishTypeError, match=r"iota: dtype must be i32 or i64, got"):
            tilefish.iota(x, dtype=bad_dt)
        with pytest.raises(TilefishTypeError, match=r"argmax: dtype must be i32 or i64, got"):
            x.argmax(-1, dtype=bad_dt)
    for bad_nan in ("invalid", 123, True):
        with pytest.raises(TilefishTypeError, match=r"to: nan must be 'canonical' or 'preserve', got"):
            x.to(bf16, nan=bad_nan)
    for bad_round in ("invalid", 123, True):
        with pytest.raises(TilefishTypeError, match=r"to: rounding must be one of \['rn', 'rz', 'rd', 'ru'\], got"):
            x.to(i32, rounding=bad_round)
    for bad_oob in ("invalid", 123, True):
        with pytest.raises(TilefishTypeError, match=r"gather_rows: oob must be 'zero' or 'clamp', got"):
            tilefish.gather_rows(x, idx, oob=bad_oob)

    # Identity lookup helper still raises ValueError when the target is absent.
    other = ctx.new_value(Tensor[M, N, f32], name="other")
    with pytest.raises(ValueError, match="is not in sequence"):
        _fusion._index_by_identity([x, out], other)

    assert len(ctx.nodes) == nodes_before


