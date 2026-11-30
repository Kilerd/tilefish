"""Unit and GPU tests for fusion verification deduplication (Issue #2 / DD-562).

No ``from __future__ import annotations`` here: tilefish evaluates annotations at declaration.
"""

import enum
import json
import math
from dataclasses import dataclass

import epilogue_graphs as eg
import fake_compile
import pytest

import tilefish
from tilefish import DevScalar, Dim, Out, Tensor, TilefishFusionError, bf16, f16, f32, i32, runtime, u8
from tilefish import _fusion, _ir, _planrun
from tilefish._launch import eval_dim, solve_dims
from tilefish.dims import DimExpr


# -- lightweight fake torch & runtime for fast CPU unit tests --------------------------------------------------------------------------------


_ITEMSIZE = {
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
    "int32": 4,
    "int64": 8,
    "int16": 2,
    "uint8": 1,
    "bool": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}


@dataclass(frozen=True)
class _FakeDtype:
    name: str

    def __str__(self):
        return f"torch.{self.name}"


@dataclass(frozen=True)
class _FakeDevice:
    type: str = "cuda"
    index: int = 0

    def __str__(self):
        return f"{self.type}:{self.index}" if self.index is not None else self.type


class _FakeFinfo:
    max = 65504.0
    tiny = 1e-4


class _FakeScalar:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _FakeTensor:
    def __init__(self, shape, dtype, device, *, tag=b"ok", strides=None, offset=0, diff_count=0):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.device = device
        self.tag = tag
        self.strides = None if strides is None else tuple(int(s) for s in strides)
        self.offset = int(offset)
        self._diff_count = diff_count

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return _ITEMSIZE[self.dtype.name]

    def to(self, target):
        if isinstance(target, _FakeDtype):
            return _FakeTensor(self.shape, target, self.device, tag=self.tag, strides=self.strides, offset=self.offset)
        return _FakeTensor(self.shape, self.dtype, target, tag=self.tag, strides=self.strides, offset=self.offset)

    def float(self):
        return self.to(_FakeDtype("float32"))

    def view(self, dtype):
        return _FakeTensor(self.shape, dtype, self.device, tag=self.tag, strides=self.strides, offset=self.offset)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeTensor(shape, self.dtype, self.device, tag=self.tag)

    def as_strided(self, sizes, strides, offset=0):
        return _FakeTensor(sizes, self.dtype, self.device, tag=self.tag, strides=strides, offset=offset)

    def contiguous(self):
        return _FakeTensor(self.shape, self.dtype, self.device, tag=self.tag)

    def clone(self):
        return _FakeTensor(self.shape, self.dtype, self.device, tag=self.tag, strides=self.strides, offset=self.offset)

    def __getitem__(self, key):
        return self

    def __setitem__(self, key, value):
        return None

    def __mul__(self, other):
        return self

    def __lt__(self, other):
        return _FakeTensor(self.shape, _FakeDtype("bool"), self.device, tag=self.tag)

    def __ne__(self, other):
        n = self.numel() if isinstance(other, _FakeTensor) and self.tag != other.tag else 0
        return _FakeTensor(self.shape, _FakeDtype("bool"), self.device, tag=self.tag, diff_count=n)

    def sum(self):
        return _FakeScalar(self._diff_count)


class _FakeCuda:
    def __init__(self, current=0):
        self._current = current

    def is_available(self):
        return True

    def current_device(self):
        return self._current


class _FakeGenerator:
    def __init__(self, device="cpu", log=None, fail_on_non_cpu=False):
        dev_str = str(device)
        if fail_on_non_cpu and dev_str != "cpu":
            raise RuntimeError(f"unsupported generator device {device!r}")
        self.device = device
        self.seed = None
        self._log = log

    def manual_seed(self, seed):
        self.seed = seed
        if self._log is not None:
            self._log.append((self.device, seed))
        return self


class _FakeTorch:
    def __init__(self, *, fail_non_cpu_generator=False):
        for name in _ITEMSIZE:
            setattr(self, name, _FakeDtype(name))
        self.cuda = _FakeCuda()
        self.generator_log = []
        self._fail_non_cpu_generator = fail_non_cpu_generator

    def device(self, kind, index=0):
        return _FakeDevice(kind, index)

    def Generator(self, device="cpu"):
        return _FakeGenerator(device=device, log=self.generator_log, fail_on_non_cpu=self._fail_non_cpu_generator)

    def _shape(self, size):
        return (size,) if isinstance(size, int) else tuple(size)

    def randn(self, size, *, generator=None, device="cpu"):
        return _FakeTensor(self._shape(size), self.float32, device)

    def rand(self, size, *, generator=None, device="cpu"):
        return _FakeTensor(self._shape(size), self.float32, device)

    def randint(self, low, high, size, *, generator=None, dtype=None, device="cpu"):
        return _FakeTensor(self._shape(size), dtype or self.int64, device)

    def pow(self, base, exponent):
        return _FakeTensor(exponent.shape, exponent.dtype, exponent.device)

    def where(self, cond, a, b):
        return _FakeTensor(a.shape, a.dtype, a.device)

    def tensor(self, data, *, dtype=None, device="cpu"):
        n = len(data) if isinstance(data, (list, tuple)) else 1
        return _FakeTensor((n,), dtype or self.float32, device)

    def zeros(self, sizes, *, dtype=None, device="cpu"):
        return _FakeTensor(sizes, dtype or self.float32, device)

    def finfo(self, dt):
        return _FakeFinfo()

    def equal(self, a, b):
        return a.shape == b.shape and a.dtype == b.dtype and a.tag == b.tag

    def split(self, tensor, sizes, dim=0):
        ax = dim if dim >= 0 else len(tensor.shape) + dim
        out = []
        for sz in sizes:
            sh = list(tensor.shape)
            sh[ax] = int(sz)
            out.append(_FakeTensor(tuple(sh), tensor.dtype, tensor.device, tag=tensor.tag))
        return tuple(out)


def _fake_outputs(fake_torch, op, args, kwargs, *, tag=b"ok"):
    """Synthesize matching output FakeTensors from ``op.signature`` and the runtime input tensors."""
    sig = op.signature
    eqs = []
    pos_idx = 0
    for p in sig.tensor_inputs:
        if p.name in kwargs:
            t = kwargs[p.name]
        elif pos_idx < len(args):
            t = args[pos_idx]
            pos_idx += 1
        else:
            continue
        for ax, (pat, actual) in enumerate(zip(p.type.shape, t.shape)):
            eqs.append((p.name, ax, pat, actual, str(p.type)))
    dims = solve_dims(op.name, eqs)
    from tilefish._reference import torch_dtype

    dev = args[0].device if args else next(iter(kwargs.values())).device
    out_types = list(sig.returns) if sig.returns else [p.type for p in sig.tensor_outputs]
    outs = []
    for ot in out_types:
        shape = tuple(int(eval_dim(s, dims)) for s in ot.shape)
        dt = torch_dtype(fake_torch, ot.dtype)
        outs.append(_FakeTensor(shape, dt, dev, tag=tag))
    return outs[0] if len(outs) == 1 else tuple(outs)


@pytest.fixture
def fake_verify_env(monkeypatch):
    """Install lightweight fake torch + fake runtime.run + counter wrappers for ``verify()`` tests."""
    ft = _FakeTorch()
    calls = []
    unfused_calls = []
    fail_on = set()  # optional set of (op_name, call_index) or op_name to return mismatched bytes

    orig_unfused = _fusion._unfused_region

    def wrapped_unfused(f, r):
        unfused_calls.append((f.source.name, r.index, r.kernel.name))
        return orig_unfused(f, r)

    def fake_run(op, *args, **kwargs):
        idx = len(calls)
        calls.append(
            {
                "op": op.name,
                "shapes": tuple(a.shape for a in args),
                "strides": tuple(a.strides for a in args),
                "offsets": tuple(a.offset for a in args),
                "dtypes": tuple(a.dtype.name for a in args),
                "kwargs": {k: (v.shape, v.dtype.name, v.strides, v.offset) for k, v in kwargs.items()},
                "in_frontend_scope": getattr(_ir._scope, "table", None) is not None,
            }
        )
        tag = b"MISMATCH" if (op.name in fail_on or (op.name, idx) in fail_on) else b"ok"
        return _fake_outputs(ft, op, args, kwargs, tag=tag)

    monkeypatch.setattr(runtime, "_torch", lambda: ft)
    monkeypatch.setattr(runtime, "_capability", lambda torch, dev: 103)
    monkeypatch.setattr(runtime, "run", fake_run)
    monkeypatch.setattr(_fusion, "_unfused_region", wrapped_unfused)
    return {"torch": ft, "calls": calls, "unfused_calls": unfused_calls, "fail_on": fail_on}


# -- 1. 28-layer isomorphic graph x 9 buckets ------------------------------------------------------------------------------------------------


def test_28_layer_isomorphic_graph_deduplicates_regions_and_lazy_unfused(fake_verify_env):
    B = Dim("B28", buckets=[1, 4, 8])
    S = Dim("S28", buckets=[16, 64, 128])
    D = 64
    T32 = tilefish.tree(32)

    @tilefish.graph
    def qwen_like_28(x: Tensor[B, S, D, bf16], r_in: Tensor[S, D, bf16], w: Tensor[D, bf16], b: Tensor[D, bf16]):
        h = x
        r = r_in
        for _ in range(28):
            # Region A (elementwise, depends on B and S -> 9 unique shapes across 9 buckets)
            h = tilefish.barrier(tilefish.silu(h.to(f32) + b.to(f32)).to(bf16))
            # Region B (row reduction + scale, depends only on S -> 3 unique shapes across 9 buckets)
            rf = r.to(f32)
            inv = tilefish.rsqrt(tilefish.mean(rf * rf, axis=-1, keepdims=True, order=T32) + 1e-6)
            r = tilefish.barrier((rf * inv * w.to(f32)).to(bf16))
        return h, r

    f = _fusion.fused(qwen_like_28)
    assert len(f.fused_regions) == 56  # 28 layers * 2 distinct region kinds
    unique_kernels = {r.kernel.name for r in f.fused_regions}
    assert len(unique_kernels) == 2

    combos = tilefish.plan(qwen_like_28).buckets()
    assert len(combos) == 9

    results = _fusion.verify(qwen_like_28, combos, seeds=(0, 1))

    # Schema compatibility: all 56 regions present with full runs/buckets/seeds
    assert set(results.keys()) == {r.index for r in f.fused_regions}
    for r in f.fused_regions:
        assert results[r.index] == {"runs": 18, "buckets": 9, "seeds": 2}

    # Fusion report includes verified entries for every region across all 28 layers
    rep = _fusion.report(qwen_like_28, results)
    verified_regions = [entry for entry in rep["regions"] if "verified" in entry]
    assert len(verified_regions) == 56
    assert all(entry["verified"] == {"runs": 18, "buckets": 9, "seeds": 2} for entry in verified_regions)

    # _unfused_region called ONLY ONCE per unique region kind (2 calls instead of 56!)
    assert len(fake_verify_env["unfused_calls"]) == 2

    # Fused kernel runs: Region A has 9 unique (B, S) shapes * 2 seeds = 18; Region B has 3 unique (S,) shapes * 2 seeds = 6
    fused_runs = [c for c in fake_verify_env["calls"] if c["op"] in unique_kernels]
    assert len(fused_runs) == (9 + 3) * 2


# -- 2. Redundant buckets (static / single-dim regions) --------------------------------------------------------------------------------------


def test_redundant_buckets_deduplicate_identical_projected_shapes(fake_verify_env):
    B = Dim("BR", buckets=[1, 2, 4])
    S = Dim("SR", buckets=[8, 16, 32])
    D = 32

    @tilefish.graph
    def mixed_bucket_deps(x: Tensor[B, S, D, bf16], y: Tensor[B, D, bf16], w: Tensor[D, bf16]):
        # Region 0: static shape (D,) -> independent of both B and S (1 unique shape across 9 buckets)
        a = tilefish.silu(w.to(f32) + 1.0).to(bf16)
        a = tilefish.barrier(a)
        # Region 1: depends only on B -> 3 unique shapes across 9 buckets
        b = tilefish.silu(y.to(f32) + a.to(f32)).to(bf16)
        b = tilefish.barrier(b)
        # Region 2: depends on B and S -> 9 unique shapes across 9 buckets
        c = tilefish.silu(x.to(f32) + 2.0).to(bf16)
        return b, c

    f = _fusion.fused(mixed_bucket_deps)
    assert len(f.fused_regions) == 3
    k_static, k_b, k_bs = [r.kernel.name for r in f.fused_regions]
    combos = tilefish.plan(mixed_bucket_deps).buckets()
    assert len(combos) == 9

    results = _fusion.verify(mixed_bucket_deps, combos, seeds=(0, 1))
    assert all(results[r.index] == {"runs": 18, "buckets": 9, "seeds": 2} for r in f.fused_regions)

    by_op = {k: [c for c in fake_verify_env["calls"] if c["op"] == k] for k in (k_static, k_b, k_bs)}
    assert len(by_op[k_static]) == 1 * 2
    assert len(by_op[k_b]) == 3 * 2
    assert len(by_op[k_bs]) == 9 * 2


# -- 3. Cross-graph deduplication (shared _verified & export_graphs) -------------------------------------------------------------------------


def test_cross_graph_dedup_via_shared_verified_and_export_graphs(fake_verify_env, monkeypatch, tmp_path):
    T = Dim("TX", buckets=[16, 64])
    D = 32

    @tilefish.graph
    def prefill_g(x: Tensor[T, D, bf16], b: Tensor[D, bf16]):
        return tilefish.silu(x.to(f32) + b.to(f32)).to(bf16)

    @tilefish.graph
    def decode_g(x: Tensor[T, D, bf16], b: Tensor[D, bf16]):
        return tilefish.silu(x.to(f32) + b.to(f32)).to(bf16)

    # First verify direct shared _verified set
    seen = set()
    c1 = tilefish.plan(prefill_g).buckets()
    c2 = tilefish.plan(decode_g).buckets()
    r1 = _fusion.verify(prefill_g, c1, seeds=(0, 1), _verified=seen)
    runs_after_g1 = len(fake_verify_env["calls"])
    unfused_after_g1 = len(fake_verify_env["unfused_calls"])
    r2 = _fusion.verify(decode_g, c2, seeds=(0, 1), _verified=seen)

    assert len(fake_verify_env["calls"]) == runs_after_g1  # zero extra kernel runs for decode_g
    assert len(fake_verify_env["unfused_calls"]) == unfused_after_g1  # zero extra _unfused_region calls
    assert r1 == r2
    assert all(v == {"runs": 4, "buckets": 2, "seeds": 2} for v in r2.values())

    # Now test full export_graphs([prefill_g, decode_g], ...) end-to-end with fake_compile
    fake_verify_env["calls"].clear()
    fake_verify_env["unfused_calls"].clear()
    fake_compile.install(monkeypatch)
    monkeypatch.setattr(runtime, "_modules", {})
    monkeypatch.setattr(runtime, "_gen_root", [])
    monkeypatch.setattr(runtime, "_warned_gen_roots", set())

    _planrun.export_graphs(
        [prefill_g, decode_g],
        tmp_path / "plan_set",
        arch=103,
        overwrite=True,
        buckets={"prefill_g": {"TX": [16, 64]}, "decode_g": {"TX": [16, 64]}},
        reuse=False,
        verify=True,
    )

    kname = _fusion.fused(prefill_g).fused_regions[0].kernel.name
    fused_calls = [c for c in fake_verify_env["calls"] if c["op"] == kname]
    assert len(fused_calls) == 2 * 2  # 2 buckets * 2 seeds, NOT 2 graphs * 2 buckets * 2 seeds
    assert len(fake_verify_env["unfused_calls"]) == 1

    # Both fusion reports have complete verified entries
    for name in ("prefill_g", "decode_g"):
        doc = json.loads((tmp_path / "plan_set" / f"{name}.fusion.json").read_text())
        assert len(doc["regions"]) == 1
        assert doc["regions"][0]["verified"] == {"runs": 4, "buckets": 2, "seeds": 2}


# -- 4. Soundness / negative cases (MUST NOT deduplicate) ------------------------------------------------------------------------------------


def test_different_constants_and_signed_zero_are_not_deduplicated(fake_verify_env):
    N = Dim("NC", buckets=[16])

    @tilefish.graph
    def diff_consts(x: Tensor[N, 32, f32]):
        a = tilefish.barrier(tilefish.silu(x + 1.0))
        b = tilefish.barrier(tilefish.silu(x + 2.0))
        c = tilefish.barrier(tilefish.silu(x + 0.0))
        d = tilefish.barrier(tilefish.silu(x + (-0.0)))
        return a, b, c, d

    f = _fusion.fused(diff_consts)
    assert len(f.fused_regions) == 4
    digests = [_fusion._region_verify_ir_digest(f, r) for r in f.fused_regions]
    assert len(set(digests)) == 4  # +0.0 vs -0.0 and 1.0 vs 2.0 MUST have distinct digests!

    _fusion.verify(diff_consts, tilefish.plan(diff_consts).buckets(), seeds=(0,))
    assert len(fake_verify_env["unfused_calls"]) == 4
    kernel_names = [r.kernel.name for r in f.fused_regions]
    for kn in set(kernel_names):
        expected = kernel_names.count(kn)
        assert sum(1 for c in fake_verify_env["calls"] if c["op"] == kn) == expected


def test_different_attrs_and_reduction_orders_are_not_deduplicated(fake_verify_env):
    R = Dim("RO", buckets=[8])
    D = 64

    @tilefish.graph
    def diff_attrs(x: Tensor[R, D, f32]):
        a = tilefish.barrier(tilefish.sum(x * x, axis=-1, keepdims=True, order=tilefish.tree(32)) * 2.0)
        b = tilefish.barrier(tilefish.sum(x * x, axis=-1, keepdims=True, order=tilefish.tree(64)) * 2.0)
        c = tilefish.barrier(tilefish.exp(x, math="fast") + 1.0)
        d = tilefish.barrier(tilefish.exp(x, math="ieee") + 1.0)
        return a, b, c, d

    f = _fusion.fused(diff_attrs)
    assert len(f.fused_regions) == 4
    digests = [_fusion._region_verify_ir_digest(f, r) for r in f.fused_regions]
    assert len(set(digests)) == 4

    _fusion.verify(diff_attrs, tilefish.plan(diff_attrs).buckets(), seeds=(0,))
    assert len(fake_verify_env["unfused_calls"]) == 4


def test_different_concrete_shapes_are_not_deduplicated(fake_verify_env):
    M = Dim("MS", buckets=[8, 16, 32])

    @tilefish.graph
    def multi_shape(x: Tensor[M, 32, bf16]):
        return tilefish.silu(x.to(f32) + 1.0).to(bf16)

    f = _fusion.fused(multi_shape)
    kname = f.fused_regions[0].kernel.name
    _fusion.verify(multi_shape, tilefish.plan(multi_shape).buckets(), seeds=(0,))
    runs = [c for c in fake_verify_env["calls"] if c["op"] == kname]
    assert [c["shapes"] for c in runs] == [((8, 32),), ((16, 32),), ((32, 32),)]


def test_different_dtypes_are_not_deduplicated(fake_verify_env):
    M = Dim("MD", buckets=[16])

    @tilefish.graph
    def diff_dtypes(a: Tensor[M, 32, f32], b: Tensor[M, 32, bf16], c: Tensor[M, 32, f16]):
        x = tilefish.barrier(tilefish.silu(a + 1.0))
        y = tilefish.barrier(tilefish.silu(b.to(f32) + 1.0).to(bf16))
        z = tilefish.barrier(tilefish.silu(c.to(f32) + 1.0).to(f16))
        return x, y, z

    f = _fusion.fused(diff_dtypes)
    assert len(f.fused_regions) == 3
    assert len({_fusion._region_verify_ir_digest(f, r) for r in f.fused_regions}) == 3

    _fusion.verify(diff_dtypes, tilefish.plan(diff_dtypes).buckets(), seeds=(0,))
    assert len(fake_verify_env["unfused_calls"]) == 3


def test_different_strided_view_offsets_and_strides_are_not_deduplicated(fake_verify_env):
    R = Dim("RV", buckets=[8])

    @tilefish.graph
    def diff_views(big: Tensor[R, 128, bf16], wide: Tensor[R, 192, bf16]):
        # a: shape (R, 64), strides (128, 1), offset 0
        # b: shape (R, 64), strides (128, 1), offset 64  (same kernel & strides, DIFFERENT offset)
        a, b = big.split(64, axis=-1)
        # c: shape (R, 64), strides (192, 1), offset 0   (same kernel & offset, DIFFERENT stride)
        c, _, _ = wide.split(64, axis=-1)
        out_a = tilefish.barrier(tilefish.silu(a.to(f32) + 1.0).to(bf16))
        out_b = tilefish.barrier(tilefish.silu(b.to(f32) + 1.0).to(bf16))
        out_c = tilefish.barrier(tilefish.silu(c.to(f32) + 1.0).to(bf16))
        return out_a, out_b, out_c

    f = _fusion.fused(diff_views)
    assert len(f.fused_regions) == 3
    # All three share the exact same Strided kernel, but differ in concrete (strides, offset)
    assert len({r.kernel.name for r in f.fused_regions}) == 1
    assert all(r.reads[r.inputs[0]] == "strided" for r in f.fused_regions)

    kname = f.fused_regions[0].kernel.name
    _fusion.verify(diff_views, tilefish.plan(diff_views).buckets(), seeds=(0,))
    fused_calls = [c for c in fake_verify_env["calls"] if c["op"] == kname]
    assert len(fused_calls) == 3
    assert {(c["strides"][0], c["offsets"][0]) for c in fused_calls} == {
        ((128, 1), 0),
        ((128, 1), 64),
        ((192, 1), 0),
    }


def test_forced_same_kernel_name_with_different_ir_is_not_deduplicated(fake_verify_env):
    M = Dim("MK", buckets=[16])

    @tilefish.graph
    def g_ir(x: Tensor[M, 32, f32]):
        a = tilefish.barrier(tilefish.silu(x + 1.0))
        b = tilefish.barrier(tilefish.silu(x * 2.0))
        return a, b

    f = _fusion.fused(g_ir)
    assert len(f.fused_regions) == 2
    r0, r1 = f.fused_regions
    # Even if two regions hypothetically shared a kernel name, their IR digests MUST differ
    orig_k = r1.kernel
    try:
        r1.kernel = r0.kernel
        assert _fusion._region_verify_ir_digest(f, r0) != _fusion._region_verify_ir_digest(f, r1)
        _fusion.verify(g_ir, tilefish.plan(g_ir).buckets(), seeds=(0,))
        assert len(fake_verify_env["unfused_calls"]) == 2
        assert sum(1 for c in fake_verify_env["calls"] if c["op"] == r0.kernel.name) == 2
    finally:
        r1.kernel = orig_k


# -- 5. Hooked epilogue regions (dedup + soundness negative cases) ---------------------------------------------------------------------------


def test_hooked_epilogue_deduplicates_across_layers_and_distinguishes_variants(fake_verify_env):
    T = Dim("TH", buckets=[64, 128])
    H, F = 128, 128
    gemm = eg.standin_gemm("epi_dedup_gemm", split=1, BN=128)
    gemm_dual = eg.standin_gemm("epi_dedup_dual", split=2, BN=128)

    @tilefish.graph
    def four_layer_hooked(x: Tensor[T, H, bf16], w: Tensor[F, H, bf16], b: Tensor[F, bf16]):
        h = x
        for _ in range(4):
            h = tilefish.gelu(gemm(h, w).to(f32) + b.to(f32)).to(bf16)
        return h

    f = _fusion.fused(four_layer_hooked)
    assert len(f.hooked) == 4
    combos = tilefish.plan(four_layer_hooked).buckets()
    assert len(combos) == 2

    res = _fusion.verify(four_layer_hooked, combos, seeds=(0, 1))
    assert set(res.keys()) == {h.region.index for h in f.hooked}
    for h in f.hooked:
        assert res[h.region.index] == {"runs": 4, "buckets": 2, "seeds": 2, "against": "U(P)"}
    # Only 1 unique hooked region -> _unfused_region called ONCE (not 4x), fused op run 2 buckets * 2 seeds = 4x (not 16x)
    assert len(fake_verify_env["unfused_calls"]) == 1
    assert sum(1 for c in fake_verify_env["calls"] if c["op"] == f.hooked[0].op.name) == 4

    # Soundness: different contract ("exact" vs "accumulator") MUST NOT deduplicate
    @tilefish.graph(fusion=tilefish.fusion(epilogues="accumulator"))
    def acc_hooked(x: Tensor[T, H, bf16], w: Tensor[F, H, bf16], b: Tensor[F, bf16]):
        return tilefish.gelu(gemm(x, w).to(f32) + b.to(f32)).to(bf16)

    seen = set()
    fake_verify_env["calls"].clear()
    fake_verify_env["unfused_calls"].clear()
    _fusion.verify(four_layer_hooked, combos, seeds=(0,), _verified=seen)
    exact_calls = len(fake_verify_env["calls"])
    res_acc = _fusion.verify(acc_hooked, combos, seeds=(0,), _verified=seen)
    assert len(fake_verify_env["calls"]) > exact_calls
    assert all(v["against"] == "U(R_acc(P))" for v in res_acc.values())

    # Soundness: different call.inputs shapes MUST NOT deduplicate
    @tilefish.graph
    def diff_call_shapes(
        x1: Tensor[T, H, bf16], w1: Tensor[F, H, bf16], b1: Tensor[F, bf16],
        x2: Tensor[T, 256, bf16], w2: Tensor[F, 256, bf16], b2: Tensor[F, bf16],
    ):
        y1 = tilefish.gelu(gemm(x1, w1).to(f32) + b1.to(f32)).to(bf16)
        y2 = tilefish.gelu(gemm(x2, w2).to(f32) + b2.to(f32)).to(bf16)
        return y1, y2

    f_shapes = _fusion.fused(diff_call_shapes)
    assert len(f_shapes.hooked) == 2
    fake_verify_env["calls"].clear()
    fake_verify_env["unfused_calls"].clear()
    _fusion.verify(diff_call_shapes, tilefish.plan(diff_call_shapes).buckets(), seeds=(0,))
    assert len(fake_verify_env["unfused_calls"]) == 2
    assert sum(1 for c in fake_verify_env["calls"] if c["op"] == f_shapes.hooked[0].op.name) == 4  # 2 shapes * 2 buckets

    # Soundness: split hook with different split sizes MUST NOT deduplicate
    @tilefish.graph
    def diff_split_sizes(
        x: Tensor[T, H, bf16],
        w1: Tensor[256, H, bf16],
        w2: Tensor[512, H, bf16],
    ):
        a1, b1 = gemm_dual(x, w1).split(128, axis=-1)
        y1 = (tilefish.silu(a1.to(f32)) * b1.to(f32)).to(bf16)
        a2, b2 = gemm_dual(x, w2).split(256, axis=-1)
        y2 = (tilefish.silu(a2.to(f32)) * b2.to(f32)).to(bf16)
        return y1, y2

    f_split = _fusion.fused(diff_split_sizes)
    assert len(f_split.hooked) == 2
    fake_verify_env["calls"].clear()
    fake_verify_env["unfused_calls"].clear()
    _fusion.verify(diff_split_sizes, tilefish.plan(diff_split_sizes).buckets(), seeds=(0,))
    assert len(fake_verify_env["unfused_calls"]) == 2


def test_regions_with_free_ops_load_and_iota_deduplicate_soundly(fake_verify_env):
    R = Dim("RF", buckets=[8, 16])
    D = 32

    @tilefish.graph
    def with_free_ops(x: Tensor[R, D, f32], n: DevScalar[i32]):
        lim = tilefish.load(n)
        # Two isomorphic layers each using free ops (iota + load)
        h1 = tilefish.barrier(tilefish.where(tilefish.iota(x, 0) < lim, x * 2.0 + 1.0, x))
        h2 = tilefish.barrier(tilefish.where(tilefish.iota(h1, 0) < lim, h1 * 2.0 + 1.0, h1))
        # Different region with iota on axis 1 instead of axis 0
        h3 = tilefish.barrier(tilefish.where(tilefish.iota(h2, 1) < lim, h2 * 2.0 + 1.0, h2))
        return h3

    f = _fusion.fused(with_free_ops)
    assert len(f.fused_regions) == 3
    assert all(r.free for r in f.fused_regions)
    d0, d1, d2 = [_fusion._region_verify_ir_digest(f, r) for r in f.fused_regions]
    assert d0 == d1
    assert d0 != d2

    combos = tilefish.plan(with_free_ops).buckets()
    res = _fusion.verify(with_free_ops, combos, seeds=(0,))
    assert len(res) == 3
    # 2 unique regions (layer 1 & 2 share digest, layer 3 has different iota axis)
    assert len(fake_verify_env["unfused_calls"]) == 2


# -- 6. Failing verification MUST NOT cache key in seen --------------------------------------------------------------------------------------


def test_failing_region_raises_and_is_not_cached_in_seen(fake_verify_env):
    M = Dim("MF", buckets=[16])

    @tilefish.graph
    def fail_g(x: Tensor[M, 32, bf16]):
        return tilefish.silu(x.to(f32) + 1.0).to(bf16)

    f = _fusion.fused(fail_g)
    kname = f.fused_regions[0].kernel.name
    combos = tilefish.plan(fail_g).buckets()
    seen = set()

    fake_verify_env["fail_on"].add(kname)
    with pytest.raises(TilefishFusionError, match="not those of its ops one by one"):
        _fusion.verify(fail_g, combos, seeds=(0, 1), _verified=seen)
    assert seen == set()  # key MUST NOT be inserted after failure

    # Once fixed, the same seen set actually runs verification (does not falsely skip!)
    fake_verify_env["fail_on"].clear()
    calls_before = len(fake_verify_env["calls"])
    res = _fusion.verify(fail_g, combos, seeds=(0, 1), _verified=seen)
    assert len(fake_verify_env["calls"]) > calls_before
    assert len(seen) == 1
    assert res[f.fused_regions[0].index] == {"runs": 2, "buckets": 1, "seeds": 2}


# -- 7. Direct verify() activates _ir.frontend_scope() + device-side sampling + canonicalizer ------------------------------------------------


def test_verify_activates_frontend_scope_and_restores_outer_state(fake_verify_env):
    M = Dim("MFS", buckets=[16])

    @tilefish.graph
    def scope_g(x: Tensor[M, 32, f32]):
        return tilefish.silu(x + 1.0)

    assert getattr(_ir._scope, "table", None) is None
    _fusion.verify(scope_g, tilefish.plan(scope_g).buckets(), seeds=(0,))
    assert fake_verify_env["calls"]
    assert all(c["in_frontend_scope"] for c in fake_verify_env["calls"])
    assert getattr(_ir._scope, "table", None) is None  # cleaned up after exit

    # Nested inside an outer frontend_scope: preserves outer table
    with _ir.frontend_scope():
        outer_table = _ir._scope.table
        assert outer_table is not None
        _fusion.verify(scope_g, tilefish.plan(scope_g).buckets(), seeds=(0,))
        assert _ir._scope.table is outer_table


def test_device_side_sampling_and_cpu_fallback():
    dev = _FakeDevice("cuda", 0)
    t_f32 = tilefish.TensorType((16,), f32)

    # Device supports torch.Generator(device=dev) -> generates directly on CUDA
    ft_gpu = _FakeTorch(fail_non_cpu_generator=False)
    out = _fusion._sample(ft_gpu, t_f32, (16,), 42, dev)
    assert out.device == dev
    assert ft_gpu.generator_log == [(dev, 42)]

    out_op = _fusion._sample_operand(ft_gpu, t_f32, (16,), 7, dev)
    assert out_op.device == dev
    assert ft_gpu.generator_log[-1] == (dev, 7)

    out_bool = _fusion._sample_bool(ft_gpu, (16,), 9, dev)
    assert out_bool.device == dev
    assert ft_gpu.generator_log[-1] == (dev, 9)

    # Fallback when torch.Generator(device=dev) rejects custom device -> CPU generator + .to(dev)
    ft_fallback = _FakeTorch(fail_non_cpu_generator=True)
    out2 = _fusion._sample(ft_fallback, t_f32, (16,), 42, dev)
    assert out2.device == dev
    assert ft_fallback.generator_log == [("cpu", 42)]


def test_canon_verify_handles_all_ir_and_special_float_types():
    class _Color(enum.Enum):
        RED = 1

    class _Custom:
        def __repr__(self):
            return "Custom(42)"

    c = _fusion._canon_verify
    assert c(0.0, {}) != c(-0.0, {})
    assert c(float("inf"), {}) != c(float("-inf"), {})
    assert c(True, {}) != c(1, {})
    assert c(f32, {}) != c(bf16, {})
    assert c(tilefish.tree(32), {}) != c(tilefish.tree(64), {})
    assert c(_Color.RED, {}) == ["enum", _Color.__module__, _Color.__qualname__, ["int", 1]]
    assert c(_Custom(), {}) == ["obj", _Custom.__module__, _Custom.__qualname__, "Custom(42)"]
    # Deterministic on dicts & sets and JSON-serializable even with NaN/inf/-0.0
    payload = c({"z": float("nan"), "a": {3, 1, 2}, "d": Dim("DX", divisible_by=16)}, {})
    s = json.dumps(payload, sort_keys=True)
    assert isinstance(s, str) and len(s) > 0


# -- 8. GPU integration test -----------------------------------------------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_export_8_layer_multi_bucket_deduplicates_verification(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("cuda.bindings.driver")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    B = Dim("BG", buckets=[1, 4])
    S = Dim("SG", buckets=[16, 64])
    D = 64

    @tilefish.graph
    def eight_layer_gpu(x: Tensor[B, S, D, bf16], b: Tensor[D, bf16]):
        h = x
        for _ in range(8):
            h = tilefish.barrier(tilefish.silu(h.to(f32) + b.to(f32)).to(bf16))
        return h

    f = _fusion.fused(eight_layer_gpu)
    assert len(f.fused_regions) == 8
    kname = f.fused_regions[0].kernel.name
    assert all(r.kernel.name == kname for r in f.fused_regions)

    unfused_calls = []
    fused_runs = []
    orig_unfused = _fusion._unfused_region
    orig_run = runtime.run

    def spy_unfused(fused_obj, r):
        unfused_calls.append(r.index)
        return orig_unfused(fused_obj, r)

    def spy_run(op, *args, **kwargs):
        if getattr(op, "name", None) == kname:
            fused_runs.append(tuple(tuple(a.shape) for a in args))
        return orig_run(op, *args, **kwargs)

    monkeypatch.setattr(_fusion, "_unfused_region", spy_unfused)
    monkeypatch.setattr(runtime, "run", spy_run)

    cap = runtime._capability(torch, torch.cuda.current_device())
    runtime.export(eight_layer_gpu, tmp_path / "exp8", arch=cap, verify=True)

    rep = json.loads((tmp_path / "exp8" / "eight_layer_gpu.fusion.json").read_text())
    assert len(rep["regions"]) == 8
    for entry in rep["regions"]:
        assert entry["verified"] == {"runs": 8, "buckets": 4, "seeds": 2}

    # Deduplicated: 1 unique region across 8 layers -> 1 _unfused_region call and 4 buckets * 2 seeds = 8 fused runs (not 64!)
    assert len(unfused_calls) == 1
    assert len(fused_runs) == 8
