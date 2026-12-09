"""GPU regression tests for traced Value identity handling in fusion verification.

No ``from __future__ import annotations`` here: tilefish evaluates annotations at declaration.
"""

import gc

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("cuda.bindings.driver")

import epilogue_graphs as eg  # noqa: E402
from gpu_util import same_bytes  # noqa: E402

import tilefish  # noqa: E402
from tilefish import DevScalar, Dim, Tensor, _fusion, bf16, f32, i32, runtime  # noqa: E402


@pytest.fixture(autouse=True)
def _cleanup_gpu_state():
    """Explicitly release tilefish caches and PyTorch cached VRAM after each test instead of relying on file order."""
    yield
    runtime.clear_caches()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_gpu_verify_hooked_and_out_of_order_value_identity(tmp_path):
    """On a real GPU, hooked verification with h.main != r.outputs[0] and out-of-order unfused steps pass byte-for-byte."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    cap = torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1]
    externs = eg.examples(cap)
    gemm = externs[0]

    # 1. Mixed-dtype hooked epilogue (add_norm_f32): verify_fusion + export
    built = eg.build(externs, prefix="gpu_vi")
    for mode in ("fused", "acc"):
        g = built["add_norm_f32"][mode]
        f = _fusion.fused(g)
        ctx = f.hooked[0].region.outputs[0].ctx
        nodes_before = len(ctx.nodes)
        rep = tilefish.verify_fusion(g)
        (r,) = [entry for entry in rep["regions"] if entry.get("route") == "hook"]
        assert r["verified"]["runs"] >= 2
        assert len(ctx.nodes) == nodes_before
    runtime.export(built["add_norm_f32"]["fused"], tmp_path / "add_norm_f32_fused", arch=cap, verify=True)

    # 2. Same-dtype hooked epilogue with h.main at index 1 (row_max [T, 1, bf16] first, out [T, D, bf16] second)
    T = Dim("TGV", buckets=[64, 128])
    H = Dim("HGV", 256)
    D = Dim("DGV", 128)

    def same_dtype_body(x, w):
        y = gemm(x, w)
        row_max = tilefish.max(y.to(f32), axis=-1, keepdims=True).to(bf16)
        out = (y.to(f32) + row_max.to(f32)).to(bf16)
        return out, row_max

    params_sd = [("x", Tensor[T, H, bf16]), ("w", Tensor[D, H, bf16])]
    g_sd_fused = eg.graph_of(same_dtype_body, params_sd, tilefish.fusion(), "gpu_vi_sd_fused")
    g_sd_unfused = eg.graph_of(same_dtype_body, params_sd, tilefish.fusion(grouping="none"), "gpu_vi_sd_unfused")
    f_sd = _fusion.fused(g_sd_fused)
    assert len(f_sd.hooked) == 1 and f_sd.hooked[0].main is f_sd.hooked[0].region.outputs[1]
    ctx_sd = f_sd.hooked[0].region.outputs[0].ctx
    nodes_sd_before = len(ctx_sd.nodes)
    rep_sd = tilefish.verify_fusion(g_sd_fused)
    assert any(entry.get("route") == "hook" and entry["verified"]["runs"] >= 2 for entry in rep_sd["regions"])
    assert len(ctx_sd.nodes) == nodes_sd_before

    gen = torch.Generator(device="cpu").manual_seed(17)
    x_sd = torch.randn((64, 256), generator=gen).to(torch.bfloat16).cuda()
    w_sd = (torch.randn((128, 256), generator=gen) / 16).to(torch.bfloat16).cuda()
    got_sd = tilefish.run(g_sd_fused, x_sd, w_sd)
    want_sd = tilefish.run(g_sd_unfused, x_sd, w_sd)
    for a, b in zip(got_sd, want_sd):
        assert same_bytes(a, b)

    # 3. Out-of-order unfused steps sharing a synthetic KernelOp (plain and hooked)
    @tilefish.graph
    def gpu_ooo_plain(x: Tensor[T, D, f32], n: DevScalar[i32]):
        lim = tilefish.load(n)
        m1 = tilefish.iota(x, 0) < lim
        m2 = tilefish.iota(x, 0) < lim
        y = tilefish.where(m2, x, 0.0)
        z = tilefish.where(m1, y, 0.0)
        return z

    ctx_op = _fusion.fused(gpu_ooo_plain).fused_regions[0].outputs[0].ctx
    nodes_op_before = len(ctx_op.nodes)
    rep_op = tilefish.verify_fusion(gpu_ooo_plain)
    assert rep_op["regions"][0]["verified"]["runs"] >= 2
    assert len(ctx_op.nodes) == nodes_op_before

    @tilefish.graph
    def gpu_ooo_hooked(x: Tensor[T, H, bf16], w: Tensor[D, H, bf16], n: DevScalar[i32]):
        y = gemm(x, w)
        lim = tilefish.load(n)
        m1 = tilefish.iota(y, 0) < lim
        m2 = tilefish.iota(y, 0) < lim
        t1 = tilefish.where(m2, y, 0.0)
        t2 = tilefish.where(m1, t1, 0.0)
        return t2

    ctx_oh = _fusion.fused(gpu_ooo_hooked).hooked[0].region.outputs[0].ctx
    nodes_oh_before = len(ctx_oh.nodes)
    rep_oh = tilefish.verify_fusion(gpu_ooo_hooked)
    assert any(entry.get("route") == "hook" and entry["verified"]["runs"] >= 2 for entry in rep_oh["regions"])
    assert len(ctx_oh.nodes) == nodes_oh_before
