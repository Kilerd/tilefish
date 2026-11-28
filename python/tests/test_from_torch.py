"""CPU unit tests for PyTorch -> tilefish onboarding (:mod:`tilefish._from_torch` & ``tilefish from-torch``)."""

import json
import types

import pytest

import tilefish
from tilefish import (
    TorchGraphIR,
    TorchOpNode,
    TorchTensorSpec,
    cli,
    from_torch,
)


def _swiglu_mlp_ir() -> TorchGraphIR:
    """A realistic SwiGLU MLP block (RMSNorm -> gate/up GEMM -> SiLU * up -> down GEMM + residual)."""
    return TorchGraphIR(
        name="swiglu_block",
        inputs=(TorchTensorSpec("x", (64, 256), "bf16"),),
        weights=(
            TorchTensorSpec("w_norm", (256,), "bf16"),
            TorchTensorSpec("w_gate", (512, 256), "bf16"),
            TorchTensorSpec("w_up", (512, 256), "bf16"),
            TorchTensorSpec("w_down", (256, 512), "bf16"),
        ),
        nodes=(
            TorchOpNode("h", "rms_norm", ("x", "w_norm"), TorchTensorSpec("h", (64, 256), "bf16"), attrs={"eps": 1e-6}),
            TorchOpNode("g", "linear", ("h", "w_gate"), TorchTensorSpec("g", (64, 512), "bf16")),
            TorchOpNode("u", "linear", ("h", "w_up"), TorchTensorSpec("u", (64, 512), "bf16")),
            TorchOpNode("sg", "silu", ("g",), TorchTensorSpec("sg", (64, 512), "bf16")),
            TorchOpNode("act", "mul", ("sg", "u"), TorchTensorSpec("act", (64, 512), "bf16")),
            TorchOpNode("d", "linear", ("act", "w_down"), TorchTensorSpec("d", (64, 256), "bf16")),
            TorchOpNode("out", "add", ("d", "x"), TorchTensorSpec("out", (64, 256), "bf16")),
        ),
        outputs=("out",),
    )


def test_from_torch_emits_plannable_tilefish_graph_and_fusion_opportunities():
    ir = _swiglu_mlp_ir()
    res = from_torch(ir, dynamic_dim="M", buckets=[32, 64, 128])
    assert res.fully_mapped is True
    assert res.mapped_ops == 7
    assert res.unsupported_ops == ()
    assert res.total_weight_bytes == (256 + 512 * 256 + 512 * 256 + 256 * 512) * 2

    # Spot key static A + B -> C opportunities right on the imported graph!
    patterns = {f.pattern for f in res.fusion_opportunities}
    assert "swiglu(silu+mul)" in patterns
    assert "linear+add" in patterns
    assert "linear+silu" in patterns

    # Prove the emitted Python source actually executes as a real, type-checked, plannable @tilefish.graph!
    mod = types.ModuleType("generated_swiglu")
    exec(compile(res.source, "<generated_swiglu>", "exec"), mod.__dict__)
    graph = mod.swiglu_block
    plan = tilefish.plan(graph)
    assert plan.name == "swiglu_block"
    assert len(plan.buckets()) == 3
    report = tilefish.fusion_report(graph)
    assert report["regions"], "inline silu+mul glue ops should be fused automatically"


def test_from_torch_emits_typed_extern_stubs_for_unsupported_ops_and_cli(tmp_path, capsys):
    ir = TorchGraphIR(
        name="attn_block",
        inputs=(TorchTensorSpec("q", (64, 256), "bf16"), TorchTensorSpec("k", (64, 256), "bf16"), TorchTensorSpec("v", (64, 256), "bf16")),
        weights=(TorchTensorSpec("w_o", (256, 256), "bf16"),),
        nodes=(
            TorchOpNode("attn", "unsupported", ("q", "k", "v"), TorchTensorSpec("attn", (64, 256), "bf16"), torch_target="scaled_dot_product_attention"),
            TorchOpNode("proj", "linear", ("attn", "w_o"), TorchTensorSpec("proj", (64, 256), "bf16")),
        ),
        outputs=("proj",),
    )
    ir_path = tmp_path / "attn_ir.json"
    ir_path.write_text(json.dumps(ir.to_dict(), indent=1) + "\n", encoding="utf-8")
    out_py = tmp_path / "attn_tf.py"

    # Exit code 1 indicates unsupported ops need @tilefish.extern stubs (still writes file + JSON report).
    rc = cli.main(["from-torch", "--ir", str(ir_path), "--dynamic-dim", "M", "--buckets", "32,64", "--out", str(out_py), "--json"])
    assert rc == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "tilefish.from-torch.v1"
    assert doc["fully_mapped"] is False
    assert doc["mapped_ops"] == 1 and doc["unsupported_count"] == 1
    assert doc["unsupported_ops"][0]["torch_target"] == "scaled_dot_product_attention"
    src = out_py.read_text(encoding="utf-8")
    assert "TODO: bind a backend" in src and "extern_attn" in src
