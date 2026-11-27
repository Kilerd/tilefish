"""The GPT-2 example (``python/examples/gpt2``, the worked example of ``docs/en/guide/migrate.md``).

Without a GPU: the port is declared, traced and planned, at a small configuration and at GPT-2 small's (no torch, no Triton). With one (marked
``gpu``, and ``transformers`` installed): a small random ``GPT2LMHeadModel`` against the port, op by op and end to end, in bf16 and f32, and its
export replayed. The full model with the Hugging Face weights is run by hand (``python -m gpt2.verify``; the numbers are in the guide).
"""

import sys

import pytest
from conftest import REPO_ROOT

import tilefish

EXAMPLES = REPO_ROOT / "python" / "examples"


@pytest.fixture(scope="module")
def gpt2():
    if not (EXAMPLES / "gpt2" / "model.py").exists():
        pytest.skip("python/examples/gpt2 is not available (not running from a source checkout)")
    sys.path.insert(0, str(EXAMPLES))  # the package `gpt2`: its attention kernel is declared as "gpt2.attention:causal_attention"
    from gpt2 import model

    return model


def small(gpt2):
    return gpt2.Config(n_layer=2, n_head=2, n_embd=128, vocab_size=512, n_positions=128, buckets=(16, 64))


def layer_ops(n_layer):
    return ["c_attn", "attention", "attn_proj", "c_fc", "mlp_proj"] * n_layer + ["lm_head"]


@pytest.mark.parametrize("dt", [tilefish.bf16, tilefish.f32], ids=["bf16", "f32"])
def test_the_port_traces_and_plans(gpt2, dt):
    m = gpt2.build(small(gpt2), dt)
    plan = tilefish.plan(m.gpt2)
    assert plan.dims == {"T": (16, 64)}
    assert plan.inputs == ["idx"] and plan.weights == list(gpt2.WEIGHTS) and plan.outputs == ["logits"]
    for tokens in (16, 64):
        steps = plan.steps(T=tokens)
        names = [s["entry"].split(".")[0] for s in steps]
        assert [n for n in names if not n.startswith("fused_")] == layer_ops(2)
        assert len(steps) == 1 + 8 * 2 + 1  # embed + ln_1, 8 steps per layer, lm_head
        assert [s["kind"] for s in steps].count("library") == 4 * 2 + 1
    attention = next(s for s in plan.steps(T=64) if s["entry"] == "attention")
    views = [a["view"] for a in attention["args"] if a["name"] in ("q", "k", "v")]
    assert [v["offset"] for v in views] == [0, 128, 256]  # q, k and v: three views of the c_attn result, nothing copied
    assert all(v["strides"] == [64, 384, 1] for v in views)


def test_the_fusion_report_of_the_port(gpt2):
    m = gpt2.build(small(gpt2), tilefish.bf16)
    regions = tilefish.fusion_report(m.gpt2)["regions"]
    assert len(regions) == 1 + 3 * 2  # embed + ln_1; per layer the residual add + ln_2, the GELU, the residual add + the next layer norm
    assert all(r["exact"] for r in regions)
    assert sum(1 for r in regions if r["template"] == "row") == 1 + 2 * 2  # the layer norms: ordered sums in row regions


def test_gpt2_small_plans_without_a_gpu(gpt2):
    plan = tilefish.plan(gpt2.build(gpt2.Config(), tilefish.bf16).gpt2)
    assert plan.dims == {"T": (64, 256, 1024)}
    for tokens in (64, 256, 1024):
        names = [s["entry"].split(".")[0] for s in plan.steps(T=tokens)]
        assert [n for n in names if not n.startswith("fused_")] == layer_ops(12)
        assert len(names) == 1 + 8 * 12 + 1


def test_a_padded_vocabulary_returns_the_real_columns(gpt2):
    plan = tilefish.plan(gpt2.build(gpt2.Config(pad_vocab=64), tilefish.bf16).gpt2)
    assert next(b for b in plan.buffers if b["name"] == "wte")["shape"] == [50304, 768]
    assert next(b for b in plan.buffers if b["name"] == "logits")["shape"] == ["T", 50257]
    steps = plan.steps(T=64)
    assert len(steps) == 1 + 8 * 12 + 2 and steps[-2]["entry"] == "lm_head.T64"
    assert steps[-1]["entry"].startswith("contiguous_")  # the real vocabulary's columns, copied into the caller's logits


def test_the_attention_extern_takes_three_views_and_one_stride_pair(gpt2):
    m = gpt2.build(small(gpt2), tilefish.bf16)
    (spec,) = tilefish.aot.compile_specs(m.attention)
    assert spec.triton == "gpt2.attention:causal_attention"
    assert list(spec.signature)[:7] == ["q", "k", "v", "o", "s_head", "s_tok", "n_tok"]
    assert spec.grid == "(cdiv(T, 64), 2)"


# -- on a GPU, against transformers ---------------------------------------------------------------------------------------------------------

EXACT = ("embed", "c_attn", "attn_proj", "c_fc", "gelu", "mlp_proj", "residual", "lm_head")  # torch's bytes: the same arithmetic in the same order


@pytest.fixture(scope="module")
def verify(gpt2):
    pytest.importorskip("transformers")
    from gpt2 import verify

    return verify


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bf16", "f32"])
def test_the_port_against_transformers(verify, dtype):
    r = verify.main(["--random", "--layers", "2", "--tokens", "64", "--dtype", dtype, "--all-layers"])
    tolerance = {"bf16": 1e-2, "f32": 1e-5}[dtype]
    for name, (equal, rel) in r["ops"].items():
        if name.split(".")[-1] in EXACT:
            assert equal == 1.0, f"{name}: {equal:.2%} of the bytes equal torch's"
        else:  # the layer norms (another order of adds) and the attention kernel (not torch's)
            assert rel < tolerance, f"{name}: max rel {rel:.2e}"
    assert r["argmax_agreement"] == 1.0
    assert r["logits_rel"] < tolerance
    assert r["padding"]  # the real rows of a right-padded prompt do not depend on the padding


@pytest.mark.gpu
def test_the_port_exports_and_replays(verify, tmp_path):
    from gpt2 import export

    r = export.main([str(tmp_path / "build"), "--random", "--layers", "2", "--dtype", "bf16"])
    assert r["replay_equals_jit"] == {16: True, 64: True}
    assert (tmp_path / "build" / "plan.pin").read_text().strip() == r["plan"].digest
    assert (tmp_path / "build" / "cases.json").exists()
