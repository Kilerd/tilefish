"""The torch capture (an experiment, ``exp/torch-superset``): ``from tilefish import torch`` is torch, and ``tilefish.from_torch`` maps a small
GPT-style module's forward (exported to core ATen on the CPU) to a ``@tilefish.graph`` and a launch plan. No GPU: skipped without torch."""

import pytest

torch = pytest.importorskip("torch")

import tilefish  # noqa: E402
from tilefish import Dim, Tensor, f32, i64  # noqa: E402
from tilefish._torchcap import TorchCaptureError  # noqa: E402

nn = torch.nn
F = torch.nn.functional


class Block(nn.Module):
    def __init__(self, c=128, h=2):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv, self.proj = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.up, self.down = nn.Linear(c, 4 * c), nn.Linear(4 * c, c)
        self.h = h

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.qkv(self.ln_1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        return x + self.down(F.gelu(self.up(self.ln_2(x))))


class Tiny(nn.Module):
    def __init__(self, vocab=1000, c=128, layers=2):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(vocab, c), nn.Embedding(256, c)
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.ln_f = nn.LayerNorm(c)
        self.head = nn.Linear(c, vocab, bias=False)
        self.head.weight = self.wte.weight

    def forward(self, idx):
        pos = torch.arange(0, idx.size(1), dtype=torch.long, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x)[:, [-1], :]), None


def test_the_import_is_torch():
    from tilefish import torch as ttorch
    from tilefish.torch import nn as tnn
    from tilefish.torch.nn import functional as tF

    assert ttorch.Tensor is torch.Tensor and ttorch.zeros is torch.zeros and ttorch.cuda is torch.cuda
    assert tnn.Module is nn.Module and tnn.Linear is nn.Linear and tnn.init is nn.init
    assert tF.scaled_dot_product_attention is F.scaled_dot_product_attention


def test_a_gpt_forward_becomes_a_plan():
    torch.manual_seed(0)
    model = Tiny().eval()
    idx = torch.randint(0, 1000, (1, 64))
    tg = tilefish.from_torch(model, (idx,), buckets={"T": [64, 128]}, name="tiny")
    rep = tg.report()
    assert rep["aten_ops"]["aten.addmm.default"] == 8 and rep["aten_ops"]["aten.mm.default"] == 1
    assert rep["aten_ops"]["aten.scaled_dot_product_attention.default"] == 2
    assert [p.name for p in tg.graph.signature.params][0] == "idx"
    assert set(tg.weights) >= {"head_weight", "wpe_weight"}
    doc = tilefish.plan(tg.graph).doc
    assert len(doc["buckets"]) == 2
    kinds = [s["entry"].split("_")[0] for s in doc["buckets"][0]["steps"]]
    assert kinds.count("tiny") == 2 + 8 + 1  # the attention externs and the pinned GEMMs (named after the graph)
    assert kinds.count("fused") >= 6  # the embeddings, residual adds + layer norms and gelus as fused regions


def test_autocast_casts_weights_once():
    torch.manual_seed(0)
    model = Tiny(layers=1).eval()
    idx = torch.randint(0, 1000, (1, 64))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        tg = tilefish.from_torch(model, (idx,), buckets={"T": [64]}, name="tiny16")
    bf = [n for n, t in tg.weights.items() if t.dtype == torch.bfloat16]
    assert "blocks_0_qkv_weight__bf16" in bf and "head_weight__bf16" in bf
    assert tg.weights["head_weight"].dtype == torch.float32  # the embedding reads the f32 table


def test_unmapped_ops_are_listed():
    class Odd(nn.Module):
        def forward(self, x):
            return torch.cumsum(x, 1) + torch.sort(x, 1).values

    with pytest.raises(TorchCaptureError, match=r"(?s)2 ATen op\(s\).*aten.cumsum.default.*aten.sort"):
        tilefish.from_torch(Odd().eval(), (torch.randn(1, 64),), buckets={"T": [64]}, name="odd")


def test_gradual_types():
    B, T, C = Dim("B"), Dim("T"), Dim("C", 128)

    class Typed(Tiny):
        def forward(self, idx: Tensor[B, T, i64]):
            return super().forward(idx)

    class Wrong(Block):
        def forward(self, x: Tensor[B, T, Dim("C", 64), f32]):
            return super().forward(x)

    torch.manual_seed(0)
    model = Typed().eval()
    idx = torch.randint(0, 1000, (1, 64))
    assert tilefish.from_torch(model, (idx,), buckets={"T": [64]}, name="typed").report()["types"]["checks"] == 1
    model.blocks[0] = Wrong().eval()
    with torch.no_grad():
        model(idx)  # plain torch ignores the annotation
    with pytest.raises(TorchCaptureError, match="axis 2 must be 64, it is 128"):
        tilefish.from_torch(model, (idx,), buckets={"T": [64]}, name="typed_wrong")
    _ = C
