"""GPT-2 ported by hand to tilefish, module for module after Hugging Face transformers' ``GPT2LMHeadModel`` (``docs/en/guide/migrate.md``).

The reference is ``transformers.GPT2LMHeadModel`` in eval mode. Every op of its forward has a counterpart here, in the same order:

* ``wte(input_ids) + wpe(arange(T))``: two ``tilefish.gather_rows`` and an add in the graph body;
* ``ln_1``, ``ln_2``, ``ln_f`` (``nn.LayerNorm``): :func:`layer_norm`, two ordered means and an affine tail in the graph body (fusion makes each
  one kernel, with the residual add before it);
* ``c_attn``, ``c_proj``, ``c_fc``, ``mlp.c_proj`` (``Conv1D``, ``torch.addmm(bias, x, W)`` with ``W`` stored ``[in, out]``): pinned cuBLASLt GEMMs
  with a bias, ``layout="NN"`` (``b`` is ``[K, N]``), algorithms chosen as torch chooses them (``heuristic="torch"``);
* the split into heads and ``scaled_dot_product_attention(is_causal=True)``: views of the ``c_attn`` result (nothing is copied) and a Triton
  flash-attention extern (``attention.py``);
* ``NewGELUActivation`` (``gelu_new``): :func:`gelu_new`, the same eight torch ops, each rounded as torch rounds it;
* ``lm_head`` (tied to ``wte``, no bias): a pinned cuBLASLt GEMM, ``a @ wte.T``.

``Config(pad_vocab=64)`` is the one change made for speed, after the port was verified (``docs/en/guide/migrate.md``, step 6): ``wte`` gets zero
rows up to a multiple of 64 (50304 rows), so the ``lm_head`` GEMM has an aligned ``N``, and the graph returns the logits of the real vocabulary.

The per-layer parameters are stacked (``attn_w[i]`` is layer ``i``'s ``c_attn.weight``, a view of the stacked tensor: no copy), so the graph has
the same 17 parameters for any depth. :func:`build` makes the declarations of one configuration and dtype; it imports neither torch nor Triton,
so the model is declared, traced and planned on any machine (the CPU test does). The naming of nanoGPT (``c_attn``, ``c_fc``, ``ln_f``) is
GPT-2's own; nanoGPT inspired the layout of the spike this was adapted from.
"""

import math
import types
from dataclasses import dataclass

import tilefish
from tilefish import Dim, Out, StrideOf, Strided, Tensor, const, f32, i64

ATTENTION = "gpt2.attention:causal_attention"  # the Triton kernel, by module path: imported when it is built, not here


@dataclass(frozen=True)
class Config:
    """GPT-2 small by default (``openai-community/gpt2``); ``buckets`` are the token counts a plan is built for, ``pad_vocab`` the multiple the
    rows of ``wte`` are padded to (1: none, as transformers has it)."""

    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    vocab_size: int = 50257
    n_positions: int = 1024
    eps: float = 1e-5
    buckets: tuple = (64, 256, 1024)
    pad_vocab: int = 1

    @property
    def padded_vocab(self):
        return -(-self.vocab_size // self.pad_vocab) * self.pad_vocab

    @classmethod
    def of(cls, hf_config, buckets=None, pad_vocab=1):
        """The configuration of a ``transformers.GPT2Config``."""
        c = hf_config
        kw = {} if buckets is None else {"buckets": tuple(buckets)}
        return cls(c.n_layer, c.n_head, c.n_embd, c.vocab_size, c.n_positions, c.layer_norm_epsilon, pad_vocab=pad_vocab, **kw)


# torch's eager arithmetic in the graph body: CUDA's f32 math without fast math (math="ieee"), and a Python scalar applied to a 16-bit tensor in f32
# (intermediates="opmath"), as torch's TensorIterator does. Every op still rounds to its own dtype, as each torch op does.
FUSION = tilefish.fusion(math="ieee", intermediates="opmath")
ROW_ORDER = tilefish.tree(256)  # the order of a layer norm's sums: 256 lanes and a halving tree (fusion puts an ordered sum in a row region)

WEIGHTS = ("wte", "wpe", "ln_1_w", "ln_1_b", "attn_w", "attn_b", "attn_proj_w", "attn_proj_b", "ln_2_w", "ln_2_b",
           "fc_w", "fc_b", "mlp_proj_w", "mlp_proj_b", "ln_f_w", "ln_f_b")


def build(cfg: Config, dt):
    """The tilefish declarations of GPT-2 at ``cfg`` in dtype ``dt`` (``tilefish.bf16`` or ``tilefish.f32``): a namespace with the graph
    (``gpt2``), the operators it calls and the graph-body functions, each also usable alone (``verify.py`` runs them on torch's inputs)."""
    T = Dim("T", buckets=list(cfg.buckets))  # tokens of the step: a runtime size, one plan per bucket (no padding: T is a bucket exactly)
    L, D, H, V, P = cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.vocab_size, cfg.n_positions
    HD, Vp = D // H, cfg.padded_vocab
    opt_in = {tilefish.bf16: "allow_bf16_reduction", tilefish.f16: "allow_f16_reduction", f32: "allow_f32_reduction"}[dt]
    gemm = dict(acc=f32, heuristic="torch", **{opt_in: True})  # torch's choice of algorithm, and its split-K partial sums: torch's bytes

    # -- the four Conv1D projections: torch.addmm(bias, x, W), W stored [in, out] ------------------------------------------------------------
    @tilefish.library("c_attn", impl="cublaslt.gemm_bias", layout="NN", **gemm)
    def c_attn(a: Tensor[T, D, dt], w: Tensor[D, 3 * D, dt], bias: Tensor[3 * D, dt]) -> Tensor[T, 3 * D, dt]: ...

    @tilefish.library("attn_proj", impl="cublaslt.gemm_bias", layout="NN", **gemm)
    def attn_proj(a: Tensor[T, D, dt], w: Tensor[D, D, dt], bias: Tensor[D, dt]) -> Tensor[T, D, dt]: ...

    @tilefish.library("c_fc", impl="cublaslt.gemm_bias", layout="NN", **gemm)
    def c_fc(a: Tensor[T, D, dt], w: Tensor[D, 4 * D, dt], bias: Tensor[4 * D, dt]) -> Tensor[T, 4 * D, dt]: ...

    @tilefish.library("mlp_proj", impl="cublaslt.gemm_bias", layout="NN", **gemm)
    def mlp_proj(a: Tensor[T, 4 * D, dt], w: Tensor[4 * D, D, dt], bias: Tensor[D, dt]) -> Tensor[T, D, dt]: ...

    # -- lm_head: nn.Linear without a bias, its weight wte [V, D] (Vp rows when padded): x @ wte.T (the default layout, "TN") ---------------
    @tilefish.library("lm_head", impl="cublaslt.gemm", **gemm)
    def lm_head(a: Tensor[T, D, dt], w: Tensor[Vp, D, dt]) -> Tensor[T, Vp, dt]: ...

    # -- causal attention: a hand-written Triton kernel, given a type -----------------------------------------------------------------------
    head = Strided[Tensor[H, T, HD, dt], 16]  # a head-major view of the fused projection: strides (HD, 3 * D, 1)

    @tilefish.extern(triton=ATTENTION, num_warps=4, grid=lambda T, BLOCK_M, H: (tilefish.cdiv(T, BLOCK_M), H))
    def attention(
        q: head, k: head, v: head, o: Out[Tensor[T, D, dt]],
        s_head: StrideOf(("q", "k", "v"), 0, divisible_by=8), s_tok: StrideOf(("q", "k", "v"), 1, divisible_by=8),
        n_tok: T,
        H: const = H, HD: const = HD, BLOCK_M: const = 64, BLOCK_N: const = 64,
        SCALE: const[f32] = 1.0 / math.sqrt(HD), IEEE: const = int(dt == f32),
    ): ...

    # -- graph-body functions: traced inline, fused into kernels by the planner -------------------------------------------------------------
    def layer_norm(x, w, b):
        """nn.LayerNorm over the last axis in f32, rounded once to the model's dtype. Not torch's order of adds (Welford), so not its bytes."""
        v = x.to(f32)
        mu = tilefish.mean(v, -1, keepdims=True, order=ROW_ORDER)
        xc = v - mu
        var = tilefish.mean(xc * xc, -1, keepdims=True, order=ROW_ORDER)
        return (xc * tilefish.rsqrt(var + cfg.eps) * w.to(f32) + b.to(f32)).to(dt)

    def gelu_new(x):
        """transformers' NewGELUActivation, op for op: ``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * pow(x, 3))))``. Every op rounds to
        the model's dtype as torch's does; ``torch.pow(x, 3.0)`` on CUDA is ``x * x * x`` in the tensor's type."""
        x3 = x * x * x
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x3)
        th = tilefish.tanh(inner.to(f32)).to(dt)  # torch.tanh of a 16-bit tensor: tanhf in f32, rounded (a cast to f32 of f32 is nothing)
        return 0.5 * x * (1.0 + th)

    def heads(qkv):
        """``c_attn(x).split(D, dim=-1)`` and ``.view(T, H, HD).transpose(0, 1)`` of each: three ``[H, T, HD]`` views, nothing copied."""
        per = qkv.reshape(T, 3, H, HD)
        return tuple(per.select(1, j).permute(1, 0, 2) for j in range(3))

    def block(x, i, w):
        """``GPT2Block`` ``i``: ``x + attn(ln_1(x))``, then ``x + mlp(ln_2(x))``."""
        q, k, v = heads(c_attn(layer_norm(x, w["ln_1_w"][i], w["ln_1_b"][i]), w["attn_w"][i], w["attn_b"][i]))
        x = x + attn_proj(attention(q, k, v), w["attn_proj_w"][i], w["attn_proj_b"][i])
        h = c_fc(layer_norm(x, w["ln_2_w"][i], w["ln_2_b"][i]), w["fc_w"][i], w["fc_b"][i])
        return x + mlp_proj(gelu_new(h), w["mlp_proj_w"][i], w["mlp_proj_b"][i])

    def embed(idx, wte, wpe):
        """``wte(input_ids) + wpe(arange(T))``. An index outside the table reads a row of zeros (``oob="zero"``; torch raises)."""
        tok = tilefish.gather_rows(wte, idx, oob="zero")
        pos = tilefish.gather_rows(wpe, tilefish.iota(idx, axis=0), oob="zero")
        return tok + pos

    @tilefish.graph(name="gpt2", inputs=("idx",), outputs=("logits",), fusion=FUSION)
    def gpt2(
        idx: Tensor[T, i64],
        wte: Tensor[Vp, D, dt], wpe: Tensor[P, D, dt],
        ln_1_w: Tensor[L, D, dt], ln_1_b: Tensor[L, D, dt],
        attn_w: Tensor[L, D, 3 * D, dt], attn_b: Tensor[L, 3 * D, dt],
        attn_proj_w: Tensor[L, D, D, dt], attn_proj_b: Tensor[L, D, dt],
        ln_2_w: Tensor[L, D, dt], ln_2_b: Tensor[L, D, dt],
        fc_w: Tensor[L, D, 4 * D, dt], fc_b: Tensor[L, 4 * D, dt],
        mlp_proj_w: Tensor[L, 4 * D, D, dt], mlp_proj_b: Tensor[L, D, dt],
        ln_f_w: Tensor[D, dt], ln_f_b: Tensor[D, dt],
    ):
        w = locals()  # the weights by name, for block()
        x = embed(idx, wte, wpe)
        for i in range(L):
            x = block(x, i, w)
        logits = lm_head(layer_norm(x, ln_f_w, ln_f_b), wte)
        return logits if Vp == V else logits.split([V, Vp - V], axis=-1)[0]  # the real vocabulary's columns (a copy step)

    return types.SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith("_")})


def weights_of(hf_model, cfg=None):
    """The graph's weights from a ``transformers.GPT2LMHeadModel``: its tensors, the per-layer ones stacked (``attn_w[i]`` is
    ``transformer.h[i].attn.c_attn.weight``), and ``wte`` with the zero rows of ``cfg.pad_vocab``. Needs torch."""
    import torch

    t = hf_model.transformer
    wte = t.wte.weight.detach()
    if cfg is not None and cfg.padded_vocab != wte.shape[0]:
        wte = torch.cat([wte, wte.new_zeros(cfg.padded_vocab - wte.shape[0], wte.shape[1])])

    def stack(get):
        return torch.stack([get(b).detach() for b in t.h]).contiguous()

    return {
        "wte": wte, "wpe": t.wpe.weight.detach(),
        "ln_1_w": stack(lambda b: b.ln_1.weight), "ln_1_b": stack(lambda b: b.ln_1.bias),
        "attn_w": stack(lambda b: b.attn.c_attn.weight), "attn_b": stack(lambda b: b.attn.c_attn.bias),
        "attn_proj_w": stack(lambda b: b.attn.c_proj.weight), "attn_proj_b": stack(lambda b: b.attn.c_proj.bias),
        "ln_2_w": stack(lambda b: b.ln_2.weight), "ln_2_b": stack(lambda b: b.ln_2.bias),
        "fc_w": stack(lambda b: b.mlp.c_fc.weight), "fc_b": stack(lambda b: b.mlp.c_fc.bias),
        "mlp_proj_w": stack(lambda b: b.mlp.c_proj.weight), "mlp_proj_b": stack(lambda b: b.mlp.c_proj.bias),
        "ln_f_w": t.ln_f.weight.detach(), "ln_f_b": t.ln_f.bias.detach(),
    }
