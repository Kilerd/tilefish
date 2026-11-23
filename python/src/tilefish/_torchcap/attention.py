"""The declaration of the attention extern of the torch capture (no Triton import: the kernel is named by its module path)."""

from __future__ import annotations

import inspect
from typing import Any

import tilefish
from tilefish import Out, StrideOf, Strided, Tensor, const

KERNEL = "tilefish._torchcap.attention_kernel:causal_attention"
BLOCK_M = BLOCK_N = 64


def make_attention(*, name: str, heads: int, d: int, dt: Any, causal: bool, scale: float, thd_out: bool, t: Any) -> Any:
    P = inspect.Parameter
    view = Strided[Tensor[heads, t, d, dt], 16]
    out = Out[Tensor[t, heads, d, dt]] if thd_out else Out[Tensor[heads, t, d, dt]]
    params = [P("q", P.POSITIONAL_OR_KEYWORD, annotation=view), P("k", P.POSITIONAL_OR_KEYWORD, annotation=view),
              P("v", P.POSITIONAL_OR_KEYWORD, annotation=view), P("o", P.POSITIONAL_OR_KEYWORD, annotation=out)]
    for x in "qkv":
        for ax in (0, 1):
            params.append(P(f"{x}_s{ax}", P.POSITIONAL_OR_KEYWORD, annotation=StrideOf(x, ax, divisible_by=8)))
    params.append(P("n_tok", P.POSITIONAL_OR_KEYWORD, annotation=t))
    consts = {"H": heads, "D": d, "BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N, "IEEE": int(dt == tilefish.f32), "OUT_THD": int(thd_out),
              "CAUSAL": int(causal)}
    for cname, cval in consts.items():
        params.append(P(cname, P.POSITIONAL_OR_KEYWORD, annotation=const, default=cval))
    params.append(P("SCALE", P.POSITIONAL_OR_KEYWORD, annotation=const[tilefish.f32], default=float(scale)))

    def stub(**kw: Any) -> None: ...

    stub.__name__ = name
    stub.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
    grid_t = t
    return tilefish.extern(triton=KERNEL, num_warps=4, grid=_grid(grid_t, heads), name=name)(stub)


def _grid(t: Any, heads: int) -> Any:
    name = t.name if hasattr(t, "name") else None
    if name is None:
        return eval("lambda: (%d, %d)" % (-(-int(t) // BLOCK_M), heads))
    ns = {"tilefish": tilefish}
    return eval(f"lambda {name}: (tilefish.cdiv({name}, {BLOCK_M}), {heads})", ns)
