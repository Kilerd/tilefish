"""Core ATen ops -> tilefish (an experiment, branch ``exp/torch-superset``).

Each handler takes the interpreter, the FX node and its arguments (already interpreted: :class:`TV` for tensors) and returns the value of the
node. A tensor value is a :class:`TV`: a *storage* (a dense tilefish value, in memory order) and torch's window on it (:class:`Geo`), so torch's
views cost nothing until an op reads them (:func:`geometry.realize`). Numerics, where torch's are known:

* elementwise ``+ - *`` of 16-bit tensors: computed in f32 and rounded once (TensorIterator's opmath); ``/`` is IEEE (``math="ieee"``).
* ``gelu``: ATen's CUDA formula ``(x * 0.5) * (1 + erff(x * M_SQRT1_2))`` in f32 with CUDA's ``erff`` (``math="ieee"``), rounded once.
* ``addmm`` / ``mm``: a pinned cuBLASLt GEMM chosen as torch chooses it (``heuristic="torch"`` with torch's reduction opt-in): torch's bytes.
* ``native_layer_norm``: two ordered means (``tilefish.tree(256)``) and ``rsqrtf``; not torch's reduction order (Welford), so not its bytes.
* ``scaled_dot_product_attention``: a causal flash-attention Triton extern (``attention.py``); not torch's kernel, so not its bytes.
"""

from __future__ import annotations

import inspect
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable

import tilefish
from tilefish import ops as tops

from .geometry import Geo, TorchCaptureError, is_row_major, realize

HANDLERS: "dict[Any, Callable[..., Any]]" = {}
NOOPS: "set[Any]" = set()


@dataclass(eq=False)
class TV:
    """A tensor of the torch program: ``root``, a dense tilefish value holding its storage (in memory order), and torch's window on it."""

    root: Any
    geo: Geo
    dtype: Any  # the torch dtype
    base: Any = 0  # the storage offset torch's fake tensors give the root's first element (an example input may be a view at an offset)

    def window(self, fake: Any) -> "TV":
        """A view of this tensor whose fake tensor is ``fake``: its window, relative to the root."""
        g = Geo.of(fake)
        return TV(self.root, Geo(g.sizes, g.strides, g.offset - self.base), self.dtype, self.base)


@dataclass(eq=False)
class Arange:
    """``torch.arange(start, start + n * step, step)``, kept symbolic: an embedding of it is a gather at ``iota``."""

    start: Any
    n: Any
    step: Any
    dtype: Any


@dataclass(eq=False)
class Split:
    """The chunks of a split: each ``getitem`` of it is a window (its node's geometry) on the tensor split."""

    src: Any  # the TV


def handles(*targets: str) -> Callable:
    def deco(fn: Callable) -> Callable:
        for t in targets:
            HANDLERS[t] = fn
        return fn

    return deco


def tdtype(dt: Any) -> Any:
    import torch

    table = {torch.float32: tilefish.f32, torch.bfloat16: tilefish.bf16, torch.float16: tilefish.f16, torch.int64: tilefish.i64, torch.int32: tilefish.i32}
    if dt not in table:
        raise TorchCaptureError(f"dtype {dt} is not mapped in the spike")
    return table[dt]


# -- views: windows on the input's storage, nothing emitted until read ---------------------------------------------------------------------


@handles(
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten.permute.default", "aten.t.default", "aten.transpose.int",
    "aten.unsqueeze.default", "aten.squeeze.dim", "aten.squeeze.dims", "aten.select.int", "aten.slice.Tensor", "aten.alias.default",
)
def _view(ip: Any, node: Any, x: TV, *args: Any, **kwargs: Any) -> TV:
    if not isinstance(x, TV):
        raise TorchCaptureError(f"{node.target}: takes a tensor, got {x!r}")
    return x.window(node.meta["val"])  # torch only makes a view where the strides allow it; the fake tensor's geometry is that view


@handles("aten.split_with_sizes.default", "aten.split.Tensor")
def _split(ip: Any, node: Any, x: TV, *args: Any, **kwargs: Any) -> Split:
    return Split(x)


@handles("<built-in function getitem>")
def _getitem(ip: Any, node: Any, src: Any, i: int) -> Any:
    if isinstance(src, Split):
        return src.src.window(node.meta["val"])
    if isinstance(src, (tuple, list)):
        v = src[i]
        if v is None:
            raise TorchCaptureError(f"{node.args[0].target}: its output {i} is read, which the spike does not compute (only output 0)")
        return v
    raise TorchCaptureError(f"getitem of {src!r}")


@handles("aten.clone.default", "aten.lift_fresh_copy.default", "aten.contiguous.default", "aten.detach.default")
def _clone(ip: Any, node: Any, x: TV, *args: Any, **kwargs: Any) -> TV:
    if not isinstance(x, TV):
        return x  # a constant of the program (a lifted index tensor), read at capture
    fake = node.meta["val"]
    geo = Geo.of(fake)
    if geo.strides == x.geo.strides and geo.sizes == x.geo.sizes:
        return x  # values are immutable: a copy with the same layout is the value itself
    v = ip.realize(x)
    if not is_row_major(ip.syms, geo):
        raise TorchCaptureError(f"{node.target}: a clone into the layout {geo.strides} is not mapped in the spike")
    if not v.type.is_dense:
        v = tilefish.contiguous(v)
        ip.note("copy", "clone of a strided view -> tilefish.contiguous")
    return ip.fresh(node, v)


@handles("aten.dropout.default")
def _dropout(ip: Any, node: Any, x: TV, p: float, train: bool) -> TV:
    if train and p > 0:
        raise TorchCaptureError("dropout in training mode: call model.eval() before the capture")
    return x


for _t in ("aten._assert_scalar.default", "aten.sym_constrain_range_for_size.default", "aten._assert_tensor_metadata.default", "aten.sym_constrain_range.default"):
    NOOPS.add(_t)


@handles("aten.sym_size.int")
def _sym_size(ip: Any, node: Any, x: TV, axis: int) -> Any:
    return ip.syms.dim(x.geo.sizes[axis], "a sym_size")


@handles("aten.arange.start_step", "aten.arange.start", "aten.arange.default")
def _arange(ip: Any, node: Any, *args: Any, dtype: Any = None, **kwargs: Any) -> Arange:
    import torch

    if node.target == torch.ops.aten.arange.default:
        start, step = 0, 1
    elif node.target == torch.ops.aten.arange.start:
        start, step = args[0], 1
    else:
        start, step = args[0], args[2] if len(args) > 2 else 1
    n = ip.syms.dim(node.meta["val"].size()[0], "the length of an arange")  # (the end is in the length)
    return Arange(start, n, step, node.meta["val"].dtype)


# -- elementwise ---------------------------------------------------------------------------------------------------------------------------


def _operand(ip: Any, x: Any, want: Any) -> Any:
    if isinstance(x, TV):
        # without torch's leading size-1 axes: broadcasting is right-aligned, so the values are the same, and the row template (rank <= 2) and
        # the fused regions then see the storage itself rather than a reshape of it (a reshape is a plan view, which ends a region)
        v = ip.realize(x, squeeze=True)
        return v if v.dtype == want else v.to(want)
    if isinstance(x, (int, float, bool)):
        return float(x) if want.is_float else x
    raise TorchCaptureError(f"an elementwise operand {x!r} is not mapped")


def _binary(ip: Any, node: Any, a: Any, b: Any, fn: Callable[[Any, Any], Any]) -> TV:
    out_dt = tdtype(node.meta["val"].dtype)
    compute = tilefish.f32 if out_dt in (tilefish.bf16, tilefish.f16) else out_dt  # torch's opmath
    r = fn(_operand(ip, a, compute), _operand(ip, b, compute))
    if r.dtype != out_dt:
        r = r.to(out_dt)
    return ip.fresh(node, r)


@handles("aten.add.Tensor", "aten.add.Scalar")
def _add(ip: Any, node: Any, a: Any, b: Any, alpha: Any = 1) -> TV:
    if alpha != 1:
        return _binary(ip, node, a, b, lambda x, y: tilefish.fma(y, float(alpha), x))  # nvcc contracts `a + alpha * b`
    return _binary(ip, node, a, b, operator.add)


@handles("aten.sub.Tensor", "aten.sub.Scalar")
def _sub(ip: Any, node: Any, a: Any, b: Any, alpha: Any = 1) -> TV:
    if alpha != 1:
        raise TorchCaptureError("sub with alpha != 1 is not mapped")
    return _binary(ip, node, a, b, operator.sub)


@handles("aten.mul.Tensor", "aten.mul.Scalar")
def _mul(ip: Any, node: Any, a: Any, b: Any) -> TV:
    return _binary(ip, node, a, b, operator.mul)


@handles("aten.div.Tensor", "aten.div.Scalar")
def _div(ip: Any, node: Any, a: Any, b: Any) -> TV:
    return _binary(ip, node, a, b, lambda x, y: tilefish.div(x, y, math="ieee"))


def _unary(fn: Callable[[Any], Any]) -> Callable:
    def h(ip: Any, node: Any, x: TV) -> TV:
        out_dt = tdtype(node.meta["val"].dtype)
        v = _operand(ip, x, tilefish.f32 if out_dt in (tilefish.bf16, tilefish.f16) else out_dt)
        r = fn(v)
        return ip.fresh(node, r if r.dtype == out_dt else r.to(out_dt))

    return h


HANDLERS["aten.tanh.default"] = _unary(lambda v: tilefish.tanh(v, math="ieee"))
HANDLERS["aten.exp.default"] = _unary(lambda v: tilefish.exp(v, math="ieee"))
HANDLERS["aten.rsqrt.default"] = _unary(lambda v: tilefish.rsqrt(v, math="ieee"))
HANDLERS["aten.neg.default"] = _unary(lambda v: -v)


@handles("aten._to_copy.default")
def _to_copy(ip: Any, node: Any, x: TV, dtype: Any = None, **kwargs: Any) -> TV:
    if dtype is None:
        return x
    v = ip.realize(x, squeeze=True)
    if not is_row_major(ip.syms, Geo.of(node.meta["val"])):
        raise TorchCaptureError("a dtype cast into a strided layout is not mapped in the spike")
    return ip.fresh(node, v.to(tdtype(dtype)))


@handles("aten.gelu.default")
def _gelu(ip: Any, node: Any, x: TV, approximate: str = "none") -> TV:
    out_dt = tdtype(node.meta["val"].dtype)
    v = _operand(ip, x, tilefish.f32)
    if approximate == "none":
        # ATen GeluCUDAKernelImpl: x * 0.5 * (1 + erf(x * M_SQRT1_2)) in opmath, CUDA's erff (no fast math): no product feeds an add, nothing contracts
        r = (v * 0.5) * (1.0 + tilefish.erf(v * 0.7071067811865476, math="ieee"))
    elif approximate == "tanh":
        inner = (v + (v * v * v) * 0.044715) * 0.7978845608028654
        r = (v * 0.5) * (1.0 + tilefish.tanh(inner, math="ieee"))
        ip.note("approx", "gelu(tanh): not ATen's evaluation order")
    else:
        raise TorchCaptureError(f"gelu(approximate={approximate!r})")
    return ip.fresh(node, r if out_dt == tilefish.f32 else r.to(out_dt))


ROW_ORDER = None  # set lazily: tilefish.tree(256)


def _row_order() -> Any:
    global ROW_ORDER
    if ROW_ORDER is None:
        ROW_ORDER = tilefish.tree(256)
    return ROW_ORDER


@handles("aten.native_layer_norm.default")
def _layer_norm(ip: Any, node: Any, x: TV, normalized_shape: Any, w: Any, b: Any, eps: float) -> tuple:
    if len(normalized_shape) != 1:
        raise TorchCaptureError("layer_norm over more than the last axis is not mapped")
    out_dt = tdtype(node.meta["val"][0].dtype)
    v = _operand(ip, x, tilefish.f32)
    mu = tilefish.mean(v, -1, keepdims=True, order=_row_order())
    xc = v - mu
    var = tilefish.mean(xc * xc, -1, keepdims=True, order=_row_order())
    y = xc * tilefish.rsqrt(var + float(eps), math="ieee")
    if w is not None:
        y = y * _operand(ip, w, tilefish.f32)
    if b is not None:
        y = y + _operand(ip, b, tilefish.f32)
    ip.note("approx", "layer_norm: two ordered means, not ATen's Welford order")
    return (ip.fresh_like(node.meta["val"][0], y if out_dt == tilefish.f32 else y.to(out_dt)), None, None)


@handles("aten._softmax.default")
def _softmax(ip: Any, node: Any, x: TV, dim: int, half_to_float: bool) -> TV:
    out_dt = tdtype(node.meta["val"].dtype)
    v = _operand(ip, x, tilefish.f32)
    if dim not in (-1, len(x.geo.sizes) - 1):
        raise TorchCaptureError("softmax over another axis than the last is not mapped")
    m = tilefish.max(v, -1, keepdims=True)
    e = tilefish.exp(v - m, math="ieee")
    s = tilefish.sum(e, -1, keepdims=True, order=_row_order())
    r = tilefish.div(e, s, math="ieee")
    ip.note("approx", "softmax: an ordered sum, not ATen's reduction order")
    return ip.fresh(node, r if out_dt == tilefish.f32 else r.to(out_dt))


# -- gathers -------------------------------------------------------------------------------------------------------------------------------


@handles("aten.embedding.default")
def _embedding(ip: Any, node: Any, w: TV, idx: Any, padding_idx: int = -1, *rest: Any) -> TV:
    table = ip.realize(w)
    if isinstance(idx, Arange):
        w = ip.witness(idx.n)
        # iota alone has no input with the dimension, and the planner refuses a region that makes a dimension none of its inputs has; adding
        # (w - w) == 0 of an i64 input of that size gives the region one (exact for integers)
        ids = tilefish.iota(w, 0, dtype=tilefish.i64) + (w - w)
        if idx.step != 1:
            ids = ids * idx.step
        if idx.start != 0:
            ids = ids + idx.start
        ip.note("arange", "embedding(arange) -> gather_rows(iota)")
    else:
        iv = ip.realize(idx)
        if iv.rank != 1:
            n = 1
            for d in iv.shape:
                n = n * d
            iv = tops.reshape(iv, n)
        ids = iv
    rows = tilefish.gather_rows(table, ids, oob="zero")  # torch raises on an index out of range; tilefish reads a row of +0.0
    sizes = [ip.syms.dim(s) for s in node.meta["val"].size()]
    if [str(d) for d in rows.type.shape] != [str(d) for d in sizes]:
        rows = tops.reshape(rows, *sizes)  # (a reshape is a plan view, not part of a fused region: only where the shape changes)
    return ip.fresh(node, rows)


@handles("aten.index.Tensor")
def _index(ip: Any, node: Any, x: TV, indices: Any) -> TV:
    import torch

    picked = [(a, i) for a, i in enumerate(indices) if i is not None]
    if len(picked) != 1 or not isinstance(picked[0][1], torch.Tensor):
        raise TorchCaptureError("index.Tensor: only one constant index tensor (x[:, [i]], x[:, [-1]]) is mapped in the spike")
    a, t = picked[0]
    vals = t.flatten().tolist()
    if not vals or vals != list(range(vals[0], vals[0] + len(vals))) or (vals[0] < 0 <= vals[-1]):
        raise TorchCaptureError(f"index.Tensor: the constant index {vals} is not a contiguous range (a gather at constants is not mapped)")
    size = x.geo.sizes[a]
    start = vals[0] if vals[0] >= 0 else size + vals[0]
    geo = Geo(
        x.geo.sizes[:a] + (len(vals),) + x.geo.sizes[a + 1 :],
        x.geo.strides,
        x.geo.offset + start * x.geo.strides[a],
    )
    v = realize(ip.syms, x.root, geo, "x[..., [i], ...]")
    if not v.type.is_dense:
        v = tilefish.contiguous(v)
    ip.note("index", f"x[:, {vals}] -> a slice (split) of the axis")
    return ip.fresh(node, v)


# -- GEMMs: pinned cuBLASLt, torch's choice -------------------------------------------------------------------------------------------------


def _gemm_operand(ip: Any, x: TV, what: str) -> "tuple[Any, bool]":
    """``(value, transposed)``: the operand as a contiguous tilefish tensor, and whether it is stored as the transpose of torch's view."""
    g = x.geo
    if is_row_major(ip.syms, g):
        v, t = ip.realize(x), False
    elif is_row_major(ip.syms, g.permuted([1, 0])):
        v, t = realize(ip.syms, x.root, g.permuted([1, 0]), what), True
    else:
        v, t = tilefish.contiguous(ip.realize(x)), False
        ip.note("copy", f"{what}: a strided GEMM operand -> tilefish.contiguous")
    if not v.type.contiguous:
        v = tilefish.contiguous(v)
        ip.note("copy", f"{what}: an unaligned GEMM operand -> tilefish.contiguous")
    return v, t


def _gemm(ip: Any, node: Any, bias: Any, a: TV, b: TV) -> TV:
    out_dt = tdtype(node.meta["val"].dtype)
    av, at = _gemm_operand(ip, a, "mat1")
    bv, bt = _gemm_operand(ip, b, "mat2")
    layout = ("T" if bt else "N") + ("T" if at else "N")
    m, k = (ip.syms.dim(s) for s in a.geo.sizes)
    n = ip.syms.dim(b.geo.sizes[1])
    args = [av, bv]
    if bias is not None:
        if len(bias.geo.sizes) != 1:
            raise TorchCaptureError("addmm with a 2-D input (beta * C) is not mapped in the spike")
        bb = ip.realize(bias)
        if bb.dtype != out_dt:
            bb = bb.to(out_dt)
        args.append(bb)
    op = ip.library(out_dt, layout, m, n, k, bias is not None)
    return ip.fresh(node, op(*args))


@handles("aten.addmm.default")
def _addmm(ip: Any, node: Any, bias: TV, a: TV, b: TV, beta: Any = 1, alpha: Any = 1) -> TV:
    if beta != 1 or alpha != 1:
        raise TorchCaptureError("addmm with alpha or beta other than 1 is not mapped")
    return _gemm(ip, node, bias, a, b)


@handles("aten.mm.default")
def _mm(ip: Any, node: Any, a: TV, b: TV) -> TV:
    return _gemm(ip, node, None, a, b)


def make_library(name: str, dt: Any, layout: str, m: Any, n: Any, k: Any, bias: bool) -> Any:
    from tilefish import Tensor

    a_shape = (m, k) if layout[1] == "N" else (k, m)
    b_shape = (n, k) if layout[0] == "T" else (k, n)
    P = inspect.Parameter
    params = [P("a", P.POSITIONAL_OR_KEYWORD, annotation=Tensor[(*a_shape, dt)]), P("b", P.POSITIONAL_OR_KEYWORD, annotation=Tensor[(*b_shape, dt)])]
    if bias:
        params.append(P("bias", P.POSITIONAL_OR_KEYWORD, annotation=Tensor[n, dt]))

    def stub(**kw: Any) -> None: ...

    stub.__name__ = name
    stub.__signature__ = inspect.Signature(params, return_annotation=Tensor[m, n, dt])  # type: ignore[attr-defined]
    optin = {tilefish.bf16: "allow_bf16_reduction", tilefish.f16: "allow_f16_reduction", tilefish.f32: "allow_f32_reduction"}[dt]
    return tilefish.library(
        name, acc=tilefish.f32, impl="cublaslt.gemm_bias" if bias else "cublaslt.gemm", layout=layout, heuristic="torch", **{optin: True}
    )(stub)


# -- attention -----------------------------------------------------------------------------------------------------------------------------


@handles("aten.scaled_dot_product_attention.default")
def _sdpa(ip: Any, node: Any, q: TV, k: TV, v: TV, attn_mask: Any = None, dropout_p: float = 0.0, is_causal: bool = False, scale: Any = None,
          enable_gqa: bool = False) -> TV:
    from .attention import make_attention

    if attn_mask is not None or dropout_p != 0.0 or enable_gqa:
        raise TorchCaptureError("scaled_dot_product_attention: only attn_mask=None, dropout_p=0 and no GQA are mapped")
    if not (len(q.geo.sizes) == 4 and q.geo.sizes == k.geo.sizes == v.geo.sizes):
        raise TorchCaptureError("scaled_dot_product_attention: q, k and v of one shape [B, H, T, D] only")
    if ip.syms.dim(q.geo.sizes[0]) != 1:
        raise TorchCaptureError("scaled_dot_product_attention: batch 1 only in the spike")
    heads, t, d = (ip.syms.dim(s) for s in q.geo.sizes[1:])
    dt = tdtype(q.dtype)
    qv, kv, vv = (realize(ip.syms, x.root, x.geo.drop(0), f"sdpa.{nm}") for x, nm in ((q, "q"), (k, "k"), (v, "v")))
    out = Geo.of(node.meta["val"])
    sz = out.sizes
    thd = Geo(sz, (sz[2] * sz[1] * sz[3], sz[3], sz[1] * sz[3], 1), 0)  # memory order [B, T, H, D]
    if is_row_major(ip.syms, out.permuted([0, 2, 1, 3])) and ip.syms.dim(out.offset) == 0:
        thd_out = True
    elif is_row_major(ip.syms, out):
        thd_out = False
    else:
        raise TorchCaptureError(f"scaled_dot_product_attention: the output layout {out.strides} is not mapped")
    _ = thd
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(d)
    op = ip.extern_attention(make_attention, heads=heads, d=d, dt=dt, causal=bool(is_causal), scale=sc, thd_out=thd_out, t=t)
    o = op(qv, kv, vv)
    ip.note("attention", "scaled_dot_product_attention -> a Triton flash-attention extern")
    return TV(o, out, node.meta["val"].dtype)
