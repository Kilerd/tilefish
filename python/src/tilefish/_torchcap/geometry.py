"""Torch view geometry -> tilefish views (an experiment).

torch.export's FX graph gives every node a fake tensor whose sizes, strides and storage offset are symbolic (``SymInt``: sympy expressions of the
symbols of the dynamic dimensions). A torch view is an arbitrary ``(sizes, strides, offset)`` window on a storage; a tilefish view is made of
``reshape`` (of a dense tensor only), ``split``, ``select`` and ``permute``. :func:`realize` turns the first into the second: it writes the window as
a mixed-radix factorisation of the storage,

    storage (dense, numel E) -> reshape [P_0, P_1, ..., P_k (, s_k)] -> a slice [start_i, start_i + n_i) of each factor -> permute

where the target axes sorted by stride are ``(s_0 > s_1 > ... > s_k)``, ``P_0 = E / s_0`` and ``P_i = s_{i-1} / s_i``. Each quantity is computed at a
few sample values of the dynamic dimension and fitted to an affine expression of it (tilefish shapes are affine), and the structure must be the same
at every sample. The tilefish type of the result is checked against torch's geometry at every sample.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Sequence

from .. import ops as tops
from ..dims import DimExpr
from ..errors import TilefishError


class TorchCaptureError(TilefishError):
    """A torch program that the torch capture of tilefish cannot map (yet)."""


@dataclass(frozen=True)
class Geo:
    """A torch tensor's geometry: symbolic (sympy or int) sizes, strides and storage offset."""

    sizes: tuple
    strides: tuple
    offset: Any

    @staticmethod
    def of(fake: Any) -> "Geo":
        return Geo(tuple(_expr(s) for s in fake.size()), tuple(_expr(s) for s in fake.stride()), _expr(fake.storage_offset()))

    def drop(self, axis: int) -> "Geo":
        return Geo(self.sizes[:axis] + self.sizes[axis + 1 :], self.strides[:axis] + self.strides[axis + 1 :], self.offset)

    def permuted(self, order: Sequence[int]) -> "Geo":
        return Geo(tuple(self.sizes[a] for a in order), tuple(self.strides[a] for a in order), self.offset)


def _expr(s: Any) -> Any:
    if isinstance(s, int):
        return s
    node = getattr(s, "node", None)
    if node is not None and hasattr(node, "expr"):
        return node.expr
    return s


class Symbols:
    """The dynamic dimensions of a capture: torch's sympy symbols, the tilefish ``Dim`` of each, and the sample values fits are made from."""

    def __init__(self, sym_dims: "dict[Any, Any]", ranges: "dict[Any, tuple[int, int]]", hints: "dict[Any, Sequence[int]]") -> None:
        if len(sym_dims) > 1:
            raise TorchCaptureError(f"the spike maps one dynamic dimension, the capture has {len(sym_dims)}: {sorted(map(str, sym_dims))}")
        self.sym_dims = dict(sym_dims)
        self.samples: list[dict] = []
        for sym, (lo, hi) in ranges.items():
            pts = sorted({v for v in (*hints.get(sym, ()), lo, hi, lo + 1, (lo + hi) // 2, 7, 13) if lo <= v <= hi})
            self.samples = [{sym: v} for v in pts]
        if not self.samples:
            self.samples = [{}]

    def ev(self, e: Any, sample: dict) -> int:
        e = _expr(e)
        if isinstance(e, int):
            return e
        if isinstance(e, DimExpr):
            return e.subst({self.sym_dims[s]: v for s, v in sample.items()}).value
        r = e.subs(sample)
        if not r.is_Integer:
            raise TorchCaptureError(f"the symbolic size {e} is not an integer at {sample}")
        return int(r)

    def fit(self, values: "Sequence[int]", what: str) -> Any:
        """The affine expression ``a * D + c`` of the dynamic dimension ``D`` that takes ``values`` at the samples (an int when constant)."""
        if len(set(values)) == 1:
            return values[0]
        (sym,) = self.samples[0].keys()
        xs = [s[sym] for s in self.samples]
        a_num, a_den = values[1] - values[0], xs[1] - xs[0]
        if a_num % a_den:
            raise TorchCaptureError(f"{what} is not an affine integer function of {sym}: {dict(zip(xs, values))}")
        a = a_num // a_den
        c = values[0] - a * xs[0]
        if any(a * x + c != v for x, v in zip(xs, values)):
            raise TorchCaptureError(f"{what} is not an affine function of {sym}: {dict(zip(xs, values))} (tilefish shapes are affine)")
        return a * self.sym_dims[sym] + c

    def dim(self, e: Any, what: str = "a size") -> Any:
        """A torch symbolic size as a tilefish dimension expression (or an int)."""
        return self.fit([self.ev(e, s) for s in self.samples], what)


# -- realize: a torch window on a dense tilefish value, as tilefish views -------------------------------------------------------------------


def _plan_at(numel: int, sizes: Sequence[int], strides: Sequence[int], offset: int) -> "tuple":
    """The factorisation of one window at one sample: (order of the big axes, factors, starts, trailing size, trailing start)."""
    big = [a for a, n in enumerate(sizes) if n != 1]
    order = sorted(big, key=lambda a: (-strides[a], a))
    factors, starts = [], []
    prev, rem = numel, offset
    if rem < 0 or (big and rem >= numel):
        raise TorchCaptureError(f"offset {offset} outside a storage of {numel} elements")
    for a in order:
        s = strides[a]
        if s <= 0 or prev % s:
            raise TorchCaptureError(f"stride {s} of a view does not divide {prev}: not a window tilefish views can make (sizes {list(sizes)}, strides {list(strides)})")
        p = prev // s
        start = rem // s
        rem -= start * s
        if start + sizes[a] > p:
            raise TorchCaptureError(f"a view of sizes {list(sizes)} and strides {list(strides)} at offset {offset} overlaps itself")
        factors.append(p)
        starts.append(start)
        prev = s
    trailing = prev  # elements below the smallest stride: one of them is taken
    return tuple(order), tuple(factors), tuple(starts), trailing, rem


def realize(syms: Symbols, root: Any, geo: Geo, what: str = "a view") -> Any:
    """The tilefish view of ``root`` (a dense tilefish value: the storage of a torch tensor, in memory order) that is torch's window ``geo``."""
    rt = root.type
    if not rt.is_dense:
        raise TorchCaptureError(f"internal: {what}: the storage {root.ref} is not dense ({rt})")
    rank = len(geo.sizes)
    plans, sizes_s = [], []
    for sample in syms.samples:
        numel = 1
        for d in rt.shape:
            numel *= syms.ev(d, sample)
        sz = [syms.ev(e, sample) for e in geo.sizes]
        st = [syms.ev(e, sample) for e in geo.strides]
        plans.append(_plan_at(numel, sz, st, syms.ev(geo.offset, sample)))
        sizes_s.append(sz)
    order = plans[0][0]
    if any(p[0] != order for p in plans) or any(len(p[1]) != len(order) for p in plans):
        raise TorchCaptureError(f"{what}: the order of its strides changes with the dynamic dimension: {[p[0] for p in plans]}")
    k = len(order)
    factors = [syms.fit([p[1][i] for p in plans], f"{what}: factor {i}") for i in range(k)]
    starts = [syms.fit([p[2][i] for p in plans], f"{what}: start {i}") for i in range(k)]
    lens = [syms.fit([s[a] for s in sizes_s], f"{what}: size {a}") for a in order]
    trailing = syms.fit([p[3] for p in plans], f"{what}: trailing extent")
    t_start = syms.fit([p[4] for p in plans], f"{what}: trailing start")
    ones = [a for a in range(rank) if all(s[a] == 1 for s in sizes_s)]
    shape = list(factors) + ([trailing] if not _is(trailing, 1) else []) + [1] * len(ones)
    x = root
    if [str(d) for d in rt.shape] != [str(d) for d in shape]:
        x = tops.reshape(root, *shape)
    # slices, from the last factor (axes keep their numbers)
    for i in reversed(range(k)):
        p, st, n = factors[i], starts[i], lens[i]
        if _same(p, n, syms):
            continue
        parts = [st, n, p - st - n]
        vals = [[syms.ev(q, s) for s in syms.samples] for q in parts]
        if any(min(v) == 0 < max(v) for v in vals):
            raise TorchCaptureError(f"{what}: a slice whose margin is empty at some sizes only ({parts}); not mapped in the spike")
        keep = [(q, j) for j, (q, v) in enumerate(zip(parts, vals)) if max(v) > 0]
        pieces = tops.split(x, [q for q, _ in keep], i)
        x = pieces[[j for _, j in keep].index(1)]
    if not _is(trailing, 1):
        if isinstance(t_start, int):
            x = tops.select(x, k, t_start)
        else:
            raise TorchCaptureError(f"{what}: a symbolic element offset below the smallest stride is not mapped in the spike")
    # x's axes: order[0..k-1], then the size-1 axes `ones`; permute to the target order
    cur = list(order) + ones
    missing = [a for a in range(rank) if a not in cur]
    if missing:
        raise TorchCaptureError(f"{what}: internal: axes {missing} not placed")
    perm = [cur.index(a) for a in range(rank)]
    if perm != list(range(rank)):
        x = tops.permute(x, *perm)
    _check(syms, x, root, geo, what)
    return x


def _is(d: Any, v: int) -> bool:
    return isinstance(d, int) and d == v


def _same(a: Any, b: Any, syms: Symbols) -> bool:
    return all(syms.ev(a, s) == syms.ev(b, s) for s in syms.samples)


def _check(syms: Symbols, x: Any, root: Any, geo: Geo, what: str) -> None:
    t = x.type
    base = root.type.offset if root.type.offset is not None else 0
    strides = t.layout_strides()
    for s in syms.samples:
        got = ([syms.ev(d, s) for d in t.shape], [syms.ev(d, s) if d is not None else None for d in strides], syms.ev(t.offset, s) - syms.ev(base, s))
        want = ([syms.ev(d, s) for d in geo.sizes], [syms.ev(d, s) for d in geo.strides], syms.ev(geo.offset, s))
        # strides of size-1 axes are free in torch
        gs = [g if n != 1 else None for g, n in zip(got[1], got[0])]
        ws = [w if n != 1 else None for w, n in zip(want[1], want[0])]
        if got[0] != want[0] or gs != ws or got[2] != want[2]:
            raise TorchCaptureError(f"internal: {what}: the tilefish view {t} is not torch's window at {s}: got {got}, want {want}")


def is_row_major(syms: Symbols, geo: Geo) -> bool:
    """Whether the window is dense and row-major (ignoring the strides of size-1 axes), at every sample."""
    for s in syms.samples:
        sz = [syms.ev(e, s) for e in geo.sizes]
        st = [syms.ev(e, s) for e in geo.strides]
        want = 1
        for n, stv in zip(reversed(sz), reversed(st)):
            if n != 1 and stv != want:
                return False
            want *= n
    return True


def contiguous_strides(sizes: Sequence[Any]) -> tuple:
    out, acc = [], 1
    for n in reversed(sizes):
        out.append(acc)
        acc = acc * n
    return tuple(reversed(out))


__all__ = ["Geo", "Symbols", "TorchCaptureError", "realize", "is_row_major", "contiguous_strides"]
_ = itertools
