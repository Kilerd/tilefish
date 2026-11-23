"""Gradual types for torch modules (an experiment): tilefish ``Tensor[...]`` annotations on ``forward`` methods, which plain torch ignores, checked
by the torch capture on an eager run of the example inputs.

``def forward(self, idx: Tensor[B, T, i64]) -> Tensor[B, T, C, f32]`` on any module of the model: every annotated parameter and return value of
every call of that module is checked for its rank, its static sizes and its dtype, and each dynamic ``Dim`` is bound once per call of the root
module, so ``T`` must be the same size everywhere in one forward. An unannotated parameter is not checked (that is the gradual part).
"""

from __future__ import annotations

import inspect
from typing import Any, Sequence

from ..dims import Dim, DimExpr
from ..types import TensorType
from .geometry import TorchCaptureError


def _annotations(mod: Any) -> "tuple[dict[str, TensorType], TensorType | None, inspect.Signature] | None":
    fwd = type(mod).forward
    try:
        sig = inspect.signature(fwd)
    except (TypeError, ValueError):
        return None
    glb = getattr(fwd, "__globals__", {})

    def ev(a: Any) -> Any:
        if isinstance(a, str):  # `from __future__ import annotations`
            try:
                a = eval(a, glb)  # noqa: S307 (the model's own annotation text, in its own module)
            except Exception:
                return None
        return a if isinstance(a, TensorType) else None

    params = {n: t for n, p in sig.parameters.items() if (t := ev(p.annotation)) is not None}
    ret = ev(sig.return_annotation)
    if not params and ret is None:
        return None
    return params, ret, sig


def check_annotations(model: Any, calls: "Sequence[tuple]") -> dict:
    """Run ``model(*args)`` for each ``args`` of ``calls`` (eagerly, as the caller's context says) and check every tilefish annotation it meets."""
    import torch
    from .aten import tdtype

    annotated = {}
    for name, mod in model.named_modules():
        a = _annotations(mod)
        if a is not None:
            annotated[mod] = (name or type(mod).__name__, *a)
    if not annotated:
        return {"annotated_modules": 0, "checks": 0}
    state = {"dims": {}, "checks": 0}

    def check(where: str, what: str, t: TensorType, x: Any) -> None:
        if not isinstance(x, torch.Tensor):
            raise TorchCaptureError(f"{where}: {what} is annotated {t} but is {type(x).__name__}")
        state["checks"] += 1
        if x.dim() != len(t.shape):
            raise TorchCaptureError(f"{where}: {what} is annotated {t} (rank {len(t.shape)}) but has shape {tuple(x.shape)}")
        if tdtype(x.dtype) != t.dtype:
            raise TorchCaptureError(f"{where}: {what} is annotated {t} but its dtype is {x.dtype}")
        for ax, (d, n) in enumerate(zip(t.shape, x.shape)):
            if d.is_static:
                if d.value != n:
                    raise TorchCaptureError(f"{where}: {what} is annotated {t}: axis {ax} must be {d.value}, it is {n}")
                continue
            if isinstance(d, Dim):
                seen = state["dims"].setdefault(d.name, (n, where))
                if seen[0] != n:
                    raise TorchCaptureError(
                        f"{where}: {what} is annotated {t}: {d.name} is {n} here but {seen[0]} in {seen[1]} (one size per dimension per forward)"
                    )
                if d.divisible_by and n % d.divisible_by:
                    raise TorchCaptureError(f"{where}: {what}: {d.name} = {n} is not divisible by {d.divisible_by}")
            elif isinstance(d, DimExpr):
                pass  # an expression of dimensions: checked once its dimensions are bound (not in the spike)

    def pre(mod: Any, args: tuple, kwargs: dict) -> None:
        name, params, _, sig = annotated[mod]
        bound = sig.bind_partial(mod, *args, **kwargs)
        for p, t in params.items():
            if p in bound.arguments:
                check(f"{name}.forward", f"parameter '{p}'", t, bound.arguments[p])

    def post(mod: Any, args: tuple, kwargs: dict, out: Any) -> None:
        name, _, ret, _ = annotated[mod]
        if ret is not None:
            if isinstance(out, tuple):  # (logits, loss): an annotation of one tensor is of the first
                out = out[0]
            check(f"{name}.forward", "the returned value", ret, out)

    hooks = []
    for mod in annotated:
        hooks.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(mod.register_forward_hook(post, with_kwargs=True))
    try:
        with torch.no_grad():
            for args in calls:
                state["dims"] = {}
                model(*args)
    finally:
        for h in hooks:
            h.remove()
    return {"annotated_modules": len(annotated), "checks": state["checks"], "modules": sorted(v[0] for v in annotated.values())}
