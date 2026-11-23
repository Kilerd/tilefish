"""``tilefish.from_torch``: a torch module's forward as a ``@tilefish.graph`` (an experiment, branch ``exp/torch-superset``).

1. **Capture.** ``torch.export.export`` traces the forward (non-strict, fake tensors, one symbolic size per dynamic dimension), then
   ``run_decompositions`` lowers it to core ATen, functionalised: no in-place op, every view explicit, parameters lifted with their state-dict
   names. ``scaled_dot_product_attention`` is kept whole (it is removed from the decomposition table). An autocast region is captured by wrapping
   the module: the export then has explicit ``_to_copy`` casts.
2. **Check.** Every op of the graph must have a handler in :mod:`.aten`; otherwise :class:`TorchCaptureError` lists all the missing ops at once.
3. **Map.** The ATen graph is interpreted inside the body of a ``@tilefish.graph`` whose signature is made from the export's: the user inputs
   (their dynamic sizes the tilefish ``Dim``s with the buckets), then one weight per parameter as the graph reads it (a parameter only read through a
   dtype cast is a weight of the cast type, cast once at bind time).
"""

from __future__ import annotations

import collections
import inspect
import re
from typing import Any, Sequence

import tilefish
from tilefish import Dim, Tensor

from . import aten
from .aten import TV, Arange, tdtype
from .geometry import Geo, Symbols, TorchCaptureError, realize


def _ident(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    return s if re.match(r"[A-Za-z_]", s) else "x_" + s


class _AutocastWrap:
    def __new__(cls, module: Any, device_type: str, dtype: Any) -> Any:
        import torch

        class Autocast(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.m = module

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                with torch.autocast(device_type, dtype=dtype):
                    return self.m(*args, **kwargs)

        return Autocast()


def export_aten(model: Any, example_inputs: Sequence[Any], dynamic: "dict[str, dict[int, str]]", ranges: "dict[str, tuple[int, int]]",
                autocast: Any = None) -> Any:
    """``torch.export`` + core ATen decompositions, with ``scaled_dot_product_attention`` kept."""
    import torch

    names = list(inspect.signature(model.forward).parameters)
    dims: dict[str, Any] = {}
    shapes: dict[str, Any] = {}
    for i, x in enumerate(example_inputs):
        spec = dynamic.get(names[i])
        if spec:
            shapes[names[i]] = {ax: dims.setdefault(dn, torch.export.Dim(dn, min=ranges[dn][0], max=ranges[dn][1])) for ax, dn in spec.items()}
        else:
            shapes[names[i]] = None
    mod = model
    if autocast is not None:
        mod = _AutocastWrap(model, _device_type(model, example_inputs), autocast)
        shapes = {"args": tuple(shapes[n] for n in names[: len(example_inputs)])}
    with torch.no_grad():
        ep = torch.export.export(mod, tuple(example_inputs), dynamic_shapes=shapes, strict=False)
    table = torch.export.default_decompositions()
    table.pop(torch.ops.aten.scaled_dot_product_attention.default, None)
    return ep.run_decompositions(table)


class Interpreter:
    """Interprets the core-ATen graph of an export inside a tilefish graph body (see :mod:`.aten`)."""

    def __init__(self, ep: Any, syms: Symbols, name: str) -> None:
        self.ep = ep
        self.syms = syms
        self.name = name
        self.notes: collections.Counter = collections.Counter()
        self.libs: dict = {}
        self.externs: dict = {}
        self.op_counts: collections.Counter = collections.Counter()
        self._witness: dict = {}
        self._realized: dict = {}

    # -- used by the handlers --
    def note(self, kind: str, text: str) -> None:
        self.notes[(kind, text)] += 1

    def realize(self, x: Any, squeeze: bool = False) -> Any:
        """The tilefish value of a torch tensor; ``squeeze`` drops its leading axes of size 1."""
        if not isinstance(x, TV):
            raise TorchCaptureError(f"expected a tensor, got {x!r}")
        key = (id(x), squeeze)
        if key not in self._realized:
            geo = x.geo
            if squeeze:
                while len(geo.sizes) > 1 and geo.sizes[0] == 1:
                    geo = geo.drop(0)
            self._realized[key] = (x, realize(self.syms, x.root, geo, "a view"))
        return self._realized[key][1]

    def fresh(self, node: Any, v: Any) -> TV:
        return self.fresh_like(node.meta["val"], v)

    def fresh_like(self, fake: Any, v: Any) -> TV:
        """The tensor an op made: ``v`` (dense, in torch's logical order) is its storage; torch's fake tensor must be row-major too."""
        geo = Geo.of(fake)
        from .geometry import is_row_major

        if not is_row_major(self.syms, geo):
            raise TorchCaptureError(f"an op's output has the strides {geo.strides}, which the spike does not map (it assumes row-major results)")
        if not v.type.is_dense:
            v = tilefish.contiguous(v)
            self.note("copy", "a strided op result -> tilefish.contiguous")
        return TV(v, geo, fake.dtype)

    def witness(self, n: Any) -> Any:
        if n not in self._witness:
            raise TorchCaptureError(f"no input has the dimension {n} (needed for an arange)")
        return self._witness[n]

    def library(self, dt: Any, layout: str, m: Any, n: Any, k: Any, bias: bool) -> Any:
        key = (str(dt), layout, str(m), str(n), str(k), bias)
        if key not in self.libs:
            nm = _ident(f"{self.name}_{'gemm_bias' if bias else 'gemm'}_{layout}_{dt}_{m}x{n}x{k}")
            self.libs[key] = aten.make_library(nm, dt, layout, m, n, k, bias)
        return self.libs[key]

    def extern_attention(self, factory: Any, **kw: Any) -> Any:
        key = tuple(sorted((k, str(v)) for k, v in kw.items()))
        if key not in self.externs:
            nm = _ident(f"{self.name}_sdpa_h{kw['heads']}_d{kw['d']}_{kw['dt']}{'_causal' if kw['causal'] else ''}")
            self.externs[key] = factory(name=nm, **kw)
        return self.externs[key]

    # -- the body --
    def run(self, inputs: "dict[Any, Any]") -> Any:
        env: dict = {}
        out = None
        for node in self.ep.graph.nodes:
            if node.op == "placeholder":
                env[node] = inputs.get(node)  # (an unused parameter: a tied weight read under its other name)
            elif node.op == "call_function":
                tgt = str(node.target)
                if tgt in aten.NOOPS:
                    env[node] = None
                    continue
                if node in inputs:  # a parameter cast folded into a weight
                    env[node] = inputs.get(node)  # (an unused parameter: a tied weight read under its other name)
                    continue
                h = aten.HANDLERS[tgt]
                args = [_load(env, a) for a in node.args]
                kwargs = {k: _load(env, a) for k, a in node.kwargs.items()}
                self.op_counts[tgt] += 1
                env[node] = h(self, node, *args, **kwargs)
            elif node.op == "output":
                out = [_load(env, a) for a in node.args[0]]
        return out


def _load(env: dict, a: Any) -> Any:
    import torch.fx

    if isinstance(a, torch.fx.Node):
        return env[a]
    if isinstance(a, (list, tuple)):
        return type(a)(_load(env, x) for x in a)
    return a


def unsupported_ops(ep: Any) -> "dict[str, int]":
    missing: collections.Counter = collections.Counter()
    for node in ep.graph.nodes:
        if node.op == "call_function":
            t = str(node.target)
            if t not in aten.HANDLERS and t not in aten.NOOPS:
                missing[t] += 1
    return dict(missing)


class TorchGraph:
    """A torch module captured as a tilefish graph: ``tg(*inputs)`` runs it (``mode=`` "jit" or "replay"), ``tg.export(directory)`` writes the
    manifest and the launch plan, ``tg.weights`` are the tensors the graph binds once."""

    def __init__(self, graph: Any, weights: "dict[str, Any]", input_names: "list[str]", out_layout: "list", out_spec: Any, interp: Interpreter,
                 ep: Any) -> None:
        self.graph = graph
        self.weights = weights
        self.input_names = input_names
        self._out_layout = out_layout  # per flat output: ("tensor", i) or ("const", value)
        self._out_spec = out_spec
        self.interp = interp
        self.ep = ep
        self._runs: dict = {}
        self.plan = None

    def runner(self, mode: str = "jit", plan: Any = None, pin: "str | None" = None, trust_directory: bool = False) -> Any:
        key = (mode, str(plan), pin, trust_directory)
        if key not in self._runs:
            kw: dict = {"mode": mode}
            if mode == "replay":
                kw.update(plan=plan, pin=pin, trust_directory=trust_directory)
            self._runs[key] = tilefish.runtime.bind_weights(self.graph, self.weights, **kw)
        return self._runs[key]

    def __call__(self, *inputs: Any, mode: str = "jit", plan: Any = None, pin: "str | None" = None, trust_directory: bool = False) -> Any:
        res = self.runner(mode, plan, pin, trust_directory).run(*inputs)
        return self.unflatten(res)

    def unflatten(self, res: Any) -> Any:
        import torch.utils._pytree as pytree

        res = res if isinstance(res, (tuple, list)) else (res,)
        flat = [res[i] if kind == "tensor" else i for kind, i in self._out_layout]
        return pytree.tree_unflatten(flat, self._out_spec)

    def export(self, directory: Any, **kw: Any) -> Any:
        self.plan = tilefish.runtime.export(self.graph, directory, **kw)
        return self.plan

    def report(self) -> dict:
        return {
            "aten_ops": dict(self.interp.op_counts),
            "notes": {f"{k}: {t}": c for (k, t), c in self.interp.notes.items()},
            "libraries": [op.name for op in self.interp.libs.values()],
            "externs": [op.name for op in self.interp.externs.values()],
            "types": getattr(self, "types_report", None),
        }


def from_torch(model: Any, example_inputs: Sequence[Any], *, buckets: "dict[str, Sequence[int]]", dynamic: "dict[str, dict[int, str]] | None" = None,
               autocast: Any = "auto", name: str = "model", ranges: "dict[str, tuple[int, int]] | None" = None, check_types: bool = True) -> TorchGraph:
    """Capture ``model``'s forward on ``example_inputs`` as a tilefish graph. ``buckets={"T": [64, 256, 1024]}`` names each dynamic dimension and
    its buckets; ``dynamic={"idx": {1: "T"}}`` says which input axes are which (inferred when one input axis has an example size among a dimension's
    buckets); ``autocast`` is a torch dtype, ``None``, or ``"auto"``: the dtype of the enclosing ``torch.autocast`` region, if any. The model
    must be in eval mode."""
    import torch

    if getattr(model, "training", False):
        raise TorchCaptureError("the model is in training mode: call model.eval() first (dropout would not be a no-op)")
    if autocast == "auto":
        dev = _device_type(model, example_inputs)
        autocast = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else None
    fwd_names = list(inspect.signature(model.forward).parameters)
    if dynamic is None:
        dynamic = {}
        for i, x in enumerate(example_inputs):
            for ax, n in enumerate(x.shape):
                hits = [d for d, bs in buckets.items() if n in bs]
                if len(hits) == 1:
                    dynamic.setdefault(fwd_names[i], {})[ax] = hits[0]
    ranges = dict(ranges or {})
    for d, bs in buckets.items():
        ranges.setdefault(d, (2, max(bs)))
    from .gradual import check_annotations

    types_report = check_annotations(model, [tuple(example_inputs)]) if check_types else None  # gradual types: tilefish annotations, eager run
    ep = export_aten(model, example_inputs, dynamic, ranges, autocast)
    missing = unsupported_ops(ep)
    if missing:
        lines = "\n".join(f"  {t}  (x{c})" for t, c in sorted(missing.items()))
        raise TorchCaptureError(f"the forward uses {len(missing)} ATen op(s) that tilefish does not map yet:\n{lines}")

    # the dynamic dimensions: torch's symbols, as tilefish Dims with the buckets
    sig = ep.graph_signature
    placeholders = [n for n in ep.graph.nodes if n.op == "placeholder"]
    by_name = {n.name: n for n in placeholders}
    user = [s for s in sig.input_specs if s.kind.name == "USER_INPUT"]
    tdims = {d: Dim(d, buckets=sorted(bs)) for d, bs in buckets.items()}
    sym_dims: dict = {}
    sym_ranges: dict = {}
    hints: dict = {}
    for s, fname in zip(user, fwd_names):  # (positional: an autocast wrapper names its placeholders args_0, ...)
        fake = by_name[s.arg.name].meta["val"]
        for ax, dn in dynamic.get(fname, {}).items():
            e = fake.size()[ax].node.expr
            sym_dims[e] = tdims[dn]
            sym_ranges[e] = ranges[dn]
            hints[e] = list(buckets[dn])
    syms = Symbols(sym_dims, sym_ranges, hints)

    # the parameters as the graph reads them
    state = dict(ep.state_dict)
    consts = dict(getattr(ep, "constants", {}) or {})
    weight_specs = {s.arg.name: s for s in sig.input_specs if s.kind.name in ("PARAMETER", "BUFFER")}
    const_specs = {s.arg.name: s for s in sig.input_specs if s.kind.name == "CONSTANT_TENSOR"}
    P = inspect.Parameter
    params: list = []
    pvalues: dict = {}  # tilefish param name -> torch tensor (weights)
    binding: dict = {}  # fx node -> ("param", name) | ("const", tensor)
    input_names: list[str] = []
    for s, fname, x in zip(user, fwd_names, example_inputs):
        node = by_name[s.arg.name]
        fake = node.meta["val"]
        if not x.is_contiguous():
            raise TorchCaptureError(f"the example input '{fname}' is not contiguous: a graph's inputs are contiguous tensors (pass x.contiguous())")
        shape = [syms.dim(d) for d in fake.size()]
        nm = _ident(fname)
        params.append(P(nm, P.POSITIONAL_OR_KEYWORD, annotation=Tensor[(*shape, tdtype(fake.dtype))]))
        binding[node] = ("param", nm)
        input_names.append(nm)
    weight_names: list[str] = []
    for node in placeholders:
        if node.name in const_specs:
            binding[node] = ("const", consts[const_specs[node.name].target])
            continue
        if node.name not in weight_specs:
            continue
        target = weight_specs[node.name].target
        tensor = state[target]
        wname = _ident(target[2:] if autocast is not None and target.startswith("m.") else target)  # its state-dict name (not the wrapper's)
        direct = [u for u in node.users if not _is_cast(u)]
        casts = [u for u in node.users if _is_cast(u)]
        if direct:
            nm = wname
            params.append(P(nm, P.POSITIONAL_OR_KEYWORD, annotation=Tensor[(*tensor.shape, tdtype(tensor.dtype))]))
            pvalues[nm] = tensor.detach().contiguous()
            binding[node] = ("param", nm)
            weight_names.append(nm)
        for c in casts:
            dt = c.kwargs["dtype"]
            nm = f"{wname}__{tdtype(dt)}"
            if nm not in pvalues:
                params.append(P(nm, P.POSITIONAL_OR_KEYWORD, annotation=Tensor[(*tensor.shape, tdtype(dt))]))
                pvalues[nm] = tensor.detach().to(dt).contiguous()
                weight_names.append(nm)
            binding[c] = ("param", nm)

    interp = Interpreter(ep, syms, _ident(name))

    def body(**kw: Any) -> Any:
        inputs: dict = {}
        for node, (kind, v) in binding.items():
            if kind == "const":
                inputs[node] = v
                continue
            val = kw[v]
            fake = node.meta["val"]
            g = Geo.of(fake)  # a parameter of the graph is a contiguous tensor of its own (an example input may be a view at an offset)
            inputs[node] = TV(val, Geo(g.sizes, g.strides, 0), fake.dtype if not _is_cast(node) else node.kwargs["dtype"], base=g.offset)
        for node, (kind, v) in binding.items():  # a [D] witness of every dynamic dimension, for iota
            if kind == "param" and v in input_names:
                val = kw[v]
                for ax, d in enumerate(val.type.shape):
                    if not d.is_static and d not in interp._witness:
                        interp._witness[d] = tilefish.ops.select(val, 1 - ax, 0) if val.rank == 2 and val.type.shape[1 - ax] == 1 else val
        outs = interp.run(inputs)
        flat_vals = []
        layout = []
        for o in _flatten(outs):
            if isinstance(o, TV):
                layout.append(("tensor", len(flat_vals)))
                flat_vals.append(interp.realize(o))
            else:
                layout.append(("const", o))
        body.layout = layout  # type: ignore[attr-defined]
        return tuple(flat_vals) if len(flat_vals) != 1 else flat_vals[0]

    body.__name__ = _ident(name)
    body.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
    graph = tilefish.graph(body, name=_ident(name), inputs=tuple(input_names))
    out_layout = [(k, v) for k, v in body.layout]  # type: ignore[attr-defined]
    interp.ep = None  # the body is traced once, at the declaration: the export (and its parameters) is held by tg.ep alone (tg.ep = None frees it)
    tg = TorchGraph(graph, pvalues, input_names, out_layout, ep.call_spec.out_spec, interp, ep)
    tg.types_report = types_report
    return tg


def _device_type(model: Any, example_inputs: Sequence[Any]) -> str:
    for p in model.parameters():
        return p.device.type
    return example_inputs[0].device.type


def _is_cast(node: Any) -> bool:
    import torch

    return node.op == "call_function" and node.target == torch.ops.aten._to_copy.default and set(node.kwargs) <= {"dtype"} and "dtype" in node.kwargs


def _flatten(x: Any) -> list:
    if isinstance(x, (list, tuple)):
        out: list = []
        for y in x:
            out.extend(_flatten(y))
        return out
    return [x]


_ = Arange
