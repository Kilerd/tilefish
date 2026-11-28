"""PyTorch -> tilefish low-friction onboarding (:mod:`tilefish._from_torch`, ``tilefish from-torch``).

Turns a PyTorch ``nn.Module`` (via ``torch.fx`` / ``torch.export``, lazily imported) or a pure-Python :class:`TorchGraphIR` into:

1. A clean, runnable ``@tilefish.graph`` + ``@tilefish.library`` + ``@tilefish.extern`` Python skeleton ready for ``tilefish.plan`` and
   ``tilefish.runtime.export``;
2. A structured :class:`TorchImportResult` (``tilefish.from-torch.v1``) reporting weight inventory (``WeightArena`` footprint), mapped vs
   unsupported ops, and immediate static fusion opportunities (``A + B -> C`` candidates with estimated HBM bytes saved).

Nothing here imports ``torch`` at module import time.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .errors import TilefishError

FROM_TORCH_SCHEMA = "tilefish.from-torch.v1"

_TORCH_TO_TF_DTYPE = {
    "float16": "f16",
    "torch.float16": "f16",
    "half": "f16",
    "f16": "f16",
    "bfloat16": "bf16",
    "torch.bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "f32",
    "torch.float32": "f32",
    "float": "f32",
    "f32": "f32",
    "int32": "i32",
    "torch.int32": "i32",
    "i32": "i32",
    "int64": "i64",
    "torch.int64": "i64",
    "long": "i64",
    "i64": "i64",
    "uint8": "u8",
    "torch.uint8": "u8",
    "u8": "u8",
    "bool": "bool_",
    "torch.bool": "bool_",
    "bool_": "bool_",
    "float8_e4m3fn": "e4m3",
    "torch.float8_e4m3fn": "e4m3",
    "e4m3": "e4m3",
    "float8_e5m2": "e5m2",
    "torch.float8_e5m2": "e5m2",
    "e5m2": "e5m2",
}

_DTYPE_BYTES = {
    "f16": 2,
    "bf16": 2,
    "f32": 4,
    "i32": 4,
    "i64": 8,
    "u8": 1,
    "bool_": 1,
    "e4m3": 1,
    "e5m2": 1,
}


class TilefishImportTorchError(TilefishError, ValueError):
    """Raised when a PyTorch model or IR cannot be traced or lowered into a tilefish skeleton."""


def _sanitize_ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not clean or clean[0].isdigit():
        clean = f"v_{clean}"
    return clean


def _norm_dtype(dtype: Any) -> str:
    key = str(dtype).strip()
    if key in _TORCH_TO_TF_DTYPE:
        return _TORCH_TO_TF_DTYPE[key]
    raise TilefishImportTorchError(f"unsupported dtype {dtype!r} for tilefish import")


@dataclass(frozen=True)
class TorchTensorSpec:
    """Tensor signature (name, static/example shape, tilefish dtype)."""

    name: str
    shape: "tuple[int, ...]"
    dtype: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _sanitize_ident(self.name))
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        object.__setattr__(self, "dtype", _norm_dtype(self.dtype))

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape or (1,)) * _DTYPE_BYTES.get(self.dtype, 2)

    def to_dict(self) -> "dict[str, Any]":
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype, "bytes": self.nbytes}


@dataclass(frozen=True)
class TorchOpNode:
    """One traced operator node in :class:`TorchGraphIR`."""

    name: str
    op: str  # canonical op kind: "linear" | "mm" | "conv1d" | "silu" | "gelu" | "tanh" | "add" | "mul" | "sub" | "div" | "rms_norm" | "reshape" | "permute" | "split" | "cast" | "unsupported"
    inputs: "tuple[str, ...]"
    output: TorchTensorSpec
    attrs: "Mapping[str, Any]" = dataclasses.field(default_factory=dict)
    torch_target: "str | None" = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _sanitize_ident(self.name))
        object.__setattr__(self, "inputs", tuple(_sanitize_ident(i) for i in self.inputs))

    def to_dict(self) -> "dict[str, Any]":
        return {
            "name": self.name,
            "op": self.op,
            "inputs": list(self.inputs),
            "output": self.output.to_dict(),
            "attrs": dict(self.attrs),
            **({"torch_target": self.torch_target} if self.torch_target else {}),
        }


@dataclass(frozen=True)
class TorchGraphIR:
    """Pure-Python canonical representation of a traced PyTorch module (no torch dependency)."""

    name: str
    inputs: "tuple[TorchTensorSpec, ...]"
    weights: "tuple[TorchTensorSpec, ...]"
    nodes: "tuple[TorchOpNode, ...]"
    outputs: "tuple[str, ...]"

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _sanitize_ident(self.name))
        object.__setattr__(self, "outputs", tuple(_sanitize_ident(o) for o in self.outputs))

    @classmethod
    def from_dict(cls, doc: "Mapping[str, Any]") -> "TorchGraphIR":
        return cls(
            name=doc["name"],
            inputs=tuple(TorchTensorSpec(x["name"], tuple(x["shape"]), x["dtype"]) for x in doc["inputs"]),
            weights=tuple(TorchTensorSpec(w["name"], tuple(w["shape"]), w["dtype"]) for w in doc.get("weights", ())),
            nodes=tuple(
                TorchOpNode(
                    name=n["name"],
                    op=n["op"],
                    inputs=tuple(n["inputs"]),
                    output=TorchTensorSpec(n["output"]["name"], tuple(n["output"]["shape"]), n["output"]["dtype"]),
                    attrs=dict(n.get("attrs", {})),
                    torch_target=n.get("torch_target"),
                )
                for n in doc["nodes"]
            ),
            outputs=tuple(doc["outputs"]),
        )

    def to_dict(self) -> "dict[str, Any]":
        return {
            "name": self.name,
            "inputs": [x.to_dict() for x in self.inputs],
            "weights": [w.to_dict() for w in self.weights],
            "nodes": [n.to_dict() for n in self.nodes],
            "outputs": list(self.outputs),
        }


@dataclass(frozen=True)
class FusionOpportunity:
    """One static ``A + B -> C`` fusion suggestion spotted directly on the imported PyTorch graph."""

    pattern: str
    nodes: "tuple[str, ...]"
    intermediate: str
    saved_bytes: int
    recommendation: str
    auto_fused_by_tilefish: bool = False

    def to_dict(self) -> "dict[str, Any]":
        return {
            "pattern": self.pattern,
            "nodes": list(self.nodes),
            "intermediate": self.intermediate,
            "saved_bytes": self.saved_bytes,
            "recommendation": self.recommendation,
            "auto_fused_by_tilefish": self.auto_fused_by_tilefish,
        }


@dataclass(frozen=True)
class TorchImportResult:
    """Generated tilefish skeleton source and static migration/fusion report (``tilefish.from-torch.v1``)."""

    name: str
    source: str
    inputs: "tuple[TorchTensorSpec, ...]"
    weights: "tuple[TorchTensorSpec, ...]"
    mapped_ops: int
    unsupported_ops: "tuple[dict[str, Any], ...]"
    fusion_opportunities: "tuple[FusionOpportunity, ...]"
    total_weight_bytes: int

    @property
    def fully_mapped(self) -> bool:
        return len(self.unsupported_ops) == 0

    def to_dict(self) -> "dict[str, Any]":
        total_ops = self.mapped_ops + len(self.unsupported_ops)
        return {
            "schema": FROM_TORCH_SCHEMA,
            "name": self.name,
            "fully_mapped": self.fully_mapped,
            "mapped_ops": self.mapped_ops,
            "unsupported_count": len(self.unsupported_ops),
            "coverage": round(self.mapped_ops / total_ops, 4) if total_ops else 1.0,
            "total_weight_bytes": self.total_weight_bytes,
            "inputs": [x.to_dict() for x in self.inputs],
            "weights": [w.to_dict() for w in self.weights],
            "unsupported_ops": list(self.unsupported_ops),
            "fusion_opportunities": [f.to_dict() for f in self.fusion_opportunities],
        }

    def write(self, path: "str | pathlib.Path") -> pathlib.Path:
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.source, encoding="utf-8")
        return out

    def summary_text(self) -> str:
        total = self.mapped_ops + len(self.unsupported_ops)
        lines = [
            f"tilefish from-torch: '{self.name}' ({self.mapped_ops}/{total} ops mapped, "
            f"{len(self.weights)} weights = {self.total_weight_bytes / (1024 * 1024):.2f} MiB)"
        ]
        if self.unsupported_ops:
            lines.append("  unsupported ops (emitted as typed @tilefish.extern stubs):")
            for u in self.unsupported_ops:
                lines.append(f"    - {u['name']}: {u.get('torch_target') or u['op']} -> {u['output']['shape']} {u['output']['dtype']}")
        if self.fusion_opportunities:
            lines.append(f"  static A + B -> C fusion opportunities ({len(self.fusion_opportunities)}):")
            for f in self.fusion_opportunities:
                tag = "[auto-fused]" if f.auto_fused_by_tilefish else "[candidate]"
                lines.append(f"    - {tag} {f.pattern}: {' -> '.join(f.nodes)} (saves {f.saved_bytes / 1024:.1f} KiB HBM): {f.recommendation}")
        return "\n".join(lines)


# -- static A + B -> C pattern scanner --------------------------------------------------------------------------------------------------------

_GLUE_ELEMENTWISE = frozenset({"silu", "gelu", "tanh", "relu", "exp", "sqrt", "rsqrt", "sin", "cos", "erf", "neg", "add", "sub", "mul", "div", "cast"})


def _scan_fusion_opportunities(ir: TorchGraphIR) -> "tuple[FusionOpportunity, ...]":
    """Spot high-leverage ``A + B -> C`` fusion candidates directly on the imported PyTorch graph."""
    consumers: "dict[str, list[TorchOpNode]]" = {}
    by_name: "dict[str, TorchOpNode]" = {n.name: n for n in ir.nodes}
    for n in ir.nodes:
        for inp in n.inputs:
            consumers.setdefault(inp, []).append(n)

    out_set = set(ir.outputs)
    found: "list[FusionOpportunity]" = []

    for node in ir.nodes:
        if node.name in out_set:
            continue
        users = consumers.get(node.name, [])
        if len(users) != 1:
            continue
        user = users[0]
        saved = 2 * node.output.nbytes  # write + read eliminated

        # 1. GEMM/Linear -> epilogue (add / relu / silu / gelu / bias)
        if node.op in ("linear", "mm") and user.op in ("add", "relu", "gelu", "silu"):
            found.append(
                FusionOpportunity(
                    pattern=f"{node.op}+{user.op}",
                    nodes=(node.name, user.name),
                    intermediate=node.name,
                    saved_bytes=saved,
                    recommendation="fuse into cublaslt.matmul epilogue or tilefish.fusion(epilogues='library')",
                    auto_fused_by_tilefish=False,
                )
            )
        # 2. SwiGLU: silu(gate) * up
        elif node.op == "silu" and user.op == "mul":
            found.append(
                FusionOpportunity(
                    pattern="swiglu(silu+mul)",
                    nodes=(node.name, user.name),
                    intermediate=node.name,
                    saved_bytes=saved,
                    recommendation="automatically fused into one glue kernel by tilefish.fusion(version=2)",
                    auto_fused_by_tilefish=True,
                )
            )
        # 3. Residual add + RMSNorm / LayerNorm
        elif node.op == "add" and user.op in ("rms_norm", "layer_norm"):
            found.append(
                FusionOpportunity(
                    pattern=f"residual_add+{user.op}",
                    nodes=(node.name, user.name),
                    intermediate=node.name,
                    saved_bytes=saved,
                    recommendation="combine into a single residual_add_norm @tilefish.kernel glue kernel",
                    auto_fused_by_tilefish=False,
                )
            )
        # 4. Conv1d -> activation
        elif node.op == "conv1d" and user.op in ("silu", "gelu", "relu", "tanh"):
            found.append(
                FusionOpportunity(
                    pattern=f"conv1d+{user.op}",
                    nodes=(node.name, user.name),
                    intermediate=node.name,
                    saved_bytes=saved,
                    recommendation="candidate for fused conv+activation extern (e.g. Triton/Gluon) raced via `tilefish tune`",
                    auto_fused_by_tilefish=False,
                )
            )
        # 5. Elementwise chain (glue fusion)
        elif node.op in _GLUE_ELEMENTWISE and user.op in _GLUE_ELEMENTWISE:
            found.append(
                FusionOpportunity(
                    pattern=f"glue({node.op}+{user.op})",
                    nodes=(node.name, user.name),
                    intermediate=node.name,
                    saved_bytes=saved,
                    recommendation="automatically fused into one glue kernel by tilefish.fusion(version=2)",
                    auto_fused_by_tilefish=True,
                )
            )

    found.sort(key=lambda f: (-f.saved_bytes, f.pattern))
    return tuple(found)


# -- code generator (pure Python -> runnable tilefish source) ---------------------------------------------------------------------------------


def _dim_expr(size: int, dim_map: "Mapping[int, str]") -> str:
    return dim_map.get(size, str(size))


def _tensor_type_str(spec: TorchTensorSpec, dim_map: "Mapping[int, str]", *, allow_dynamic_axis0: bool = True) -> str:
    parts = [
        (_dim_expr(d, dim_map) if (idx == 0 and allow_dynamic_axis0) else str(d))
        for idx, d in enumerate(spec.shape)
    ]
    return f"Tensor[{', '.join(parts)}, {spec.dtype}]"


def lower_torch_ir(
    ir: TorchGraphIR,
    *,
    dynamic_dim_name: "str | None" = None,
    buckets: "Sequence[int] | None" = None,
) -> TorchImportResult:
    """Emit a runnable ``tilefish`` Python module and static analysis report from :class:`TorchGraphIR`."""
    all_specs: "dict[str, TorchTensorSpec]" = {s.name: s for s in (*ir.inputs, *ir.weights)}
    for n in ir.nodes:
        all_specs[n.name] = n.output

    # Optional bucketed leading batch/token dimension matching the first input's axis 0
    dim_map: "dict[int, str]" = {}
    dim_decls: "list[str]" = []
    if dynamic_dim_name and ir.inputs and ir.inputs[0].shape:
        lead = ir.inputs[0].shape[0]
        bvals = list(buckets) if buckets else sorted({lead})
        dim_map[lead] = dynamic_dim_name
        dim_decls.append(f'{dynamic_dim_name} = Dim("{dynamic_dim_name}", buckets={bvals})')

    used_dtypes: "set[str]" = {s.dtype for s in all_specs.values()} | {"f32"}
    lib_decls: "list[str]" = []
    kernel_decls: "list[str]" = []
    extern_decls: "list[str]" = []
    body_lines: "list[str]" = []
    mapped_ops = 0
    unsupported: "list[dict[str, Any]]" = []
    declared_ops: "set[str]" = set()

    def shape_str(spec: TorchTensorSpec, dyn0: bool = True) -> str:
        return _tensor_type_str(spec, dim_map, allow_dynamic_axis0=dyn0)

    for node in ir.nodes:
        op = node.op
        ins = node.inputs
        out = node.output

        if op in ("linear", "mm"):
            x_spec = all_specs[ins[0]]
            w_spec = all_specs[ins[1]]
            has_bias = len(ins) >= 3
            op_fn = f"gemm_{node.name}"
            if op_fn not in declared_ops:
                declared_ops.add(op_fn)
                impl = "cublaslt.gemm_bias" if has_bias else "cublaslt.gemm"
                if has_bias:
                    b_spec = all_specs[ins[2]]
                    lib_decls.append(
                        f'@tilefish.library("{op_fn}", acc=f32, impl="{impl}")\n'
                        f"def {op_fn}(a: {shape_str(x_spec)}, b: {shape_str(w_spec, False)}, bias: {shape_str(b_spec, False)}) -> {shape_str(out)}: ...\n"
                    )
                else:
                    lib_decls.append(
                        f'@tilefish.library("{op_fn}", acc=f32, impl="{impl}")\n'
                        f"def {op_fn}(a: {shape_str(x_spec)}, b: {shape_str(w_spec, False)}) -> {shape_str(out)}: ...\n"
                    )
            args_txt = ", ".join(ins[:3] if has_bias else ins[:2])
            body_lines.append(f"    {node.name} = {op_fn}({args_txt})")
            mapped_ops += 1

        elif op == "conv1d":
            x_spec = all_specs[ins[0]]
            w_spec = all_specs[ins[1]]
            padding = int(node.attrs.get("padding", 0))
            stride = int(node.attrs.get("stride", 1))
            dilation = int(node.attrs.get("dilation", 1))
            groups = int(node.attrs.get("groups", 1))
            op_fn = f"conv_{node.name}"
            if op_fn not in declared_ops:
                declared_ops.add(op_fn)
                lib_decls.append(
                    f'@tilefish.library("{op_fn}", impl="cudnn.conv_fwd", layout="NHWC", '
                    f"padding={padding}, stride={stride}, dilation={dilation}, groups={groups})\n"
                    f"def {op_fn}(x: {shape_str(x_spec, False)}, w: {shape_str(w_spec, False)}) -> {shape_str(out, False)}: ...\n"
                )
            body_lines.append(f"    {node.name} = {op_fn}({ins[0]}, {ins[1]})")
            mapped_ops += 1

        elif op == "rms_norm":
            x_spec = all_specs[ins[0]]
            w_spec = all_specs[ins[1]]
            eps = float(node.attrs.get("eps", 1e-6))
            op_fn = f"rmsnorm_{node.name}"
            if op_fn not in declared_ops:
                declared_ops.add(op_fn)
                kernel_decls.append(
                    "@tilefish.kernel\n"
                    f"def {op_fn}(x: {shape_str(x_spec)}, w: {shape_str(w_spec, False)}) -> {shape_str(out)}:\n"
                    "    xf = x.to(f32)\n"
                    f"    rstd = tilefish.rsqrt(tilefish.mean(xf * xf, axis=-1, keepdims=True) + {eps!r})\n"
                    f"    return (xf * rstd * w.to(f32)).to({out.dtype})\n"
                )
            body_lines.append(f"    {node.name} = {op_fn}({ins[0]}, {ins[1]})")
            mapped_ops += 1

        elif op in ("silu", "gelu", "tanh", "sqrt", "rsqrt", "exp", "sin", "cos", "erf"):
            x_spec = all_specs[ins[0]]
            if x_spec.dtype in ("bf16", "f16"):
                body_lines.append(f"    {node.name} = tilefish.{op}({ins[0]}.to(f32)).to({out.dtype})")
            else:
                body_lines.append(f"    {node.name} = tilefish.{op}({ins[0]})")
            mapped_ops += 1

        elif op == "neg":
            body_lines.append(f"    {node.name} = -{ins[0]}")
            mapped_ops += 1

        elif op in ("add", "sub", "mul", "div"):
            sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
            a_spec = all_specs[ins[0]]
            b_spec = all_specs[ins[1]]
            if a_spec.dtype in ("bf16", "f16") or b_spec.dtype in ("bf16", "f16"):
                body_lines.append(f"    {node.name} = ({ins[0]}.to(f32) {sym} {ins[1]}.to(f32)).to({out.dtype})")
            else:
                body_lines.append(f"    {node.name} = {ins[0]} {sym} {ins[1]}")
            mapped_ops += 1

        elif op == "cast":
            body_lines.append(f"    {node.name} = {ins[0]}.to({out.dtype})")
            mapped_ops += 1

        elif op == "reshape":
            dims = ", ".join(_dim_expr(d, dim_map) if i == 0 else str(d) for i, d in enumerate(out.shape))
            body_lines.append(f"    {node.name} = {ins[0]}.reshape({dims})")
            mapped_ops += 1

        elif op == "permute":
            order = ", ".join(str(int(a)) for a in node.attrs["dims"])
            body_lines.append(f"    {node.name} = {ins[0]}.permute({order})")
            mapped_ops += 1

        else:
            # Emit a typed @tilefish.extern stub so the user / AI agent sees the exact tensor contract immediately.
            op_fn = f"extern_{node.name}"
            params = ", ".join(f"arg{i}: {shape_str(all_specs[inp])}" for i, inp in enumerate(ins))
            extern_decls.append(
                f"# TODO: bind a backend (Triton / Gluon / CuTe DSL / prebuilt PTX) for {node.torch_target or op!r}\n"
                f"# @tilefish.extern(triton=..., grid=...)\n"
                f"# def {op_fn}({params}, out: Out[{shape_str(out)}]): ...\n"
            )
            body_lines.append(f"    {node.name} = {op_fn}({', '.join(ins)})  # TODO: implement extern")
            unsupported.append(node.to_dict())

    dtype_imports = ", ".join(sorted(used_dtypes))
    header = [
        f'"""Auto-generated tilefish graph skeleton for `{ir.name}` (from `tilefish from-torch`).',
        "",
        "Next steps:",
        "  1. Replace any TODO @tilefish.extern stubs with Triton/Gluon/CuTe/library backends.",
        "  2. Run `tilefish.runtime.export` -> `tilefish advise --perf-db ... --json` for fusion guidance.",
        "  3. Race candidate backends with `tilefish tune` and lock with `tilefish lock write`.",
        '"""',
        "",
        "import tilefish",
        f"from tilefish import Dim, Out, Tensor, {dtype_imports}",
        "",
    ]

    sections: "list[str]" = ["\n".join(header)]
    if dim_decls:
        sections.append("\n".join(dim_decls) + "\n")
    if lib_decls:
        sections.append("\n".join(lib_decls))
    if kernel_decls:
        sections.append("\n".join(kernel_decls))
    if extern_decls:
        sections.append("\n".join(extern_decls))

    in_names = [x.name for x in ir.inputs]
    wt_names = [w.name for w in ir.weights]
    param_sigs = [f"{x.name}: {shape_str(x)}" for x in ir.inputs] + [f"{w.name}: {shape_str(w, False)}" for w in ir.weights]
    ret_expr = ir.outputs[0] if len(ir.outputs) == 1 else f"({', '.join(ir.outputs)})"

    graph_decorator = (
        f"@tilefish.graph(inputs={in_names!r}, weights={wt_names!r})" if wt_names else "@tilefish.graph"
    )
    graph_block = [
        graph_decorator,
        f"def {ir.name}(",
        *[f"    {sig}," for sig in param_sigs],
        "):",
        *body_lines,
        f"    return {ret_expr}",
        "",
    ]
    sections.append("\n".join(graph_block))

    source = "\n".join(sections)
    opportunities = _scan_fusion_opportunities(ir)
    total_weight_bytes = sum(w.nbytes for w in ir.weights)

    return TorchImportResult(
        name=ir.name,
        source=source,
        inputs=ir.inputs,
        weights=ir.weights,
        mapped_ops=mapped_ops,
        unsupported_ops=tuple(unsupported),
        fusion_opportunities=opportunities,
        total_weight_bytes=total_weight_bytes,
    )


# -- live PyTorch FX tracer (lazy torch import) -----------------------------------------------------------------------------------------------


def trace_torch_module(
    model: Any,
    example_inputs: "Sequence[Any]",
    *,
    name: "str | None" = None,
) -> TorchGraphIR:
    """Trace a PyTorch ``nn.Module`` with ``torch.fx`` + ``ShapeProp`` into a :class:`TorchGraphIR`."""
    try:
        import operator
        import torch
        import torch.fx as fx
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.fx.passes.shape_prop import ShapeProp
    except ImportError as e:
        raise TilefishImportTorchError(
            "tracing a live PyTorch nn.Module requires torch (`pip install \"tilefish[gpu]\"`), "
            "or pass a pure-Python TorchGraphIR"
        ) from e

    if not isinstance(model, nn.Module):
        raise TilefishImportTorchError(f"expected a torch.nn.Module, got {type(model).__name__}")
    ex_tuple = tuple(example_inputs) if isinstance(example_inputs, (list, tuple)) else (example_inputs,)

    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ShapeProp(gm).propagate(*ex_tuple)

    modules = dict(gm.named_modules())
    inputs: "list[TorchTensorSpec]" = []
    weights: "list[TorchTensorSpec]" = []
    weight_seen: "set[str]" = set()
    nodes: "list[TorchOpNode]" = []
    outputs: "list[str]" = []

    def add_weight(wname: str, tensor: Any) -> str:
        ident = _sanitize_ident(wname)
        if ident not in weight_seen:
            weight_seen.add(ident)
            weights.append(TorchTensorSpec(ident, tuple(tensor.shape), str(tensor.dtype)))
        return ident

    def meta_spec(fx_node: Any) -> TorchTensorSpec:
        meta = fx_node.meta.get("tensor_meta")
        if meta is None:
            raise TilefishImportTorchError(f"FX node '{fx_node.name}' has no inferred tensor shape/dtype")
        return TorchTensorSpec(fx_node.name, tuple(meta.shape), str(meta.dtype))

    fn_map = {
        F.silu: "silu",
        torch.nn.functional.silu: "silu",
        F.gelu: "gelu",
        torch.tanh: "tanh",
        torch.sqrt: "sqrt",
        torch.rsqrt: "rsqrt",
        torch.exp: "exp",
        torch.sin: "sin",
        torch.cos: "cos",
        torch.erf: "erf",
        operator.add: "add",
        torch.add: "add",
        operator.sub: "sub",
        torch.sub: "sub",
        operator.mul: "mul",
        torch.mul: "mul",
        operator.truediv: "div",
        torch.div: "div",
        operator.neg: "neg",
        torch.neg: "neg",
        torch.mm: "mm",
        torch.matmul: "mm",
    }

    for n in gm.graph.nodes:
        if n.op == "placeholder":
            inputs.append(meta_spec(n))
        elif n.op == "get_attr":
            attr_obj: Any = gm
            for part in str(n.target).split("."):
                attr_obj = getattr(attr_obj, part)
            add_weight(n.name, attr_obj)
        elif n.op == "call_module":
            mod = modules[n.target]
            in_names = [a.name for a in n.args if isinstance(a, fx.Node)]
            out_spec = meta_spec(n)
            if isinstance(mod, nn.Linear):
                w_id = add_weight(f"{n.target}_weight", mod.weight)
                op_ins = [in_names[0], w_id]
                if mod.bias is not None:
                    op_ins.append(add_weight(f"{n.target}_bias", mod.bias))
                nodes.append(TorchOpNode(n.name, "linear", tuple(op_ins), out_spec, torch_target="nn.Linear"))
            elif isinstance(mod, nn.Conv1d):
                w_id = add_weight(f"{n.target}_weight", mod.weight)
                nodes.append(
                    TorchOpNode(
                        n.name,
                        "conv1d",
                        (in_names[0], w_id),
                        out_spec,
                        attrs={
                            "padding": int(mod.padding[0]) if isinstance(mod.padding, tuple) else int(mod.padding),
                            "stride": int(mod.stride[0]),
                            "dilation": int(mod.dilation[0]),
                            "groups": int(mod.groups),
                        },
                        torch_target="nn.Conv1d",
                    )
                )
            elif isinstance(mod, nn.SiLU):
                nodes.append(TorchOpNode(n.name, "silu", (in_names[0],), out_spec, torch_target="nn.SiLU"))
            elif isinstance(mod, nn.GELU):
                nodes.append(TorchOpNode(n.name, "gelu", (in_names[0],), out_spec, torch_target="nn.GELU"))
            elif isinstance(mod, nn.Tanh):
                nodes.append(TorchOpNode(n.name, "tanh", (in_names[0],), out_spec, torch_target="nn.Tanh"))
            elif hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm) and mod.weight is not None:
                w_id = add_weight(f"{n.target}_weight", mod.weight)
                nodes.append(
                    TorchOpNode(
                        n.name,
                        "rms_norm",
                        (in_names[0], w_id),
                        out_spec,
                        attrs={"eps": float(mod.eps or 1e-6)},
                        torch_target="nn.RMSNorm",
                    )
                )
            else:
                nodes.append(TorchOpNode(n.name, "unsupported", tuple(in_names), out_spec, torch_target=type(mod).__name__))
        elif n.op == "call_function":
            in_names = [a.name for a in n.args if isinstance(a, fx.Node)]
            out_spec = meta_spec(n)
            mapped = fn_map.get(n.target)
            if n.target is F.linear:
                mapped = "linear"
            if mapped is not None:
                nodes.append(TorchOpNode(n.name, mapped, tuple(in_names), out_spec, torch_target=getattr(n.target, "__name__", str(n.target))))
            else:
                nodes.append(TorchOpNode(n.name, "unsupported", tuple(in_names), out_spec, torch_target=getattr(n.target, "__name__", str(n.target))))
        elif n.op == "call_method":
            in_names = [a.name for a in n.args if isinstance(a, fx.Node)]
            out_spec = meta_spec(n)
            m = str(n.target)
            if m in ("reshape", "view"):
                nodes.append(TorchOpNode(n.name, "reshape", (in_names[0],), out_spec, torch_target=f"Tensor.{m}"))
            elif m == "permute":
                dims = [int(a) for a in n.args[1:]]
                nodes.append(TorchOpNode(n.name, "permute", (in_names[0],), out_spec, attrs={"dims": dims}, torch_target="Tensor.permute"))
            elif m in ("to", "half", "bfloat16", "float"):
                nodes.append(TorchOpNode(n.name, "cast", (in_names[0],), out_spec, torch_target=f"Tensor.{m}"))
            else:
                nodes.append(TorchOpNode(n.name, "unsupported", tuple(in_names), out_spec, torch_target=f"Tensor.{m}"))
        elif n.op == "output":
            ret = n.args[0]
            if isinstance(ret, fx.Node):
                outputs.append(ret.name)
            elif isinstance(ret, (tuple, list)):
                outputs.extend(r.name for r in ret if isinstance(r, fx.Node))

    graph_name = name or type(model).__name__.lower()
    return TorchGraphIR(
        name=graph_name,
        inputs=tuple(inputs),
        weights=tuple(weights),
        nodes=tuple(nodes),
        outputs=tuple(outputs),
    )


def from_torch(
    model_or_ir: Any,
    example_inputs: "Sequence[Any] | None" = None,
    *,
    name: "str | None" = None,
    dynamic_dim: "str | None" = None,
    buckets: "Sequence[int] | None" = None,
) -> TorchImportResult:
    """Import a PyTorch ``nn.Module`` (with ``example_inputs``) or a :class:`TorchGraphIR` into a runnable ``tilefish`` skeleton."""
    if isinstance(model_or_ir, TorchGraphIR):
        ir = model_or_ir
    else:
        if example_inputs is None:
            raise TilefishImportTorchError("from_torch(model, example_inputs) requires example_inputs when passing a torch.nn.Module")
        ir = trace_torch_module(model_or_ir, example_inputs, name=name)
    return lower_torch_ir(ir, dynamic_dim_name=dynamic_dim, buckets=buckets)


def _parse_shape_spec(spec: str) -> "tuple[tuple[int, ...], str]":
    shape_part, sep, dtype_part = spec.partition(":")
    dtype = _norm_dtype(dtype_part if sep else "bf16")
    dims = tuple(int(p) for p in shape_part.split("x") if p.strip())
    if not dims:
        raise TilefishImportTorchError(f"--shape expects e.g. '128x1024:bf16', got {spec!r}")
    return dims, dtype


def main(argv: "Sequence[str] | None" = None) -> int:
    """CLI entrypoint for ``tilefish from-torch``."""
    ap = argparse.ArgumentParser(
        prog="tilefish from-torch",
        description="Import a PyTorch nn.Module (or serialized TorchGraphIR JSON) into a runnable tilefish graph skeleton + fusion report.",
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--load", metavar="MODULE:ATTR", help="PyTorch nn.Module instance or zero-arg factory.")
    src.add_argument("--ir", metavar="FILE", help="Pure-Python TorchGraphIR JSON file (CPU-only, no torch needed).")
    ap.add_argument("--shape", action="append", default=[], metavar="DxD:DTYPE", help="Example input shape for --load (e.g. 64x256:bf16, repeatable).")
    ap.add_argument("--name", default=None, help="Override generated @tilefish.graph name.")
    ap.add_argument("--dynamic-dim", default=None, metavar="NAME", help="Bind axis 0 of the first input to a bucketed Dim NAME.")
    ap.add_argument("--buckets", default=None, metavar="N,N,...", help="Comma-separated bucket sizes for --dynamic-dim (e.g. 32,64,128).")
    ap.add_argument("--out", "-o", default=None, metavar="FILE", help="Write generated Python skeleton to FILE.")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON migration & fusion report.")
    args = ap.parse_args(argv)

    try:
        buckets = [int(x.strip()) for x in args.buckets.split(",") if x.strip()] if args.buckets else None
        if args.ir:
            ir = TorchGraphIR.from_dict(json.loads(pathlib.Path(args.ir).read_text(encoding="utf-8")))
            res = from_torch(ir, dynamic_dim=args.dynamic_dim, buckets=buckets)
        else:
            module_name, sep, attr = args.load.partition(":")
            if not sep or not module_name or not attr:
                raise TilefishImportTorchError(f"--load expects MODULE:ATTR, got {args.load!r}")
            if "" not in sys.path and str(pathlib.Path.cwd()) not in sys.path:
                sys.path.insert(0, str(pathlib.Path.cwd()))
            mod = importlib.import_module(module_name)
            obj: Any = mod
            for part in attr.split("."):
                obj = getattr(obj, part)
            if callable(obj) and not hasattr(obj, "forward"):
                obj = obj()
            try:
                import torch
            except ImportError as e:
                raise TilefishImportTorchError("--load requires torch (`pip install \"tilefish[gpu]\"`); use --ir on CPU-only machines") from e
            if not args.shape:
                raise TilefishImportTorchError("--load requires at least one --shape (e.g. --shape 64x256:bf16)")
            dtype_lookup = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32, "i32": torch.int32, "i64": torch.int64}
            device = None
            if hasattr(obj, "parameters"):
                first_param = next(obj.parameters(), None)
                if first_param is not None:
                    device = first_param.device
            ex = [torch.zeros(shape, dtype=dtype_lookup[dt], device=device) for shape, dt in (_parse_shape_spec(s) for s in args.shape)]
            res = from_torch(obj, ex, name=args.name, dynamic_dim=args.dynamic_dim, buckets=buckets)

        if args.out:
            res.write(args.out)
        if args.json:
            payload = res.to_dict()
            if args.out:
                payload["output_file"] = str(args.out)
            print(json.dumps(payload, indent=1, sort_keys=True))
        else:
            print(res.summary_text())
            if args.out:
                print(f"wrote {args.out}")
        return 0 if res.fully_mapped else 1
    except (TilefishError, OSError, ValueError, KeyError) as e:
        if args.json:
            print(json.dumps({"ok": False, "error": str(e)}, indent=1, sort_keys=True))
        else:
            print(f"tilefish from-torch: {e}", file=sys.stderr)
        return 2


__all__ = [
    "FROM_TORCH_SCHEMA",
    "FusionOpportunity",
    "TilefishImportTorchError",
    "TorchGraphIR",
    "TorchImportResult",
    "TorchOpNode",
    "TorchTensorSpec",
    "from_torch",
    "lower_torch_ir",
    "main",
    "trace_torch_module",
]
