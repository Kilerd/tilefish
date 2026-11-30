"""Static launch plans: a ``@tilefish.graph`` compiled into an ordered list of launches over one memory arena, per shape bucket.

``tilefish.plan(graph, buckets=...)`` walks the traced graph once and makes, for every combination of the bucket values of the graph's
dimensions,

* **steps**: one launch of a manifest entry each (a Triton kernel, a prebuilt PTX or cubin, or a pinned cuBLASLt GEMM), in the order of the IR.
  Every pointer argument of a step is bound to a *buffer*, possibly through a *view* (shape, element strides and an element offset, from the view
  operations ``reshape``, ``permute``, ``select`` and ``split``, which copy nothing);
* **buffers**: the graph's inputs, weights, in-place tensors and returned values (the *externals*: the caller provides them), the
  intermediates, one slot per ``DevScalar`` input and one workspace for the cuBLASLt GEMMs. Everything that is not external lives in **one
  contiguous arena**, at a byte offset that is a multiple of 256 and that is **the same in every bucket**, so a plan can be captured in a CUDA
  graph once per bucket at fixed addresses. The arena is sized for the largest bucket (each buffer for the largest it ever is);
* **no implicit synchronization**: every step goes on one stream, in order. A buffer that a step writes is written before every later reader, in
  the order of the IR (an in-place call keeps the storage of the version it consumes), and with ``reuse=True`` two intermediates share bytes only
  where no step uses both: their live ranges, from the first step that touches a buffer to the last, do not intersect.

The plan is a document (``plan.json``, schema ``tilefish.plan.v1``, specified in ``docs/en/plan-schema-1.md``) with a digest that includes the digest
of the manifest it was built against, so a pin of the plan digest pins every binary it launches. This module is pure Python: it needs no torch, no
Triton and no GPU. :mod:`tilefish._planrun` runs a plan.

What a plan accepts. A graph body is calls to declared operators (``kernel``, ``extern``, ``library`` with an ``impl``), views and traced
arithmetic (``x + y``, a cast, a comparison, a reduction): the arithmetic is grouped into fused regions, each a launch of a kernel tilefish
generates, byte for byte the unfused composition of its ops (:mod:`tilefish._fusion`, ``docs/en/rfcs/0001-plan-fusion.md``). A call to another
``graph``, a ``Dim`` parameter and an ``Out`` parameter are refused with the rule that says so (a graph's results are its returned values); ``tilefish.copy``
and a ``store`` into an ``InOut`` parameter are copy steps (a device-to-device copy of dense bytes), ``tilefish.zeros_like`` a memset step, and a parameter
declared ``carried=`` a buffer of role ``carried`` that the arena holds between executions (section 15.2 of the plan schema). An in-place
call (``InOut``) must take a whole buffer, not a view of another tensor (the IR says a chunk that is updated does not change its parent; a plan
has no copy to make that true). A returned value is the buffer a call made (all of it, in any shape: a reshape costs nothing), or a copy step at the end
copies it (a dense view, a parameter, a value returned twice); a view that is not dense (and a ``tilefish.copy`` of one) is materialised by a launch
of the generated op ``tilefish.contiguous``.
"""

from __future__ import annotations

import bisect
import hashlib
import heapq
import itertools
import json
import math
import pathlib
import re
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from . import _specvalid as sv
from ._launch import (
    TORCH_DTYPE_NAMES,
    TensorInfo,
    bind_infos,
    bind_outputs,
    check_consts,
    check_dim_constraints,
    check_no_alias,
    check_spec_preconditions,
    eval_dim,
    extent_elements,
    select_spec,
    tf_dtype_name,
)
from .decorators import ExternOp, GraphOp, KernelOp, LibraryOp
from .dims import Dim, DimExpr
from .dtypes import BlockScaled
from .errors import TilefishError, TilefishManifestError, TilefishPlanError, TilefishPreconditionError
from .ir import BucketRequirement, Requirement
from .trace import Value
from .types import row_major_strides

PLAN_SCHEMA = "tilefish.plan.v1"
PLAN_NAME = "plan.json"
ARENA_ALIGNMENT = 256
DIGEST_TAG = b"tilefish.plan-digest.v1\0"  # part of what is hashed: another canonical form must change it
MAX_PLAN_BYTES = 1 << 28
MAX_BUCKETS = 1 << 12  # bucket combinations of one plan
MAX_BUFFERS = 1 << 15
MAX_STEPS = 1 << 20  # per bucket
MAX_ARGS = 256  # pointer arguments of one step

ROLES = ("input", "output", "inout", "weight", "intermediate", "devscalar", "workspace", "carried")
EXTERNAL_ROLES = ("input", "output", "inout", "weight")
ARENA_ROLES = ("intermediate", "devscalar", "workspace")
CARRIED = "carried"  # a parameter whose tensor the arena holds, in its carried region (section 15.2): placed by the host, not by the plan
HOST_PLACED_ROLES = EXTERNAL_ROLES + (CARRIED,)  # the buffers whose offset is null: the caller's tensors, and the carried buffers
WRITABLE_ROLES = ("intermediate", "output", "inout", CARRIED)  # what a step may write
PROVIDED_ROLES = ("input", "weight", "inout", "devscalar", CARRIED)  # what a step may read before any step of the plan wrote it
TOP_KEYS = "schema tilefish graph arch manifest_digest dims reuse arena_alignment arena_bytes buffers outputs buckets plan_digest".split()
OPTIONAL_TOP_KEYS = (
    "roles",  # "roles": "declared" when the graph declares its inputs and weights (absent: the roles were chosen from the shapes)
    "bucket_mode",  # "bucket_mode": "explicit" when buckets lists a strict subset of the Cartesian product of dims (coupled/explicit multi-dim buckets)
)
ROLES_DECLARED = "declared"
BUCKET_MODE_EXPLICIT = "explicit"
BUFFER_KEYS = "name role dtype shape offset bytes".split()
STEP_KEYS = "entry kind args".split()
KINDS = ("kernel", "library", "copy", "memset")
COPY_KEYS = "kind args".split()  # a copy step has no entry (it launches no binary) and no workspace
MEMSET_KEYS = "kind args".split()  # a memset step neither: the bytes of its one argument, dst, set to zero
_VIEW_OPS = ("reshape", "permute", "select", "split")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ARCH = re.compile(r"sm_[0-9]{2,3}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def _is_int(v: Any) -> bool:
    return type(v) is int


def align_up(n: int, to: int = ARENA_ALIGNMENT) -> int:
    return -(-n // to) * to


# -- the digest ---------------------------------------------------------------------------------------------------------------------


def plan_digest(doc: "Mapping[str, Any]") -> str:
    """The sha256 (lowercase hex) of a plan document via Rust `tilefish::plan_digest` (single source of truth)."""
    from . import _native

    if not isinstance(doc, dict):
        raise TilefishManifestError(f"the plan cannot be digested, it is not plain JSON data: expected dict, got {type(doc).__name__}")
    try:
        return _native.plan_digest(doc)
    except OverflowError:
        # Synthetic negative test vectors can carry >64-bit integers to verify strict readers reject them.
        body = {k: v for k, v in doc.items() if k not in ("plan_digest", "tilefish")}
        text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(DIGEST_TAG + text.encode("utf-8")).hexdigest()


# -- what a graph calls -------------------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class Callee:
    """A declared operator a graph calls, with what a step needs to bind and check a launch of it.

    ``kind`` is ``"kernel"`` (a Triton kernel or a prebuilt binary: a kernel, a lowered ``@tilefish.kernel`` or an extern) or ``"library"`` (a pinned
    cuBLASLt GEMM or cuDNN convolution). ``specs`` are its compile specs (``CompileSpec``) or library specs (``LibrarySpec``, ``ConvSpec``), one per bucket.
    """

    kind: str
    op: Any
    name: str
    public: Any  # the Signature a caller sees
    target: Any  # runtime._Target for a kernel / extern, else None
    extern: "ExternOp | None"  # what is launched for a kernel / extern
    names: "dict[str, str]"  # public parameter name -> the launched kernel's parameter name
    specs: "list[Any]"
    # an extern declared with by_arch=: the callee of each implementation, by its key (``specs`` is empty: what is launched is one of them, which
    # :meth:`at` picks for an architecture). They have the same stems and ABI, so the plan of a graph is the same document whichever runs.
    implementations: "dict[str, Callee] | None" = None

    @property
    def by_stem(self) -> "dict[str, Any]":
        return {s.stem: s for s in self.specs}

    def at(self, arch: "int | str") -> "Callee":
        """The callee that is launched on ``arch``: the implementation of that architecture (refused when there is none), or this one."""
        if self.implementations is None:
            return self
        assert self.extern is not None
        return self.implementations[self.extern.for_arch(arch).implementation]  # type: ignore[index]

    def variants(self) -> "list[Callee]":
        """Every callee a step of this one may launch, whatever the architecture: its implementations, or itself."""
        return [self] if self.implementations is None else list(self.implementations.values())


def callee_of(op: Any) -> Callee:
    """The :class:`Callee` of a declared operator (cached on the operator: an op is immutable, and no global table keeps it alive through its callee): raises
    :class:`~tilefish.errors.TilefishPlanError` for one a plan cannot launch."""
    found = getattr(op, "__dict__", {}).get("_tf_callee")
    if found is not None:
        return found
    from . import runtime

    try:
        if isinstance(op, LibraryOp):
            if op.impl is None:
                raise TilefishPlanError(
                    f"the library op '{op.name}' has no implementation (impl=...), so there is nothing to launch: declare it with "
                    "impl='cublaslt.gemm', 'cublaslt.gemm_bias', 'cublaslt.matmul' or 'cudnn.conv_fwd'"
                )
            specs = runtime.library_specs_of(op)
            callee = Callee("library", op, op.name, op.signature, None, None, {}, list(specs))
        elif isinstance(op, ExternOp) and op.implementations is not None:  # an implementation per architecture: a callee of each
            target = runtime._target(op)
            impls = {key: callee_of(one) for key, one in op.implementations.items()}
            callee = Callee("kernel", op, op.name, target.public, target, op, runtime._extern_names(target, op), [], impls)
        elif isinstance(op, (KernelOp, ExternOp)):
            target = runtime._target(op)
            extern = target.launch_extern()
            callee = Callee("kernel", op, op.name, target.public, target, extern, runtime._extern_names(target, extern), list(target.compile_specs()))
        else:
            raise TilefishPlanError(f"the {getattr(op, 'kind', type(op).__name__)} op '{getattr(op, 'name', op)}' cannot be launched by a plan")
    except TilefishPlanError:
        raise
    except TilefishError as e:
        raise TilefishPlanError(f"cannot plan the call to '{op.name}': {e}") from e
    op.__dict__["_tf_callee"] = callee
    return callee


# -- the walk: where every value lives ----------------------------------------------------------------------------------------------


@dataclass(eq=False)
class _Buffer:
    name: str
    role: str
    dtype: str  # a tilefish dtype name
    shape: "tuple[DimExpr, ...]"
    creation: int  # position in the order buffers appear, for stable names and layout
    first: int = -1  # the first and the last step that has it as an argument
    last: int = -1
    offset: "int | None" = None
    bytes: int = 0
    version: int = 0  # how many steps have written it so far, while the graph is walked (a parameter starts at 0: the caller wrote it)


@dataclass(frozen=True)
class _Loc:
    """Where a traced value lives: a buffer, and the shape, element strides and element offset of the view of it (all dimension expressions).

    ``version`` is the version of the buffer's contents the value is: the IR gives a value the contents it had when it was made (an in-place call makes a
    new version and consumes the old), but a view shares its buffer's storage, so a view that is read after its buffer was updated in place would read
    the new bytes. A step that reads a value whose ``version`` is not the buffer's current one is refused (:func:`_walk`).
    """

    buffer: _Buffer
    shape: "tuple[DimExpr, ...]"
    strides: "tuple[DimExpr, ...]"
    offset: DimExpr
    whole: bool  # the value is the buffer itself (not a view of it)
    version: int = 0


@dataclass
class _Arg:
    name: str  # the launched kernel's parameter name (a library GEMM: a, b, bias, out)
    loc: _Loc
    access: str  # "in" | "out" | "inout"


@dataclass
class _SymStep:
    callee: "Callee | None"  # None for a copy step
    args: "list[_Arg]"
    what: str  # for messages: "the call to 'rmsnorm' (node #3)"
    library: bool = False
    consts: "dict[str, Any] | None" = None  # the compile-time arguments the call gave a value other than the declared default: a binary cannot take them
    copy: bool = False  # a copy step (tilefish.copy, or a store into an InOut parameter): args src and dst, no binary
    memset: bool = False  # a memset step (tilefish.zeros_like): arg dst, its bytes set to zero, no binary


@dataclass
class _Walk:
    buffers: "list[_Buffer]"
    steps: "list[_SymStep]"
    outputs: "list[_Buffer]"
    dims: "tuple[Dim, ...]"
    paired_names: "dict[_Buffer, tuple[_Buffer, str]]" = field(default_factory=dict)


def _brief(value: Any, limit: int = 12) -> str:
    """``repr`` of a list that is cut after ``limit`` entries (a message must not echo a list of thousands)."""
    items = list(value) if isinstance(value, (list, tuple, set, frozenset)) else None
    if items is None or len(items) <= limit:
        return repr(value if items is None else items)
    return repr(items[:limit])[:-1] + f", ... ({len(items)} in all)]"


def _fail(graph: str, message: str) -> Any:
    raise TilefishPlanError(f"graph '{graph}': {message}")


def _layout(graph: str, what: str, t: Any) -> "tuple[tuple[DimExpr, ...], DimExpr]":
    strides = t.layout_strides()
    if any(s is None for s in strides) or t.offset is None:
        _fail(graph, f"{what} has the type {t}, a view whose strides or offset are unknown, so it cannot be planned")
    return tuple(strides), t.offset  # type: ignore[arg-type]


_RETURNED = 1 << 62  # the "last use" of a value the graph returns: after every node


def _storage_uses(g: Any) -> "tuple[dict[Value, Value], dict[Value, int]]":
    """``(root, last)``: the *storage root* of every value of the graph (a view and a new version of an in-place update or a store share the storage of
    the value they come from; anything else is its own root), and for every root the index of the last node that reads a value of that storage
    (:data:`_RETURNED` for one the graph returns). What an in-place write needs to know: a value whose storage nothing reads after a call may be written
    over by that call (``Out[..., MayAlias(...)]``)."""
    root: "dict[Value, Value]" = {}
    last: "dict[Value, int]" = {}

    def of(v: Value) -> Value:
        return root.get(v, v)

    for i, n in enumerate(g.nodes):
        for x in n.inputs:
            if isinstance(x, Value):
                last[of(x)] = i
        kind = n.attrs.get("kind")
        if kind is None and n.op in _VIEW_OPS:
            for o in n.outputs:
                root[o] = of(n.inputs[0])  # type: ignore[arg-type]
        elif kind is None and n.op == "store":
            for o in n.outputs:  # the new version of the parameter stored into
                root[o] = of(n.inputs[0])  # type: ignore[arg-type]
        elif kind in ("kernel", "extern", "library") and n.callee is not None:
            try:
                public = callee_of(n.callee).public
            except TilefishError:  # the walk refuses the call, with its own message
                continue
            n_new = len(public.returns) + len(public.tensor_outputs)
            inout_inputs = [v for p, v in zip(public.tensor_inputs, n.inputs) if p.access == "inout"]
            for version, consumed in zip(n.outputs[n_new:], inout_inputs):
                root[version] = of(consumed)  # type: ignore[arg-type]
    for v in g.outputs:
        last[of(v)] = _RETURNED
    return root, last


def _whole_reshape(l: _Loc) -> bool:
    """Whether a view is all of its buffer in another shape: offset 0, the row-major strides of its shape, and provably as many elements as the buffer
    (a reshape of a whole tensor). Returning one costs nothing: the buffer is the caller's output, in the returned shape."""
    from .ops import _same_count

    if not (l.offset.folded().is_static and l.offset.folded().value == 0):
        return False
    dense = row_major_strides(l.shape)
    if any(d is None for d in dense) or any(s.folded() != d.folded() for s, d in zip(l.strides, dense) if d is not None):  # type: ignore[union-attr]
        return False
    return _same_count(tuple(l.shape), tuple(l.buffer.shape))


def _in_place(
    p: Any, ins: "Mapping[str, Value]", loc: "Mapping[Value, _Loc]", roots: "Mapping[Value, Value]", last_use: "Mapping[Value, int]", n: Any, index: int
) -> "_Loc | None":
    """Where the ``Out`` parameter ``p`` of the call ``n`` (node ``index``) is written when it may be written over an input (``MayAlias``): that input's
    location, if writing there changes no value the graph reads, else ``None`` (a buffer of its own). In place when the input is a whole intermediate
    at its current version (made by a call of this graph: not a parameter, which is the caller's, and not a view), no later node reads its storage
    (a view of it, a version of it, or the graph's return), and no other argument of this call is in that storage."""
    if p.alias is None:
        return None
    value = ins[p.alias]
    src = loc[value]
    if not src.whole or src.buffer.role != "intermediate" or src.version != src.buffer.version:
        return None
    root = roots.get(value, value)
    if last_use.get(root, -1) != index:
        return None
    if sum(1 for x in n.inputs if isinstance(x, Value) and roots.get(x, x) is root) != 1:
        return None
    return src


def _store_in_place(
    value: Value,
    target: _Loc,
    loc: "Mapping[Value, _Loc]",
    makers: "Mapping[Value, int]",
    steps: "list[_SymStep]",
    buffers: "list[_Buffer]",
    roots: "Mapping[Value, Value]",
    last_use: "Mapping[Value, int]",
    index: int,
) -> bool:
    """``param[...] = value`` (node ``index``) written by the step that made ``value`` instead of a copy step after it, when that changes no value
    the graph computes. Only for what has no plan of before to keep: a value of ``tilefish.zeros_like`` (its memset writes the parameter) and a store
    into a carried parameter (the step that made the value writes the arena's carried buffer). The value is a whole intermediate the latest step made
    (one argument of that step, which no other argument of it shares with the parameter), at its first version, and nothing reads its storage after
    the store. Then that argument is the parameter, and the value's buffer is dropped."""
    at = makers.get(value)
    if at is None or at != len(steps) - 1:
        return False
    step = steps[at]
    src = loc[value]
    if not target.whole or not (step.memset or target.buffer.role == CARRIED):
        return False
    if not src.whole or src.buffer.role != "intermediate" or src.version != 1 or src.buffer.version != 1:
        return False
    if last_use.get(roots.get(value, value), -1) != index:
        return False
    if tuple(d.folded() for d in src.shape) != tuple(d.folded() for d in target.shape) or src.buffer.dtype != target.buffer.dtype:
        return False
    mine = [a for a in step.args if a.loc.buffer is src.buffer]
    if len(mine) != 1 or mine[0].access != "out" or any(a.loc.buffer is target.buffer for a in step.args):
        return False
    mine[0].loc = target
    buffers.remove(src.buffer)
    return True


def _walk(gop: GraphOp, *, prune_weights: bool = False) -> _Walk:
    from ._fusion import planned_graph

    g = planned_graph(gop)  # the arithmetic of the body as fused regions, each a call of a generated kernel (docs/en/rfcs/0001-plan-fusion.md)
    name = g.name
    sig = gop.signature
    buffers: "list[_Buffer]" = []
    loc: "dict[Value, _Loc]" = {}
    aux_locs: "dict[Value, tuple[tuple[str, _Loc], ...]]" = {}
    paired_names: "dict[_Buffer, tuple[_Buffer, str]]" = {}
    steps: "list[_SymStep]" = []
    roots, last_use = _storage_uses(g)

    def new_buffer(role: str, dtype: Any, shape: "tuple[DimExpr, ...]", name_: str) -> _Buffer:
        try:
            tf = tf_dtype_name(dtype, f"a tensor of graph '{name}'")
        except TilefishError as e:
            raise TilefishPlanError(f"graph '{name}': {e}") from None
        b = _Buffer(name_, role, tf, tuple(shape), len(buffers))
        buffers.append(b)
        return b

    def make_loc(b: _Buffer, shape: "tuple[DimExpr, ...]", version: int = 0) -> _Loc:
        return _Loc(b, tuple(shape), row_major_strides(shape), DimExpr.const(0), True, version)  # type: ignore[arg-type]

    for p in sig.params:
        if p.kind == "dim":
            _fail(name, f"the runtime scalar parameter '{p.name}' is not planned (pass sizes as tensor shapes; a value the host writes is a DevScalar)")
        if p.kind == "tensor" and p.access == "out":
            _fail(name, f"the Out parameter '{p.name}' is not planned: a graph's results are its returned values, and a store into a parameter has no launch to make it")
    for v in g.inputs:
        if not _NAME.match(v.name):
            _fail(name, f"the parameter name {v.name!r} is not an ASCII identifier, which a plan needs for the name of its buffer")
        if v.type.devscalar:
            role = "devscalar"
        elif v.name in gop.carried:  # the arena holds it (section 15.2): read (In) or read and written (InOut), never the caller's
            role = CARRIED
        elif v.access == "inout":
            role = "inout"
        elif gop.param_roles is not None:  # declared: @tilefish.graph(inputs=..., weights=...)
            role = gop.param_roles[v.name]
        else:  # by its shape (not a contract a host can rely on: a fully static graph labels its inputs weights)
            role = "weight" if not v.type.free_dims() else "input"
        offset = v.type.offset
        if not (v.type.contiguous and v.type.strides is None and offset is not None and offset.is_static and offset.value == 0):
            _fail(
                name,
                f"the parameter '{v.name}' has the type {v.type} ({v.type.layout_text()}), which is not a contiguous tensor: a plan binds a parameter as a "
                "contiguous row-major tensor, and a run checks that it is one (a parameter that is a view is declared Strided[...], which a graph does not take)",
            )
        if isinstance(v.type.dtype, BlockScaled):
            specs = v.type.dtype.buffer_specs(v.name, v.type.shape)
            d_name, d_dt, d_shape = specs[0]
            b = new_buffer(role, d_dt, d_shape, d_name)
            loc[v] = make_loc(b, d_shape)
            comps: "list[tuple[str, _Loc]]" = []
            for c_name, c_dt, c_shape in specs[1:]:
                suffix = c_name[len(v.name) :]
                cb = new_buffer(role, c_dt, c_shape, c_name)
                comps.append((suffix, make_loc(cb, c_shape)))
            aux_locs[v] = tuple(comps)
        else:
            b = new_buffer(role, v.type.dtype, v.type.shape, v.name)
            loc[v] = make_loc(b, tuple(v.type.shape))

    def fresh(value: Value, role: str = "intermediate") -> _Loc:
        t = value.type
        if isinstance(t.dtype, BlockScaled):
            specs = t.dtype.buffer_specs("", t.shape)
            _, d_dt, d_shape = specs[0]
            b = new_buffer(role, d_dt, d_shape, "")
            b.version = 1
            comps: "list[tuple[str, _Loc]]" = []
            for suffix, c_dt, c_shape in specs[1:]:
                cb = new_buffer(role, c_dt, c_shape, "")
                cb.version = 1
                paired_names[cb] = (b, suffix)
                comps.append((suffix, make_loc(cb, c_shape, 1)))
            aux_locs[value] = tuple(comps)
            return make_loc(b, d_shape, 1)
        b = new_buffer(role, t.dtype, t.shape, "")
        b.version = 1  # the step that makes it writes it once
        # (the row-major strides of [H, L, L] are (L*L, L, 1): a product of sizes, which the plan writes per bucket as a number)
        return make_loc(b, tuple(t.shape), 1)

    makers: "dict[Value, int]" = {}  # a value a step made in a buffer of its own (a fresh one) -> the index of that step
    for index, n in enumerate(g.nodes):
        kind = n.attrs.get("kind")
        where = f"the call to '{n.op}' (node #{index})" if kind else f"the op '{n.op}' (node #{index})"
        if kind is None:
            if n.op in _VIEW_OPS:
                if n.inputs[0] in aux_locs:
                    _fail(name, f"{where}: views of block-scaled tensors are not planned")
                parent = loc[n.inputs[0]]  # type: ignore[index]
                for out in n.outputs:
                    strides, offset = _layout(name, f"the view {out.ref} made by {n.op} (node #{index})", out.type)
                    loc[out] = _Loc(parent.buffer, tuple(out.type.shape), strides, offset, False, parent.version)
                continue
            if n.op == "zeros":  # tilefish.zeros_like: a memset step into a buffer of its own
                out_v = n.outputs[0]
                dst = loc[out_v] = fresh(out_v)
                makers[out_v] = len(steps)
                steps.append(_SymStep(None, [_Arg("dst", dst, "out")], where, memset=True))
                for _, aloc in aux_locs.get(out_v, ()):
                    steps.append(_SymStep(None, [_Arg("dst", aloc, "out")], where, memset=True))
                continue
            if n.op == "store" and n.inputs[1] is not n.inputs[0]:
                if n.inputs[0] in aux_locs or n.inputs[1] in aux_locs:
                    _fail(name, f"{where}: in-place store on block-scaled tensors is not planned")
                target = loc[n.inputs[0]]  # type: ignore[index]
                if _store_in_place(n.inputs[1], target, loc, makers, steps, buffers, roots, last_use, index):  # type: ignore[arg-type]
                    target.buffer.version += 1
                    loc[n.outputs[0]] = replace(target, version=target.buffer.version)
                    continue
            if n.op in ("copy", "store"):
                value = n.inputs[0] if n.op == "copy" else n.inputs[1]
                src = loc[value]  # type: ignore[index]
                if src.version != src.buffer.version:
                    _fail(
                        name,
                        f"{where} copies {value.ref} ({value.type}), a view of a tensor that was updated in place after the view was made: the IR gives a "  # type: ignore[union-attr]
                        "view the contents its tensor had then, but a view shares the storage. Take the view from the updated version (its .live)",
                    )
                if n.op == "copy":
                    dst = loc[n.outputs[0]] = fresh(n.outputs[0])
                else:
                    current = loc[n.inputs[0]]  # type: ignore[index]
                    if value is n.inputs[0]:  # `x[...] = x`: a copy onto itself, no step
                        loc[n.outputs[0]] = current
                        if value in aux_locs:
                            aux_locs[n.outputs[0]] = aux_locs[value]
                        continue
                    if src.buffer is current.buffer:
                        _fail(name, f"{where} stores a view of '{n.attrs.get('target')}' into it: the source and the destination of a copy overlap")
                    dst = current
                steps.append(_SymStep(None, [_Arg("src", src, "in"), _Arg("dst", dst, "out")], where, copy=True))  # type: ignore[arg-type]
                if n.op == "copy" and value in aux_locs:
                    for (_, saloc), (_, daloc) in zip(aux_locs[value], aux_locs[n.outputs[0]]):
                        steps.append(_SymStep(None, [_Arg("src", saloc, "in"), _Arg("dst", daloc, "out")], where, copy=True))
                if n.op == "store":
                    dst.buffer.version += 1
                    loc[n.outputs[0]] = replace(dst, version=dst.buffer.version)
                continue
            _fail(  # pragma: no cover - the fusion pass makes every arithmetic op part of a region
                name,
                f"{where} is arithmetic traced in the graph body that no fused region took (a bug of tilefish's fusion): put it in a @tilefish.kernel",
            )
        if kind == "graph":
            _fail(name, f"{where} calls another graph, which a plan does not inline yet: write its body in this graph, or make it a kernel")
        if kind not in ("kernel", "extern", "library") or n.callee is None:
            _fail(name, f"{where} is a {kind!r} call that a plan cannot launch")
        callee = callee_of(n.callee)
        sig_op = callee.public
        ins = {p.name: v for p, v in zip(sig_op.tensor_inputs, n.inputs)}
        for pname, v in ins.items():
            l = loc[v]
            if l.version != l.buffer.version:
                _fail(
                    name,
                    f"{where} reads '{pname}' = {v.ref} ({v.type}), a view of a tensor that was updated in place after the view was made: the IR gives a view the "
                    "contents its tensor had then, but a view shares the storage, so a plan would read the updated bytes. Take the view from the updated "
                    "version (its .live), or read the view before the update",
                )
        n_ret, n_out = len(sig_op.returns), len(sig_op.tensor_outputs)
        returned, outs, inouts = n.outputs[:n_ret], n.outputs[n_ret : n_ret + n_out], n.outputs[n_ret + n_out :]
        out_locs: "dict[Value, _Loc]" = {}
        for o in returned:
            out_locs[o] = loc[o] = fresh(o)
            makers[o] = len(steps)
        for p, o in zip(sig_op.tensor_outputs, outs):
            over = None if isinstance(o.type.dtype, BlockScaled) else _in_place(p, ins, loc, roots, last_use, n, index)
            if over is not None:  # Out[..., MayAlias(r)]: the result is written over r, whose storage nothing reads after this call
                over.buffer.version += 1
                out_locs[o] = loc[o] = replace(over, version=over.buffer.version)
            else:
                out_locs[o] = loc[o] = fresh(o)
                makers[o] = len(steps)
        for p, version in zip((p for p in sig_op.tensor_inputs if p.access == "inout"), inouts):
            src_val = ins[p.name]
            src = loc[src_val]
            if not src.whole:
                _fail(
                    name,
                    f"{where} updates '{p.name}' in place, but the argument is a view of another tensor ({src_val.ref}: {src_val.type}); the IR says "
                    "updating a view does not change its parent, and a plan has no copy to make that true: pass a whole tensor",
                )
            src.buffer.version += 1
            loc[version] = replace(src, version=src.buffer.version)
            if src_val in aux_locs:
                updated_aux: "list[tuple[str, _Loc]]" = []
                for suffix, aloc in aux_locs[src_val]:
                    aloc.buffer.version += 1
                    updated_aux.append((suffix, replace(aloc, version=aloc.buffer.version)))
                aux_locs[version] = tuple(updated_aux)
        args: "list[_Arg]" = []

        def append_arg(pname: str, val: Value, access: str) -> None:
            args.append(_Arg(pname, loc[val], access))
            for suffix, aloc in aux_locs.get(val, ()):
                args.append(_Arg(f"{pname}{suffix}", aloc, access))

        if callee.kind == "library":
            for p in sig_op.params:
                append_arg(p.name, ins[p.name], "in")
            append_arg("out", returned[0], "out")
        else:
            assert callee.extern is not None
            user = len(sig_op.params)
            appended = iter(returned)  # the stub of a lowered kernel lists its own parameters, then one Out per returned value
            outs_iter = iter(outs)
            for i, q in enumerate(callee.extern.signature.params):
                if q.kind != "tensor":
                    continue
                if i < user:
                    pp = sig_op.params[i]
                    if pp.access == "out":
                        append_arg(q.name, next(outs_iter), "out")
                    else:
                        append_arg(q.name, ins[pp.name], pp.access)
                else:
                    append_arg(q.name, next(appended), "out")
        given = n.attrs.get("consts") or {}
        changed = {p.name: given[p.name] for p in sig_op.consts if p.name in given and given[p.name] is not p.default}
        steps.append(_SymStep(callee, args, where, library=callee.kind == "library", consts=changed))

    outputs: "list[_Buffer]" = []
    for i, v in enumerate(g.outputs):
        l = loc[v]
        if l.version != l.buffer.version:
            _fail(
                name,
                f"the returned value {v.ref} ({v.type}) is a view of a tensor that was updated in place after the view was made: the IR gives a view the "
                "contents its tensor had then, but a view shares the storage. Return the view of the updated version (its .live)",
            )
        if l.buffer.role == "devscalar":
            _fail(name, f"the returned value {v.ref} is the DevScalar '{l.buffer.name}', one element the host writes: return a tensor an op made from it")
        made = l.buffer.role == "intermediate" and not any(l.buffer is o for o in outputs)
        if made and l.whole:  # a tensor a call made: the caller's output buffer is where the call writes it
            l.buffer.role = "output"
            primary_out = l.buffer
            outputs.append(primary_out)
        elif made and _whole_reshape(l):  # a dense view of all of it from its first element (a reshape): the same bytes in the returned shape
            l.buffer.shape = tuple(v.type.shape)
            l.buffer.role = "output"
            primary_out = l.buffer
            outputs.append(primary_out)
        else:  # a parameter, a part of a tensor, a value returned twice: a copy step at the end into a buffer of the caller's
            out_dtype = v.type.dtype.data_storage_dtype if isinstance(v.type.dtype, BlockScaled) else v.type.dtype
            out_shape = v.type.dtype.data_storage_shape_expr(v.type.shape) if isinstance(v.type.dtype, BlockScaled) else tuple(v.type.shape)
            out = new_buffer("output", out_dtype, out_shape, "")
            dst = make_loc(out, out_shape, 1)
            steps.append(_SymStep(None, [_Arg("src", l, "in"), _Arg("dst", dst, "out")], f"the return of {v.ref} ({v.type})", copy=True))
            primary_out = out
            outputs.append(primary_out)
        for suffix, aloc in aux_locs.get(v, ()):
            c_made = aloc.buffer.role == "intermediate" and not any(aloc.buffer is o for o in outputs)
            if c_made and aloc.whole:
                aloc.buffer.role = "output"
                paired_names[aloc.buffer] = (primary_out, suffix)
                outputs.append(aloc.buffer)
            else:
                cb = new_buffer("output", aloc.buffer.dtype, aloc.shape, "")
                cdst = make_loc(cb, aloc.shape, 1)
                steps.append(_SymStep(None, [_Arg("src", aloc, "in"), _Arg("dst", cdst, "out")], f"the return of {v.ref}{suffix} ({v.type})", copy=True))
                paired_names[cb] = (primary_out, suffix)
                outputs.append(cb)
    if any(s.library or _has_scratch(s.callee) for s in steps):  # a GEMM's workspace, a kernel's global scratch: one buffer of the arena
        # (sized for the GEMMs here, and for the global scratch of every kernel step at every bucket once the steps are resolved: plan())
        words = max((s.callee.op.workspace_bytes for s in steps if s.library), default=1)
        ws = _Buffer("", "workspace", "u8", (DimExpr.const(words),), len(buffers))
        buffers.append(ws)
    if prune_weights:
        used_buffers = {a.loc.buffer for s in steps for a in s.args}
        buffers = [b for b in buffers if b.role != "weight" or b in used_buffers]
    dims = g.symbols
    return _Walk(buffers, steps, outputs, dims, paired_names)


def _has_scratch(callee: "Callee | None") -> bool:
    """Whether a step of ``callee`` launches a kernel with a global scratch (``extern(global_scratch=)``): its step has the plan's workspace, every CTA of
    the launch its share (every implementation of an extern declared with ``by_arch=`` has one, or none has)."""
    if callee is None or callee.kind != "kernel":
        return False
    return any(c.extern is not None and c.extern.global_scratch > 0 for c in callee.variants())


def _scratch_bytes(bound: "Bound") -> int:
    """The bytes of global scratch a launch of the resolved step ``bound`` needs at most: ``global_scratch`` per CTA of its grid (a persistent grid's tiles,
    which the programs a device runs are at most)."""
    return bound.spec.global_scratch * math.prod(bound.grid) * bound.spec.num_ctas


def _name_buffers(
    buffers: "list[_Buffer]",
    outputs: "Sequence[_Buffer]",
    names: "Sequence[str] | None" = None,
    paired_names: "Mapping[_Buffer, tuple[_Buffer, str]] | None" = None,
) -> None:
    """Names: a parameter keeps its own, the returned values the names the graph gives them (``@tilefish.graph(outputs=...)``) or ``out0``, ``out1``,
    ... in the order the graph returns them, the rest ``t0``, ``t1``, ... in the order they are made, and the workspace ``workspace`` (a name that a
    parameter or a returned value already has gets underscores). Companion buffers of a block-scaled tensor inherit ``f"{parent.name}{suffix}"``."""
    paired = paired_names or {}
    used = {b.name for b in buffers if b.name}

    def unique(base: str) -> str:
        while base in used:
            base += "_"
        used.add(base)
        return base

    out_idx = 0
    for b in outputs:
        if b in paired:
            continue
        b.name = unique(names[out_idx] if names is not None else f"out{out_idx}")
        out_idx += 1
    count = 0
    for b in buffers:
        if b.name or b in paired:
            continue
        if b.role == "workspace":
            b.name = unique("workspace")
        else:
            b.name = unique(f"t{count}")
            count += 1
    for b in buffers:
        if b.name or b not in paired:
            continue
        parent, suffix = paired[b]
        b.name = unique(f"{parent.name}{suffix}")


_LEGACY_OUTPUT = re.compile(r"out(0|[1-9][0-9]*)\Z")


def output_buffer(doc: "Mapping[str, Any]", name: Any) -> "str | None":
    """The buffer of the returned value a host calls ``name``: its own name, or ``out<i>`` for the ``i``-th returned value whatever its name (the name
    every returned value had before a graph could name them), when no buffer of the plan is called ``out<i>``. ``None`` when it is neither."""
    outs = doc["outputs"]
    if not isinstance(name, str):
        return None
    if name in outs:
        return name
    m = _LEGACY_OUTPUT.match(name)
    if m is not None and int(m.group(1)) < len(outs) and all(b["name"] != name for b in doc["buffers"]):
        return outs[int(m.group(1))]
    return None


# -- the dimensions and their buckets -------------------------------------------------------------------------------------------------


def _bucket_values(graph: str, dims: "Sequence[Dim]", buckets: Any) -> "dict[str, tuple[int, ...]]":
    given: "dict[str, Any]" = {}
    if buckets is not None:
        if not isinstance(buckets, Mapping):
            raise TilefishPlanError(f"graph '{graph}': buckets= maps dimension names to lists of values, such as {{'M': [32, 64]}}, got {buckets!r}")
        for k, v in buckets.items():
            key = k.name if isinstance(k, Dim) else k
            if not isinstance(key, str):
                raise TilefishPlanError(f"graph '{graph}': buckets= keys are dimension names or dimensions, got {k!r}")
            given[key] = v
        unknown = sorted(set(given) - {d.name for d in dims})
        if unknown:
            raise TilefishPlanError(
                f"graph '{graph}': buckets= names {unknown}, which are not dimensions of the graph (its dimensions: {sorted(d.name for d in dims)})"
            )
    out: "dict[str, tuple[int, ...]]" = {}
    for d in sorted(dims, key=lambda d: d.name):
        if d.name in given:
            values = given[d.name]
            try:
                if isinstance(values, (str, bytes)):
                    raise TypeError
                values = list(values)
            except TypeError:
                raise TilefishPlanError(f"graph '{graph}': buckets[{d.name!r}] is a list of sizes, got {_brief(values)}") from None
            if not values or any(not _is_int(v) or v < 1 for v in values):
                raise TilefishPlanError(f"graph '{graph}': buckets[{d.name!r}] must be a non-empty list of positive ints, got {_brief(values)}")
            chosen = tuple(sorted(set(values)))
            if d.buckets is not None and not set(chosen) <= set(d.buckets):
                raise TilefishPlanError(
                    f"graph '{graph}': buckets[{d.name!r}] = {_brief(chosen)} has values that {d.name} is not declared with (its buckets are {_brief(d.buckets)}): "
                    "an operator the graph calls may have binaries for those sizes only"
                )
        elif d.buckets is not None:
            chosen = tuple(d.buckets)
        else:
            raise TilefishPlanError(
                f"graph '{graph}': the dimension {d.name} has no buckets, and a plan has one list of steps per bucket: declare Dim({d.name!r}, buckets=[...]) "
                f"or pass buckets={{{d.name!r}: [...]}}"
            )
        if d.divisible_by:
            bad = [v for v in chosen if v % d.divisible_by]
            if bad:
                raise TilefishPlanError(f"graph '{graph}': {d.name} is declared divisible_by={d.divisible_by}, but buckets[{d.name!r}] has {_brief(bad)}")
        out[d.name] = chosen
    return out


def bucket_combinations(dims: "Mapping[str, Sequence[int]]") -> "list[dict[str, int]]":
    """Every combination of bucket values, in order: the dimensions sorted by name, the first one varying slowest, each in ascending order."""
    names = sorted(dims)
    return [dict(zip(names, combo)) for combo in itertools.product(*(sorted(dims[n]) for n in names))]


def _resolve_buckets(
    graph: str, dims: "Sequence[Dim]", buckets: Any
) -> "tuple[dict[str, tuple[int, ...]], list[dict[str, int]], bool]":
    """Resolve ``buckets=`` into ``(dims_map, combos, is_explicit)``.

    ``buckets=`` may be ``None`` or a mapping ``{dim: [sizes, ...]}`` (the Cartesian product of the lists, as always), or a non-empty sequence of
    explicit bucket dicts ``[{"F": 64, "Q": 2}, ...]`` (coupled multi-dim buckets). An explicit list is deduplicated and sorted in canonical
    lexicographic order by sorted dimension name; ``is_explicit`` is ``True`` only when it is a strict subset of the Cartesian product of the
    derived ``dims_map`` (a full Cartesian product omits ``bucket_mode`` so its document and digest match the dict form).
    """
    if buckets is None or isinstance(buckets, Mapping):
        dims_map = _bucket_values(graph, dims, buckets)
        count = math.prod(len(v) for v in dims_map.values())
        if count > MAX_BUCKETS:
            raise TilefishPlanError(
                f"graph '{graph}': {count} bucket combinations are planned, more than the {MAX_BUCKETS} a plan may have (plan fewer sizes)"
            )
        return dims_map, bucket_combinations(dims_map), False
    if isinstance(buckets, (str, bytes)) or not isinstance(buckets, Sequence):
        raise TilefishPlanError(
            f"graph '{graph}': buckets= maps dimension names to lists of values (such as {{'M': [32, 64]}}) or is a list of explicit bucket dicts "
            f"(such as [{{'F': 64, 'Q': 2}}]), got {buckets!r}"
        )
    if not buckets:
        raise TilefishPlanError(f"graph '{graph}': buckets= must be a non-empty list of bucket dicts")
    by_name = {d.name: d for d in dims}
    names = sorted(by_name)
    seen: "dict[tuple[int, ...], dict[str, int]]" = {}
    for i, item in enumerate(buckets):
        if not isinstance(item, Mapping):
            raise TilefishPlanError(f"graph '{graph}': buckets[{i}] must be a mapping of dimension names to positive ints, got {item!r}")
        row: "dict[str, int]" = {}
        for k, v in item.items():
            key = k.name if isinstance(k, Dim) else k
            if not isinstance(key, str):
                raise TilefishPlanError(f"graph '{graph}': buckets[{i}] keys are dimension names or dimensions, got {k!r}")
            if key in row:
                raise TilefishPlanError(f"graph '{graph}': buckets[{i}] gives dimension {key!r} twice")
            if not _is_int(v) or v < 1:
                raise TilefishPlanError(f"graph '{graph}': buckets[{i}][{key!r}] must be a positive int, got {v!r}")
            row[key] = v
        unknown = sorted(set(row) - set(by_name))
        if unknown:
            raise TilefishPlanError(
                f"graph '{graph}': buckets[{i}] names {unknown}, which are not dimensions of the graph (its dimensions: {names})"
            )
        missing = [n for n in names if n not in row]
        if missing:
            raise TilefishPlanError(
                f"graph '{graph}': buckets[{i}] is missing dimension(s) {missing} (explicit buckets must specify every dimension: {names})"
            )
        for n in names:
            d = by_name[n]
            v = row[n]
            if d.buckets is not None and v not in d.buckets:
                raise TilefishPlanError(
                    f"graph '{graph}': buckets[{i}][{n!r}] = {v} is not declared on {n} (its buckets are {_brief(d.buckets)}): "
                    "an operator the graph calls may have binaries for those sizes only"
                )
            if d.divisible_by and v % d.divisible_by:
                raise TilefishPlanError(f"graph '{graph}': {n} is declared divisible_by={d.divisible_by}, but buckets[{i}][{n!r}] is {v}")
        key_tuple = tuple(row[n] for n in names)
        seen[key_tuple] = {n: row[n] for n in names}
    if len(seen) > MAX_BUCKETS:
        raise TilefishPlanError(
            f"graph '{graph}': {len(seen)} bucket combinations are planned, more than the {MAX_BUCKETS} a plan may have (plan fewer sizes)"
        )
    combos = [seen[k] for k in sorted(seen)]
    dims_map = {n: tuple(sorted({c[n] for c in combos})) for n in names}
    full_count = math.prod(len(v) for v in dims_map.values())
    return dims_map, combos, len(combos) < full_count


def _eval(expr: DimExpr, mapping: "Mapping[Any, int]", graph: str, what: str) -> int:
    v = eval_dim(expr, mapping)
    if v is None:
        _fail(graph, f"{what} = {expr} mentions a dimension that has no value")
    return v  # type: ignore[return-value]


def _row_major(shape: "Sequence[int]") -> "tuple[int, ...]":
    out, acc = [], 1
    for n in reversed(tuple(shape)):
        out.append(acc)
        acc *= n
    return tuple(reversed(out))


def _contiguous(shape: "Sequence[int]", strides: "Sequence[int]") -> bool:
    """Torch's ``is_contiguous``: the strides of the axes whose size is not 1 are the row-major ones."""
    expected = 1
    for n, s in reversed(list(zip(shape, strides))):
        if n != 1:
            if s != expected:
                return False
            expected *= n
    return True


# -- a copy step -------------------------------------------------------------------------------------------------------------------------

COPY_ARGS = ("src", "dst")


def copy_view(a: "Mapping[str, Any]", shapes: "Mapping[str, tuple[str, tuple[int, ...]]]") -> "tuple[tuple[int, ...], tuple[int, ...], int]":
    """``(shape, strides, offset)`` in elements of the argument ``a`` of a step at a bucket: its view, or the whole buffer."""
    _, bshape = shapes[a["binding"]]
    v = a.get("view")
    if v is None:
        return tuple(bshape), _row_major(bshape), 0
    return tuple(v["shape"]), tuple(v["strides"]), v["offset"]


def copy_problem(args: "Sequence[Mapping[str, Any]]", shapes: "Mapping[str, tuple[str, tuple[int, ...]]]") -> "str | None":
    """What is wrong with the arguments of a copy step at a bucket (``None``: nothing): exactly ``src`` then ``dst``, each a dense tensor (the whole
    buffer or a view whose axes of a size other than 1 have the row-major strides: one run of bytes), of one dtype and one number of elements, and,
    in one buffer, not overlapping. ``shapes`` are the buffers' ``(dtype, shape)`` at the bucket."""
    if [a.get("name") for a in args] != list(COPY_ARGS):
        return f"a copy step has the arguments {list(COPY_ARGS)}, in that order, got {[a.get('name') for a in args]}"
    runs = []
    for a in args:
        shape, strides, offset = copy_view(a, shapes)
        if not _contiguous(shape, strides):
            return (
                f"the {a['name']} of a copy is a view of '{a['binding']}' with the shape {list(shape)} and the strides {list(strides)}, which is not dense: "
                "a copy step copies one run of bytes (compute a view that is not dense with an operator)"
            )
        runs.append((shapes[a["binding"]][0], math.prod(shape), offset))
    (sd, sn, so), (dd, dn, do) = runs
    if sd != dd or sn != dn:
        return f"a copy step copies {sn} {sd} elements into {dn} {dd} elements: the dtype and the number of elements must be the same"
    if args[0]["binding"] == args[1]["binding"] and so < do + dn and do < so + sn:
        return f"the source and the destination of a copy step overlap in '{args[0]['binding']}'"
    return None


MEMSET_ARGS = ("dst",)


def memset_problem(args: "Sequence[Mapping[str, Any]]", shapes: "Mapping[str, tuple[str, tuple[int, ...]]]") -> "str | None":
    """What is wrong with the arguments of a memset step at a bucket (``None``: nothing): exactly one, ``dst``, a dense tensor (the whole buffer or a
    view whose axes of a size other than 1 have the row-major strides: one run of bytes, which the host sets to zero)."""
    if [a.get("name") for a in args] != list(MEMSET_ARGS):
        return f"a memset step has the one argument {list(MEMSET_ARGS)}, got {[a.get('name') for a in args]}"
    shape, strides, _ = copy_view(args[0], shapes)
    if not _contiguous(shape, strides):
        return (
            f"the dst of a memset is a view of '{args[0]['binding']}' with the shape {list(shape)} and the strides {list(strides)}, which is not dense: a "
            "memset step sets one run of bytes"
        )
    return None


# -- binding one step at one bucket ----------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class Bound:
    """One step at one bucket, resolved: the binary (``spec``), the bound dimensions, the runtime scalars and the grid, and the facts about every
    pointer argument. ``infos`` have *virtual* addresses (distinct per buffer, the offset of the view inside it); a launch replaces them by the real
    ones and checks the pointer-dependent preconditions again (:meth:`check`)."""

    callee: Callee
    spec: Any
    dims: "dict[Dim, int]"
    scalars: "dict[str, int]"
    grid: "tuple[int, ...]"
    names: "tuple[str, ...]"  # the pointer arguments, in the ABI's order
    bindings: "tuple[str, ...]"  # the buffer of each
    offsets: "tuple[int, ...]"  # the byte offset of each in its buffer
    infos: "dict[str, TensorInfo]"
    written: "frozenset[str]"
    aliases: "Mapping[str, str]" = field(default_factory=dict)  # an Out that may be written over an input (MayAlias) -> that input
    _align_checks: "tuple[tuple[str, int], ...]" = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._align_checks = tuple(
            (pre.arg, pre.bytes)  # type: ignore[misc]
            for pre in self.spec.preconditions
            if pre.kind == "pointer_alignment"
        )

    @property
    def stem(self) -> str:
        return self.spec.stem

    @property
    def given(self) -> "dict[str, int]":
        """The values of the fixed arguments per call of a prebuilt binary (``given`` in its ABI), by name: what the step records."""
        if self.callee.kind == "library":
            return {}
        return {a.name: self.scalars[a.name] for a in self.spec.args if a.kind == "given"}

    def check(self, bases: "Mapping[str, int]") -> "dict[str, TensorInfo]":
        """The facts with the real addresses (``bases``: buffer name -> address of its first byte), after the checks that depend on them: every
        pointer's alignment (and what else the spec's preconditions say) and that a tensor that is written overlaps no other argument."""
        infos = self.infos
        real: "dict[str, TensorInfo]" = {}
        for n, b, off in zip(self.names, self.bindings, self.offsets):
            i = infos[n]
            real[n] = TensorInfo(i.shape, i.dtype, bases[b] + off, i.contiguous, i.device, i.nbytes, i.strides, i.itemsize)
        if self.callee.kind == "library":
            check_no_alias(real, {"out"})
        else:
            check_no_alias(real, self.written, self.aliases)
        for arg, align in self._align_checks:
            ptr = real[arg].ptr
            if ptr % align:
                raise TilefishPreconditionError(
                    f"argument '{arg}' is at address {ptr:#x}, which is not aligned to "
                    f"{align} bytes; every pointer of '{self.spec.stem}' is compiled as {align}-byte aligned "
                    "(allocate it aligned, or copy it)",
                    kind="pointer_alignment",
                    arg=arg,
                )
        return real


def _info(shape: "Sequence[int]", strides: "Sequence[int]", offset: int, dtype: str, base: int) -> TensorInfo:
    itemsize = _itemsize(dtype)
    return TensorInfo(
        shape=tuple(shape),
        dtype=TORCH_DTYPE_NAMES[dtype],
        ptr=base + offset * itemsize,
        contiguous=_contiguous(shape, strides),
        device="cuda:0",
        nbytes=extent_elements(shape, strides) * itemsize,
        strides=tuple(strides),
        itemsize=itemsize,
    )


ITEMSIZE = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8, "u8": 1, "e4m3": 1, "e5m2": 1}  # the dtypes that have a torch storage type (_launch.TORCH_DTYPE_NAMES)


def _itemsize(dtype: str) -> int:
    return ITEMSIZE[dtype]


def resolve_step(
    callee: Callee,
    args: "Sequence[Mapping[str, Any]]",
    buffers: "Mapping[str, tuple[str, tuple[int, ...]]]",
    where: str,
    given: "Mapping[str, Any] | None" = None,
    *,
    _order: "Mapping[str, int] | None" = None,
) -> Bound:
    """Bind one step at one bucket: the facts about its arguments (from the document: each ``{name, binding, view?}`` against the buffers' dtype
    and shape at this bucket), the dimensions, the binary, the scalars and the grid. This is the one place that decides all of them: a plan is
    built with it, and a plan is run with it, so what was planned is what runs. Raises the errors a launch of the binary would (a precondition
    that no address can change is checked here; the address-dependent ones in :meth:`Bound.check`). ``given`` are the values of the fixed
    arguments per call of a prebuilt binary (the step's ``given``), by the launched kernel's parameter name. An extern declared with ``by_arch=`` is
    resolved per implementation (``callee.at(arch)``, ``callee.variants()``)."""
    if callee.implementations is not None:  # pragma: no cover - a bug of the caller: which implementation is launched depends on the architecture
        raise TilefishPlanError(f"{where}: '{callee.name}' has an implementation per architecture: a step is resolved with callee.at(arch)")
    infos: "dict[str, TensorInfo]" = {}
    names, bindings, offsets = [], [], []
    order = {n: i for i, n in enumerate(buffers)} if _order is None else _order
    for a in args:
        dtype, bshape = buffers[a["binding"]]
        view = a.get("view")
        if view is None:
            shape, strides, offset = tuple(bshape), _row_major(bshape), 0
        else:
            shape, strides, offset = tuple(view["shape"]), tuple(view["strides"]), view["offset"]
            if len(shape) != len(strides) or any(n < 1 for n in shape) or any(s < 0 for s in strides) or offset < 0:
                raise TilefishPlanError(f"{where}: the view of '{a['binding']}' for argument '{a['name']}' is malformed: {view}")
            if offset + extent_elements(shape, strides) > math.prod(bshape):
                raise TilefishPlanError(
                    f"{where}: the view of '{a['binding']}' for argument '{a['name']}' (shape {list(shape)}, strides {list(strides)}, offset {offset}) "
                    f"reaches past the {math.prod(bshape)} elements of the buffer"
                )
        vbase = (order[a["binding"]] + 1) << 44  # a virtual address per buffer: two arguments overlap only where views of one buffer do
        infos[a["name"]] = _info(shape, strides, offset, dtype, vbase)
        names.append(a["name"])
        bindings.append(a["binding"])
        offsets.append(offset * _itemsize(dtype))
    try:
        if callee.kind == "library":
            op = callee.op
            public = {p.name: infos[p.name] for p in op.signature.params}
            dims = bind_infos(op.name, op.signature, public)
            check_dim_constraints(dims)
            spec = select_spec(op.name, callee.specs, dims)
            for p in op.signature.params:
                if p.kind == "tensor" and p.type is not None and isinstance(p.type.dtype, BlockScaled):
                    fmt = p.type.dtype
                    logical = tuple(int(eval_dim(d, dims)) for d in p.type.shape)  # type: ignore[arg-type]
                    want_scale = fmt.scale_storage_shape(logical)
                    sname = f"{p.name}__scale"
                    if infos[sname].shape != want_scale:
                        raise TilefishPlanError(
                            f"{where}: parameter '{sname}' of '{op.name}' has scale storage shape {list(want_scale)}, "
                            f"but the buffer it is bound to has {list(infos[sname].shape)}"
                        )
            want = tuple(eval_dim(d, dims) for d in op.signature.returns[0].shape)
            if infos["out"].shape != want:
                raise TilefishPlanError(f"{where}: the result of '{op.name}' has shape {list(want)}, but the buffer it is bound to has {list(infos['out'].shape)}")
            check_no_alias(infos, {"out"})
            check_spec_preconditions(spec, infos, {}, dims)
            return Bound(callee, spec, dims, {}, (), tuple(names), tuple(bindings), tuple(offsets), infos, frozenset({"out"}))
        assert callee.extern is not None
        extern = callee.extern
        public = {pp.name: infos[callee.names[pp.name]] for pp in callee.public.params if pp.kind == "tensor" and pp.access != "out"}
        dims = bind_infos(callee.name, callee.public, public)
        # a dimension only the callee's Out parameters mention is bound from the Out buffer of the step, as any launch given its Out tensor binds it
        outs = {pp.name: infos[callee.names[pp.name]] for pp in callee.public.tensor_outputs}
        dims = bind_outputs(callee.name, callee.public, outs, dims)
        check_dim_constraints(dims)
        spec = select_spec(callee.name, callee.specs, dims)
        for q in extern.signature.params:  # a result is allocated by the callee's signature: the plan's buffer must be that
            if q.kind != "tensor":
                continue
            assert q.type is not None
            if isinstance(q.type.dtype, BlockScaled):
                fmt = q.type.dtype
                logical = tuple(eval_dim(d, dims) for d in q.type.shape)
                if any(v is None for v in logical):
                    raise TilefishPlanError(f"{where}: cannot evaluate logical shape of block-scaled parameter '{q.name}'")
                logical_ints = tuple(int(v) for v in logical)  # type: ignore[arg-type]
                want_data = fmt.data_storage_shape(logical_ints)
                want_scale = fmt.scale_storage_shape(logical_ints)
                if infos[q.name].shape != want_data:
                    raise TilefishPlanError(
                        f"{where}: parameter '{q.name}' of '{callee.name}' has data storage shape {list(want_data)}, "
                        f"but the buffer it is bound to has {list(infos[q.name].shape)}"
                    )
                sname = f"{q.name}__scale"
                if infos[sname].shape != want_scale:
                    raise TilefishPlanError(
                        f"{where}: parameter '{sname}' of '{callee.name}' has scale storage shape {list(want_scale)}, "
                        f"but the buffer it is bound to has {list(infos[sname].shape)}"
                    )
                if fmt.global_scale is not None:
                    gname = f"{q.name}__global_scale"
                    if infos[gname].shape != (1,):
                        raise TilefishPlanError(
                            f"{where}: parameter '{gname}' of '{callee.name}' has shape [1], "
                            f"but the buffer it is bound to has {list(infos[gname].shape)}"
                        )
            elif q.access == "out":
                want = tuple(eval_dim(d, dims) for d in q.type.shape)
                if infos[q.name].shape != want:
                    raise TilefishPlanError(f"{where}: the result '{q.name}' of '{callee.name}' has shape {list(want)}, but the buffer it is bound to has {list(infos[q.name].shape)}")
        from .runtime import _finish_launch

        scalars, grid = _finish_launch(extern, spec, dims, infos, given)
        written = frozenset(a.name for a in spec.args if a.kind in ("pointer", "tensordesc") and a.access != "in")
        aliases = {p.name: p.alias for p in extern.signature.params if p.alias is not None}
        return Bound(callee, spec, dims, scalars, grid, tuple(names), tuple(bindings), tuple(offsets), infos, written, aliases)
    except TilefishPreconditionError as e:
        raise TilefishPreconditionError(f"{where}: {e}", kind=e.kind, arg=e.arg) from None


# -- the memory plan ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArenaItem:
    name: str
    bytes: int
    first: int  # the first and the last step that uses it
    last: int
    reusable: bool  # may share bytes with a buffer whose steps are disjoint from its own (an intermediate); a slot and the workspace live for the whole plan


def plan_arena(items: "Sequence[ArenaItem]", reuse: bool) -> "tuple[dict[str, int], int]":
    """Byte offsets (multiples of 256) of the arena buffers and the arena's size.

    Without ``reuse`` every buffer has its own region, one after the other in the order given. With it, the buffers that live for the whole plan (the
    slots and the workspace) come first, one region each, and the others are placed first-fit by the order of their first step: a buffer gets the lowest
    offset where its region meets no region of a buffer whose live range ``[first, last]`` (inclusive: a step that reads one buffer and writes
    another has both live) intersects its own. Two regions that overlap therefore belong to buffers that no step uses together, and every write of
    one comes after every use of the other in the order of the steps, which run on one stream.
    """
    offsets: "dict[str, int]" = {}
    cursor = 0
    fixed = [i for i in items if not (reuse and i.reusable)]
    for it in fixed:
        offsets[it.name] = cursor
        cursor += align_up(it.bytes)
    base = cursor
    placed: "list[tuple[int, int, ArenaItem]]" = []
    order = {i.name: n for n, i in enumerate(items)}
    for it in sorted((i for i in items if reuse and i.reusable), key=lambda i: (i.first, order[i.name])):
        size = align_up(it.bytes)
        conflicts = [(o, o + s) for o, s, other in placed if other.first <= it.last and it.first <= other.last]
        off = first_fit(base, size, conflicts)
        offsets[it.name] = off
        placed.append((off, size, it))
    end = max((offsets[i.name] + align_up(i.bytes) for i in items), default=0)
    return offsets, align_up(end)


@dataclass(frozen=True)
class CarriedLayout:
    """Where the carried buffers of the plans of one arena are (``docs/en/plan-schema-1.md``, section 15.2): after the plans' own regions.

    ``base`` is the largest ``arena_bytes`` of the plans (each plan's buffers keep their offsets from the arena's first byte, below it); every carried
    name of any of the plans has one region from there, in code point order of the names, each ``align_up(bytes)`` long, where ``bytes`` is the largest
    ``bytes`` the plans give the name, at a multiple of 256. ``total`` is the bytes of the arena: ``base`` and the carried regions. A function of the
    plans' documents alone, which their digests cover: the pin of the plans (or of their set) covers it, and both hosts compute it alike."""

    base: int
    regions: "dict[str, tuple[int, int, str]]"  # carried name -> (offset from the arena's first byte, bytes, dtype)
    total: int


def carried_layout(docs: "Sequence[Mapping[str, Any]]") -> CarriedLayout:
    """The :class:`CarriedLayout` of an arena of the plans ``docs`` (one plan's document for an arena of its own). Two plans that give one carried name
    two dtypes are refused (:class:`~tilefish.errors.TilefishRuntimeError`): a carried buffer is one tensor of the arena."""
    from .errors import TilefishRuntimeError

    base = max((d["arena_bytes"] for d in docs), default=0)
    found: "dict[str, tuple[int, str, str]]" = {}  # name -> (bytes, dtype, the graph that gave the dtype)
    for d in docs:
        for b in d["buffers"]:
            if b["role"] != CARRIED:
                continue
            have = found.get(b["name"])
            if have is not None and have[1] != b["dtype"]:
                raise TilefishRuntimeError(
                    f"the carried buffer '{b['name']}' is {have[1]} in the plan of graph '{have[2]}' but {b['dtype']} in the plan of graph '{d['graph']}': "
                    "the plans of one arena name one tensor by a carried name (give them one dtype, or another name)"
                )
            found[b["name"]] = (max(b["bytes"], have[0]) if have else b["bytes"], b["dtype"], have[2] if have else d["graph"])
    regions: "dict[str, tuple[int, int, str]]" = {}
    cursor = align_up(base)
    for name in sorted(found):
        nbytes, dtype, _ = found[name]
        regions[name] = (cursor, nbytes, dtype)
        cursor += align_up(nbytes)
    return CarriedLayout(base, regions, cursor)


def first_fit(base: int, size: int, taken: "Sequence[tuple[int, int]]") -> int:
    """The lowest offset ``>= base`` at which ``[offset, offset + size)`` meets none of the half-open regions ``taken``, which may overlap or nest
    (:func:`plan_arena` happens to give it disjoint ones: every buffer it conflicts with is live at its first step, so they are live together)."""
    off = base
    for a, b in sorted(taken):
        if off + size <= a:
            break
        off = max(off, b)  # a region nested in one already passed ends before it: it must not move the offset back
    return off


# -- the plan --------------------------------------------------------------------------------------------------------------------------


class Plan:
    """A launch plan of a graph: the steps of every bucket and the memory plan, as the document ``plan.json`` holds them.

    ``doc`` is the document (a ``dict``; ``to_json()`` is its text), ``digest`` its digest. ``arch`` and ``manifest_digest`` are ``None`` for a plan that
    was only made (:func:`plan`, what ``jit`` runs) and the architecture and the digest of the manifest for one that was exported or loaded.
    """

    def __init__(
        self,
        graph: GraphOp,
        doc: "dict[str, Any]",
        callees: "dict[str, Callee]",
        arena_variants: "dict[bool, int]",
        *,
        resolved: "dict[tuple[Any, ...], Bound] | None" = None,
    ) -> None:
        self.graph = graph
        self._doc = doc
        self._callees = callees  # entry stem -> the operator whose binary it is
        self._arena_variants = arena_variants
        self._resolved: "dict[tuple[Any, ...], Bound]" = {} if resolved is None else resolved
        self._jit_runner: Any = None  # the runner that ``jit`` made for this plan (kept here, so that a plan and its runner are freed together)
        self._layout: "str | None" = None
        self.directory: "pathlib.Path | None" = None  # where it was exported to or loaded from (a plan that was only made has none)
        self.manifest: Any = None  # the verified manifest of that directory (:class:`~tilefish.Manifest`)
        self.set_digest: "str | None" = None  # the digest of the plan set it was loaded through, when that was the pin
        self._native: Any = None  # tilefish._native.NativeLaunchPlan (verified Rust handle, set on load)

    def __deepcopy__(self, memo: "dict[int, Any]") -> "Plan":
        import copy

        dup = Plan(
            self.graph,
            copy.deepcopy(self._doc, memo),
            copy.deepcopy(self._callees, memo),
            copy.deepcopy(self._arena_variants, memo),
        )
        dup.directory = copy.deepcopy(self.directory, memo)
        dup.manifest = copy.deepcopy(self.manifest, memo)
        dup.set_digest = self.set_digest
        dup._native = self._native
        memo[id(self)] = dup
        return dup

    def native_plan(self) -> Any:
        """Return the verified Rust `NativeLaunchPlan` handle (loading lazily if exported on disk without one)."""
        if self._native is None:
            if self.directory is None or self.manifest is None:
                return None
            from . import _native

            plan_file = self.directory / plan_file_name(self.name)
            if not plan_file.is_file():
                plan_file = self.directory / PLAN_NAME
            self._native = _native.NativeLaunchPlan.load_with_manifest(
                str(plan_file),
                self.manifest.native_manifest(),
                pin=self.digest if self.manifest.pinned else None,
                trust_directory=not self.manifest.pinned,
            )
        return self._native

    # -- what the document says -------------------------------------------------------------------------------------------------

    @property
    def doc(self) -> "dict[str, Any]":
        """The plan document, with its ``plan_digest`` (a fresh copy: change it and the digest no longer fits)."""
        return json.loads(json.dumps(self._doc))

    @property
    def name(self) -> str:
        return self._doc["graph"]

    @property
    def arch(self) -> "str | None":
        return self._doc["arch"]

    @property
    def manifest_digest(self) -> "str | None":
        return self._doc["manifest_digest"]

    @property
    def digest(self) -> str:
        """The digest of the plan (``plan_digest``): what to pin."""
        return self._doc["plan_digest"]

    @property
    def dims(self) -> "dict[str, tuple[int, ...]]":
        return {k: tuple(v) for k, v in self._doc["dims"].items()}

    @property
    def reuse(self) -> bool:
        return self._doc["reuse"]

    @property
    def arena_bytes(self) -> int:
        """The size of the arena in bytes (with the liveness reuse this plan was made with)."""
        return self._doc["arena_bytes"]

    @property
    def arena_bytes_without_reuse(self) -> int:
        return self._arena_variants[False]

    @property
    def arena_bytes_with_reuse(self) -> int:
        return self._arena_variants[True]

    @property
    def buffers(self) -> "list[dict[str, Any]]":
        return json.loads(json.dumps(self._doc["buffers"]))

    @property
    def outputs(self) -> "list[str]":
        """The names of the buffers the graph returns, in the order it returns them (the graph's names, ``@tilefish.graph(outputs=...)``, or ``out0``, ...)."""
        return list(self._doc["outputs"])

    def output_buffer(self, name: str) -> "str | None":
        """The buffer of the returned value ``name``: its own name, or ``out<i>`` for the ``i``-th (:func:`output_buffer`)."""
        return output_buffer(self._doc, name)

    @property
    def roles_declared(self) -> bool:
        """Whether the graph declares which parameters are inputs and which weights (``@tilefish.graph(inputs=..., weights=...)``; the document has
        ``"roles": "declared"``). Otherwise the roles ``input`` and ``weight`` were chosen from the parameters' shapes and are not a contract."""
        return self._doc.get("roles") == ROLES_DECLARED

    @property
    def explicit_buckets(self) -> bool:
        """Whether ``buckets`` is an explicit strict subset of the Cartesian product of ``dims`` (``"bucket_mode": "explicit"``)."""
        return self._doc.get("bucket_mode") == BUCKET_MODE_EXPLICIT

    @property
    def weights(self) -> "list[str]":
        """The parameters of role ``weight``, in the order of the signature (what a host binds once when the roles are declared)."""
        return [b["name"] for b in self._doc["buffers"] if b["role"] == "weight"]

    @property
    def inputs(self) -> "list[str]":
        """The parameters of role ``input``, in the order of the signature (what a call gives every time, with the ``inout`` and ``devscalar`` ones)."""
        return [b["name"] for b in self._doc["buffers"] if b["role"] == "input"]

    @property
    def carried(self) -> "list[str]":
        """The parameters of role ``carried``, in the order of the signature: what the arena holds, not the caller (section 15.2)."""
        return [b["name"] for b in self._doc["buffers"] if b["role"] == CARRIED]

    def shape_of(self, name: str, **values: int) -> "tuple[int, ...]":
        """The shape of the buffer ``name`` at the bucket ``values`` (``plan.shape_of("t3", M=64)``): what a tap of it (``taps=``) is given; its dtype
        is in :attr:`buffers`."""
        buffer = name if any(b["name"] == name for b in self._doc["buffers"]) else self.output_buffer(name)
        if buffer is None:
            raise TilefishPlanError(f"the plan of graph '{self.name}' has no buffer '{name}'")
        self.steps(**values)  # the bucket must be one of the plan's
        return buffer_shapes(self._doc, values)[buffer][1]

    def buckets(self) -> "list[dict[str, int]]":
        """The bucket combinations that have steps, in the order of the document."""
        return [dict(b["values"]) for b in self._doc["buckets"]]

    def steps(self, **values: int) -> "list[dict[str, Any]]":
        """The steps of one bucket combination, as in the document (``plan.steps(M=64)``)."""
        for b in self._doc["buckets"]:
            if b["values"] == values:
                return json.loads(json.dumps(b["steps"]))
        raise TilefishPlanError(f"the plan of graph '{self.name}' has no bucket {values} (it has {self.buckets()})")

    def to_json(self) -> str:
        return json.dumps(self._doc, indent=2, allow_nan=False) + "\n"

    def describe(self) -> str:
        """A readable report: the dimensions and buckets, the arena with and without reuse, every buffer (role, shape, offset, bytes) and the steps of the largest bucket."""
        d = self._doc
        lines = [
            f"plan of graph '{self.name}' ({self.digest[:12]}): dims {self.dims}, {len(d['buckets'])} bucket(s), {len(d['buckets'][0]['steps'])} step(s)",
            f"arena: {self.arena_bytes} bytes ({'with' if self.reuse else 'without'} reuse); without reuse {self.arena_bytes_without_reuse}, with reuse {self.arena_bytes_with_reuse}",
            "buffers:",
        ]
        for b in d["buffers"]:
            place = "carried (the arena's carried region)" if b["role"] == CARRIED else "external" if b["offset"] is None else f"arena +{b['offset']}"
            lines.append(f"  {b['name']:<12} {b['role']:<12} {b['dtype']:<5} {b['shape']} {b['bytes']} bytes, {place}")
        last = d["buckets"][-1]
        lines.append(f"steps at {last['values'] or 'the only size'}:")
        for i, st in enumerate(last["steps"]):
            args = ", ".join(a["binding"] + ("[view]" if "view" in a else "") for a in st["args"])
            lines.append(f"  #{i} {st.get('entry', st['kind'])} ({st['kind']}): {args}")
        return "\n".join(lines)

    # -- what a runner needs ----------------------------------------------------------------------------------------------------

    @property
    def callees(self) -> "dict[str, Callee]":
        return dict(self._callees)

    @property
    def layout_key(self) -> str:
        """A digest of everything about the memory layout and the steps but the architecture and the manifest: plans that have it are one arena (a runner of any of them
        on one device uses the same memory, so an arena outlives the runner and the plan object that made it)."""
        if self._layout is None:
            body = {k: v for k, v in self._doc.items() if k not in ("plan_digest", "tilefish", "arch", "manifest_digest")}
            self._layout = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return self._layout

    def with_manifest(self, arch: str, manifest_digest: str, *, tilefish_version: "str | None" = None) -> "Plan":
        """The same plan built against the manifest ``manifest_digest`` for ``arch`` (its digest changes with them)."""
        doc = {k: v for k, v in self._doc.items() if k != "plan_digest"}
        if tilefish_version is not None:
            doc["tilefish"] = tilefish_version
        doc["arch"] = arch
        doc["manifest_digest"] = manifest_digest
        doc["plan_digest"] = plan_digest(doc)
        return Plan(self.graph, doc, self._callees, self._arena_variants, resolved=self._resolved)

    def with_document(self, doc: "dict[str, Any]") -> "Plan":
        """This plan's operators with another (verified) document: what a replay runs, after the document was shown to be this graph's plan."""
        return Plan(self.graph, doc, self._callees, self._arena_variants, resolved=self._resolved)

    def stale_reason(self, doc: "Mapping[str, Any]") -> "str | None":
        """Where ``doc`` first differs from this graph's plan (ignoring the architecture, the manifest digest, the version and the digest), or ``None``."""
        from .aot import _first_difference, _show

        skip = ("plan_digest", "tilefish", "arch", "manifest_digest")
        want = {k: v for k, v in self._doc.items() if k not in skip}
        got = {k: v for k, v in doc.items() if k not in skip}
        found = _first_difference(want, got, "")
        if found is None:
            return None
        path, w, h = found
        return f"first difference at {path}: plan.json has {_show(h)}, the graph gives {_show(w)}"

    def __repr__(self) -> str:
        return (
            f"<Plan {self.name!r}: {len(self._doc['buckets'])} buckets, {len(self._doc['buckets'][0]['steps'])} steps, "
            f"arena {self.arena_bytes} bytes, digest {self.digest[:12]}>"
        )


def plan(graph: Any, buckets: Any = None, *, reuse: bool = False, prune_weights: "bool | None" = None) -> Plan:
    """Compile a ``@tilefish.graph`` into a :class:`Plan`: for every planned combination of bucket values of its dimensions, the launches in order and
    the arena offsets of every buffer.

    ``buckets`` maps a dimension name to the sizes to plan (``{"M": [32, 64, 128]}``, Cartesian product): for a dimension that has ``buckets=`` it
    defaults to those (and may name some of them); for one that has none it must be given. ``buckets`` may also be a list of explicit bucket dicts
    (``[{"F": 64, "Q": 2}, {"F": 128, "Q": 4}]``) to plan only coupled combinations without expanding the full Cartesian product. ``reuse=True`` lets
    intermediates whose live ranges do not intersect share bytes (the default gives every buffer its own region). ``prune_weights`` omits unused
    parameters of role ``weight`` (defaults to the graph's ``@tilefish.graph(prune_weights=...)``). Needs no GPU: nothing is built, no binary is
    chosen but by name (the stem of its manifest entry), no torch is imported.
    """
    return _plan_impl(graph, buckets, reuse=reuse, prune_weights=prune_weights, self_check=True)


def _plan_impl(
    graph: Any,
    buckets: Any = None,
    *,
    reuse: bool = False,
    prune_weights: "bool | None" = None,
    self_check: bool = True,
) -> Plan:
    if not isinstance(graph, GraphOp) or isinstance(graph, KernelOp):
        raise TilefishPlanError(
            f"tilefish.plan takes a @tilefish.graph, got {graph!r}" + (" (a kernel is launched by tilefish.run directly)" if isinstance(graph, KernelOp) else "")
        )
    if not isinstance(reuse, bool):
        raise TilefishPlanError(f"reuse= is True or False, got {reuse!r}")
    if prune_weights is not None and not isinstance(prune_weights, bool):
        raise TilefishPlanError(f"prune_weights= is True, False or None, got {prune_weights!r}")
    name = graph.graph.name
    prune = graph.prune_weights if prune_weights is None else prune_weights
    w = _walk(graph, prune_weights=prune)
    _name_buffers(w.buffers, w.outputs, graph.output_names, w.paired_names)
    dims, combos, is_explicit = _resolve_buckets(name, w.dims, buckets)
    by_name = {d.name: d for d in w.dims}
    # a copy of a view that is not dense at some bucket (a permutation, a column block: what a returned value, tilefish.copy or a store may be) is
    # not one run of bytes: it is materialised by a launch of tilefish.contiguous instead, at every bucket (a dense one stays a copy step)
    for index, s in enumerate(w.steps):
        if s.copy and not _dense_at_every_bucket(s.args[0].loc, combos, by_name, name):
            w.steps[index] = _materialised(s, name)

    for index, s in enumerate(w.steps):  # the live range of every buffer: from the first step that has it as an argument to the last
        for a in s.args:
            b = a.loc.buffer
            if b.first < 0:
                b.first = index
            b.last = index
    workspace_name: "str | None" = None
    for b in w.buffers:
        if b.role == "workspace":
            b.first, b.last = 0, max(len(w.steps) - 1, 0)
            if workspace_name is None:
                workspace_name = b.name

    sizes: "dict[str, int]" = {b.name: 0 for b in w.buffers}
    buffer_order: "dict[str, int]" = {b.name: i for i, b in enumerate(w.buffers)}
    scratch = 0  # the most global scratch a kernel step needs, at any bucket: the workspace holds it
    buckets_doc: "list[dict[str, Any]]" = []
    callees: "dict[str, Callee]" = {}
    resolved: "dict[tuple[Any, ...], Bound]" = {}
    first_kinds: "list[tuple[str, str]] | None" = None
    for combo in combos:
        mapping = {by_name[n]: v for n, v in combo.items()}
        for req in _requirements(graph):
            _check_requirement(name, req, mapping, combo)
        shapes: "dict[str, tuple[str, tuple[int, ...]]]" = {}
        for b in w.buffers:
            shape = tuple(_eval(d, mapping, name, f"the shape of '{b.name}'") for d in b.shape)
            shapes[b.name] = (b.dtype, shape)
            sizes[b.name] = max(sizes[b.name], math.prod(shape) * _itemsize(b.dtype))
        bucket_key = tuple(sorted(combo.items()))
        steps_doc: "list[dict[str, Any]]" = []
        for step_idx, s in enumerate(w.steps):
            args_doc: "list[dict[str, Any]]" = []
            for a in s.args:
                l = a.loc
                b = l.buffer
                shape = tuple(_eval(d, mapping, name, f"the shape of a view of '{b.name}'") for d in l.shape)
                strides = tuple(_eval(d, mapping, name, f"a stride of a view of '{b.name}'") for d in l.strides)
                offset = _eval(l.offset, mapping, name, f"the offset of a view of '{b.name}'")
                entry: "dict[str, Any]" = {"name": a.name, "binding": b.name}
                bshape = shapes[b.name][1]
                if not (offset == 0 and shape == bshape and strides == _row_major(bshape)):
                    entry["view"] = {"shape": list(shape), "strides": list(strides), "offset": offset}
                args_doc.append(entry)
            if s.copy:  # a copy step: the dense bytes of src into dst (no binary, no manifest entry)
                problem = copy_problem(args_doc, shapes)
                if problem is not None:
                    raise TilefishPlanError(f"graph '{name}' at {combo or 'its only size'}, {s.what}: {problem}")
                steps_doc.append({"kind": "copy", "args": args_doc})
                continue
            if s.memset:  # a memset step: the dense bytes of dst set to zero (no binary, no manifest entry)
                problem = memset_problem(args_doc, shapes)
                if problem is not None:  # pragma: no cover - the writer's dst is a whole buffer
                    raise TilefishPlanError(f"graph '{name}' at {combo or 'its only size'}, {s.what}: {problem}")
                steps_doc.append({"kind": "memset", "args": args_doc})
                continue
            assert s.callee is not None
            values: "dict[str, Any]" = {}  # the call's constants by the launched kernel's names: a fixed argument per call is evaluated at the bucket
            for k, v in (s.consts or {}).items():
                if isinstance(v, DimExpr) and not v.is_static:
                    v = _eval(v, mapping, name, f"{s.what}: the value of '{k}'")
                values[s.callee.names.get(k, k)] = v
            where = f"graph '{name}' at {combo or 'its only size'}, {s.what}"
            # every implementation of an extern declared with by_arch= binds the step (the plan is for any architecture), to the same entry, with
            # its own ABI and preconditions (a TMA descriptor's 16-byte strides, say): a plan relies on no architecture
            variants_list = s.callee.variants()
            bounds = [resolve_step(c, args_doc, shapes, _variant_where(where, s.callee, c), values, _order=buffer_order) for c in variants_list]
            bound = bounds[0]
            if any(b.stem != bound.stem or b.given != bound.given for b in bounds[1:]):  # pragma: no cover - the declaration holds them to one ABI
                raise TilefishPlanError(f"{where}: the implementations of '{s.callee.name}' bind the step to {sorted({b.stem for b in bounds})}")
            if s.consts and s.callee.kind == "kernel":  # a constexpr is compiled into the binary: a call may restate its value, not change it (as for a single launch)
                try:
                    for b in bounds:
                        check_consts(b.spec, {s.callee.names[k]: v for k, v in s.consts.items()})
                except TilefishError as e:
                    raise TilefishPlanError(f"graph '{name}': {s.what}: {e}") from None
            callees.setdefault(bound.stem, s.callee)
            if callees[bound.stem] is not s.callee:
                raise TilefishPlanError(
                    f"graph '{name}': two different operators are both named '{s.callee.name}' (the binary '{bound.stem}' would be the entry of both): rename one"
                )
            for c, b in zip(variants_list, bounds):
                resolved[(bucket_key, step_idx, id(c), bound.stem)] = b
            step: "dict[str, Any]" = {"entry": bound.stem, "kind": s.callee.kind, "args": args_doc}
            if s.library:
                assert workspace_name is not None
                step["workspace"] = workspace_name
            elif _has_scratch(s.callee):  # a kernel with a global scratch: the workspace is its scratch (the steps run one after the other)
                if any(b.spec.global_scratch == 0 for b in bounds):  # pragma: no cover - the declaration holds the implementations to one
                    raise TilefishPlanError(f"{where}: some implementations of '{s.callee.name}' have a global scratch and some do not")
                assert workspace_name is not None
                step["workspace"] = workspace_name
                scratch = max(scratch, *(_scratch_bytes(b) for b in bounds))
            given = bound.given
            if given:  # the fixed arguments per call of a prebuilt binary: the values this call gives, at this bucket (part of the digest)
                big = [k for k, v in given.items() if abs(v) > MAX_INT]
                if big:
                    raise TilefishPlanError(f"graph '{name}' at {combo or 'its only size'}, {s.what}: the value of '{big[0]}' is beyond 2**53, which a plan number cannot be")
                step["given"] = given
            steps_doc.append(step)
        kinds = [(st["kind"], st.get("workspace", "")) for st in steps_doc]
        first_kinds = first_kinds or kinds
        buckets_doc.append({"values": dict(combo), "steps": steps_doc})
    if not combos:  # pragma: no cover - itertools.product of nothing is one empty combination
        raise TilefishPlanError(f"graph '{name}' has no bucket")
    for b in w.buffers:  # the workspace holds the GEMMs' workspace and the global scratch of every kernel step, at every bucket
        if b.role == "workspace" and scratch > sizes[b.name]:
            sizes[b.name] = scratch
            b.shape = (DimExpr.const(scratch),)

    items = [
        ArenaItem(b.name, sizes[b.name], b.first, b.last, b.role == "intermediate")
        for b in w.buffers
        if b.role in ARENA_ROLES
    ]
    planned_arenas = {flag: plan_arena(items, flag) for flag in (False, True)}
    variants = {flag: planned_arenas[flag][1] for flag in (False, True)}
    offsets, arena = planned_arenas[reuse]
    buffers_doc = []
    for b in w.buffers:
        buffers_doc.append(
            {
                "name": b.name,
                "role": b.role,
                "dtype": b.dtype,
                "shape": [_shape_entry(d) for d in b.shape],
                "offset": offsets.get(b.name) if b.role in ARENA_ROLES else None,
                "bytes": sizes[b.name],
            }
        )
    from . import __version__

    doc: "dict[str, Any]" = {
        "schema": PLAN_SCHEMA,
        "tilefish": __version__,
        "graph": name,
        "arch": None,
        "manifest_digest": None,
        "dims": {n: list(v) for n, v in sorted(dims.items())},
        "reuse": reuse,
        "arena_alignment": ARENA_ALIGNMENT,
        "arena_bytes": arena,
        "buffers": buffers_doc,
        "outputs": [b.name for b in w.outputs],
        "buckets": buckets_doc,
    }
    if graph.param_roles is not None:  # only then: a plan of a graph that declares no roles (and its digest) is what it always was
        doc["roles"] = ROLES_DECLARED
    if is_explicit:  # only then: a Cartesian plan (and its digest) is what it always was
        doc["bucket_mode"] = BUCKET_MODE_EXPLICIT
    if not self_check:
        return Plan(graph, doc, callees, variants, resolved=resolved)
    doc["plan_digest"] = plan_digest(doc)
    try:  # every rule a reader holds a file to, the overlap sweep of the arena among them: what jit runs is checked as a replay's plan is
        validate_doc(doc, made=True)
    except TilefishManifestError as e:
        raise TilefishPlanError(f"graph '{name}': the plan made is not a valid plan (a bug of the planner): {str(e).removeprefix('plan.json: ')}") from e
    made = Plan(graph, doc, callees, variants, resolved=resolved)
    _check_resolves(made)
    return made


def _dense_at_every_bucket(l: _Loc, combos: "Sequence[Mapping[str, int]]", by_name: "Mapping[str, Dim]", graph: str) -> bool:
    """Whether the view ``l`` is one run of elements (dense: the strides of its axes of a size other than 1 are the row-major ones) at every bucket."""
    for combo in combos:
        mapping = {by_name[n]: v for n, v in combo.items()}
        shape = tuple(_eval(d, mapping, graph, "the shape of a view") for d in l.shape)
        strides = tuple(_eval(d, mapping, graph, "a stride of a view") for d in l.strides)
        if not _contiguous(shape, strides):
            return False
    return True


def _materialised(s: _SymStep, graph: str) -> _SymStep:
    """A copy step whose source is a view that is not dense, as a launch of the generated op ``tilefish.contiguous`` (a strided view of rank 1 to 4 into
    a contiguous tensor of its shape, raw bits): the destination, the whole buffer (in the view's shape when it has another one)."""
    from ._copyops import contiguous_op
    from .dtypes import ALL_DTYPES

    src, dst = s.args[0].loc, s.args[1].loc
    rank = len(src.shape)
    if not 1 <= rank <= 4:
        _fail(graph, f"{s.what} copies a view that is not dense and has rank {rank}: tilefish.contiguous materialises views of rank 1 to 4 (compute it with an operator)")
    last = src.shape[-1].folded()
    try:
        op = contiguous_op(rank, ALL_DTYPES[src.buffer.dtype], last.value if last.is_static else None)
    except TilefishError as e:
        raise TilefishPlanError(f"graph '{graph}': {s.what} copies a view that is not dense, which tilefish.contiguous cannot materialise: {e}") from None
    callee = callee_of(op)
    if tuple(d.folded() for d in dst.shape) == tuple(d.folded() for d in src.shape):
        out = dst
    else:  # the destination in the shape of the view (as many elements: a copy is of bytes)
        strides = row_major_strides(src.shape)
        out = _Loc(dst.buffer, tuple(src.shape), tuple(strides), dst.offset, False, dst.version)  # type: ignore[arg-type]
    args = [_Arg(callee.names["x"], src, "in"), _Arg(callee.names["y"], out, "out")]
    return _SymStep(callee, args, f"{s.what}, materialised by tilefish.contiguous (the view is not dense)")


def _shape_entry(d: DimExpr) -> "int | str":
    folded = d.folded()
    return folded.value if folded.is_static else str(folded)


def _requirements(gop: GraphOp) -> "tuple[Any, ...]":
    return tuple(gop.graph.requirements)


def _check_requirement(graph: str, req: "Requirement | BucketRequirement", mapping: "Mapping[Any, int]", combo: "Mapping[str, int]") -> None:
    value = eval_dim(req.dim, mapping)
    if value is None:
        return
    if isinstance(req, Requirement):
        if value % req.divisor:
            raise TilefishPlanError(f"graph '{graph}': at {dict(combo)} {req}: it is {value}")
    elif value not in req.buckets:
        raise TilefishPlanError(f"graph '{graph}': at {dict(combo)} {req}: it is {value}")


def _variant_where(where: str, callee: Callee, variant: Callee) -> str:
    """Where a step is resolved, for messages: with the implementation of an extern declared with ``by_arch=`` that is being bound."""
    if callee.implementations is None or variant.extern is None:
        return where
    return f"{where}, its implementation '{variant.extern.implementation}' (a plan is for every architecture)"


def _check_resolves(p: Plan) -> None:
    """Resolve every step of the finished document again, the way a runner does (from the document alone): what a runner will bind is what the plan found."""
    doc = p._doc
    order = {b["name"]: i for i, b in enumerate(doc["buffers"])}
    for b in doc["buckets"]:
        shapes = buffer_shapes(doc, b["values"])
        for i, st in enumerate(b["steps"]):
            if st["kind"] in ("copy", "memset"):  # no binary: copy_problem (memset_problem) held it to its rules when it was made
                continue
            outer = p._callees[st["entry"]]
            for callee in outer.variants():
                where = _variant_where(f"graph '{doc['graph']}' at {b['values'] or 'its only size'}, step #{i}", outer, callee)
                bound = resolve_step(callee, st["args"], shapes, where, st.get("given"), _order=order)
                if bound.stem != st["entry"]:  # pragma: no cover - the entry was taken from this very resolution
                    raise TilefishPlanError(f"step #{i} of graph '{doc['graph']}' resolves to '{bound.stem}', not '{st['entry']}'")


def buffer_shapes(doc: "Mapping[str, Any]", values: "Mapping[str, int]") -> "dict[str, tuple[str, tuple[int, ...]]]":
    """Every buffer of a plan document as ``(dtype, shape)`` at one bucket combination (the shape expressions evaluated)."""
    out: "dict[str, tuple[str, tuple[int, ...]]]" = {}
    table = {Dim(n): v for n, v in values.items()}
    for b in doc["buffers"]:
        shape = []
        for e in b["shape"]:
            if _is_int(e):
                shape.append(e)
            else:
                p = sv._ExprParser(e, f"the shape of buffer '{b['name']}'")
                expr = p.expr()
                p.done()
                v = None if expr is None else eval_dim(expr, table)
                if v is None:
                    raise TilefishPlanError(f"the shape {e!r} of buffer '{b['name']}' has no value at {dict(values)}")
                shape.append(v)
        out[b["name"]] = (b["dtype"], tuple(shape))
    return out


# -- reading and validating a plan file -------------------------------------------------------------------------------------------------


def _bad(message: str) -> Any:
    if len(message) > 1000:  # a refusal quotes what it refuses, and what it refuses may be a list of a million entries
        message = message[:1000] + f"... ({len(message)} characters in all)"
    raise TilefishManifestError(f"plan.json: {message}")


def _keys(obj: Any, where: str, keys: "Sequence[str]", optional: "Sequence[str]" = ()) -> None:
    if not isinstance(obj, dict):
        _bad(f"{where} must be an object, got {type(obj).__name__}")
    missing = [k for k in keys if k not in obj]
    unknown = sorted(str(k) for k in set(obj) - set(keys) - set(optional))
    if missing or unknown:
        _bad(f"{where} must have exactly the fields {list(keys)}" + (f" (and optionally {list(optional)})" if optional else "") + (f"; missing {missing}" if missing else "") + (f"; unknown {unknown}" if unknown else ""))


def validate_doc(doc: Any, *, made: bool = False) -> None:
    """Strict reading of a plan document, with the rules of ``docs/en/plan-schema-1.md`` (raises :class:`~tilefish.errors.TilefishManifestError`).

    Structure and types of every field; the buffers (names, roles, dtypes, shapes over the dimensions, the arena offsets: aligned, inside the arena,
    and overlapping only where ``reuse`` allows it and the buffers' live ranges are disjoint); the buckets (exactly the combinations of ``dims``, in
    order) and the steps (the same kinds and bindings in every bucket, every view inside its buffer, a result bound to a buffer a step may write, a
    buffer written before it is read). What needs the manifest (that an entry exists and its pointers are what the arguments say) is
    :func:`check_against_manifest`. ``made``: the document of a plan that was only made (what ``jit`` runs), whose ``arch`` and
    ``manifest_digest`` are ``null``; every other rule is the same (:func:`plan` checks every plan it makes with it).
    """
    try:
        _validate(doc, made)
    except TilefishManifestError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError, RecursionError, TilefishError) as e:
        raise TilefishManifestError(f"plan.json is malformed: {type(e).__name__}: {e}") from None


def _validate(doc: Any, made: bool = False) -> None:
    _keys(doc, "the document", TOP_KEYS, OPTIONAL_TOP_KEYS)
    if "roles" in doc and (type(doc["roles"]) is not str or doc["roles"] != ROLES_DECLARED):
        _bad(f"roles is the string {ROLES_DECLARED!r} when present (the graph declares which parameters are inputs and which weights), got {doc['roles']!r}")
    explicit_buckets = False
    if "bucket_mode" in doc:
        if type(doc["bucket_mode"]) is not str or doc["bucket_mode"] != BUCKET_MODE_EXPLICIT:
            _bad(
                f"bucket_mode is the string {BUCKET_MODE_EXPLICIT!r} when present (buckets lists an explicit subset of the combinations of dims), "
                f"got {doc['bucket_mode']!r}"
            )
        explicit_buckets = True
    if doc["schema"] != PLAN_SCHEMA or type(doc["schema"]) is not str:
        _bad(f"schema must be the string {PLAN_SCHEMA!r}, got {doc['schema']!r}")
    if not isinstance(doc["tilefish"], str):
        _bad("tilefish must be a string")
    if not isinstance(doc["graph"], str) or not _NAME.match(doc["graph"]):
        _bad(f"graph must be an identifier, got {doc['graph']!r}")
    if made:  # a plan that was only made names no architecture and no manifest (a file always does)
        if doc["arch"] is not None or doc["manifest_digest"] is not None:
            _bad(f"a plan that was only made has null arch and manifest_digest, got {doc['arch']!r} and {doc['manifest_digest']!r}")
    elif not isinstance(doc["arch"], str) or not _ARCH.match(doc["arch"]):
        _bad(f"arch must look like 'sm_103', got {doc['arch']!r}")
    for key in ("plan_digest",) if made else ("manifest_digest", "plan_digest"):
        if not (isinstance(doc[key], str) and _HEX64.match(doc[key])):
            _bad(f"{key} must be 64 lowercase hex digits (a sha256), got {doc[key]!r}")
    if type(doc["reuse"]) is not bool:
        _bad(f"reuse must be true or false, got {doc['reuse']!r}")
    if not _is_int(doc["arena_alignment"]) or doc["arena_alignment"] != ARENA_ALIGNMENT:
        _bad(f"arena_alignment must be {ARENA_ALIGNMENT}, got {doc['arena_alignment']!r}")
    dims = doc["dims"]
    if not isinstance(dims, dict):
        _bad("dims must be an object")
    for n, vs in dims.items():
        if not _NAME.match(n):
            _bad(f"the dimension name {n!r} is not an identifier")
        if not isinstance(vs, list) or not vs or any(not _is_int(v) or v < 1 for v in vs) or vs != sorted(set(vs)):
            _bad(f"dims.{n} must be a non-empty, strictly increasing list of positive ints, got {vs!r}")
    # buffers
    buffers = doc["buffers"]
    if not isinstance(buffers, list) or not buffers:
        _bad("buffers must be a non-empty list")
    if len(buffers) > MAX_BUFFERS:
        _bad(f"a plan has at most {MAX_BUFFERS} buffers, this one has {len(buffers)}")
    by_name: "dict[str, dict[str, Any]]" = {}
    for i, b in enumerate(buffers):
        _keys(b, f"buffers[{i}]", BUFFER_KEYS)
        if not isinstance(b["name"], str) or not _NAME.match(b["name"]) or b["name"] in by_name:
            _bad(f"buffers[{i}].name must be a unique identifier, got {b['name']!r}")
        if b["role"] not in ROLES or type(b["role"]) is not str:
            _bad(f"buffers[{i}].role must be one of {list(ROLES)}, got {b['role']!r}")
        if b["dtype"] not in TORCH_DTYPE_NAMES or type(b["dtype"]) is not str:
            _bad(f"buffers[{i}].dtype must be one of {sorted(TORCH_DTYPE_NAMES)}, got {b['dtype']!r}")
        if not isinstance(b["shape"], list) or any(not (_is_int(e) and e >= 1) and not isinstance(e, str) for e in b["shape"]):
            _bad(f"buffers[{i}].shape must be a list of positive ints and dimension expressions")
        if not _is_int(b["bytes"]) or b["bytes"] < 1:
            _bad(f"buffers[{i}].bytes must be a positive int, got {b['bytes']!r}")
        if b["role"] in HOST_PLACED_ROLES:
            if b["offset"] is not None:
                where = "carried (the host places it in the arena's carried region)" if b["role"] == CARRIED else f"external (role {b['role']})"
                _bad(f"buffers[{i}] ('{b['name']}') is {where}: its offset must be null, not {b['offset']!r}")
        elif not _is_int(b["offset"]) or b["offset"] < 0 or b["offset"] % ARENA_ALIGNMENT:
            _bad(f"buffers[{i}] ('{b['name']}') lives in the arena: its offset must be a non-negative multiple of {ARENA_ALIGNMENT}, got {b['offset']!r}")
        by_name[b["name"]] = b
    if sum(1 for b in buffers if b["role"] == "workspace") > 1:
        _bad("at most one buffer has the role workspace")
    outputs = doc["outputs"]
    if (
        not isinstance(outputs, list)
        or any(not isinstance(o, str) or o not in by_name or by_name[o]["role"] != "output" for o in outputs)
        or len(set(outputs)) != len(outputs)
        or set(outputs) != {b["name"] for b in buffers if b["role"] == "output"}
    ):
        _bad("outputs must list the buffers of role output, each once, in the order the graph returns them")
    for b in buffers:
        if b["role"] == "devscalar" and b["shape"] != []:
            _bad(f"the devscalar '{b['name']}' is one element in device memory: its shape must be []")
        if b["role"] == "workspace" and (b["dtype"] != "u8" or len(b["shape"]) != 1 or not _is_int(b["shape"][0])):
            _bad(f"the workspace '{b['name']}' must be a u8 buffer with one static size")
    # buckets (counted before they are listed: a document must not make a reader build a list of 10**30 combinations)
    n_combos = math.prod(len(v) for v in dims.values())
    buckets = doc["buckets"]
    if explicit_buckets:
        if not isinstance(buckets, list) or not buckets or len(buckets) > MAX_BUCKETS:
            _bad(f"buckets must be a non-empty list of at most {MAX_BUCKETS} explicit bucket entries")
        if not dims or len(buckets) >= n_combos:
            _bad(
                "bucket_mode 'explicit' requires a strict subset of the Cartesian product of dims (omit bucket_mode when every combination is listed)"
            )
        dim_names = sorted(dims)
        allowed = {n: set(v) for n, v in dims.items()}
        seen_vals: "dict[str, set[int]]" = {n: set() for n in dim_names}
        combos: "list[dict[str, int]]" = []
        prev_key: "tuple[int, ...] | None" = None
        for bucket in buckets:
            _keys(bucket, "a bucket", ["values", "steps"])
            vals = bucket["values"]
            if (
                not isinstance(vals, dict)
                or set(vals) != set(dim_names)
                or any(not _is_int(vals[n]) or vals[n] not in allowed[n] for n in dim_names)
            ):
                _bad(f"an explicit bucket's values must map every dim in {dim_names} to an int in its dims list, got {vals!r}")
            key = tuple(vals[n] for n in dim_names)
            if prev_key is not None and key <= prev_key:
                _bad(f"explicit buckets must be unique and in strictly increasing lexicographic order by {dim_names}, got {vals!r}")
            prev_key = key
            for n in dim_names:
                seen_vals[n].add(vals[n])
            combos.append({n: vals[n] for n in dim_names})
        for n in dim_names:
            unused = sorted(allowed[n] - seen_vals[n])
            if unused:
                _bad(f"dims.{n} lists value(s) {unused} that appear in no explicit bucket")
    else:
        if n_combos > MAX_BUCKETS:
            _bad(f"dims have {n_combos} bucket combinations, more than the {MAX_BUCKETS} a plan may have")
        if not isinstance(buckets, list) or len(buckets) != n_combos:
            _bad(f"buckets must have one entry per combination of the dims ({n_combos}), in order")
        combos = bucket_combinations({n: v for n, v in dims.items()})
    sizes = {n: 0 for n in by_name}
    shapes_by_bucket: "list[dict[str, tuple[str, tuple[int, ...]]]]" = []
    for combo, bucket in zip(combos, buckets):
        if not explicit_buckets:
            _keys(bucket, "a bucket", ["values", "steps"])
            if bucket["values"] != combo or any(not _is_int(v) for v in bucket["values"].values()):
                _bad(f"the buckets must follow the combinations of the dims in order: expected {combo}, got {bucket['values']!r}")
        try:
            shapes = buffer_shapes(doc, combo)
        except TilefishPlanError as e:
            _bad(str(e))
        for n, (dtype, shape) in shapes.items():
            if any(d < 1 for d in shape):
                _bad(f"the shape of '{n}' at {combo} has a non-positive size {list(shape)}")
            sizes[n] = max(sizes[n], math.prod(shape) * _itemsize(dtype))
        shapes_by_bucket.append(shapes)
    for n, b in by_name.items():
        if b["bytes"] != sizes[n]:
            _bad(f"buffers '{n}': bytes must be the largest size of its shape over the buckets ({sizes[n]}), got {b['bytes']}")
    # steps
    n_steps = len(buckets[0]["steps"]) if isinstance(buckets[0].get("steps"), list) else 0
    if n_steps > MAX_STEPS:
        _bad(f"a bucket has at most {MAX_STEPS} steps, this one has {n_steps}")
    skeleton: "list[Any] | None" = None
    first: "dict[str, int]" = {}
    last: "dict[str, int]" = {}
    for bi, (bucket, shapes) in enumerate(zip(buckets, shapes_by_bucket)):
        steps = bucket["steps"]
        if not isinstance(steps, list) or len(steps) != n_steps:
            _bad(f"every bucket must have the same number of steps ({n_steps})")
        shape_of = {n: s for n, (_, s) in shapes.items()}
        this: "list[Any]" = []
        for si, st in enumerate(steps):
            is_copy = isinstance(st, dict) and type(st.get("kind")) is str and st.get("kind") == "copy"
            is_memset = isinstance(st, dict) and type(st.get("kind")) is str and st.get("kind") == "memset"
            if is_copy:  # a copy step: no entry, no workspace
                _keys(st, f"step #{si}", COPY_KEYS)
            elif is_memset:  # a memset step: no entry, no workspace
                _keys(st, f"step #{si}", MEMSET_KEYS)
            else:
                _keys(st, f"step #{si}", STEP_KEYS, ["workspace", "given"])
                if not isinstance(st["entry"], str) or not sv._STEM.match(st["entry"]):
                    _bad(f"step #{si}: entry must be a manifest stem such as 'gemm.M64', got {st['entry']!r}")
            if st["kind"] not in KINDS or type(st["kind"]) is not str:
                _bad(f"step #{si}: kind must be one of {list(KINDS)}, got {st['kind']!r}")
            if st["kind"] == "library" and "workspace" not in st:  # (a kernel step has one when its entry has a global scratch: check_against_manifest)
                _bad(f"step #{si}: a step of kind 'library' has a workspace")
            if "workspace" in st:
                ws = by_name.get(st["workspace"])
                if ws is None or ws["role"] != "workspace":
                    _bad(f"step #{si}: workspace must name the buffer of role workspace, got {st['workspace']!r}")
            given_names: "tuple[str, ...]" = ()
            if "given" in st:  # the values of a prebuilt binary's fixed arguments per call (check_against_manifest: exactly the entry's)
                g = st["given"]
                if st["kind"] != "kernel" or not isinstance(g, dict) or not g or len(g) > MAX_ARGS:
                    _bad(f"step #{si}: given is a non-empty object of at most {MAX_ARGS} values, on a step of kind 'kernel' only")
                for k, v in g.items():
                    if not _NAME.match(k) or not _is_int(v):
                        _bad(f"step #{si}: given maps argument names to ints, got {k!r}: {v!r}")
                given_names = tuple(sorted(g))
            if not isinstance(st["args"], list) or not st["args"] or len(st["args"]) > MAX_ARGS:
                _bad(f"step #{si}: args must be a non-empty list of at most {MAX_ARGS} arguments")
            names_here = []
            for ai, a in enumerate(st["args"]):
                _keys(a, f"step #{si} args[{ai}]", ["name", "binding"], ["view"])
                if not isinstance(a["name"], str) or not _NAME.match(a["name"]):
                    _bad(f"step #{si} args[{ai}]: name must be an identifier")
                b = by_name.get(a["binding"]) if isinstance(a["binding"], str) else None
                if b is None:
                    _bad(f"step #{si} args[{ai}]: binding {a['binding']!r} is not a buffer")
                if b["role"] == "workspace":
                    _bad(f"step #{si} args[{ai}]: the workspace is not an argument, it is the workspace field of a step")
                names_here.append((a["name"], a["binding"]))
                if "view" in a:
                    v = a["view"]
                    _keys(v, f"step #{si} args[{ai}].view", ["shape", "strides", "offset"])
                    if (
                        not isinstance(v["shape"], list)
                        or not isinstance(v["strides"], list)
                        or len(v["shape"]) != len(v["strides"])
                        or any(not _is_int(x) or x < 1 for x in v["shape"])
                        or any(not _is_int(x) or x < 0 for x in v["strides"])
                        or not _is_int(v["offset"])
                        or v["offset"] < 0
                    ):
                        _bad(f"step #{si} args[{ai}].view must be {{shape: positive ints, strides: non-negative ints (same length), offset: non-negative int}}")
                    if v["offset"] + extent_elements(v["shape"], v["strides"]) > math.prod(shape_of[a["binding"]]):
                        _bad(f"step #{si} args[{ai}]: the view reaches past the end of buffer '{a['binding']}' at {bucket['values']}")
                    if b["role"] == "devscalar":
                        _bad(f"step #{si} args[{ai}]: a devscalar is bound whole, without a view")
            if len({a for a, _ in names_here}) != len(names_here):
                _bad(f"step #{si}: the argument names must be distinct, got {[a for a, _ in names_here]}")
            if is_copy:  # src then dst, dense, one dtype and one count, not overlapping; dst a buffer a step may write
                problem = copy_problem(st["args"], shapes)
                if problem is not None:
                    _bad(f"step #{si} at {bucket['values']}: {problem}")
                dst = by_name[st["args"][1]["binding"]]
                if dst["role"] not in WRITABLE_ROLES:
                    _bad(f"step #{si}: a copy step writes '{dst['name']}', whose role is {dst['role']}")
            if is_memset:  # one dense dst, a buffer a step may write
                problem = memset_problem(st["args"], shapes)
                if problem is not None:
                    _bad(f"step #{si} at {bucket['values']}: {problem}")
                dst = by_name[st["args"][0]["binding"]]
                if dst["role"] not in WRITABLE_ROLES:
                    _bad(f"step #{si}: a memset step writes '{dst['name']}', whose role is {dst['role']}")
            this.append((st["kind"], st.get("workspace"), tuple(names_here), given_names))
            if bi == 0:
                for a in st["args"]:
                    n = a["binding"]
                    first.setdefault(n, si)
                    last[n] = si
        if skeleton is None:
            skeleton = this
        elif this != skeleton:
            _bad(f"bucket {bucket['values']} has other kinds, workspaces, argument names or bindings (or names of given values) than the first bucket: only the entries, the views and the given values may differ")
    uses_workspace = any("workspace" in st for st in buckets[0]["steps"])
    if uses_workspace != any(b["role"] == "workspace" for b in buffers):
        _bad("there is a buffer of role workspace exactly when some step has a workspace (a library step, a kernel step with a global scratch)")
    # the arena: every region inside, overlaps only where the live ranges are disjoint
    arena = [b for b in buffers if b["role"] in ARENA_ROLES]
    end = max((b["offset"] + align_up(b["bytes"]) for b in arena), default=0)
    if not _is_int(doc["arena_bytes"]) or doc["arena_bytes"] != align_up(end):
        _bad(f"arena_bytes must be the end of the last region rounded up to {ARENA_ALIGNMENT} ({align_up(end)}), got {doc['arena_bytes']!r}")
    # A sweep over the regions by offset, in O(n log n): the regions that cover the current offset are the *active* ones. A region that may not share (reuse is false, or it is not an
    # intermediate that some step uses) must start with no active region and have none start under it; the ones that may share must have pairwise disjoint live ranges, which
    # is kept as a sorted list of ranges (disjoint, so a new range only has to be compared with its two neighbours).
    heap: "list[tuple[int, int, str, tuple[int, int, str] | None]]" = []  # (end of region, sequence, name, its live range if it shares)
    lives: "list[tuple[int, int, str]]" = []
    exclusive = ""  # the name of an active region that may not share, if there is one
    for seq, b in enumerate(sorted(arena, key=lambda r: (r["offset"], r["bytes"]))):
        while heap and heap[0][0] <= b["offset"]:
            _, _, gone, span = heapq.heappop(heap)
            if span is not None:
                del lives[bisect.bisect_left(lives, span)]
            elif gone == exclusive:
                exclusive = ""
        name = b["name"]
        shares = bool(doc["reuse"]) and b["role"] == "intermediate" and name in first
        overlap = "overlap, which only reuse=true allows, and only for two intermediates that no step uses together"
        if not shares:
            if heap:
                _bad(f"the regions of '{name}' and '{heap[0][2]}' {overlap}")
            span = None
            exclusive = name
        else:
            if exclusive:
                _bad(f"the regions of '{name}' and '{exclusive}' {overlap}")
            span = (first[name], last[name], name)
            at = bisect.bisect_left(lives, span)
            for neighbour in (lives[at - 1] if at else None, lives[at] if at < len(lives) else None):
                if neighbour is not None and neighbour[0] <= span[1] and span[0] <= neighbour[1]:
                    _bad(f"the regions of '{name}' and '{neighbour[2]}' {overlap}")
            lives.insert(at, span)
        heapq.heappush(heap, (b["offset"] + align_up(b["bytes"]), seq, name, span))
    # (that an intermediate or an output is written before it is read needs the access of each pointer, which the manifest has: check_against_manifest)


def check_against_manifest(doc: "Mapping[str, Any]", manifest: Any) -> None:
    """Check a plan document against the manifest it names: the digest, and for every step that the entry exists on the plan's architecture with the
    kind the step says, and that the pointers of its ABI are the arguments the step binds (count, names, dtype, rank, access, and which buffers
    may be written); a buffer is written before it is read; every output is written by some step of every bucket. Raises
    :class:`~tilefish.errors.TilefishManifestError`."""
    if manifest.digest != doc["manifest_digest"]:
        _bad(
            f"the plan was built against the manifest with digest {doc['manifest_digest']}, but the manifest in {str(manifest.directory)!r} has digest "
            f"{manifest.digest}: the plan is refused (export it again, or restore the manifest it was built with)"
        )
    arch = doc["arch"]
    by_name = {b["name"]: b for b in doc["buffers"]}
    for bucket in doc["buckets"]:
        # provided by the caller, by the host (a device scalar) or by an earlier execution on the arena (a carried buffer, section 15.2)
        written: "set[str]" = {b["name"] for b in doc["buffers"] if b["role"] in PROVIDED_ROLES}
        for si, st in enumerate(bucket["steps"]):
            if st["kind"] == "copy":  # no entry: it reads src and writes dst (validate_doc held it to its rules)
                src, dst = (a["binding"] for a in st["args"])
                if src not in written:
                    _bad(f"step #{si} (copy) of bucket {bucket['values']}: argument 'src' reads '{src}' before any step has written it")
                written.add(dst)
                continue
            if st["kind"] == "memset":  # no entry: it writes dst (validate_doc held it to its rules)
                written.add(st["args"][0]["binding"])
                continue
            stem = st["entry"]
            where = f"step #{si} ({stem}) of bucket {bucket['values']}"
            if st["kind"] == "kernel":
                artifact = manifest.get(stem, arch)
                if artifact is None:
                    _bad(f"{where}: the manifest has no kernel '{stem}' for {arch}")
                # the tensors of the binary: its pointers and its TMA descriptors (a step binds a descriptor's tensor as it binds a pointer's; a CuTe DSL kernel's too)
                pointers = [p for p in artifact.entry["abi"]["params"] if p["kind"] in ("pointer", "tensordesc", "tensormap")]
                # the fixed arguments per call of a prebuilt binary: the step gives a value for every one of them, of its type, and for nothing else
                wanted = {p["name"]: p["type"] for p in artifact.entry["abi"]["params"] if p["kind"] == "given"}
                values = st.get("given", {})
                if set(values) != set(wanted):
                    _bad(f"{where}: the binary takes the fixed arguments per call {sorted(wanted)}, the step gives {sorted(values)}")
                for k, v in values.items():
                    lo, hi = (-(1 << 31), (1 << 31) - 1) if wanted[k] == "i32" else (-(1 << 63), (1 << 63) - 1)
                    if not lo <= v <= hi:
                        _bad(f"{where}: the value {v} of '{k}' does not fit the {wanted[k]} the binary takes")
                # a kernel with a global scratch is given the plan's workspace (whose size for the launch a host checks when it prepares the bucket:
                # it depends on the grid); any other kernel step has none
                scratch = artifact.entry["launch"].get("global_scratch_size", 0)
                if bool(scratch) != ("workspace" in st):
                    _bad(
                        f"{where}: the binary has {scratch} bytes of global scratch per CTA, and the step "
                        + ("has no workspace" if scratch else "has a workspace (only a binary with a global scratch takes one)")
                    )
            else:
                entry = manifest.library_entry(stem, arch)
                if entry is None:
                    _bad(f"{where}: the manifest has no library entry '{stem}' for {arch}")
                pointers = entry["abi"]["params"]
                ws = by_name[st["workspace"]]
                if ws["bytes"] < entry["workspace_bytes"]:
                    _bad(f"{where}: the workspace '{ws['name']}' has {ws['bytes']} bytes, but the entry needs {entry['workspace_bytes']}")
            if len(pointers) != len(st["args"]):
                _bad(f"{where}: the binary takes {len(pointers)} pointers ({', '.join(p['name'] for p in pointers)}), the step binds {len(st['args'])}")
            for p, a in zip(pointers, st["args"]):
                buf = by_name[a["binding"]]
                if p["name"] != a["name"]:
                    _bad(f"{where}: argument '{a['name']}' is bound where the binary has '{p['name']}'")
                if p["dtype"] != buf["dtype"]:
                    _bad(f"{where}: argument '{a['name']}' is bound to '{buf['name']}' ({buf['dtype']}), but the binary takes {p['dtype']}")
                rank = len(a["view"]["shape"]) if "view" in a else len(buf["shape"])
                if rank != len(p["shape"]):
                    _bad(f"{where}: argument '{a['name']}' has rank {rank}, but the binary takes rank {len(p['shape'])}")
                if (p["shape"] == []) != (buf["role"] == "devscalar"):
                    _bad(f"{where}: argument '{a['name']}': a device scalar (a pointer of shape []) is bound to the buffer of role devscalar, and only it")
                writes = p["access"] in ("out", "inout")
                if writes and buf["role"] not in WRITABLE_ROLES:
                    _bad(f"{where}: argument '{a['name']}' is written by the binary but bound to '{buf['name']}', whose role is {buf['role']}")
                if p["access"] != "out" and buf["name"] not in written:
                    _bad(f"{where}: argument '{a['name']}' reads '{buf['name']}' before any step has written it")
                if writes:
                    written.add(buf["name"])
        unwritten = [o for o in doc["outputs"] if o not in written]
        if unwritten:  # a result no step writes would be returned as whatever the caller's (or a fresh) tensor held
            _bad(f"bucket {bucket['values']}: no step writes the output '{unwritten[0]}' (every returned value is written by a step of every bucket)")


def check_anchor(pin: "str | None", trust_directory: bool) -> None:
    """A replay of a plan needs exactly one trust anchor: ``pin`` or ``trust_directory=True``."""
    from .errors import TilefishRuntimeError

    if pin is not None and trust_directory:
        raise TilefishRuntimeError("pass either pin= (a plan with another digest is refused) or trust_directory=True (whatever the directory holds is accepted), not both")
    if pin is None and not trust_directory:
        raise TilefishRuntimeError(
            "replaying a plan needs a trust anchor: the digests in a plan directory sit next to the files they describe, so whoever can write the "
            "directory can make a replay run any binary. Pass pin=<the plan's digest> (Plan.digest, which export returns; keep it somewhere you trust), "
            "or trust_directory=True to run whatever the directory holds"
        )


def load_plan(
    path: "str | pathlib.Path",
    graph: GraphOp,
    *,
    pin: "str | None" = None,
    trust_directory: bool = False,
    instrumented: bool = False,
    manifest: Any = None,
) -> Plan:
    """Load the plan of ``graph`` from an exported directory (or its ``plan.json``) for a replay, and refuse everything that is not it.

    The plan needs a trust anchor like a manifest does: ``pin`` (the digest of the plan, :attr:`Plan.digest`, which pins the manifest it was built
    against and so every binary) or ``trust_directory=True``. Then, in this order: ``plan.json`` is read strictly and its digest is checked against
    the pin and against the ``plan_digest`` it carries (an edited plan is refused here); the manifest next to it is loaded (every cubin checked) and
    its digest must be the ``manifest_digest`` the plan names; every step must be what the manifest's entries say (:func:`check_against_manifest`);
    and the document must be exactly the plan this process derives from ``graph`` for the same buckets (:meth:`Plan.stale_reason`): a graph that
    changed since the export is refused, as a kernel that changed is. Raises :class:`~tilefish.errors.TilefishManifestError` (a
    :class:`~tilefish.errors.TilefishRuntimeError`). The plan of an instrumented export (``docs/en/instrument.md``) is refused unless ``instrumented=True``.

    ``manifest`` is the manifest of the directory as the caller already loaded and verified it (``Manifest.load``, every cubin checked): the plans of a
    set share it instead of each loading every binary again (an export of a set of many plans reads the set back plan by plan). It is held to the same
    checks: its directory must be the plan's, and its digest the one the plan names.
    """
    from ._manifest import Manifest

    check_anchor(pin, trust_directory)
    if not isinstance(graph, GraphOp) or isinstance(graph, KernelOp):
        raise TilefishPlanError(f"a plan is loaded for a @tilefish.graph, got {graph!r}")
    path = pathlib.Path(path)
    directory = path if path.is_dir() else path.parent
    if path.is_dir() and (directory / plan_file_name(graph.graph.name)).is_file():  # a directory of a plan set: the graph's own file
        path = directory / plan_file_name(graph.graph.name)
    set_pin = None
    if pin is not None and (directory / PLAN_SET_NAME).is_file():  # the pin may be the digest of the plan set that lists this plan
        index = read_plan_set(directory)
        if index["set_digest"] == pin:
            listed = index["plans"].get(graph.graph.name)
            if listed is None:
                raise TilefishManifestError(
                    f"the plan set in {str(directory)!r} (the one pinned) lists no plan of graph '{graph.graph.name}'; it has {_brief(sorted(index['plans']))}"
                )
            set_pin, pin = pin, listed
            path = directory / plan_file_name(graph.graph.name)
    doc = read_plan(path, pin=pin)
    if doc["graph"] != graph.graph.name:
        raise TilefishManifestError(f"the plan in {str(directory)!r} is the plan of graph '{doc['graph']}', not of '{graph.graph.name}'")
    if set_pin is not None and doc["manifest_digest"] != index["manifest_digest"]:
        raise TilefishManifestError(f"the plan of graph '{graph.graph.name}' was built against the manifest {doc['manifest_digest']}, not the one of its plan set")
    if manifest is None:
        manifest = Manifest.load(directory, instrumented=instrumented)
    elif pathlib.Path(manifest.directory).resolve() != directory.resolve():
        raise TilefishManifestError(
            f"the manifest given for the plan in {str(directory)!r} is the one in {str(manifest.directory)!r}: a plan is checked against the manifest next to it"
        )
    elif manifest.instrumented and not instrumented:
        raise TilefishManifestError(
            f"the manifest in {str(directory)!r} is an instrumented export (docs/en/instrument.md): its plans are loaded with instrumented=True"
        )
    check_against_manifest(doc, manifest)
    buckets_arg: Any = (
        [dict(b["values"]) for b in doc["buckets"]]
        if doc.get("bucket_mode") == BUCKET_MODE_EXPLICIT
        else {n: v for n, v in doc["dims"].items()}
    )
    try:
        derived = _plan_impl(graph, buckets_arg, reuse=doc["reuse"], self_check=False)
    except (TilefishPlanError, TilefishPreconditionError) as e:  # the graph (or an operator it calls) is not what it was: the plan on disk is stale
        from ._fusion import other_version_of_plan

        version = other_version_of_plan(graph, doc, lambda g: _plan_impl(g, buckets_arg, reuse=doc["reuse"], self_check=False))
        raise TilefishManifestError(
            f"the plan in {str(directory)!r} is not the plan of graph '{graph.graph.name}' as this process holds it: the graph can no longer be planned for the "
            f"same buckets ({str(e)[:400]}); " + (version if version else "export it again (and pin the new plan)")
        ) from e
    why = derived.stale_reason(doc)
    if why is not None:
        from ._fusion import other_version_of_plan

        version = other_version_of_plan(graph, doc, lambda g: _plan_impl(g, buckets_arg, reuse=doc["reuse"], self_check=False))
        raise TilefishManifestError(
            f"the plan in {str(directory)!r} is not the plan of graph '{graph.graph.name}' as this process holds it: {why}; "
            + (version if version else "the graph (or an operator it calls) changed since the plan was exported, so its steps are stale: export it again (and pin the new plan)")
        )
    loaded = derived.with_document(doc)
    loaded.directory = directory
    loaded.manifest = manifest
    loaded.set_digest = set_pin
    manifest.pinned = pin is not None
    from . import _native

    plan_file = path / PLAN_NAME if path.is_dir() else path
    loaded._native = _native.NativeLaunchPlan.load_with_manifest(
        str(plan_file),
        manifest.native_manifest(),
        pin=pin,
        trust_directory=(pin is None),
    )
    return loaded


# -- a plan set: several plans over one manifest ----------------------------------------------------------------------------------------

PLAN_SET_SCHEMA = "tilefish.plan-set.v1"
PLAN_SET_NAME = "plans.json"
SET_DIGEST_TAG = b"tilefish.plan-set-digest.v1\0"
SET_KEYS = "schema tilefish arch manifest_digest plans set_digest".split()
MAX_PLANS = 1 << 16


def plan_file_name(graph: str) -> str:
    """The file of the plan of graph ``graph`` in a directory of a plan set: ``<graph>.plan.json``, next to the shared ``manifest.json``."""
    return f"{graph}.plan.json"


def set_digest(doc: "Mapping[str, Any]") -> str:
    """The sha256 (lowercase hex) of a plan set's index via Rust `tilefish::plan_set_digest` (single source of truth)."""
    from . import _native

    if not isinstance(doc, dict):
        raise TilefishManifestError(f"the plan set cannot be digested, it is not plain JSON data: expected dict, got {type(doc).__name__}")
    return _native.plan_set_digest(doc)


def validate_set(doc: Any) -> None:
    """The rules of a plan set's index: exactly its keys, the schema, an architecture, the manifest's digest, and a non-empty object of graph names
    (identifiers) to plan digests."""

    def bad(message: str) -> Any:
        raise TilefishManifestError(f"plans.json: {message[:1000]}")

    if not isinstance(doc, dict):
        bad(f"the document must be an object, got {type(doc).__name__}")
    missing, unknown = [k for k in SET_KEYS if k not in doc], sorted(str(k) for k in set(doc) - set(SET_KEYS))
    if missing or unknown:
        bad(f"the document must have exactly the fields {SET_KEYS}" + (f"; missing {missing}" if missing else "") + (f"; unknown {unknown}" if unknown else ""))
    if type(doc["schema"]) is not str or doc["schema"] != PLAN_SET_SCHEMA:
        bad(f"schema must be the string {PLAN_SET_SCHEMA!r}, got {doc['schema']!r}")
    if not isinstance(doc["tilefish"], str):
        bad("tilefish must be a string")
    if not isinstance(doc["arch"], str) or not _ARCH.match(doc["arch"]):
        bad(f"arch must look like 'sm_103', got {doc['arch']!r}")
    for key in ("manifest_digest", "set_digest"):
        if not (isinstance(doc[key], str) and _HEX64.match(doc[key])):
            bad(f"{key} must be 64 lowercase hex digits (a sha256), got {doc[key]!r}")
    plans = doc["plans"]
    if not isinstance(plans, dict) or not plans or len(plans) > MAX_PLANS:
        bad(f"plans must be a non-empty object of at most {MAX_PLANS} graph names to plan digests")
    for name, digest in plans.items():
        if not _NAME.match(name) or not (isinstance(digest, str) and _HEX64.match(digest)):
            bad(f"plans maps graph names (identifiers) to plan digests (64 lowercase hex digits), got {name!r}: {digest!r}")


def _parse_strict_plan_json(text: str, what: str, file: pathlib.Path) -> Any:
    """Parse strict JSON via Rust ``tilefish._native.parse_strict_json`` and enforce double-exact integers (|n| <= 2**53)."""
    from . import _native

    try:
        doc = _native.parse_strict_json(text)
    except TilefishManifestError as e:
        msg = str(e)
        if "does not fit 64 bits" in msg:
            num = msg.removeprefix("the integer ").removesuffix(" does not fit 64 bits")
            raise TilefishManifestError(
                f"the {what} is not strict JSON: the integer {num[:40]}{'...' if len(num) > 40 else ''} does not fit a double (at most 2**53 in magnitude)"
            ) from None
        if "does not fit" in msg or "constant " in msg or "twice" in msg or "nested too deeply" in msg:
            raise TilefishManifestError(f"the {what} is not strict JSON: {msg}") from None
        raise TilefishManifestError(f"the {what} {str(file)!r} is not valid JSON: {msg}") from None
    stack: "list[Any]" = [doc]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
        elif type(node) is int and abs(node) > MAX_INT:
            s = str(node)
            raise TilefishManifestError(
                f"the plan is not strict JSON: the integer {s[:40]}{'...' if len(s) > 40 else ''} does not fit a double (at most 2**53 in magnitude)"
            )
    return doc


def read_plan_set(directory: "str | pathlib.Path", *, pin: "str | None" = None) -> "dict[str, Any]":
    """Read the index of a plan set (``<directory>/plans.json``): strict JSON, its digest against ``pin`` when given and against the ``set_digest`` it
    carries, then :func:`validate_set`. Returns the document. Raises :class:`~tilefish.errors.TilefishManifestError`."""
    file = pathlib.Path(directory) / PLAN_SET_NAME
    try:
        if file.is_symlink():
            raise TilefishManifestError(f"{str(file)!r} is a symbolic link; refusing to read through it")
        size = file.stat().st_size
        if size > MAX_PLAN_BYTES:
            raise TilefishManifestError(f"the plan set {str(file)!r} is {size} bytes, more than the {MAX_PLAN_BYTES} it may have")
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise TilefishManifestError(f"cannot read the plan set {str(file)!r}: {e}") from e
    doc = _parse_strict_plan_json(text, "plan set", file)
    if not isinstance(doc, dict) or type(doc.get("schema")) is not str or doc["schema"] != PLAN_SET_SCHEMA:
        raise TilefishManifestError(f"{str(file)!r} is not a tilefish plan set of schema {PLAN_SET_SCHEMA!r}")
    if pin is not None and not (isinstance(pin, str) and _HEX64.match(pin)):
        raise TilefishManifestError(f"pin= is the 64 lowercase hex digits of a plan set digest, got {pin!r}")
    found = set_digest(doc)
    if pin is not None and found != pin:
        raise TilefishManifestError(f"the plan set in {str(file)!r} has digest {found}, but the pin is {pin}: it is not the plan set that was pinned")
    if doc.get("set_digest") != found:
        raise TilefishManifestError(f"the plan set in {str(file)!r} was edited: its set_digest says {doc.get('set_digest')!r}, but its content has digest {found}")
    validate_set(doc)
    return doc


class PlanSet:
    """Several plans exported to one directory with **one manifest** (``tilefish.runtime.export([g1, g2, ...], directory)``): ``<graph>.plan.json`` per
    graph and ``plans.json``, the index that lists the digest of every plan. ``digest`` (the index's ``set_digest``) pins every plan, their manifest and
    every binary; ``plans`` are the plans loaded back (``plans["g1"]``, each also pinned by its own digest)."""

    def __init__(self, doc: "dict[str, Any]", directory: pathlib.Path, plans: "dict[str, Plan]") -> None:
        self.doc = doc
        self.directory = directory
        self.plans = plans
        self._native: Any = None

    def native_plan_set(self, *, pin: "str | None" = None, trust_directory: bool = False, instrumented: bool = False) -> Any:
        """Return the verified Rust `NativePlanSet` handle for this plan set directory."""
        if self._native is None or pin is not None or instrumented:
            from . import _native

            use_pin = pin if pin is not None else self.digest
            self._native = _native.NativePlanSet.load(
                str(self.directory),
                pin=None if trust_directory and pin is None else use_pin,
                trust_directory=trust_directory and pin is None,
                instrumented=instrumented,
            )
        return self._native

    @property
    def digest(self) -> str:
        return self.doc["set_digest"]

    @property
    def manifest_digest(self) -> str:
        return self.doc["manifest_digest"]

    def __getitem__(self, name: str) -> Plan:
        return self.plans[name]

    def __repr__(self) -> str:
        return f"<PlanSet of {len(self.plans)} plans, manifest {self.manifest_digest[:12]}, digest {self.digest[:12]}>"


MAX_INT = 1 << 53  # the integers a double holds exactly: a plan number is read as one in every language


def read_plan(path: "str | pathlib.Path", *, pin: "str | None" = None) -> "dict[str, Any]":
    """Read ``plan.json`` (a directory holding it, or the file): strict JSON, the digest checked against the ``plan_digest`` it carries and against
    ``pin`` when given, then every rule of :func:`validate_doc`. Returns the document. Raises :class:`~tilefish.errors.TilefishManifestError`."""
    path = pathlib.Path(path)
    file = path / PLAN_NAME if path.is_dir() else path
    try:
        size = file.stat().st_size
        if size > MAX_PLAN_BYTES:
            raise TilefishManifestError(f"the plan {str(file)!r} is {size} bytes, more than the {MAX_PLAN_BYTES} a plan may have")
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise TilefishManifestError(f"cannot read the plan {str(file)!r}: {e}") from e
    doc = _parse_strict_plan_json(text, "plan", file)
    if not isinstance(doc, dict) or type(doc.get("schema")) is not str or doc["schema"] != PLAN_SCHEMA:
        raise TilefishManifestError(f"{str(file)!r} is not a tilefish plan of schema {PLAN_SCHEMA!r} (schema {doc.get('schema') if isinstance(doc, dict) else None!r})")
    if pin is not None and not (isinstance(pin, str) and _HEX64.match(pin)):
        raise TilefishManifestError(f"pin= is the 64 lowercase hex digits of a plan digest, got {pin!r}")
    found = plan_digest(doc)
    if pin is not None and found != pin:
        raise TilefishManifestError(
            f"the plan in {str(file)!r} has digest {found}, but the pin is {pin}: it is not the plan that was pinned (it was changed, or it is another export)"
        )
    if doc.get("plan_digest") != found:
        raise TilefishManifestError(
            f"the plan in {str(file)!r} was edited: its plan_digest says {doc.get('plan_digest')!r}, but its content has digest {found}"
        )
    validate_doc(doc)
    return doc
