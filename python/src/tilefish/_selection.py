"""What chose each operator's implementation: the ``selections`` of a lock and of ``selection.json`` (``docs/en/guide/locked-export.md``).

A declaration says which implementation runs, or leaves it to tilefish: ``by_arch=`` (an implementation per architecture), ``by_bucket=`` (a
configuration per bucket), ``algos=`` (an imported table of cuBLASLt algorithms or cuDNN pins) against a library's heuristic, and tilefish's own rules
(the warps of a generated kernel, the regions of a graph's fusion). An export writes, next to the manifest, ``selection.json``: per architecture, one
record per **choice point** (a declared extern, a ``by_arch`` op counted once; a kernel tilefish generated; a library declaration), with

* ``candidates``: what the declaration offers, as declared (each ``by_arch`` implementation with its kernel, its launch and its ``by_bucket``
  configurations; the tables of an ``algos=`` declaration, or the heuristic and what it is asked);
* ``chosen``: what this export took, grouped over the buckets that took the same (``at``), with ``chosen_by`` (who decided: ``by_arch``,
  ``by_bucket``, ``algos``, ``heuristic:<posture>``, ``rule:<name>``, or ``call``, an operator with no declared alternative that the code called),
  the readable configuration of a library pin (a cuBLASLt algorithm's nine attributes, a cuDNN engine and its knobs) and the ``entries`` it made;
* ``made_by``, for an operator tilefish made: a fused region, an extern with an epilogue hook, a cuBLASLt matmul with an epilogue.

The file is outside every digest (no host reads it) and a lock holds it, with the selections of its architecture copied into the lock
(``tilefish._lock``). Everything in it is made from the declarations, but for the configuration of a cuBLASLt pin, which cuBLASLt decodes on the
device (:func:`decode_algo`): a locked export, with no device, makes the file again from the declarations and the lock's configurations, and is
refused when the lock says otherwise.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Iterable

from .errors import TilefishBuildError, TilefishLockError

SCHEMA = "tilefish.selection.v1"
FILE_NAME = "selection.json"
CHOSEN_BY = re.compile(r"(by_arch|by_bucket|algos|call|measured|heuristic:[a-z_0-9]+|rule:[a-z0-9.\-]+)(, (by_bucket))?\Z")
# cudnnBackendKnobType_t (cudnn_graph.h of cuDNN 9.10.2): the names of a backend pin's knob types
KNOB_NAMES = (
    "SPLIT_K", "SWIZZLE", "TILE_SIZE", "USE_TEX", "EDGE", "KBLOCK", "LDGA", "LDGB", "CHUNK_K", "SPLIT_H", "WINO_TILE", "MULTIPLY", "SPLIT_K_BUF",
    "TILEK", "STAGES", "REDUCTION_MODE", "CTA_SPLIT_K_MODE", "SPLIT_K_SLC", "IDX_MODE", "SLICED", "SPLIT_RS", "SINGLEBUFFER", "LDGC", "SPECFILT",
    "KERNEL_CFG", "WORKSPACE", "TILE_CGA", "TILE_CGA_M", "TILE_CGA_N", "BLOCK_SIZE", "OCCUPANCY", "ARRAY_SIZE_PER_THREAD", "NUM_C_PER_BLOCK",
    "SPLIT_COLS", "TILE_ROWS", "TILE_COLS", "LOAD_SIZE", "CTA_COUNT", "STREAM_K", "SPLIT_P_SLC", "TILE_M", "TILE_N", "WARP_SPEC_CFG",
)  # fmt: skip


def decode_algo(algo: str) -> "dict[str, int]":
    """The nine configuration attributes of a pinned cuBLASLt algorithm, read back by the library (``cublasLtMatmulAlgoConfigGetAttribute``): an export
    on the device asks it; a locked export never does."""
    from . import _cublaslt

    return _cublaslt.algo_info(algo)


# -- the texts ---------------------------------------------------------------------------------------------------------------------------------


def _value(v: Any) -> str:
    from .dims import DimExpr

    return str(v) if isinstance(v, DimExpr) else json.dumps(v) if isinstance(v, str) else repr(v)


def _grid(grid: Any) -> str:
    from .decorators import grid_to_string

    return "none" if grid is None else grid_to_string(grid)


def _consts(ext: Any, overrides: "dict[str, Any] | None" = None) -> str:
    from .signature import MISSING

    out = []
    for p in ext.signature.consts:
        v = (overrides or {}).get(p.name, p.default)
        out.append(f"{p.name}=given per call" if v is MISSING else f"{p.name}={_value(v)}")
    return " ".join(out)


def _warps(n: int) -> str:
    return f"{n} warp" + ("" if n == 1 else "s")


def _arch_key(a: str) -> "tuple[int, str]":
    return (int(a[3:]) if a[3:].isdigit() else 0, a)


def kernel_text(ext: Any) -> str:
    """What an extern launches: ``triton module:function``, ``gluon module:function``, a prebuilt binary's kind, symbol and digest, a CuTe DSL host."""
    b = ext.binary
    if b is None:
        return f"{ext.language} {ext.triton}"
    if b.kind == "cute":
        return f"cute {b.spec_section().get('host', ext.name)}"
    digest = next(iter(b.digests.values()))
    return f"{b.kind} {b.symbol} (sha256 {digest[:16]})" if b.kind == "ptx" else f"cubin {b.symbol} ({', '.join(f'{a} sha256 {d[:16]}' for a, d in b.digests.items())})"


def launch_text(ext: Any, warps: bool = True) -> str:
    """How an extern is compiled and launched, as declared: its grid, warps and stages (or a prebuilt binary's block and shared memory), and the
    value of every const parameter."""
    b = ext.binary
    if b is not None and b.kind == "cute":
        return "the launch the DSL compiled, captured on the device"
    parts = [f"grid {_grid(ext.grid)}"]
    if b is not None:
        parts += [f"block {list(b.block)}", f"{b.shared} B shared"]
        if tuple(b.cluster) != (1, 1, 1):
            parts.append(f"cluster {list(b.cluster)}")
    else:
        parts += [_warps(ext.num_warps) if warps else "warps per bucket", f"{ext.num_stages} stages"]
        if ext.num_ctas != 1:
            parts.append(f"{ext.num_ctas} CTAs")
    if ext.persistent is not None:
        parts.append("persistent")
    if ext.global_scratch:
        parts.append(f"{ext.global_scratch} B global scratch")
    consts = _consts(ext)
    return ", ".join(parts) + (f"; {consts}" if consts else "")


def config_text(ext: Any, config: "dict[str, Any]") -> str:
    """A ``by_bucket=`` configuration, made whole with the declaration's values: its warps, stages, CTAs, consts and grid."""
    parts = [_warps(config["num_warps"]), f"{config['num_stages']} stages"]
    if config["num_ctas"] != 1:
        parts.append(f"{config['num_ctas']} CTAs")
    consts = _consts(ext, dict(config["consts"]))
    return ", ".join(parts) + f", grid {_grid(config['grid'])}" + (f"; {consts}" if consts else "")


def _bucket_label(buckets: "dict[str, int]") -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(buckets.items()))


def _at(buckets: "list[dict[str, int]]") -> str:
    labels = [_bucket_label(b) for b in buckets if b]
    return ", ".join(labels) if labels else "every call"


def _order(buckets: "dict[str, int]") -> "tuple[Any, ...]":
    return tuple(v for _, v in sorted(buckets.items()))


def pin_text(pin: Any) -> str:
    """A cuDNN pin as it reads: ``legacy algorithm 1 (IMPLICIT_PRECOMP_GEMM)`` or ``engine 22: TILE_SIZE=7 TILEK=0 STAGES=4``."""
    from . import _cudnn

    if pin.api == "legacy":
        return f"legacy algorithm {pin.algo} ({_cudnn.ALGO_NAMES[pin.algo]})"
    knobs = " ".join(f"{KNOB_NAMES[t] if 0 <= t < len(KNOB_NAMES) else f'knob {t}'}={v}" for t, v in pin.knobs)
    return f"engine {pin.engine}" + (f": {knobs}" if knobs else "")


def _problem(op: Any, spec: Any) -> str:
    from ._conv import ConvSpec

    sig = op.signature
    text = ", ".join(f"{p.name}: {p.type}" for p in sig.params) + " -> " + ", ".join(str(r) for r in sig.returns)
    if isinstance(spec, ConvSpec):
        p = spec.problem
        return f"{text}; layout {p.layout}, stride {list(p.stride)}, padding {list(p.padding)}, dilation {list(p.dilation)}, groups {p.groups}, math {p.math}"
    out = f"{text}; layout {spec.layout}, f32 accumulate, epilogue {spec.epilogue if spec.matmul else ('bias' if spec.bias else 'none')}"
    return out + (", beta 1" if spec.beta else "")


def _asks(spec: Any) -> str:
    """What the heuristic is asked for a declaration that imports nothing."""
    from ._conv import ConvSpec

    target = f", SM count target {spec.sm_count_target}" if getattr(spec, "sm_count_target", None) is not None else ""
    if isinstance(spec, ConvSpec):
        return (
            f"cuDNN's {spec.api} API: its first deterministic answer whose numerical notes the math allows, within {spec.workspace_bytes} B of "
            f"workspace{target}"
        )
    opt_in = spec.allow_bf16_reduction or spec.allow_f16_reduction or spec.allow_f32_reduction
    if opt_in:
        split = "split-K partial sums in any type (the opt-in)"
    elif spec.bias or (spec.matmul and spec.epilogue != "none"):
        split = "no split-K (a bias or an epilogue)"
    else:
        split = "split-K partial sums in f32 only"
    count = "the first of 8 answers, 16-byte alignment" if spec.heuristic == "tilefish" else "its one answer"
    return f"cuBLASLt's heuristic, {count}, within {spec.workspace_bytes} B of workspace, {split}{target}"


def _table_text(t: Any) -> str:
    version = f"cuBLASLt {t.cublaslt_version}" if hasattr(t, "cublaslt_version") else f"cuDNN {t.cudnn_version}"
    return f"{t.arch} with {t.sm_count} SMs, {version}"


# -- the records -------------------------------------------------------------------------------------------------------------------------------


def made_by(graphs: "Iterable[Any]") -> "dict[str, str]":
    """What tilefish made in ``graphs`` (their fusion), by operator name: a fused region's kernel, an extern with an epilogue hook, a cuBLASLt matmul
    with the arithmetic after a GEMM in its epilogue."""
    from . import _fusion

    out: "dict[str, list[str]]" = {}
    for g in sorted(graphs, key=lambda g: g.name):
        if not _fusion.has_arithmetic(g):
            continue
        f = _fusion.fused(g)
        src = f.source.nodes
        for i, r in enumerate(f.regions):
            h = f.hooked_region(r)
            if h is not None:
                out.setdefault(h.op.name, []).append(f"rule:fusion.hook, {g.name} region {i} in the epilogue hook of {h.extern.name}")
            else:
                ops = ", ".join(src[k].op for k in sorted({f.origin[k] for k in r.nodes}))
                out.setdefault(r.kernel.name, []).append(f"rule:fusion.v{f.settings.version}, {g.name} region {i} ({ops})")
        for w in f.rewrites:
            if w.get("kind") == "library-epilogue" and w.get("applied"):
                out.setdefault(w["into"], []).append(f"rule:fusion.library-epilogue, {g.name}: {w['call']} and the {w['epilogue']} after it")
    return {k: "; ".join(dict.fromkeys(v)) for k, v in sorted(out.items())}


def _group(rows: "list[tuple[Any, dict[str, Any]]]") -> "list[dict[str, Any]]":
    """``(key, group)`` rows of one record (``group`` with its ``entries`` as ``(buckets, stem)``) merged by key, in bucket order."""
    merged: "dict[str, dict[str, Any]]" = {}
    for key, g in rows:
        k = json.dumps(key, sort_keys=True)
        if k in merged:
            merged[k]["entries"] += g["entries"]
        else:
            merged[k] = g
    out = []
    for g in merged.values():
        entries = sorted(g["entries"], key=lambda e: (_order(e[0]), e[1]))
        out.append({**g, "at": _at([b for b, _ in entries]), "entries": [s for _, s in entries], "_order": (_order(entries[0][0]), entries[0][1])})
    out.sort(key=lambda g: g.pop("_order"))
    return out


def _extern_record(op: Any, items: "list[Any]", cap: int) -> "dict[str, Any]":
    impls = op.implementations
    if impls is not None:
        candidates: "dict[str, Any]" = {}
        for key, impl in sorted(impls.items()):
            archs = sorted((a for a, k in (op.selection or {}).items() if k == key), key=_arch_key)
            if op.fallback_key == key:
                archs.append("any other architecture (the fallback)")
            candidates[key] = _candidate(impl, ", ".join(archs))
        chosen_key = op.for_arch(cap).implementation
        impl = impls[chosen_key]
        by = ["by_arch"] if len(impls) > 1 else []
    else:
        candidates = {"declared": _candidate(op, None)}
        chosen_key, impl, by = "declared", op, []
    if impl.by_bucket_dims:
        by.append("by_bucket")
    chosen_by = ", ".join(by) or "call"
    rows = []
    for spec, _ in items:
        g: "dict[str, Any]" = {"candidate": chosen_key, "chosen_by": chosen_by, "entries": [(spec.buckets, spec.stem)]}
        if impl.by_bucket_dims:
            g["config"] = config_text(impl, impl.bucket_config(spec.buckets))
        rows.append((g.get("config"), g))
    return {"candidates": candidates, "chosen": _group(rows)}


def _candidate(ext: Any, archs: "str | None") -> "dict[str, Any]":
    out: "dict[str, Any]" = {"kernel": kernel_text(ext), "launch": launch_text(ext)}
    if archs is not None:
        out["for"] = archs
    if ext.by_bucket_dims:
        configs: "dict[str, list[dict[str, int]]]" = {}
        for key, c in ext.bucket_configs.items():
            configs.setdefault(config_text(ext, c), []).append(dict(key))
        out["by_bucket"] = {text: _at(sorted(bs, key=_order)) for text, bs in configs.items()}
    return out


def _generated_record(op: Any, low: Any, items: "list[Any]") -> "dict[str, Any]":
    from .decorators import KernelOp

    ext = low.extern
    per_bucket = bool(ext.bucket_num_warps)
    if isinstance(op, KernelOp):
        if getattr(op, "context_free", False):  # the kernel of a fused region (what made it: made_by)
            what = f"a fused region lowered by tilefish, template {low.template}, lowering {op.lowering}"
        else:
            what = f"lowered {op.__module__}:{op.__qualname__}, template {low.template}, lowering {op.lowering}"
        chosen_by = f"rule:{low.warps_rule}" if low.warps_rule else "call"
    elif low.template == "generated":  # tilefish.contiguous, im2col, im2col1d, col2im1d: a copy tilefish writes the Triton of
        what = f"generated {op.name}, template copy"
        chosen_by = "rule:copy"
    else:  # an extern with an epilogue hook (what made it: made_by)
        what = f"generated {ext.language} {ext.triton}, template {low.template}"
        chosen_by = "call"
    candidates = {"generated": {"kernel": what, "launch": launch_text(ext, warps=not per_bucket)}}
    rows = []
    for spec, _ in items:
        g: "dict[str, Any]" = {"candidate": "generated", "chosen_by": chosen_by, "entries": [(spec.buckets, spec.stem)]}
        if per_bucket:
            g["config"] = _warps(spec.num_warps)
        rows.append((g.get("config"), g))
    return {"candidates": candidates, "chosen": _group(rows)}


def _library_record(op: Any, items: "list[Any]", config_of: Any) -> "dict[str, Any]":
    from ._conv import ConvSpec

    spec0 = items[0][0]
    if spec0.algos:
        candidates: "dict[str, Any]" = {"algos": {"tables": [_table_text(t) for t in spec0.algos]}}
        key, chosen_by = "algos", "algos"
    else:
        candidates = {"heuristic": {"posture": spec0.heuristic, "asks": _asks(spec0)}}
        key, chosen_by = "heuristic", f"heuristic:{spec0.heuristic}"
    rows = []
    for spec, built in items:
        g: "dict[str, Any]" = {"candidate": key, "chosen_by": chosen_by, "entries": [(spec.buckets, spec.stem)]}
        if isinstance(spec, ConvSpec):
            g["pin"] = pin_text(built.pin)
            rows.append((g["pin"], g))
        else:
            g["config"] = dict(config_of(spec, built))
            rows.append((g["config"], g))
    return {"candidates": candidates, "chosen": _group(rows), "problem": _problem(op, spec0)}


def records(items: "Iterable[tuple[Any, Any, Any, Any]]", cap: int, config_of: Any, made: "dict[str, str] | None" = None) -> "dict[str, Any]":
    """The selection record of every operator of an export for ``sm_<cap>``, by name. ``items`` are ``(op, lowered, spec, built)`` per entry: the
    operator as declared (a ``by_arch`` op, not its implementation), its :class:`~tilefish.lower.LoweredKernel` when tilefish generated its Triton,
    the compile or library spec of the entry, and for a library entry what pinned it (``BuiltLibrary``, ``BuiltConv``). ``config_of(spec, built)``
    is the nine attributes of a cuBLASLt pin (:func:`config_for`). ``made`` is :func:`made_by` of the export's graphs."""
    from .decorators import KernelOp, LibraryOp

    by_op: "dict[str, tuple[Any, Any, list[Any]]]" = {}
    for op, low, spec, built in items:
        found = by_op.setdefault(op.name, (op, low, []))
        found[2].append((spec, built))
    out: "dict[str, Any]" = {}
    for name in sorted(by_op):
        op, low, entries = by_op[name]
        if isinstance(op, LibraryOp):
            rec = _library_record(op, entries, config_of)
        elif low is not None or isinstance(op, KernelOp):
            if low is None:  # (the lowering the export built from: made once and kept on the kernel)
                from .runtime import _lower_cached

                low = _lower_cached(op)
            rec = _generated_record(op, low, entries)
        else:
            rec = _extern_record(op, entries, cap)
        if made and name in made:
            rec["made_by"] = made[name]
        out[name] = normal(rec)
    return out


def normal(doc: Any) -> Any:
    """``doc`` as JSON reads it back (tuples as lists): what a lock holds and what is compared with it."""
    return json.loads(json.dumps(doc, allow_nan=False))


def declared_row(spec: Any, arch: str, sm_count: int, version: int) -> "dict[str, int] | None":
    """The configuration an ``algos=`` table of ``spec`` declares for this device, when it is given as the nine attributes (``None``: the heuristic's,
    or a row of 128 hex digits)."""
    from ._library import table_for

    if not spec.algos:
        return None
    table = table_for(spec.algos, arch, sm_count, version)
    row = None if table is None else table.algos.get(spec.key)
    return dict(row) if isinstance(row, dict) else None


def config_for(lock: Any = None) -> Any:
    """``config_of`` of :func:`records`. Without a lock (an export on the device): what cuBLASLt reads back from the pin, which must be the
    declared configuration when a table declares one. With ``lock`` (a locked export, no device): the declared configuration, else the lock's
    record of the entry, else a refusal."""
    recorded: "dict[str, Any]" = {}
    if lock is not None:
        for name, rec in lock.doc["selections"].items():
            for g in rec["chosen"]:
                if "config" in g:
                    for stem in g["entries"]:
                        recorded[stem] = g["config"]

    def config_of(spec: Any, built: Any) -> "dict[str, int]":
        row = declared_row(spec, built.arch, built.sm_count, built.cublaslt_version)
        if lock is None:
            got = decode_algo(built.algo)
            if row is not None and got != row:
                raise TilefishBuildError(
                    f"'{spec.stem}': cuBLASLt encodes the configuration its algos= table declares, {row}, as an algorithm that it reads back as {got}; "
                    "the selection would not say what runs. Declare the configuration cuBLASLt reads back (or the algorithm's 128 hex digits)"
                )
            return got
        if row is not None:
            return row
        if spec.stem not in recorded:
            raise TilefishLockError(
                f"the lock {lock.path!r} has no configuration of the cuBLASLt pin of '{spec.stem}' in its selections; re-lock on a GPU of the target "
                "device (export there, then tilefish.runtime.write_lock)"
            )
        return dict(recorded[spec.stem])

    return config_of


# -- the file ----------------------------------------------------------------------------------------------------------------------------------


def dumps(doc: "dict[str, Any]") -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def read(directory: "str | pathlib.Path") -> "dict[str, Any] | None":
    """``selection.json`` of ``directory``, or ``None`` when there is none. A file that is not one is refused (:class:`TilefishLockError`)."""
    path = pathlib.Path(directory) / FILE_NAME
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as e:
        raise TilefishLockError(f"cannot read {str(path)!r}: {e}") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or set(doc) != {"schema", "selections"} or not isinstance(doc["selections"], dict):
        raise TilefishLockError(f"{str(path)!r} is not the selection file of an export ({SCHEMA})")
    return doc


def write(directory: "str | pathlib.Path", cap: int, recs: "dict[str, Any]") -> None:
    """Write the records of an export for ``sm_<cap>`` to ``directory/selection.json``, merged into the file that is there (as the manifest is: the
    records of other operators and other architectures stay; this export's replace theirs)."""
    from ._build import write_file

    directory = pathlib.Path(directory)
    try:
        doc = read(directory)
    except TilefishLockError:
        doc = None
    if doc is None:
        doc = {"schema": SCHEMA, "selections": {}}
    arch = f"sm_{cap}"
    merged = dict(doc["selections"].get(arch, {}))
    merged.update(recs)
    doc["selections"][arch] = dict(sorted(merged.items()))
    write_file(directory / FILE_NAME, dumps(doc))


def check_against_lock(recs: "dict[str, Any]", lock: Any) -> None:
    """A locked export's selections, made from the declarations, must be the lock's (before anything is written): the declarations chose what the
    lock says, and a lock edited by hand where the declarations show it is refused."""
    from .aot import _first_difference, _show

    want = lock.doc["selections"]
    for name in sorted(set(recs) | set(want)):
        if name not in want:
            raise TilefishLockError(
                f"the export selects an implementation of '{name}', and the lock {lock.path!r} has no selection of it: the lock is of other operators, or "
                "this one is new; re-lock on a GPU of the target device (export there, then tilefish.runtime.write_lock)"
            )
        if name not in recs:
            raise TilefishLockError(
                f"the lock {lock.path!r} has a selection of '{name}', which this export does not build: the lock is of other operators (or of other "
                "options); re-lock on a GPU of the target device (export there, then tilefish.runtime.write_lock)"
            )
        found = _first_difference(want[name], recs[name], f"selections.{name}")
        if found is not None:
            path, w, g = found
            raise TilefishLockError(
                f"the lock {lock.path!r} says at {path} {_show(w)}, and the declarations give {_show(g)}: what chose the implementation is not what the "
                "lock was made of (a declaration changed, or the lock was edited by hand); if the change is meant, re-lock on a GPU of the target device"
            )


__all__ = ["FILE_NAME", "SCHEMA", "config_for", "made_by", "read", "records", "write"]
