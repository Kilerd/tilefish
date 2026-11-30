"""Locked exports: an export that needs no GPU, from a compact lock file made once on a GPU (``docs/en/guide/locked-export.md``).

An export learns some facts from the device it runs on: the cuBLASLt algorithm (and its nine configuration attributes) and the cuDNN engine each
library entry pins (with the cuBLASLt and cuDNN versions that chose them, and the SM count of the device), the verification of each
``cublaslt.matmul`` pin, the canary digests, and the verification of a graph's fused regions. Everything else (every cubin: Triton compiles ahead of
time for an architecture, ptxas assembles PTX, the launch plans and ``selection.json``) is a function of the sources, the declarations and the
toolchain.

* :func:`write_lock` reads an export directory (made on a GPU of the target device) and writes its **lock** (``tilefish.lock.v3``): the deduplicated
  device ``pins`` table (content-addressed by pin hash so adding one pin never renumbers others), per-op grouped ``library`` entries referencing those
  pins, verified ``fusion`` regions, ``kernels`` (cubin/sha256/sha256_code), ``digests``, and ``files`` (the sha256 of every file in the directory,
  including ``selection.json``). It reads files only.
* ``tilefish.runtime.export(ops, directory, lock=path)`` is the **locked export**: it builds every binary for the lock's architecture, takes every
  device fact from the lock and never asks a heuristic, runs nothing on a device (with or without one), writes the files an export writes (including
  ``selection.json``), and holds every file to the lock's sha256 (:func:`verify_tree`). A fact the lock does not have refuses the export with what to
  do: re-lock on a GPU.

The lock is canonical compact-leaf JSON (sorted keys within every map, one line per pin/stem/kernel/file, single-line leaf records), so a re-lock
that changes nothing changes no byte of it, and a diff stays concise and readable. Previous lock schemas (``v1``, ``v2``) are refused with a clear
re-lock message.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

from .errors import TilefishError, TilefishLockError, TilefishManifestError

if TYPE_CHECKING:
    from ._build import BuiltKernel

LOCK_SCHEMA = "tilefish.lock.v3"
OLD_LOCK_SCHEMAS = ("tilefish.lock.v1", "tilefish.lock.v2")
# Compiler/exporter recipe for locked exports: bumped ONLY when tilefish changes generated binaries, lowering, fusion, or exported JSON bytes.
# Pure runtime, CLI, PerfDB, docs, or package __version__ bumps do NOT change COMPILER_RECIPE, so existing GPU locks keep working on CPU.
# 1: initial recipe (locks written before compiler_recipe existed omit it and default to 1).
# 2: Triton builds strip source line info by default (line_info=False / disable_line_info=True), changing default cubin bytes.
COMPILER_RECIPE = 2
TOP_KEYS = ("schema", "tilefish", "device", "toolchain", "pins", "library", "fusion", "kernels", "digests", "files")
OPTIONAL_TOP_KEYS = ("compiler_recipe",)
TOOLCHAIN_KEYS = {"triton": str, "ptxas": str, "cublaslt": int, "cudnn": int}
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX128 = re.compile(r"[0-9a-f]{128}\Z")
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")
_ARCH = re.compile(r"sm_([0-9]{2,3})\Z")
_STEM = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
_PIN_ID = re.compile(r"[cg]:[0-9a-f]{8,64}\Z")
CONV_IMPL = "cudnn.conv_fwd"
RELOCK = "re-lock on a GPU of the target device (export there, then tilefish.runtime.write_lock)"
RELOCK_HERE = "re-lock with this toolchain on a GPU of the target device (export there, then tilefish.runtime.write_lock)"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inline(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(", ", ": "), allow_nan=False)


def _compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _lines_map(mapping: "dict[str, Any]", indent: str, fmt_val: Any = _inline) -> "list[str]":
    if not mapping:
        return ["{}"]
    items = sorted(mapping.items())
    out = ["{"]
    for i, (k, v) in enumerate(items):
        comma = "," if i + 1 < len(items) else ""
        rendered = fmt_val(v)
        if "\n" in rendered:
            first, *rest = rendered.splitlines()
            out.append(f"{indent} {json.dumps(k)}: {first}")
            out.extend(rest[:-1])
            out.append(f"{rest[-1]}{comma}")
        else:
            out.append(f"{indent} {json.dumps(k)}: {rendered}{comma}")
    out.append(f"{indent}}}")
    return out


def _fmt_library_op(group: "dict[str, Any]") -> str:
    lines = ["{"]
    lines.append(f'   "impl": {json.dumps(group["impl"])},')
    lines.append(f'   "declaration_digest": {json.dumps(group["declaration_digest"])},')
    lines.append(f'   "workspace_bytes": {json.dumps(group["workspace_bytes"])},')
    entries_lines = _lines_map(group["entries"], "   ")
    lines.append(f'   "entries": {entries_lines[0]}')
    lines.extend(entries_lines[1:])
    lines.append("  }")
    return "\n".join(lines)


def _fmt_digests(digests: "dict[str, Any]") -> str:
    lines = ["{"]
    lines.append(f'  "manifest": {json.dumps(digests["manifest"])},')
    if "set" in digests:
        lines.append(f'  "set": {json.dumps(digests["set"])},')
    plans_lines = _lines_map(digests["plans"], "  ")
    lines.append(f'  "plans": {plans_lines[0]}')
    lines.extend(plans_lines[1:])
    lines.append(" }")
    return "\n".join(lines)


def canonical(doc: "dict[str, Any]") -> bytes:
    """The canonical bytes of a ``tilefish.lock.v3`` document: deterministic, strict JSON, one line per pin/stem/kernel/file."""
    parts: "list[str]" = ["{"]
    ordered = [
        ("schema", _inline(doc["schema"])),
        ("tilefish", _inline(doc["tilefish"])),
        *(
            [("compiler_recipe", _inline(doc["compiler_recipe"]))]
            if "compiler_recipe" in doc
            else []
        ),
        ("device", _inline(doc["device"])),
        ("toolchain", _inline(doc["toolchain"])),
        ("pins", "\n".join(_lines_map(doc["pins"], " "))),
        ("library", "\n".join(_lines_map(doc["library"], " ", _fmt_library_op))),
        ("fusion", "\n".join(_lines_map(doc["fusion"], " "))),
        ("kernels", "\n".join(_lines_map(doc["kernels"], " "))),
        ("digests", _fmt_digests(doc["digests"])),
        ("files", "\n".join(_lines_map(doc["files"], " "))),
    ]
    for i, (key, rendered) in enumerate(ordered):
        comma = "," if i + 1 < len(ordered) else ""
        if "\n" in rendered:
            first, *rest = rendered.splitlines()
            parts.append(f' {json.dumps(key)}: {first}')
            parts.extend(rest[:-1])
            parts.append(f"{rest[-1]}{comma}")
        else:
            parts.append(f' {json.dumps(key)}: {rendered}{comma}')
    parts.append("}")
    return ("\n".join(parts) + "\n").encode("utf-8")


# -- the files of an export directory ---------------------------------------------------------------------------------------------------------


def tree(directory: pathlib.Path) -> "dict[str, str]":
    """The sha256 of every regular file under ``directory``, by its path relative to it (``/``-separated), except ``trace/`` (the trace of a traced
    export is outside the pinned artefact, as it is outside every digest). A symbolic link is refused: an export writes none."""
    from ._trace import TRACE_DIR

    def unreadable(e: OSError) -> NoReturn:
        raise TilefishLockError(f"cannot read the export directory {str(directory)!r}: {e}")

    out: "dict[str, str]" = {}
    for root, dirs, files in os.walk(directory, onerror=unreadable):
        here = pathlib.Path(root)
        rel = here.relative_to(directory)
        for name in [*dirs, *files]:
            if (here / name).is_symlink():
                raise TilefishLockError(f"{str(here / name)!r} is a symbolic link; an export directory has none")
        if rel == pathlib.Path("."):
            dirs[:] = [d for d in dirs if d != TRACE_DIR]
        for name in files:
            key = (rel / name).as_posix() if rel != pathlib.Path(".") else name
            out[key] = _sha256((here / name).read_bytes())
    return dict(sorted(out.items()))


# -- making a lock -----------------------------------------------------------------------------------------------------------------------------


def _one(values: "dict[str, set[Any]]", key: str, value: Any, what: str) -> None:
    values.setdefault(key, set()).add(value)
    if len(values[key]) > 1:
        raise TilefishLockError(
            f"the export directory has binaries of more than one {what} ({sorted(map(str, values[key]))}): a lock is of one export, made with one "
            "toolchain on one device; export into an empty directory and lock that"
        )


def _pin_ids(kind_to_objs: "list[tuple[str, dict[str, Any]]]") -> "tuple[dict[str, dict[str, Any]], dict[tuple[str, str], str]]":
    """Assign deterministic, content-addressed IDs (``c:<hex>`` / ``g:<hex>``) to distinct pins so adding one pin never renumbers existing ones."""
    unique: "dict[tuple[str, str], dict[str, Any]]" = {}
    for kind, obj in kind_to_objs:
        unique.setdefault((kind, _compact(obj)), obj)
    by_full: "list[tuple[str, str, str, dict[str, Any]]]" = []
    for (kind, canon), obj in sorted(unique.items()):
        by_full.append((kind, _sha256(canon.encode("utf-8")), canon, obj))
    width = 8
    while width < 64:
        keys = [f"{kind}:{digest[:width]}" for kind, digest, _, _ in by_full]
        if len(keys) == len(set(keys)):
            break
        width += 4
    pins: "dict[str, dict[str, Any]]" = {}
    lookup: "dict[tuple[str, str], str]" = {}
    for kind, digest, canon, obj in by_full:
        pid = f"{kind}:{digest[:width]}"
        pins[pid] = obj
        lookup[(kind, canon)] = pid
    return dict(sorted(pins.items())), lookup


def _selection_algo_configs(directory: pathlib.Path, found: "dict[str, Any]", arch: str, manifest: "dict[str, Any]") -> "dict[str, dict[str, int]]":
    """Verify ``selection.json`` against ``manifest`` and extract the nine-attribute cuBLASLt config of every cuBLASLt stem."""
    from . import _cublaslt, _cudnn, _selection

    def stale(why: str) -> NoReturn:
        raise TilefishLockError(
            f"{_selection.FILE_NAME} in {str(directory)!r} does not describe the manifest next to it ({why}): it is left from another export into the "
            "directory; export into an empty directory and lock that"
        )

    other = sorted(set(found["selections"]) - {arch})
    if other or arch not in found["selections"]:
        stale(f"it has selections for {other or 'no architecture'}, and the manifest's entries are for {arch}")
    selections = found["selections"][arch]
    where: "dict[str, tuple[str, dict[str, Any]]]" = {}
    for name, rec in selections.items():
        for g in rec.get("chosen", []) if isinstance(rec, dict) else []:
            for stem in g.get("entries", []) if isinstance(g, dict) else []:
                if stem in where:
                    stale(f"'{stem}' is in two selections")
                where[stem] = (name, g)
    entries = {e["stem"]: e for e in [*manifest["kernels"], *manifest["library"]]}
    if set(where) != set(entries):
        missing, extra = sorted(set(entries) - set(where)), sorted(set(where) - set(entries))
        stale(f"entries without a selection: {missing[:5]}; selections of entries the manifest does not have: {extra[:5]}")
    configs: "dict[str, dict[str, int]]" = {}
    want_fields = sorted(_cublaslt.ALGO_CONFIG_FIELDS)
    for stem, e in entries.items():
        name, g = where[stem]
        if name != e["op"]:
            stale(f"'{stem}' is an entry of the operator '{e['op']}', and its selection is of '{name}'")
        if "impl" in e:
            if e["impl"] == CONV_IMPL:
                want = "algos" if e["choice"] == "imported" else f"heuristic:{e['choice']}"
                if g.get("pin") != _selection.pin_text(_cudnn.pin_of(e["pin"])):
                    stale(f"the pin of '{stem}' reads {g.get('pin')!r} in it, and the entry's is {_selection.pin_text(_cudnn.pin_of(e['pin']))!r}")
            else:
                want = "algos" if e.get("algo_source") == "imported" else f"heuristic:{e.get('heuristic', 'tilefish')}"
                cfg = g.get("config")
                if not (isinstance(cfg, dict) and sorted(cfg) == want_fields and all(type(v) is int for v in cfg.values())):
                    stale(f"the cuBLASLt pin of '{stem}' has no valid configuration in it")
                configs[stem] = dict(sorted(cfg.items()))
            if g.get("chosen_by") != want:
                stale(f"it says {g.get('chosen_by')!r} chose the pin of '{stem}', and the entry records {want!r}")
    return configs


def lock_of(directory: "str | os.PathLike[str]", *, include_recipe: bool = True) -> "dict[str, Any]":
    """The lock document of an export directory (:func:`write_lock`). Reads files only: the manifest (verified as a load verifies it: every cubin
    against its digests), the plans (each against its digest and the manifest's), the fusion reports, ``selection.json`` and the sha256 of every file."""
    from . import _selection
    from ._build import CUTE_DIGEST_KIND
    from ._fusion import REPORT_SCHEMA
    from ._manifest import MANIFEST_NAME, Manifest
    from ._plan import PLAN_NAME, PLAN_SET_NAME, plan_file_name, read_plan, read_plan_set

    directory = pathlib.Path(directory)
    if not (directory / MANIFEST_NAME).is_file():
        raise TilefishLockError(f"{str(directory)!r} has no {MANIFEST_NAME}: a lock is made from the directory tilefish.runtime.export wrote")
    m = Manifest.load(directory, instrumented=True)
    manifest_version = m.doc.get("tilefish")
    if not isinstance(manifest_version, str) or not manifest_version:
        raise TilefishLockError(f"the manifest in {str(directory)!r} has no tilefish version string")
    arches = sorted({e["arch"] for e in [*m.doc["kernels"], *m.doc["library"]]})
    if len(arches) != 1:
        raise TilefishLockError(
            f"the manifest in {str(directory)!r} has entries for {arches or 'no architecture'}: a lock is of one device, so lock a directory of one "
            "architecture's export"
        )
    arch = arches[0]
    seen: "dict[str, set[Any]]" = {}
    toolchain: "dict[str, Any]" = {}
    kernels: "dict[str, Any]" = {}
    for e in m.doc["kernels"]:
        if e.get("source_digest_kind") == CUTE_DIGEST_KIND:
            raise TilefishLockError(
                f"'{e['stem']}' is a CuTe DSL kernel: its build compiles it on a GPU and captures its launch there, which a locked export cannot do "
                "without one; a directory with a CuTe DSL kernel is not locked (docs/en/guide/locked-export.md, limitations)"
            )
        for key in ("triton", "ptxas"):
            if e["toolchain"].get(key):
                _one(seen, key, e["toolchain"][key], f"{key} version")
                toolchain[key] = e["toolchain"][key]
        kernels[e["stem"]] = {"cubin": e["cubin"], "sha256": e["sha256"], "sha256_code": e["sha256_code"]}
    found_sel = _selection.read(directory)
    if found_sel is None:
        raise TilefishLockError(
            f"{str(directory)!r} has no {_selection.FILE_NAME}: an export of this tilefish writes one (what chose each operator's implementation), so the "
            "directory is of an older export, or the file was removed; export with this tilefish into an empty directory and lock that"
        )
    algo_configs = _selection_algo_configs(directory, found_sel, arch, m.doc)

    # Deduplicate pins across all library entries and group entries by op.
    sm_counts: "dict[str, set[Any]]" = {}
    raw_pins: "list[tuple[str, dict[str, Any]]]" = []
    lib_entries_by_op: "dict[str, list[dict[str, Any]]]" = {}
    for e in m.doc["library"]:
        is_conv = e["impl"] == CONV_IMPL
        version_key = "cudnn" if is_conv else "cublaslt"
        version = e["cudnn_version" if is_conv else "cublaslt_version"]
        _one(seen, version_key, version, f"{'cuDNN' if version_key == 'cudnn' else 'cuBLASLt'} version")
        toolchain[version_key] = version
        _one(sm_counts, "sm_count", e["sm_count"], "SM count (the library entries were pinned on devices of other SM counts)")
        if is_conv:
            raw_pins.append(("c", dict(sorted(e["pin"].items()))))
        else:
            raw_pins.append(("g", {"algo": e["algo"], "config": algo_configs[e["stem"]]}))
        lib_entries_by_op.setdefault(e["op"], []).append(e)
    sm_count = next(iter(sm_counts["sm_count"])) if sm_counts else None
    pins, pin_lookup = _pin_ids(raw_pins)

    library: "dict[str, Any]" = {}
    all_library_stems: "set[str]" = set()
    for op_name in sorted(lib_entries_by_op):
        entries = sorted(lib_entries_by_op[op_name], key=lambda item: item["stem"])
        impl = entries[0]["impl"]
        if any(e["impl"] != impl for e in entries):
            raise TilefishLockError(f"library op '{op_name}' has entries of more than one impl in {str(directory)!r}")
        default_digest = Counter(e["declaration_digest"] for e in entries).most_common(1)[0][0]
        default_ws = Counter(e["workspace_bytes"] for e in entries).most_common(1)[0][0]
        op_entries: "dict[str, Any]" = {}
        for e in entries:
            stem = e["stem"]
            all_library_stems.add(stem)
            is_conv = impl == CONV_IMPL
            if is_conv:
                pid = pin_lookup[("c", _compact(dict(sorted(e["pin"].items()))))]
            else:
                pid = pin_lookup[("g", _compact({"algo": e["algo"], "config": algo_configs[stem]}))]
            extras: "dict[str, Any]" = {}
            if e["declaration_digest"] != default_digest:
                extras["declaration_digest"] = e["declaration_digest"]
            if e["workspace_bytes"] != default_ws:
                extras["workspace_bytes"] = e["workspace_bytes"]
            if "contract" in e:
                extras["contract"] = e["contract"]
                extras["verification"] = dict(sorted(e["verification"].items()))
            if "canary" in e:
                extras["canary"] = dict(sorted(e["canary"].items()))
            if extras:
                op_entries[stem] = dict(sorted({"pin": pid, **extras}.items()))
            else:
                op_entries[stem] = pid
        library[op_name] = {
            "impl": impl,
            "declaration_digest": default_digest,
            "workspace_bytes": default_ws,
            "entries": op_entries,
        }

    known = {MANIFEST_NAME, _selection.FILE_NAME, *(k["cubin"] for k in kernels.values())}
    digests: "dict[str, Any]" = {"manifest": m.digest, "plans": {}}
    docs = []
    if (directory / PLAN_SET_NAME).is_file():
        index = read_plan_set(directory)
        if index["manifest_digest"] != m.digest:
            raise TilefishLockError(f"{PLAN_SET_NAME} in {str(directory)!r} is of another manifest than the one next to it: lock the directory an export wrote")
        if index.get("tilefish") != manifest_version:
            raise TilefishLockError(
                f"{PLAN_SET_NAME} in {str(directory)!r} was written by tilefish {index.get('tilefish')!r}, while {MANIFEST_NAME} was written by "
                f"{manifest_version!r}: lock the directory one export wrote"
            )
        for name, digest in sorted(index["plans"].items()):
            doc = read_plan(directory / plan_file_name(name))
            if doc["plan_digest"] != digest or doc["manifest_digest"] != m.digest:
                raise TilefishLockError(f"the plan of '{name}' in {str(directory)!r} is not the one {PLAN_SET_NAME} lists: lock the directory an export wrote")
            if doc.get("tilefish") != manifest_version:
                raise TilefishLockError(
                    f"the plan of '{name}' in {str(directory)!r} was written by tilefish {doc.get('tilefish')!r}, while {MANIFEST_NAME} was written by "
                    f"{manifest_version!r}: lock the directory one export wrote"
                )
            digests["plans"][name] = digest
            known.add(plan_file_name(name))
            docs.append(doc)
        digests["set"] = index["set_digest"]
        known.add(PLAN_SET_NAME)
    elif (directory / PLAN_NAME).is_file():
        doc = read_plan(directory)
        if doc["manifest_digest"] != m.digest:
            raise TilefishLockError(f"{PLAN_NAME} in {str(directory)!r} is of another manifest than the one next to it: lock the directory an export wrote")
        if doc.get("tilefish") != manifest_version:
            raise TilefishLockError(
                f"{PLAN_NAME} in {str(directory)!r} was written by tilefish {doc.get('tilefish')!r}, while {MANIFEST_NAME} was written by "
                f"{manifest_version!r}: lock the directory one export wrote"
            )
        digests["plans"][doc["graph"]] = doc["plan_digest"]
        known.add(PLAN_NAME)
        docs.append(doc)
    if docs:
        launched = {st["entry"] for d in docs for b in d["buckets"] for st in b["steps"] if "entry" in st}
        stray = sorted({*kernels, *all_library_stems} - launched)
        if stray:
            raise TilefishLockError(
                f"the manifest in {str(directory)!r} has entries no plan of the directory launches ({', '.join(stray[:5])}{' ...' if len(stray) > 5 else ''}): "
                "they are left from another export into it; a lock is of one export, so export into an empty directory and lock that"
            )
    fusion: "dict[str, Any]" = {}
    for report_file in sorted(directory.glob("*.fusion.json")) if digests["plans"] else []:
        known.add(report_file.name)
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise TilefishLockError(f"cannot read the fusion report {str(report_file)!r}: {e}") from None
        name = report.get("graph") if isinstance(report, dict) else None
        regions = report.get("regions") if isinstance(report, dict) else None
        if (
            not isinstance(report, dict)
            or report.get("schema") != REPORT_SCHEMA
            or f"{name}.fusion.json" != report_file.name
            or not isinstance(regions, list)
            or any(not isinstance(item, dict) or not isinstance(item.get("op"), str) or not isinstance(item.get("verified", {}), dict) for item in regions)
        ):
            raise TilefishLockError(f"{str(report_file)!r} is not the fusion report of a graph of the export")
        if name not in digests["plans"]:
            raise TilefishLockError(f"{str(report_file)!r} is the fusion report of '{name}', which has no plan in {str(directory)!r}: it is left from another export")
        verified = []
        for i, item in enumerate(regions):
            if "verified" not in item:
                continue
            if "skipped" in item["verified"]:
                raise TilefishLockError(
                    f"the fused regions of '{name}' were not verified by the export ({item['verified']['skipped']}): a lock records what a device "
                    "verified, so export on a GPU of the lock's architecture (or with verify=False) and lock that"
                )
            verified.append({"op": item["op"], "region": i, "verified": dict(sorted(item["verified"].items()))})
        if verified:
            fusion[name] = verified
    files = tree(directory)
    unknown = sorted(set(files) - known)
    if unknown:
        raise TilefishLockError(
            f"{str(directory)!r} has files an export does not write ({', '.join(unknown[:5])}{' ...' if len(unknown) > 5 else ''}): a lock holds every file "
            "of the directory, so lock a directory that holds one export and nothing else"
        )
    out: "dict[str, Any]" = {
        "schema": LOCK_SCHEMA,
        "tilefish": manifest_version,
    }
    if include_recipe:
        out["compiler_recipe"] = COMPILER_RECIPE
    out.update(
        {
            "device": {"arch": arch, "sm_count": sm_count},
            "toolchain": dict(sorted(toolchain.items())),
            "pins": pins,
            "library": library,
            "fusion": dict(sorted(fusion.items())),
            "kernels": dict(sorted(kernels.items())),
            "digests": digests,
            "files": files,
        }
    )
    return out


def write_lock(directory: "str | os.PathLike[str]", path: "str | os.PathLike[str]") -> "dict[str, Any]":
    """Write the lock of the export ``directory`` to ``path`` (canonical compact-leaf JSON: :func:`lock_of`) and return it. The file is written
    through a temporary file and renamed, and read back (:func:`read_lock`)."""
    from ._build import write_file

    doc = lock_of(directory)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_file(path, canonical(doc))
    read_lock(path)
    return doc


# -- reading a lock ----------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Lock:
    """A lock file, read and checked (:func:`read_lock`)."""

    path: str
    doc: "dict[str, Any]"
    _stems: "dict[str, tuple[str, dict[str, Any], Any]]"
    _algo_configs: "dict[str, dict[str, int]]"

    @property
    def arch(self) -> str:
        return self.doc["device"]["arch"]

    @property
    def cap(self) -> int:
        return int(self.arch[3:])

    @property
    def sm_count(self) -> "int | None":
        return self.doc["device"]["sm_count"]

    @property
    def compiler_recipe(self) -> int:
        # Locks written by tilefish 0.0.17 / 0.0.18 omit compiler_recipe and correspond to recipe 1.
        return int(self.doc.get("compiler_recipe", 1))

    @property
    def toolchain(self) -> "dict[str, Any]":
        return self.doc["toolchain"]

    @property
    def device_words(self) -> str:
        return f"{self.arch}" + (f" with {self.sm_count} SMs" if self.sm_count is not None else "")

    def library_entry(self, stem: str) -> "dict[str, Any] | None":
        """Resolve one library stem from the op-grouped ``library`` and deduplicated ``pins`` into its full record."""
        found = self._stems.get(stem)
        if found is None:
            return None
        _op, group, entry = found
        pid = entry if isinstance(entry, str) else entry["pin"]
        pin_obj = self.doc["pins"][pid]
        rec: "dict[str, Any]" = {
            "impl": group["impl"],
            "declaration_digest": group["declaration_digest"] if isinstance(entry, str) else entry.get("declaration_digest", group["declaration_digest"]),
            "workspace_bytes": group["workspace_bytes"] if isinstance(entry, str) else entry.get("workspace_bytes", group["workspace_bytes"]),
        }
        if group["impl"] == CONV_IMPL:
            rec["pin"] = pin_obj
        else:
            rec["algo"] = pin_obj["algo"]
            rec["config"] = pin_obj["config"]
        if isinstance(entry, dict):
            for k in ("contract", "verification", "canary"):
                if k in entry:
                    rec[k] = entry[k]
        return rec

    def algo_config(self, algo: str) -> "dict[str, int] | None":
        """The nine cuBLASLt configuration attributes recorded in ``pins`` for ``algo`` (128 hex digits)."""
        cfg = self._algo_configs.get(algo)
        return None if cfg is None else dict(cfg)


def _bad(path: str, message: str) -> NoReturn:
    raise TilefishLockError(f"the lock {path!r} is malformed: {message}")


def _keys(path: str, where: str, value: Any, required: "tuple[str, ...]", optional: "tuple[str, ...]" = ()) -> None:
    if not isinstance(value, dict):
        _bad(path, f"{where} must be an object, got {type(value).__name__}")
    missing = [k for k in required if k not in value]
    unknown = sorted(str(k) for k in set(value) - set(required) - set(optional))
    if missing or unknown:
        _bad(path, f"{where} must have the fields {list(required)}" + (f" (and may have {list(optional)})" if optional else "")
             + (f"; missing {missing}" if missing else "") + (f"; unknown {unknown}" if unknown else ""))  # fmt: skip


def _int(value: Any, low: int) -> bool:
    return type(value) is int and value >= low


def _check_canary(path: str, where: str, value: Any, digest_key: str) -> None:
    _keys(path, f"{where}.canary", value, ("seed", digest_key))
    if not (_int(value["seed"], 0) and value["seed"] < 1 << 32 and isinstance(value[digest_key], str) and _HEX32.match(value[digest_key])):
        _bad(path, f"{where}.canary must be {{\"seed\": an int from 0 to 2**32 - 1, \"{digest_key}\": 32 lowercase hex digits}}, got {value!r}")


def _check_pins(path: str, pins: Any) -> "dict[str, dict[str, int]]":
    from . import _cublaslt, _cudnn

    if not isinstance(pins, dict):
        _bad(path, "pins must be an object")
    want_fields = sorted(_cublaslt.ALGO_CONFIG_FIELDS)
    algo_configs: "dict[str, dict[str, int]]" = {}
    for pid, obj in pins.items():
        if not (isinstance(pid, str) and _PIN_ID.match(pid)):
            _bad(path, f"pins has an invalid pin id: {pid!r} (expected 'c:<hex>' or 'g:<hex>')")
        where = f"pins.{pid}"
        if pid.startswith("c:"):
            try:
                _cudnn.pin_of(obj, where)
            except TilefishError as e:
                _bad(path, str(e))
        else:
            _keys(path, where, obj, ("algo", "config"))
            if not (isinstance(obj["algo"], str) and _HEX128.match(obj["algo"])):
                _bad(path, f"{where}.algo must be 128 lowercase hex digits (the 64 bytes of a cublasLtMatmulAlgo_t)")
            cfg = obj["config"]
            if not (isinstance(cfg, dict) and sorted(cfg) == want_fields and all(type(v) is int for v in cfg.values())):
                _bad(path, f"{where}.config must be the nine attributes of a cuBLASLt algorithm ({', '.join(_cublaslt.ALGO_CONFIG_FIELDS)}), ints")
            prev = algo_configs.get(obj["algo"])
            if prev is not None and prev != cfg:
                _bad(path, f"{where}.algo appears twice in pins with different configs")
            algo_configs[obj["algo"]] = dict(cfg)
    return algo_configs


def _check_library_groups(path: str, doc: "dict[str, Any]") -> "dict[str, tuple[str, dict[str, Any], Any]]":
    from ._library import CONTRACTS, CUBLASLT_IMPLS, IMPL_MATMUL, VERIFICATION_KEYS

    pins = doc["pins"]
    stems: "dict[str, tuple[str, dict[str, Any], Any]]" = {}
    used_pins: "set[str]" = set()
    for op_name, group in doc["library"].items():
        where = f"library.{op_name}"
        if not (isinstance(op_name, str) and _STEM.match(op_name)):
            _bad(path, f"library has a key that is not an operator name: {op_name!r}")
        _keys(path, where, group, ("impl", "declaration_digest", "workspace_bytes", "entries"))
        impl = group["impl"]
        if impl not in (*CUBLASLT_IMPLS, CONV_IMPL):
            _bad(path, f"{where}.impl must be one of {sorted([*CUBLASLT_IMPLS, CONV_IMPL])}, got {impl!r}")
        if not (isinstance(group["declaration_digest"], str) and _HEX64.match(group["declaration_digest"])):
            _bad(path, f"{where}.declaration_digest must be 64 lowercase hex digits")
        if not (_int(group["workspace_bytes"], 1) and group["workspace_bytes"] <= 1 << 40):
            _bad(path, f"{where}.workspace_bytes must be an int from 1 to 2**40, got {group['workspace_bytes']!r}")
        entries = group["entries"]
        if not isinstance(entries, dict) or not entries:
            _bad(path, f"{where}.entries must be a non-empty object")
        is_conv = impl == CONV_IMPL
        is_matmul = impl == IMPL_MATMUL
        want_prefix = "c:" if is_conv else "g:"
        version_key = "cudnn" if is_conv else "cublaslt"
        if version_key not in doc["toolchain"] or doc["device"]["sm_count"] is None:
            _bad(path, f"{where} is a {impl} pin, so toolchain.{version_key} and device.sm_count must be there")
        for stem, entry in entries.items():
            at = f"{where}.entries.{stem}"
            if not (isinstance(stem, str) and _STEM.match(stem)):
                _bad(path, f"{where}.entries has a key that is not a stem: {stem!r}")
            if stem in stems:
                _bad(path, f"library lists stem {stem!r} under two operators")
            if isinstance(entry, str):
                if is_matmul:
                    _bad(path, f"{at} is a {IMPL_MATMUL} entry and must carry contract and verification")
                pid = entry
            elif isinstance(entry, dict):
                if is_conv:
                    _keys(path, at, entry, ("pin",), ("canary", "declaration_digest", "workspace_bytes"))
                    if "canary" in entry:
                        _check_canary(path, at, entry["canary"], "y_digest")
                elif is_matmul:
                    _keys(path, at, entry, ("pin", "contract", "verification"), ("canary", "declaration_digest", "workspace_bytes"))
                    if entry["contract"] not in CONTRACTS:
                        _bad(path, f"{at}.contract must be one of {list(CONTRACTS)}, got {entry['contract']!r}")
                    _keys(path, f"{at}.verification", entry["verification"], tuple(VERIFICATION_KEYS))
                    if "canary" in entry:
                        _check_canary(path, at, entry["canary"], "out_digest")
                else:
                    _keys(path, at, entry, ("pin",), ("declaration_digest", "workspace_bytes"))
                if "declaration_digest" in entry and not (isinstance(entry["declaration_digest"], str) and _HEX64.match(entry["declaration_digest"])):
                    _bad(path, f"{at}.declaration_digest must be 64 lowercase hex digits")
                if "workspace_bytes" in entry and not (_int(entry["workspace_bytes"], 1) and entry["workspace_bytes"] <= 1 << 40):
                    _bad(path, f"{at}.workspace_bytes must be an int from 1 to 2**40, got {entry['workspace_bytes']!r}")
                pid = entry["pin"]
            else:
                _bad(path, f"{at} must be a pin id string or an object, got {type(entry).__name__}")
            if not (isinstance(pid, str) and pid in pins):
                _bad(path, f"{at} references unknown pin {pid!r}")
            if not pid.startswith(want_prefix):
                _bad(path, f"{at} ({impl}) references pin {pid!r} of the wrong library kind")
            used_pins.add(pid)
            stems[stem] = (op_name, group, entry)
    unused = sorted(set(pins) - used_pins)
    if unused:
        _bad(path, f"pins has unreferenced entries: {unused[:5]}")
    return stems


def _check_doc(path: str, doc: Any) -> "tuple[dict[str, tuple[str, dict[str, Any], Any]], dict[str, dict[str, int]]]":
    if isinstance(doc, dict) and doc.get("schema") in OLD_LOCK_SCHEMAS:
        old = doc["schema"]
        raise TilefishLockError(
            f"the lock {path!r} is a {old} lock, and this tilefish reads {LOCK_SCHEMA} (deduplicated pins, op-grouped library entries, no duplicated "
            f"selections/graphs): {RELOCK_HERE}"
        )
    _keys(path, "the document", doc, TOP_KEYS, OPTIONAL_TOP_KEYS)
    if doc["schema"] != LOCK_SCHEMA:
        _bad(path, f"schema must be {LOCK_SCHEMA!r}, got {doc['schema']!r}")
    if not isinstance(doc["tilefish"], str) or not doc["tilefish"]:
        _bad(path, "tilefish must be a non-empty version string")
    if "compiler_recipe" in doc and not _int(doc["compiler_recipe"], 1):
        _bad(path, f"compiler_recipe must be a positive int, got {doc['compiler_recipe']!r}")
    _keys(path, "device", doc["device"], ("arch", "sm_count"))
    if not (isinstance(doc["device"]["arch"], str) and _ARCH.match(doc["device"]["arch"])):
        _bad(path, f"device.arch must look like 'sm_103', got {doc['device']['arch']!r}")
    if doc["device"]["sm_count"] is not None and not _int(doc["device"]["sm_count"], 1):
        _bad(path, f"device.sm_count must be a positive int or null, got {doc['device']['sm_count']!r}")
    _keys(path, "toolchain", doc["toolchain"], (), tuple(TOOLCHAIN_KEYS))
    for key, value in doc["toolchain"].items():
        if (TOOLCHAIN_KEYS[key] is int and not _int(value, 1)) or (TOOLCHAIN_KEYS[key] is str and not (isinstance(value, str) and value)):
            _bad(path, f"toolchain.{key} must be a {'positive int' if TOOLCHAIN_KEYS[key] is int else 'non-empty string'}, got {value!r}")
    for section in ("pins", "library", "fusion", "kernels", "files"):
        if not isinstance(doc[section], dict):
            _bad(path, f"{section} must be an object")
    algo_configs = _check_pins(path, doc["pins"])
    stems = _check_library_groups(path, doc)
    for graph, regions in doc["fusion"].items():
        if not isinstance(regions, list) or not regions:
            _bad(path, f"fusion.{graph} must be a non-empty list")
        for k, r in enumerate(regions):
            _keys(path, f"fusion.{graph}[{k}]", r, ("region", "op", "verified"))
            if not _int(r["region"], 0) or not isinstance(r["op"], str) or not isinstance(r["verified"], dict):
                _bad(path, f"fusion.{graph}[{k}] must be {{\"region\": an index, \"op\": a name, \"verified\": an object}}")
    for stem, k in doc["kernels"].items():
        if not _STEM.match(stem):
            _bad(path, f"kernels has a key that is not a stem: {stem!r}")
        _keys(path, f"kernels.{stem}", k, ("cubin", "sha256", "sha256_code"))
        if not (isinstance(k["cubin"], str) and "/" not in k["cubin"] and k["cubin"] not in ("", ".", "..")):
            _bad(path, f"kernels.{stem}.cubin must be a plain file name, got {k['cubin']!r}")
        for key in ("sha256", "sha256_code"):
            if not (isinstance(k[key], str) and _HEX64.match(k[key])):
                _bad(path, f"kernels.{stem}.{key} must be 64 lowercase hex digits")
    _keys(path, "digests", doc["digests"], ("manifest", "plans"), ("set",))
    for key, value in [("manifest", doc["digests"]["manifest"]), ("set", doc["digests"].get("set", "0" * 64))]:
        if not (isinstance(value, str) and _HEX64.match(value)):
            _bad(path, f"digests.{key} must be 64 lowercase hex digits")
    if not isinstance(doc["digests"]["plans"], dict) or any(not (isinstance(v, str) and _HEX64.match(v)) for v in doc["digests"]["plans"].values()):
        _bad(path, "digests.plans must map graph names to 64 lowercase hex digits")
    for name, digest in doc["files"].items():
        parts = name.split("/")
        if not name or name.startswith("/") or any(p in ("", ".", "..") for p in parts) or parts[0] == "trace":
            _bad(path, f"files has a path that is not a relative path inside the directory: {name!r}")
        if not (isinstance(digest, str) and _HEX64.match(digest)):
            _bad(path, f"files.{name} must be 64 lowercase hex digits")
    return stems, algo_configs


def read_lock(path: "str | os.PathLike[str]") -> Lock:
    """Read and check a lock file (strict JSON via Rust ``tilefish._native.parse_strict_json``). Raises :class:`~tilefish.errors.TilefishLockError`."""
    from . import _native

    shown = str(path)
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise TilefishLockError(f"cannot read the lock {shown!r}: {e}") from None
    try:
        doc = _native.parse_strict_json(text)
    except (ValueError, RecursionError, TilefishManifestError) as e:
        raise TilefishLockError(f"the lock {shown!r} is not valid JSON: {e}") from None
    stems, algo_configs = _check_doc(shown, doc)
    return Lock(shown, doc, stems, algo_configs)


def lock_arg(lock: Any) -> Lock:
    """``export(..., lock=)``: a path to a lock file (or a :class:`Lock`)."""
    if isinstance(lock, Lock):
        return lock
    if isinstance(lock, (str, os.PathLike)):
        return read_lock(lock)
    raise TilefishLockError(f"lock= is the path of a lock file (tilefish.runtime.write_lock wrote it), got {lock!r}")


# -- the locked export ---------------------------------------------------------------------------------------------------------------------------


def target(lock: Lock, arch: "int | str | None") -> int:
    """The architecture of a locked export: the lock's; an ``arch=`` that is another is refused (the lock is of another device). Also checks the
    ``compiler_recipe`` and the toolchain that compiles (:func:`check_versions`)."""
    from ._build import parse_arch

    if arch is not None and parse_arch(arch) != lock.cap:
        raise TilefishLockError(
            f"the lock {lock.path!r} is of a device of {lock.device_words}, and this export is for sm_{parse_arch(arch)}: a lock is of one device; use "
            f"the lock of the sm_{parse_arch(arch)} device (or make one: export on a GPU of it and tilefish.runtime.write_lock)"
        )
    check_versions(lock)
    return lock.cap


def check_versions(lock: Lock) -> None:
    """The compiler recipe and toolchain versions the lock was made with must match this process's (another recipe or toolchain writes other bytes)."""
    from . import __version__

    if lock.compiler_recipe != COMPILER_RECIPE:
        raise TilefishLockError(
            f"the lock {lock.path!r} was made with compiler recipe {lock.compiler_recipe} (tilefish {lock.doc['tilefish']}), and this is tilefish "
            f"{__version__} (compiler recipe {COMPILER_RECIPE}): the export format or lowering changed, so {RELOCK_HERE}"
        )
    toolchain = lock.toolchain
    if "triton" in toolchain:
        try:
            import triton
        except ImportError:
            raise TilefishLockError(f"the lock {lock.path!r} has binaries Triton {toolchain['triton']} built, and Triton is not installed here") from None
        if str(triton.__version__) != toolchain["triton"]:
            raise TilefishLockError(
                f"the lock {lock.path!r} was made with Triton {toolchain['triton']}, and this process has Triton {triton.__version__}: another Triton "
                f"compiles other binaries; install Triton {toolchain['triton']}, or {RELOCK_HERE}"
            )
    if "ptxas" in toolchain:
        from . import _binary, _build, _ptxas

        try:
            here = (
                _ptxas.call_with_arch(_build.ptxas_version, lock.cap)
                if "triton" in toolchain
                else _build._ptxas_version(_ptxas.call_with_arch(_binary.find_ptxas, lock.cap))
            )
        except TilefishError as e:
            raise TilefishLockError(f"the lock {lock.path!r} has binaries assembled by ptxas ({toolchain['ptxas']}), and none is found here: {e}") from None
        if here != toolchain["ptxas"]:
            raise TilefishLockError(
                f"the lock {lock.path!r} was made with the ptxas '{toolchain['ptxas']}', and this process compiles with '{here}': another ptxas "
                f"assembles other cubins; set TRITON_PTXAS_PATH (or TILEFISH_PTXAS_PATH) to the lock's ptxas, or {RELOCK_HERE}"
            )


def check_built(built: "BuiltKernel", lock: Lock) -> None:
    """A binary the locked export built must be the lock's (its toolchain, its sha256), before anything is written."""
    rec = lock.doc["kernels"].get(built.stem)
    if rec is None:
        raise TilefishLockError(
            f"the export builds '{built.stem}' ({built.arch}), and the lock {lock.path!r} has no binary of that name: the lock is of another set of "
            f"operators, or this one is new; {RELOCK}"
        )
    for key, here in (("triton", built.triton_version), ("ptxas", built.ptxas_version)):
        if here and lock.toolchain.get(key) != here:
            raise TilefishLockError(
                f"'{built.stem}' ({built.arch}) was built with the {key} '{here}', and the lock {lock.path!r} was made with "
                f"'{lock.toolchain.get(key)}': install the lock's, or {RELOCK_HERE}"
            )
    if built.sha256 != rec["sha256"]:
        if built.sha256_code == rec["sha256_code"]:
            why = (
                "its machine code (sha256_code) is the lock's, so its other sections differ "
                "(the debug/line-info sections differ: is TILEFISH_LINE_INFO or TILEFISH_DEBUG_PATHS set?)"
            )
        else:
            why = (
                f"its machine code differs too (sha256_code {built.sha256_code} here, {rec['sha256_code']} in the lock): its source, its declaration "
                "or the toolchain is not the one the lock was made from"
            )
        raise TilefishLockError(
            f"the cubin of '{built.stem}' ({built.arch}) is not the lock's: sha256 {built.sha256} here, {rec['sha256']} in the lock; {why}. If the change "
            f"is meant, {RELOCK}"
        )


def refuse_cute(stem: str, lock: Lock) -> NoReturn:
    raise TilefishLockError(
        f"'{stem}' is a CuTe DSL kernel, which is compiled on a GPU and whose launch is captured there: a locked export runs without a GPU and cannot "
        "build it (docs/en/guide/locked-export.md, limitations); export it on a GPU"
    )


def locked_library(spec: Any, lock: Lock, cap: int) -> Any:
    """The pinned library entry of ``spec`` (a ``LibrarySpec`` or a ``ConvSpec``) from the lock, for ``sm_<cap>``: what the GPU export pinned, measured
    and recorded, with no device, no library and no heuristic. The lock's pin must be of this declaration on the lock's device (its
    ``declaration_digest``); a stem the lock does not have is refused."""
    from . import _conv, _cudnn
    from ._library import CANARY_KEYS, VERIFICATION_KEYS, BuiltLibrary

    arch = f"sm_{cap}"
    rec = lock.library_entry(spec.stem)
    impl = spec.impl
    if rec is None:
        raise TilefishLockError(
            f"the lock {lock.path!r} has no pin for '{spec.stem}' ({impl}) on {arch}: the lock was made without this operator (or before it was "
            f"declared), and a locked export never asks a heuristic; {RELOCK}"
        )
    if rec["impl"] != impl:
        raise TilefishLockError(f"the lock {lock.path!r} pins '{spec.stem}' as a {rec['impl']}, and the declaration is a {impl}; {RELOCK}")
    sms = lock.sm_count
    assert sms is not None  # (read_lock: a library record needs the device's SM count)
    want = spec.pinned_digest(sms)
    if rec["declaration_digest"] != want or rec["workspace_bytes"] != spec.workspace_bytes:
        raise TilefishLockError(
            f"the lock {lock.path!r} pins '{spec.stem}' ({impl}) for another declaration: its declaration digest is {rec['declaration_digest']}, and this "
            f"declaration's on a device of {sms} SMs is {want} (the operator, its options or its buckets changed since the lock was made); {RELOCK}"
        )
    if isinstance(spec, _conv.ConvSpec):
        pin = _cudnn.pin_of(rec["pin"], f"the lock's pin of '{spec.stem}'")
        if pin.api != spec.api:
            raise TilefishLockError(f"the lock {lock.path!r} has a {pin.api} pin for '{spec.stem}', and the declaration's api is {spec.api!r}; {RELOCK}")
        if "canary" not in rec:
            raise TilefishLockError(f"the lock {lock.path!r} has no canary for the cuDNN convolution '{spec.stem}'; {RELOCK}")
        return _valid(_conv.BuiltConv(spec, arch, pin, lock.toolchain["cudnn"], sms, _ordered(rec["canary"], ("seed", "y_digest"))), lock)
    version = lock.toolchain["cublaslt"]
    if not spec.matmul:
        return _valid(BuiltLibrary(spec, arch, rec["algo"], version, sms), lock)
    if spec.contract == "measured-exact" and rec["contract"] != "measured-exact":
        raise TilefishLockError(
            f"the lock {lock.path!r} records the pin of '{spec.stem}' as {rec['contract']}, and the declaration asks for contract='measured-exact' (an "
            f"export refuses such a pin); {RELOCK}"
        )
    if spec.canary and "canary" not in rec:
        raise TilefishLockError(f"the lock {lock.path!r} has no canary for '{spec.stem}', and its declaration has one (canary=True); {RELOCK}")
    canary = _ordered(rec["canary"], CANARY_KEYS) if spec.canary else None
    return _valid(BuiltLibrary(spec, arch, rec["algo"], version, sms, rec["contract"], _ordered(rec["verification"], VERIFICATION_KEYS), canary), lock)


def _valid(built: Any, lock: Lock) -> Any:
    """``built`` (from the lock), after its entry passed every rule a manifest reader holds a library entry to (``validate_entry``): a record of the
    lock that would make an entry no host reads is refused here, before anything is written."""
    from ._library import validate_entry

    try:
        validate_entry(json.loads(json.dumps(built.entry())))
    except TilefishManifestError as e:
        raise TilefishLockError(f"the lock {lock.path!r} has a record of '{built.stem}' that makes no valid manifest entry: {e}") from None
    return built


def _ordered(record: "dict[str, Any]", keys: "tuple[str, ...]") -> "dict[str, Any]":
    """A record of the lock (whose keys are sorted) in the order of the keys the export writes it in: the manifest is written in the order of its
    dicts, not sorted."""
    return {k: record[k] for k in keys}


def locked_fusion(graph: Any, verify: "bool | None", lock: Lock) -> "dict[int, Any] | None":
    """What the export's verification of ``graph``'s fused regions found, from the lock (the ``checked`` of :func:`tilefish._fusion.verify_for_export`,
    which the fusion report records): ``None`` when the export verifies nothing. A region the export would verify that the lock has no record of is
    refused: re-lock on a GPU."""
    from . import _fusion
    from .errors import TilefishRuntimeError

    if verify is not None and not isinstance(verify, bool):
        raise TilefishRuntimeError(f"verify= is True, False or None (the graph's tilefish.fusion(verify=...)), got {verify!r}")
    if not _fusion.has_arithmetic(graph):
        return None
    want = _fusion.settings_of(graph).verify if verify is None else verify
    f = _fusion.fused(graph)
    if not want or not (f.fused_regions or f.hooked):
        return None
    recorded = {r["region"]: r for r in lock.doc["fusion"].get(f.source.name, [])}
    position = {id(r): i for i, r in enumerate(f.regions)}
    out: "dict[int, Any]" = {}
    for r in [*f.fused_regions, *(h.region for h in f.hooked)]:
        i = position[id(r)]
        h = f.hooked_region(r)
        op = h.op.name if h is not None else r.kernel.name
        rec = recorded.get(i)
        if rec is None or rec["op"] != op:
            raise TilefishLockError(
                f"the lock {lock.path!r} has no verification of the fused region {i} ('{op}') of graph '{graph.name}': a locked export runs nothing on a "
                f"device, and the region is verified on one; {RELOCK} (or export with verify=False)"
            )
        out[r.index] = rec["verified"]
    return out


def verify_tree(directory: "str | os.PathLike[str]", lock: Lock) -> None:
    """Every file of ``directory`` (but ``trace/``) must be a file of the lock, with its sha256, and every file of the lock must be there. Raises
    :class:`~tilefish.errors.TilefishLockError` naming the first difference: a missing file, then a file that differs (the cubins first, then the
    manifest, then the plans and the rest), then a file the lock does not have."""
    from ._manifest import MANIFEST_NAME

    directory = pathlib.Path(directory)
    have = tree(directory)
    want = lock.doc["files"]
    missing = [name for name in want if name not in have]
    if missing:
        raise TilefishLockError(
            f"the export did not write {missing[0]!r}, which the lock {lock.path!r} has: the lock is of an export of other operators (or of other "
            f"options: buckets=, reuse=, verify=); {RELOCK}"
        )
    cubins = {k["cubin"] for k in lock.doc["kernels"].values()}

    def order(name: str) -> "tuple[int, str]":
        return (0 if name in cubins else 1 if name == MANIFEST_NAME else 2, name)

    for name in sorted(want, key=order):
        if have[name] != want[name]:
            what = "the manifest" if name == MANIFEST_NAME else "a cubin" if name in cubins else "a file"
            raise TilefishLockError(
                f"{what} the export wrote, {name!r}, is not the lock's: sha256 {have[name]} here, {want[name]} in the lock {lock.path!r}. A locked "
                f"export writes what an export on a GPU writes with the lock's pins; if the change is meant, {RELOCK}"
            )
    extra = sorted(set(have) - set(want))
    if extra:
        raise TilefishLockError(
            f"{str(directory)!r} has {extra[0]!r}, a file the lock {lock.path!r} does not have: export into an empty directory (a locked export holds "
            f"every file of it to the lock), or {RELOCK}"
        )
    # the directory locks to the very lock: what the files say (the digests to pin, the binaries, the pins, the regions) is what the lock says, so a lock
    # whose files and digests disagree (a digest a host would be told to pin, edited by hand) is refused too
    from .aot import _first_difference, _show

    found = _first_difference(lock.doc, lock_of(directory, include_recipe="compiler_recipe" in lock.doc), "")
    if found is not None:
        path, want_v, got_v = found
        raise TilefishLockError(
            f"the lock {lock.path!r} is not the lock of the files it holds: at {path} it has {_show(want_v)}, and the directory, whose every file is the "
            f"lock's, gives {_show(got_v)}; the lock was edited by hand: {RELOCK}"
        )


# -- CLI helpers: inspect & diff ---------------------------------------------------------------------------------------------------------------


def _diff_paths(a: Any, b: Any, at: str = "") -> "list[str]":
    if isinstance(a, dict) and isinstance(b, dict):
        out: "list[str]" = []
        for k in sorted(set(a) | set(b)):
            here = f"{at}.{k}" if at else k
            out.extend(_diff_paths(a[k], b[k], here) if k in a and k in b else [here])
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in _diff_paths(x, y, f"{at}[{i}]")]
    return [] if a == b else [at or "."]


def diff_locks(path_a: "str | os.PathLike[str]", path_b: "str | os.PathLike[str]") -> "list[str]":
    """Semantic JSON paths where two lock files differ (empty list when their parsed documents are identical)."""
    a = read_lock(path_a).doc
    b = read_lock(path_b).doc
    return _diff_paths(a, b)


def inspect_lock(path: "str | os.PathLike[str]") -> str:
    """Human-readable summary of a ``tilefish.lock.v3`` file (device, toolchain, pins, library ops, kernels, digests, file count)."""
    from . import _cudnn, _selection

    lock = read_lock(path)
    doc = lock.doc
    stems = sum(len(g["entries"]) for g in doc["library"].values())
    lines = [
        f"lock: {path} ({doc['schema']}, tilefish {doc['tilefish']}, recipe {lock.compiler_recipe})",
        f"device: {lock.device_words}",
        f"toolchain: {_inline(doc['toolchain'])}",
        f"digests: manifest={doc['digests']['manifest'][:16]}..."
        + (f" set={doc['digests']['set'][:16]}..." if "set" in doc["digests"] else "")
        + f" ({len(doc['digests']['plans'])} plans)",
        f"counts: {len(doc['pins'])} distinct pins, {len(doc['library'])} library ops ({stems} stems), "
        f"{len(doc['kernels'])} kernels, {len(doc['fusion'])} fused graphs, {len(doc['files'])} files",
    ]
    if doc["pins"]:
        lines.append("pins:")
        for pid, obj in doc["pins"].items():
            if pid.startswith("c:"):
                desc = _selection.pin_text(_cudnn.pin_of(obj, pid))
            else:
                cfg = obj["config"]
                desc = f"algo {obj['algo'][:16]}... (id={cfg['id']} tile={cfg['tile_id']} stages={cfg['stages_id']} splitk={cfg['splitk_num']})"
            lines.append(f"  {pid}: {desc}")
    return "\n".join(lines)


def main(argv: "list[str] | None" = None) -> int:
    """CLI entrypoint (``tilefish-lock``): ``write``, ``inspect``, and ``diff``."""
    ap = argparse.ArgumentParser(prog="tilefish-lock", description="Write, inspect, or diff tilefish lock files (tilefish.lock.v3).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_write = sub.add_parser("write", help="Write a lock file from an export directory.")
    p_write.add_argument("directory", help="Export directory written by tilefish.runtime.export.")
    p_write.add_argument("output", help="Output lock file path.")
    p_inspect = sub.add_parser("inspect", help="Print a readable summary of a lock file.")
    p_inspect.add_argument("lock", help="Path to a lock file.")
    p_diff = sub.add_parser("diff", help="Compare two lock files (exit 0 when byte-identical, 1 when different).")
    p_diff.add_argument("a", help="First lock file.")
    p_diff.add_argument("b", help="Second lock file.")
    p_diff.add_argument("--limit", type=int, default=20, help="Maximum differing paths to print (default: 20).")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "write":
            doc = write_lock(args.directory, args.output)
            raw = pathlib.Path(args.output).read_bytes()
            stems = sum(len(g["entries"]) for g in doc["library"].values())
            print(
                f"{args.output}: {doc['device']['arch']} (sm_count={doc['device']['sm_count']}), "
                f"{len(doc['pins'])} pins, {stems} library stems, {len(doc['kernels'])} kernels, {len(doc['files'])} files "
                f"({len(raw.splitlines())} lines, {len(raw)} bytes)"
            )
            return 0
        if args.cmd == "inspect":
            print(inspect_lock(args.lock))
            return 0
        if args.cmd == "diff":
            ra, rb = pathlib.Path(args.a).read_bytes(), pathlib.Path(args.b).read_bytes()
            if ra == rb:
                return 0
            changed = diff_locks(args.a, args.b)
            if not changed:
                print("0 JSON paths differ (same JSON, different bytes)")
            else:
                shown = ", ".join(changed[: args.limit])
                more = f" ... (+{len(changed) - args.limit} more)" if len(changed) > args.limit else ""
                print(f"{len(changed)} paths differ: {shown}{more}")
            return 1
    except TilefishLockError as e:
        print(f"tilefish-lock: {e}", file=sys.stderr)
        return 2
    return 0


__all__ = ["LOCK_SCHEMA", "Lock", "canonical", "diff_locks", "inspect_lock", "lock_of", "main", "read_lock", "verify_tree", "write_lock"]
