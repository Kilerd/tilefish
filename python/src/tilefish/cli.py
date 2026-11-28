"""Unified, agent-friendly CLI entrypoint for tilefish (``tilefish`` / ``python -m tilefish``).

Subcommands:
- ``tilefish version [--json]``: show package version, lock schema, and runtime capabilities.
- ``tilefish verify DIR [--lock FILE] [--pin DIGEST] [--json]``: verify an export directory (manifest, plan/plan-set, optional pin & lock) on CPU.
- ``tilefish lock <write|inspect|diff> ... [--json]``: write, inspect, or diff ``tilefish.lock.v3`` lock files.
- ``tilefish advise DIR [options]``: rank fusion candidates and estimate savings (top-level alias for ``tilefish-explain DIR --advise``).
- ``tilefish profile DIR --out FILE --load MODULE:ATTR [options]``: measure per-step GPU timings for a plan.
- ``tilefish explain ...``: pass-through to ``tilefish-explain`` (SASS annotation, diff, probes).
- ``tilefish perf ...``: pass-through to ``tilefish-perf`` (``tilefish.perf.v1`` performance prior database, when installed).

Exit codes:
- ``0``: success / verified / identical.
- ``1``: semantic difference (``lock diff``) or verification failure (``verify``).
- ``2``: CLI usage error, missing file, or invalid input.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys
from typing import Any, Sequence

from .errors import TilefishError, TilefishLockError, TilefishManifestError


def _emit(data: Any, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(data, indent=1, sort_keys=True))
    else:
        print(text)


def _cmd_version(argv: "Sequence[str]") -> int:
    from . import __version__, _lock

    ap = argparse.ArgumentParser(prog="tilefish version", description="Show tilefish version, schemas, and runtime capabilities.")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    args = ap.parse_args(argv)

    native_available = False
    try:
        from . import _native  # noqa: F401

        native_available = True
    except Exception:
        native_available = False

    perf_available = importlib.util.find_spec("tilefish._perf") is not None
    recipe = getattr(_lock, "COMPILER_RECIPE", 1)
    payload: "dict[str, Any]" = {
        "tilefish": __version__,
        "lock_schema": _lock.LOCK_SCHEMA,
        "compiler_recipe": recipe,
        "native_runtime": native_available,
        "perf_db": perf_available,
        "commands": ["version", "verify", "lock", "tune", "from-torch", "advise", "profile", "explain", "perf"],
    }
    text = (
        f"tilefish {__version__} (lock={_lock.LOCK_SCHEMA}, recipe={recipe}, "
        f"native={'yes' if native_available else 'no'}, perf_db={'yes' if perf_available else 'no'})"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def _cmd_verify(argv: "Sequence[str]") -> int:
    from . import _lock, _plan
    from ._manifest import MANIFEST_NAME, Manifest

    ap = argparse.ArgumentParser(
        prog="tilefish verify",
        description="Verify an export directory (manifest, plan or plan set, optional pin and lock file) on CPU.",
    )
    ap.add_argument("directory", help="Export directory written by tilefish.runtime.export.")
    ap.add_argument("--lock", metavar="FILE", help="Also verify every file in the directory against a tilefish.lock.v3 lock file.")
    ap.add_argument("--pin", metavar="DIGEST", help="Expected 64-hex digest (plan set digest, plan digest, or manifest digest).")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    args = ap.parse_args(argv)

    directory = pathlib.Path(args.directory)
    if not directory.is_dir():
        msg = f"export directory not found: {str(directory)!r}"
        if args.json:
            print(json.dumps({"ok": False, "directory": str(directory), "error": msg}, indent=1, sort_keys=True))
        else:
            print(f"tilefish verify: {msg}", file=sys.stderr)
        return 2

    try:
        manifest = Manifest.load(directory / MANIFEST_NAME, instrumented=True)
        kind = "manifest"
        set_digest: "str | None" = None
        plans: "dict[str, str]" = {}
        primary_digest = manifest.digest

        if (directory / _plan.PLAN_SET_NAME).is_file():
            kind = "plan_set"
            index = _plan.read_plan_set(directory)
            if index["manifest_digest"] != manifest.digest:
                raise TilefishManifestError(f"{_plan.PLAN_SET_NAME} references another manifest than {MANIFEST_NAME}")
            for name, digest in sorted(index["plans"].items()):
                pdoc = _plan.read_plan(directory / _plan.plan_file_name(name))
                if pdoc["plan_digest"] != digest or pdoc["manifest_digest"] != manifest.digest:
                    raise TilefishManifestError(f"plan '{name}' does not match {_plan.PLAN_SET_NAME} or {MANIFEST_NAME}")
                plans[name] = digest
            set_digest = index["set_digest"]
            primary_digest = set_digest
        elif (directory / _plan.PLAN_NAME).is_file():
            kind = "plan"
            pdoc = _plan.read_plan(directory)
            if pdoc["manifest_digest"] != manifest.digest:
                raise TilefishManifestError(f"{_plan.PLAN_NAME} references another manifest than {MANIFEST_NAME}")
            plans[pdoc["graph"]] = pdoc["plan_digest"]
            primary_digest = pdoc["plan_digest"]

        if args.pin is not None:
            if args.pin != primary_digest:
                raise TilefishManifestError(
                    f"pin mismatch for {kind} in {str(directory)!r}: got {primary_digest}, expected {args.pin}"
                )

        lock_verified = False
        if args.lock is not None:
            lock = _lock.read_lock(args.lock)
            _lock.verify_tree(directory, lock)
            lock_verified = True

        payload: "dict[str, Any]" = {
            "ok": True,
            "directory": str(directory),
            "kind": kind,
            "tilefish": manifest.doc.get("tilefish"),
            "manifest_digest": manifest.digest,
            "set_digest": set_digest,
            "plans": plans,
            "kernels": len(manifest.doc["kernels"]),
            "library_entries": len(manifest.doc["library"]),
            "pin_verified": args.pin is not None,
            "lock_verified": lock_verified,
        }
        summary = (
            f"OK {directory}: {kind} digest={primary_digest[:16]}... "
            f"(kernels={payload['kernels']}, library={payload['library_entries']}, plans={len(plans)}"
            + (", lock=ok" if lock_verified else "")
            + ")"
        )
        _emit(payload, as_json=args.json, text=summary)
        return 0
    except (TilefishLockError, TilefishManifestError, TilefishError) as e:
        if args.json:
            print(json.dumps({"ok": False, "directory": str(directory), "error": str(e)}, indent=1, sort_keys=True))
        else:
            print(f"tilefish verify: {e}", file=sys.stderr)
        return 1


def _cmd_lock(argv: "Sequence[str]") -> int:
    from . import _lock

    ap = argparse.ArgumentParser(prog="tilefish lock", description="Write, inspect, or diff tilefish lock files (tilefish.lock.v3).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_write = sub.add_parser("write", help="Write a lock file from an export directory.")
    p_write.add_argument("directory", help="Export directory written by tilefish.runtime.export.")
    p_write.add_argument("output", help="Output lock file path.")
    p_write.add_argument("--json", action="store_true", help="Emit structured JSON summary.")

    p_inspect = sub.add_parser("inspect", help="Print a summary of a lock file.")
    p_inspect.add_argument("lock", help="Path to a lock file.")
    p_inspect.add_argument("--json", action="store_true", help="Emit structured JSON summary.")

    p_diff = sub.add_parser("diff", help="Compare two lock files (exit 0 when byte-identical, 1 when different).")
    p_diff.add_argument("a", help="First lock file.")
    p_diff.add_argument("b", help="Second lock file.")
    p_diff.add_argument("--limit", type=int, default=20, help="Maximum differing paths to print (default: 20).")
    p_diff.add_argument("--json", action="store_true", help="Emit structured JSON diff result.")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "write":
            doc = _lock.write_lock(args.directory, args.output)
            raw = pathlib.Path(args.output).read_bytes()
            stems = sum(len(g["entries"]) for g in doc["library"].values())
            payload = {
                "output": str(args.output),
                "schema": doc["schema"],
                "tilefish": doc["tilefish"],
                "device": doc["device"],
                "pins": len(doc["pins"]),
                "library_ops": len(doc["library"]),
                "library_stems": stems,
                "kernels": len(doc["kernels"]),
                "files": len(doc["files"]),
                "lines": len(raw.splitlines()),
                "bytes": len(raw),
                "digests": doc["digests"],
            }
            text = (
                f"{args.output}: {doc['device']['arch']} (sm_count={doc['device']['sm_count']}), "
                f"{len(doc['pins'])} pins, {stems} library stems, {len(doc['kernels'])} kernels, {len(doc['files'])} files "
                f"({len(raw.splitlines())} lines, {len(raw)} bytes)"
            )
            _emit(payload, as_json=args.json, text=text)
            return 0
        if args.cmd == "inspect":
            lock = _lock.read_lock(args.lock)
            doc = lock.doc
            stems = sum(len(g["entries"]) for g in doc["library"].values())
            payload = {
                "path": str(args.lock),
                "schema": doc["schema"],
                "tilefish": doc["tilefish"],
                "compiler_recipe": getattr(lock, "compiler_recipe", 1),
                "device": doc["device"],
                "toolchain": doc["toolchain"],
                "digests": doc["digests"],
                "counts": {
                    "pins": len(doc["pins"]),
                    "library_ops": len(doc["library"]),
                    "library_stems": stems,
                    "kernels": len(doc["kernels"]),
                    "fused_graphs": len(doc["fusion"]),
                    "files": len(doc["files"]),
                },
            }
            _emit(payload, as_json=args.json, text=_lock.inspect_lock(args.lock))
            return 0
        if args.cmd == "diff":
            ra, rb = pathlib.Path(args.a).read_bytes(), pathlib.Path(args.b).read_bytes()
            if ra == rb:
                if args.json:
                    print(json.dumps({"identical": True, "diff_count": 0, "paths": []}, indent=1, sort_keys=True))
                return 0
            changed = _lock.diff_locks(args.a, args.b)
            if args.json:
                print(
                    json.dumps(
                        {
                            "identical": False,
                            "same_json": len(changed) == 0,
                            "diff_count": len(changed),
                            "paths": changed[: args.limit],
                            "truncated": max(0, len(changed) - args.limit),
                        },
                        indent=1,
                        sort_keys=True,
                    )
                )
            elif not changed:
                print("0 JSON paths differ (same JSON, different bytes)")
            else:
                shown = ", ".join(changed[: args.limit])
                more = f" ... (+{len(changed) - args.limit} more)" if len(changed) > args.limit else ""
                print(f"{len(changed)} paths differ: {shown}{more}")
            return 1
    except (TilefishLockError, OSError) as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(e)}, indent=1, sort_keys=True))
        else:
            print(f"tilefish lock: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_advise(argv: "Sequence[str]") -> int:
    from . import explain

    if any(a in ("-h", "--help") for a in argv):
        ap = argparse.ArgumentParser(
            prog="tilefish advise",
            description="Rank fusion candidates of a plan and estimate time/bandwidth savings (forwards to tilefish-explain --advise).",
        )
        ap.add_argument("directory", help="Export directory containing manifest.json and plan(s).")
        ap.add_argument("--graph", help="Graph name (required for a plan set).")
        ap.add_argument("--bucket", help="Bucket selection (e.g. D=96,T=128).")
        ap.add_argument("--timing", metavar="FILE", help="Measured step timings JSON from `tilefish profile`.")
        ap.add_argument("--perf-db", metavar="FILE", help="Performance prior database (.jsonl) when supported.")
        ap.add_argument("--machine", metavar="ARCH", help="Roofline architecture override (e.g. sm_90, sm_103, sm_120).")
        ap.add_argument("--bandwidth", type=float, metavar="GBPS", help="Memory bandwidth override in GB/s.")
        ap.add_argument("--keep", action="append", default=[], metavar="BUFFER", help="Buffer to keep stored (repeatable).")
        ap.add_argument("--top", type=int, default=20, help="Maximum candidates to show in text output (default: 20).")
        ap.add_argument("--json", action="store_true", help="Emit structured JSON advice.")
        ap.parse_args(argv)
        return 0
    return explain.main([*argv, "--advise"])


def _cmd_profile(argv: "Sequence[str]") -> int:
    from . import explain

    ap = argparse.ArgumentParser(
        prog="tilefish profile",
        description="Measure per-step device time of a plan at a bucket (needs a GPU and --load).",
    )
    ap.add_argument("directory", help="Export directory containing manifest.json and plan(s).")
    ap.add_argument("--out", "-o", required=True, metavar="FILE", help="Output timing JSON file.")
    ap.add_argument("--load", required=True, metavar="MODULE:ATTR", help="@tilefish.graph to replay with.")
    ap.add_argument("--graph", help="Graph name (optional when inferred from --load).")
    ap.add_argument("--bucket", help="Bucket selection (e.g. M=128).")
    ap.add_argument("--reps", type=int, default=50, help="Timed repetitions (default: 50).")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup runs (default: 5).")
    ap.add_argument("--method", choices=("graph", "events"), default="graph", help="Timing method (default: graph).")
    ap.add_argument("--devscalar", action="append", default=[], metavar="NAME=VALUE", help="Device scalar value (repeatable).")
    ap.add_argument("--pin", help="Plan or plan-set digest pin.")
    ap.add_argument("--trust-directory", action="store_true", help="Replay without a pin.")
    ap.add_argument("--advise", action="store_true", help="Also run fusion advisor using the measured timings.")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    args = ap.parse_args(argv)

    forwarded: "list[str]" = [
        args.directory,
        "--profile",
        args.out,
        "--load",
        args.load,
        "--reps",
        str(args.reps),
        "--warmup",
        str(args.warmup),
        "--method",
        args.method,
    ]
    if args.graph:
        forwarded.extend(["--graph", args.graph])
    if args.bucket:
        forwarded.extend(["--bucket", args.bucket])
    for ds in args.devscalar:
        forwarded.extend(["--devscalar", ds])
    if args.pin:
        forwarded.extend(["--pin", args.pin])
    if args.trust_directory:
        forwarded.append("--trust-directory")
    if args.advise:
        forwarded.append("--advise")
    if args.json:
        forwarded.append("--json")
    return explain.main(forwarded)


def _cmd_explain(argv: "Sequence[str]") -> int:
    from . import explain

    return explain.main(argv)


def _cmd_tune(argv: "Sequence[str]") -> int:
    from . import _tune

    return _tune.main(argv)


def _cmd_from_torch(argv: "Sequence[str]") -> int:
    from . import _from_torch

    return _from_torch.main(argv)


def _cmd_perf(argv: "Sequence[str]") -> int:
    try:
        mod = importlib.import_module("tilefish._perf")
    except ImportError:
        print("tilefish perf: PerfDB (`tilefish._perf`) is not available in this build.", file=sys.stderr)
        return 2
    return int(mod.main(list(argv)))


_COMMANDS = {
    "version": (_cmd_version, "Show tilefish version, schemas, and runtime capabilities."),
    "verify": (_cmd_verify, "Verify an export directory (manifest, plan/plan-set, optional pin & lock) on CPU."),
    "lock": (_cmd_lock, "Write, inspect, or diff tilefish.lock.v3 lock files."),
    "tune": (_cmd_tune, "Race heterogeneous backends per bucket with PerfDB pruning and numerical gates."),
    "from-torch": (_cmd_from_torch, "Import a PyTorch nn.Module (or IR) into a runnable tilefish skeleton + fusion report."),
    "advise": (_cmd_advise, "Rank fusion candidates and estimate time/bandwidth savings."),
    "profile": (_cmd_profile, "Measure per-step GPU timings of a plan."),
    "explain": (_cmd_explain, "Inspect kernel SASS, diffs, and intra-kernel probe traces."),
    "perf": (_cmd_perf, "Query and manage tilefish.perf.v1 performance prior databases."),
}


def _help_text() -> str:
    lines = [
        "usage: tilefish <command> [args...]",
        "",
        "Unified CLI for tilefish (deterministic GPU inference plans, locks, advisor & PerfDB).",
        "",
        "commands:",
    ]
    for name, (_, desc) in _COMMANDS.items():
        lines.append(f"  {name:<10} {desc}")
    lines.append("")
    lines.append("Run `tilefish <command> --help` for command-specific options.")
    return "\n".join(lines)


def main(argv: "Sequence[str] | None" = None) -> int:
    """Entrypoint for the ``tilefish`` CLI."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(_help_text())
        return 0
    if args[0] in ("-V", "--version"):
        return _cmd_version([])
    cmd, rest = args[0], args[1:]
    entry = _COMMANDS.get(cmd)
    if entry is None:
        print(f"tilefish: unknown command {cmd!r}. Run `tilefish --help` for available commands.", file=sys.stderr)
        return 2
    fn, _ = entry
    return fn(rest)


__all__ = ["main"]
