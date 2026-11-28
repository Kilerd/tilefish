"""Performance prior & candidate-pruning database (:mod:`tilefish._perf`, ``tilefish-perf``).

Records measured operator timings (``tilefish.perf.v1``, one canonical JSON object per line in ``.jsonl``) indexed by hardware/toolchain environment,
canonical operator problem, backend/implementation configuration, and numerical contract. It lives outside every manifest, plan, and lock digest:
it is strictly advisory — used to prune candidate backends/algorithms before running on a target GPU, emit draft ``AlgoTable`` / ``CudnnTable``
snippets for exact contract-compatible hits, and supply better-than-roofline offline timing priors to ``tilefish-explain --advise --perf-db``.

Nothing here imports torch, Triton, or CUDA drivers.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import pathlib
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .errors import TilefishError

PERF_SCHEMA = "tilefish.perf.v1"
MODES = ("plan_graph", "plan_events", "isolated")
L2_STATES = ("warm", "cold", "unknown")
PROVENANCES = ("official", "ci", "local")
CONTRACTS = ("exact", "measured-exact", "binary-defined", "library")
CONFIDENCE_LEVELS = ("exact", "near_version", "interpolated", "roofline")

DEFAULT_MAX_JITTER = 1.35  # p90_us / p10_us above this is considered noisy
DEFAULT_HEALTH_BW_RATIO = 0.70  # copy_GBps below 70% of the same (arch, gpu, sm_count) median is flagged unhealthy
DEFAULT_MAX_SHAPE_DIST = 1.6  # max log-space Euclidean distance for L3 shape interpolation (~5x along a single dim)
CACHE_ENV = "TILEFISH_PERF_CACHE"


class TilefishPerfError(TilefishError, ValueError):
    """A performance database file, record, ingest input, or query is malformed or cannot be read."""


# -- canonical JSON & validation ---------------------------------------------------------------------------------------------------------------


def _compact(doc: Any) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _positive_num(val: Any, what: str, *, allow_none: bool = False) -> "float | None":
    if val is None:
        if allow_none:
            return None
        raise TilefishPerfError(f"{what} is required and must be a positive number")
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
        raise TilefishPerfError(f"{what} must be a positive finite number, got {val!r}")
    return float(val)


def _nonneg_int(val: Any, what: str, *, allow_none: bool = False) -> "int | None":
    if val is None:
        if allow_none:
            return None
        raise TilefishPerfError(f"{what} is required and must be a non-negative integer")
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise TilefishPerfError(f"{what} must be a non-negative integer, got {val!r}")
    return val


def _norm_arch(arch: str) -> str:
    s = str(arch).strip()
    return s if s.startswith("sm_") else f"sm_{s}"


def validate_record(doc: Any, *, where: str = "record") -> "dict[str, Any]":
    """Validate a ``tilefish.perf.v1`` record dict and return it (raises :class:`TilefishPerfError`)."""
    if not isinstance(doc, Mapping):
        raise TilefishPerfError(f"{where}: expected a JSON object")
    if doc.get("schema") != PERF_SCHEMA:
        raise TilefishPerfError(f"{where}: schema is {doc.get('schema')!r}, expected {PERF_SCHEMA!r}")
    for sec in ("env", "problem", "impl", "numerics", "measurement", "meta"):
        if not isinstance(doc.get(sec), Mapping):
            raise TilefishPerfError(f"{where}: missing or non-object section {sec!r}")
    env, prob, impl, num, meas, meta = (doc[k] for k in ("env", "problem", "impl", "numerics", "measurement", "meta"))
    arch = env.get("arch")
    if not isinstance(arch, str) or not arch.startswith("sm_"):
        raise TilefishPerfError(f"{where}: env.arch must be 'sm_<cap>', got {arch!r}")
    _nonneg_int(env.get("sm_count"), f"{where}: env.sm_count", allow_none=True)
    _positive_num(env.get("copy_GBps"), f"{where}: env.copy_GBps", allow_none=True)
    _positive_num(env.get("clock_khz"), f"{where}: env.clock_khz", allow_none=True)
    op_class = prob.get("op_class")
    if not isinstance(op_class, str) or not op_class:
        raise TilefishPerfError(f"{where}: problem.op_class must be a non-empty string")
    if not isinstance(impl.get("backend"), str) or not impl["backend"]:
        raise TilefishPerfError(f"{where}: impl.backend must be a non-empty string")
    if meas.get("mode") not in MODES:
        raise TilefishPerfError(f"{where}: measurement.mode must be one of {MODES}, got {meas.get('mode')!r}")
    if meas.get("l2_state", "unknown") not in L2_STATES:
        raise TilefishPerfError(f"{where}: measurement.l2_state must be one of {L2_STATES}, got {meas.get('l2_state')!r}")
    _positive_num(meas.get("net_us"), f"{where}: measurement.net_us")
    _positive_num(meas.get("trimmed_us"), f"{where}: measurement.trimmed_us", allow_none=True)
    _positive_num(meas.get("p10_us"), f"{where}: measurement.p10_us", allow_none=True)
    _positive_num(meas.get("p90_us"), f"{where}: measurement.p90_us", allow_none=True)
    prov = meta.get("provenance", "local")
    if prov not in PROVENANCES:
        raise TilefishPerfError(f"{where}: meta.provenance must be one of {PROVENANCES}, got {prov!r}")
    if num.get("contract") is not None and num["contract"] not in CONTRACTS:
        raise TilefishPerfError(f"{where}: numerics.contract must be one of {CONTRACTS}, got {num['contract']!r}")
    return dict(doc)


def record_fingerprint(doc: "Mapping[str, Any]") -> str:
    """Stable content key identifying what a record measures (env + problem + impl + numerics + measurement mode/l2_state).

    Used to deduplicate repeated ingests of the exact same benchmark point while keeping distinct configs or environments separate.
    """
    env = {k: doc["env"].get(k) for k in ("arch", "gpu", "sm_count", "sm_count_target", "cuda_driver", "cuda_runtime", "cublaslt", "cudnn", "triton", "ptxas")}
    key = {
        "env": env,
        "problem": doc["problem"],
        "impl": doc["impl"],
        "numerics": doc["numerics"],
        "mode": doc["measurement"].get("mode"),
        "l2_state": doc["measurement"].get("l2_state", "unknown"),
    }
    return hashlib.sha256(_compact(key).encode("utf-8")).hexdigest()[:24]


# -- ingesting from an export directory + step-timing.v1 ---------------------------------------------------------------------------------------


def _extract_ptxas_version(text: "str | None") -> "str | None":
    if not text:
        return None
    s = str(text).strip()
    if ", V" in s:
        s = s.rsplit(", V", 1)[1].strip()
    return s.split(";", 1)[0].split()[0] if s else None


def _selection_lookup(directory: pathlib.Path, arch: "str | None") -> "dict[str, tuple[str, dict[str, Any]]]":
    """Map entry stem -> (op_name, chosen_group) from ``selection.json`` when present."""
    from . import _selection

    try:
        doc = _selection.read(directory)
    except TilefishError:
        return {}
    if doc is None:
        return {}
    sels = doc.get("selections") or {}
    arch_map = sels.get(arch) if arch else (next(iter(sels.values())) if len(sels) == 1 else {})
    if not isinstance(arch_map, Mapping):
        return {}
    out: "dict[str, tuple[str, dict[str, Any]]]" = {}
    for op_name, rec in arch_map.items():
        if not isinstance(rec, Mapping):
            continue
        for g in rec.get("chosen") or []:
            if not isinstance(g, Mapping):
                continue
            for stem in g.get("entries") or []:
                out[str(stem)] = (str(op_name), dict(g))
    return out


def _problem_and_impl_for_entry(
    info: Any,
    cost: Any,
    entry: "Mapping[str, Any] | None",
    sel_group: "Mapping[str, Any] | None",
    *,
    op_classes: "Mapping[str, str] | None" = None,
) -> "tuple[dict[str, Any], dict[str, Any], dict[str, Any]]":
    """Build ``(problem, impl, numerics)`` for one plan step from its manifest entry, resolved cost, and optional selection record."""
    nbytes = int(cost.nbytes)
    flops = int(cost.flops) if cost.flops is not None else None
    override = (op_classes or {}).get(info.op or "") or (op_classes or {}).get(info.entry or "")

    if entry is not None and "impl" in entry:
        backend = str(entry["impl"])
        if backend in ("cublaslt.gemm", "cublaslt.gemm_bias", "cublaslt.matmul"):
            dtypes = entry.get("dtypes") or {}
            layout = f"{entry.get('transa', 'T')}{entry.get('transb', 'N')}"
            if backend == "cublaslt.matmul":
                epilogue = str(entry.get("epilogue", "none"))
                beta = int(entry.get("beta", 0))
                contract: "str | None" = entry.get("contract") or "library"
            elif backend == "cublaslt.gemm_bias":
                epilogue = "bias"
                beta = 0
                contract = "library"
            else:
                epilogue = "none"
                beta = 0
                contract = "library"
            in_dt = str(dtypes.get("a", "bf16"))
            out_dt = str(dtypes.get("out", dtypes.get("d", in_dt)))
            acc_dt = "f32"
            problem: "dict[str, Any]" = {
                "op_class": override or "gemm",
                "layout": layout,
                "m": int(entry["m"]),
                "n": int(entry["n"]),
                "k": int(entry["k"]),
                "in_dtype": in_dt,
                "out_dtype": out_dt,
                "acc_dtype": acc_dt,
                "epilogue": epilogue,
                "beta": beta,
                "bytes": nbytes,
                "flops": flops,
            }
            if entry.get("algo_source") == "imported":
                source = "algos"
            else:
                source = f"heuristic:{entry.get('heuristic', 'tilefish')}"
            impl_doc: "dict[str, Any]" = {
                "backend": backend,
                "source": (sel_group or {}).get("chosen_by") or source,
                "workspace_bytes": entry.get("workspace_bytes"),
                "config": (sel_group or {}).get("config"),
                "algo": entry.get("algo"),
            }
            reduced = bool(
                entry.get("allow_bf16_reduction") or entry.get("allow_f16_reduction") or entry.get("allow_f32_reduction")
            )
            tf32 = "TF32" in str(entry.get("compute_type", ""))
            numerics: "dict[str, Any]" = {
                "contract": contract,
                "allow_reduced_reduction": reduced,
                "tf32": tf32,
                "fp_fusion": None,
            }
            return problem, impl_doc, numerics

        if backend == "cudnn.conv_fwd":
            dtypes = entry.get("dtypes") or {}
            in_dt = str(dtypes.get("x", "f16"))
            out_dt = str(dtypes.get("y", dtypes.get("out", in_dt)))
            math_mode = str(entry.get("math", "tensor_op"))
            problem = {
                "op_class": override or "conv_fwd",
                "layout": str(entry.get("layout", "NHWC")),
                "n": int(entry["n"]),
                "c": int(entry["c"]),
                "k": int(entry["k"]),
                "groups": int(entry.get("groups", 1)),
                "input": [int(x) for x in entry.get("input") or []],
                "filter": [int(x) for x in entry.get("filter") or []],
                "output": [int(x) for x in entry.get("output") or []],
                "stride": [int(x) for x in entry.get("stride") or []],
                "padding": [int(x) for x in entry.get("padding") or []],
                "dilation": [int(x) for x in entry.get("dilation") or []],
                "in_dtype": in_dt,
                "out_dtype": out_dt,
                "acc_dtype": "f32",
                "math": math_mode,
                "bytes": nbytes,
                "flops": flops,
            }
            choice = str(entry.get("choice", "instant"))
            source = "algos" if choice == "imported" else f"heuristic:{choice}"
            impl_doc = {
                "backend": backend,
                "source": (sel_group or {}).get("chosen_by") or source,
                "workspace_bytes": entry.get("workspace_bytes"),
                "config": entry.get("pin"),
                "pin_text": (sel_group or {}).get("pin"),
            }
            numerics = {
                "contract": "library",
                "allow_reduced_reduction": False,
                "tf32": math_mode == "tf32",
                "fp_fusion": None,
            }
            return problem, impl_doc, numerics

    # Kernel or copy/memset step
    op_name = info.op or info.kind
    kind = (entry or {}).get("kind", info.kind)
    if info.cls == "opaque":
        backend = f"extern.{kind}"
        op_class = override or "extern"
    elif info.cls in ("elementwise", "row", "fused"):
        backend = f"lowered.{info.cls}"
        op_class = override or info.cls
    else:
        backend = f"copy.{info.sub or info.kind}"
        op_class = override or "copy"

    opts = (entry or {}).get("options") or {}
    fp_fusion = opts.get("enable_fp_fusion") if isinstance(opts, Mapping) else None
    problem = {
        "op_class": op_class,
        "op": op_name,
        "bytes": nbytes,
        "flops": flops,
    }
    cfg: Any = (sel_group or {}).get("config")
    if cfg is None and entry is not None:
        parts = []
        if entry.get("num_warps") is not None:
            parts.append(f"{entry['num_warps']} warps")
        if entry.get("num_stages") is not None:
            parts.append(f"{entry['num_stages']} stages")
        if entry.get("block"):
            parts.append(f"block {entry['block']}")
        cfg = ", ".join(parts) if parts else None
    impl_doc = {
        "backend": backend,
        "source": (sel_group or {}).get("chosen_by") or "call",
        "workspace_bytes": ((entry or {}).get("launch") or {}).get("global_scratch_size"),
        "config": cfg,
        "kernel_id": (entry or {}).get("symbol") or op_name,
        "code_sha256": (entry or {}).get("sha256_code") or (entry or {}).get("sha256"),
    }
    numerics = {
        "contract": "exact" if fp_fusion is False else None,
        "allow_reduced_reduction": False,
        "tf32": False,
        "fp_fusion": fp_fusion if isinstance(fp_fusion, bool) else None,
    }
    return problem, impl_doc, numerics


def ingest_export(
    directory: "str | pathlib.Path",
    timing: "str | pathlib.Path | Mapping[str, Any]",
    *,
    graph: "str | None" = None,
    l2_state: str = "warm",
    provenance: str = "local",
    cuda_driver: "str | None" = None,
    cuda_runtime: "int | None" = None,
    op_classes: "Mapping[str, str] | None" = None,
    include_non_library: bool = True,
) -> "list[dict[str, Any]]":
    """Extract ``tilefish.perf.v1`` records from an export directory and a ``tilefish.step-timing.v1`` file/document.

    No GPU is required. Uses ``manifest.json``, the graph's plan, optional ``selection.json``, and the timing file.
    """
    from . import __version__, _advise
    from ._plan import buffer_shapes

    if l2_state not in L2_STATES:
        raise TilefishPerfError(f"l2_state must be one of {L2_STATES}, got {l2_state!r}")
    if provenance not in PROVENANCES:
        raise TilefishPerfError(f"provenance must be one of {PROVENANCES}, got {provenance!r}")

    d = pathlib.Path(directory)
    if isinstance(timing, (str, pathlib.Path)):
        try:
            tdoc = json.loads(pathlib.Path(timing).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise TilefishPerfError(f"cannot read timing file {str(timing)!r}: {e}") from e
    else:
        tdoc = timing
    if not isinstance(tdoc, Mapping) or tdoc.get("schema") != _advise.TIMING_SCHEMA:
        raise TilefishPerfError(f"timing input is not a {_advise.TIMING_SCHEMA} document")

    graph_name = graph or tdoc.get("graph")
    adv = _advise.advise(d, graph_name, timing=tdoc)
    plan_doc = adv.plan
    ex = adv.ex
    arch = str((tdoc.get("device") or {}).get("arch") or tdoc.get("arch") or plan_doc.get("arch") or "sm_103")
    sel_by_stem = _selection_lookup(d, arch)

    # Toolchain versions from manifest entries
    triton_ver: "str | None" = None
    ptxas_ver: "str | None" = None
    for k in ex.kernels.values():
        tc = k.get("toolchain") or {}
        if tc.get("triton") and triton_ver is None:
            triton_ver = str(tc["triton"])
        if tc.get("ptxas") and ptxas_ver is None:
            ptxas_ver = _extract_ptxas_version(tc["ptxas"])

    dev = tdoc.get("device") or {}
    method = str(tdoc.get("method") or "graph")
    mode = "plan_graph" if method == "graph" else "plan_events"
    reps = int(tdoc.get("reps") or 1)
    copy_gbps = dev.get("copy_GBps")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Map step index -> raw timing stats
    step_timing: "dict[int, dict[str, Any]]" = {}
    for st in tdoc.get("steps") or []:
        if isinstance(st, Mapping) and isinstance(st.get("index"), int):
            step_timing[st["index"]] = dict(st.get("us") or {})

    rk = _advise._key(adv.rank_bucket)
    costs = adv.costs[rk]
    _ = buffer_shapes(plan_doc, adv.rank_bucket.get("values") or {})

    records: "list[dict[str, Any]]" = []
    for info, cost in zip(adv.infos, costs):
        if not include_non_library and info.cls != "library":
            continue
        us = step_timing.get(info.index) or {}
        net_us = us.get("net")
        if net_us is None:
            net_us = us.get("trimmed") if us.get("trimmed") is not None else us.get("median")
        if net_us is None or not isinstance(net_us, (int, float)) or not math.isfinite(net_us) or net_us <= 0:
            continue
        entry = ex.library.get(info.entry) if info.kind == "library" else ex.kernels.get(info.entry)
        sel_pair = sel_by_stem.get(info.entry or "")
        sel_group = sel_pair[1] if sel_pair is not None else None
        problem, impl_doc, numerics = _problem_and_impl_for_entry(info, cost, entry, sel_group, op_classes=op_classes)

        cublaslt_ver = entry.get("cublaslt_version") if isinstance(entry, Mapping) else None
        cudnn_ver = entry.get("cudnn_version") if isinstance(entry, Mapping) else None
        sm_count = dev.get("sm_count")
        if sm_count is None and isinstance(entry, Mapping):
            sm_count = entry.get("sm_count")
        sm_target = entry.get("sm_count_target") if isinstance(entry, Mapping) else None

        achieved_gbps = round(cost.nbytes / (net_us * 1e-6) / 1e9, 2) if cost.nbytes > 0 else None
        achieved_tflops = round(cost.flops / (net_us * 1e-6) / 1e12, 3) if cost.flops else None
        bw_util = round(achieved_gbps / copy_gbps, 4) if (achieved_gbps is not None and copy_gbps) else None

        rec = {
            "schema": PERF_SCHEMA,
            "env": {
                "arch": _norm_arch(arch),
                "gpu": dev.get("name"),
                "sm_count": int(sm_count) if sm_count is not None else None,
                "sm_count_target": int(sm_target) if sm_target is not None else None,
                "clock_khz": int(dev["clock_khz"]) if dev.get("clock_khz") is not None else None,
                "copy_GBps": float(copy_gbps) if copy_gbps is not None else None,
                "cuda_driver": cuda_driver,
                "cuda_runtime": cuda_runtime,
                "cublaslt": int(cublaslt_ver) if cublaslt_ver is not None else None,
                "cudnn": int(cudnn_ver) if cudnn_ver is not None else None,
                "triton": triton_ver if info.kind != "library" else None,
                "ptxas": ptxas_ver if info.kind != "library" else None,
            },
            "problem": problem,
            "impl": impl_doc,
            "numerics": numerics,
            "measurement": {
                "mode": mode,
                "l2_state": l2_state,
                "reps": reps,
                "net_us": round(float(net_us), 3),
                "trimmed_us": round(float(us["trimmed"]), 3) if us.get("trimmed") is not None else None,
                "median_us": round(float(us["median"]), 3) if us.get("median") is not None else None,
                "p10_us": round(float(us["p10"]), 3) if us.get("p10") is not None else None,
                "p90_us": round(float(us["p90"]), 3) if us.get("p90") is not None else None,
                "achieved_GBps": achieved_gbps,
                "achieved_TFLOPS": achieved_tflops,
                "bw_util": bw_util,
            },
            "meta": {
                "tilefish": str(tdoc.get("tilefish") or __version__),
                "provenance": provenance,
                "recorded_at": now,
                "source_graph": plan_doc.get("graph"),
                "source_stem": info.entry,
            },
        }
        records.append(validate_record(rec))
    return records


def write_records(path: "str | pathlib.Path", records: "Sequence[Mapping[str, Any]]", *, append: bool = True, dedup: bool = True) -> int:
    """Write ``tilefish.perf.v1`` records as canonical JSONL. Returns the total number of records written to ``path``."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing: "list[dict[str, Any]]" = []
    if append and p.is_file():
        existing = _read_jsonl(p)
    combined = [*existing, *(validate_record(r) for r in records)]
    if dedup:
        by_fp: "dict[str, dict[str, Any]]" = {}
        for r in combined:
            by_fp[record_fingerprint(r)] = r
        combined = list(by_fp.values())
    lines = [_compact(r) for r in combined]
    p.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return len(combined)


# -- loading & caching -------------------------------------------------------------------------------------------------------------------------


def _read_jsonl(path: pathlib.Path) -> "list[dict[str, Any]]":
    out: "list[dict[str, Any]]" = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise TilefishPerfError(f"cannot read perf db {str(path)!r}: {e}") from e
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            doc = json.loads(line)
        except ValueError as e:
            raise TilefishPerfError(f"{path}:{lineno}: invalid JSON: {e}") from e
        out.append(validate_record(doc, where=f"{path}:{lineno}"))
    return out


def _cache_dir() -> pathlib.Path:
    raw = os.environ.get(CACHE_ENV)
    if raw:
        return pathlib.Path(raw)
    return pathlib.Path.home() / ".cache" / "tilefish" / "perf"


def _fetch_url(url: str, *, refresh: bool = False, timeout: float = 15.0) -> pathlib.Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    cdir = _cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    dest = cdir / f"{digest}.jsonl"
    if dest.is_file() and not refresh:
        return dest
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "tilefish-perf/1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except (urllib.error.URLError, OSError) as e:
        if dest.is_file():
            return dest
        raise TilefishPerfError(f"cannot fetch perf db {url!r}: {e}") from e
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


# -- querying, filtering & 4-level matching ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetEnv:
    """Target hardware and software environment to query performance priors for."""

    arch: str
    sm_count: "int | None" = None
    gpu: "str | None" = None
    cublaslt: "int | None" = None
    cudnn: "int | None" = None
    triton: "str | None" = None
    ptxas: "str | None" = None
    cuda_driver: "str | None" = None
    cuda_runtime: "int | None" = None
    copy_GBps: "float | None" = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "arch", _norm_arch(self.arch))


@dataclass(frozen=True)
class NumericsReq:
    """Hard numerical and resource constraints that a candidate record must satisfy."""

    contract: "str | None" = None  # "exact" | "measured-exact" | None (any)
    allow_reduced_reduction: bool = False
    tf32: bool = False
    workspace_bytes: "int | None" = None


@dataclass(frozen=True)
class CandidateResult:
    """One ranked backend/configuration candidate returned by :meth:`PerfDB.query_problem`."""

    backend: str
    source: str
    config: Any
    net_us: float
    achieved_GBps: "float | None"
    achieved_TFLOPS: "float | None"
    contract: "str | None"
    samples: int
    confidence: str
    needs_reverify: bool
    env_summary: str
    algo: "str | None" = None
    kernel_id: "str | None" = None
    pin_text: "str | None" = None

    def to_dict(self) -> "dict[str, Any]":
        d = dataclasses.asdict(self)
        return {k: v for k, v in d.items() if v is not None or k in ("config", "contract")}


@dataclass(frozen=True)
class QueryResult:
    """Result of querying :class:`PerfDB` for one operator problem."""

    confidence: str  # "exact" | "near_version" | "interpolated" | "roofline"
    est_us: "float | None"
    candidates: "tuple[CandidateResult, ...]"
    skipped: "dict[str, int]"  # reason -> count filtered out
    note: str = ""

    def to_dict(self) -> "dict[str, Any]":
        return {
            "confidence": self.confidence,
            "est_us": None if self.est_us is None else round(self.est_us, 3),
            "candidates": [c.to_dict() for c in self.candidates],
            "skipped": dict(self.skipped),
            "note": self.note,
        }


def _jitter_ratio(rec: "Mapping[str, Any]") -> "float | None":
    m = rec["measurement"]
    p10, p90 = m.get("p10_us"), m.get("p90_us")
    if p10 is not None and p90 is not None and p10 > 0:
        return float(p90) / float(p10)
    return None


def _is_numerics_compatible(rec: "Mapping[str, Any]", req: NumericsReq) -> "str | None":
    """Return a skip reason if ``rec`` violates ``req``, else ``None``."""
    num = rec["numerics"]
    contract = num.get("contract")
    if req.contract == "measured-exact" and contract != "measured-exact":
        return "contract"
    if req.contract == "exact" and contract == "binary-defined":
        return "contract"
    if not req.allow_reduced_reduction and num.get("allow_reduced_reduction") is True:
        return "reduced_reduction"
    if not req.tf32 and num.get("tf32") is True:
        return "tf32"
    ws = rec["impl"].get("workspace_bytes")
    if req.workspace_bytes is not None and isinstance(ws, int) and ws > req.workspace_bytes:
        return "workspace"
    return None


def _structural_match(query: "Mapping[str, Any]", rec_prob: "Mapping[str, Any]") -> bool:
    """Whether ``rec_prob`` is the same kind of operator/dtypes/layout/epilogue (ignoring exact shape)."""
    op_class = query.get("op_class")
    if rec_prob.get("op_class") != op_class:
        return False
    if op_class == "gemm":
        for k in ("layout", "in_dtype", "out_dtype", "acc_dtype", "epilogue", "beta"):
            if k in query and query[k] is not None and rec_prob.get(k) != query[k]:
                return False
        return True
    if op_class == "conv_fwd":
        for k in ("layout", "in_dtype", "out_dtype", "math"):
            if k in query and query[k] is not None and rec_prob.get(k) != query[k]:
                return False
        return True
    if query.get("op") is not None and rec_prob.get("op") is not None:
        return query["op"] == rec_prob["op"]
    return True


def _exact_shape_match(query: "Mapping[str, Any]", rec_prob: "Mapping[str, Any]") -> bool:
    op_class = query.get("op_class")
    if op_class == "gemm":
        return all(rec_prob.get(k) == query.get(k) for k in ("m", "n", "k"))
    if op_class == "conv_fwd":
        keys = ("n", "c", "k", "groups", "input", "filter", "stride", "padding", "dilation")
        present = [k for k in keys if k in query]
        if present:
            return all(rec_prob.get(k) == query.get(k) for k in present)
    if "shape" in query and rec_prob.get("shape") != query["shape"]:
        return False
    if "dims" in query and rec_prob.get("dims") != query["dims"]:
        return False
    if query.get("bytes") is not None and rec_prob.get("bytes") is not None:
        return int(query["bytes"]) == int(rec_prob["bytes"])
    return True


def _shape_distance(query: "Mapping[str, Any]", rec_prob: "Mapping[str, Any]") -> "float | None":
    """Log-space Euclidean distance between two shapes of the same structural problem."""
    op_class = query.get("op_class")
    if op_class == "gemm":
        pairs = [(query.get(k), rec_prob.get(k)) for k in ("m", "n", "k")]
    elif op_class == "conv_fwd":
        q_in = math.prod(query.get("input") or [1])
        r_in = math.prod(rec_prob.get("input") or [1])
        q_fl = math.prod(query.get("filter") or [1])
        r_fl = math.prod(rec_prob.get("filter") or [1])
        pairs = [
            (query.get("n"), rec_prob.get("n")),
            (query.get("c"), rec_prob.get("c")),
            (query.get("k"), rec_prob.get("k")),
            (q_in, r_in),
            (q_fl, r_fl),
        ]
    else:
        pairs = [(query.get("bytes"), rec_prob.get("bytes"))]
    if not pairs or any(a is None or b is None or a <= 0 or b <= 0 for a, b in pairs):
        return None
    return math.sqrt(sum((math.log(float(a) / float(b))) ** 2 for a, b in pairs))


def _toolchain_exact(rec: "Mapping[str, Any]", target: TargetEnv) -> bool:
    """Whether the record's critical backend toolchain version matches ``target`` (when ``target`` specifies it)."""
    env = rec["env"]
    backend = rec["impl"]["backend"]
    if backend.startswith("cublaslt"):
        if target.cublaslt is not None and env.get("cublaslt") != target.cublaslt:
            return False
    elif backend.startswith("cudnn"):
        if target.cudnn is not None and env.get("cudnn") != target.cudnn:
            return False
    else:
        if target.triton is not None and env.get("triton") != target.triton:
            return False
        if target.ptxas is not None and env.get("ptxas") != target.ptxas:
            return False
    if target.cuda_driver is not None and env.get("cuda_driver") is not None and env["cuda_driver"] != target.cuda_driver:
        return False
    if target.cuda_runtime is not None and env.get("cuda_runtime") is not None and env["cuda_runtime"] != target.cuda_runtime:
        return False
    return True


def _env_summary(env: "Mapping[str, Any]") -> str:
    parts = [str(env["arch"])]
    if env.get("sm_count") is not None:
        parts.append(f"{env['sm_count']}SM")
    if env.get("cublaslt") is not None:
        parts.append(f"cublaslt={env['cublaslt']}")
    if env.get("cudnn") is not None:
        parts.append(f"cudnn={env['cudnn']}")
    if env.get("triton") is not None:
        parts.append(f"triton={env['triton']}")
    if env.get("cuda_driver") is not None:
        parts.append(f"drv={env['cuda_driver']}")
    return " ".join(parts)


def _rank_candidates(
    recs: "Sequence[Mapping[str, Any]]",
    *,
    confidence: str,
    needs_reverify: bool,
    top_k: int,
) -> "tuple[CandidateResult, ...]":
    """Group records by distinct (backend, config/kernel_id) and rank by median ``net_us``."""
    groups: "dict[str, list[Mapping[str, Any]]]" = {}
    for r in recs:
        impl = r["impl"]
        gk = _compact(
            {
                "backend": impl.get("backend"),
                "config": impl.get("config"),
                "kernel_id": impl.get("kernel_id"),
                "source": impl.get("source") if impl.get("config") is None else None,
            }
        )
        groups.setdefault(gk, []).append(r)

    ranked: "list[CandidateResult]" = []
    for items in groups.values():
        net_vals = [float(r["measurement"]["net_us"]) for r in items]
        gbps_vals = [float(r["measurement"]["achieved_GBps"]) for r in items if r["measurement"].get("achieved_GBps") is not None]
        tflops_vals = [float(r["measurement"]["achieved_TFLOPS"]) for r in items if r["measurement"].get("achieved_TFLOPS") is not None]
        rep = items[0]
        impl = rep["impl"]
        is_lib = str(impl["backend"]).startswith(("cublaslt", "cudnn"))
        ranked.append(
            CandidateResult(
                backend=str(impl["backend"]),
                source=str(impl.get("source") or ""),
                config=impl.get("config"),
                net_us=round(statistics.median(net_vals), 3),
                achieved_GBps=round(statistics.median(gbps_vals), 1) if gbps_vals else None,
                achieved_TFLOPS=round(statistics.median(tflops_vals), 2) if tflops_vals else None,
                contract=rep["numerics"].get("contract"),
                samples=len(items),
                confidence=confidence,
                needs_reverify=needs_reverify and is_lib,
                env_summary=_env_summary(rep["env"]),
                algo=impl.get("algo"),
                kernel_id=impl.get("kernel_id"),
                pin_text=impl.get("pin_text"),
            )
        )
    ranked.sort(key=lambda c: (c.net_us, c.backend))
    return tuple(ranked[: max(1, top_k)])


def _roofline_estimate(problem: "Mapping[str, Any]", target: TargetEnv) -> "float | None":
    from ._advise import MACHINES

    m = MACHINES.get(target.arch)
    if m is None:
        return None
    if target.sm_count or target.copy_GBps:
        m = m.scaled(bandwidth=target.copy_GBps, sms=target.sm_count)
    nbytes = problem.get("bytes") or 0
    flops = problem.get("flops") or 0
    bw_us = (nbytes / (m.bandwidth * 1e9)) * 1e6 if nbytes > 0 and m.bandwidth > 0 else 0.0
    comp_us = 0.0
    if flops > 0:
        in_dt = problem.get("in_dtype", "bf16")
        if in_dt in ("bf16", "f16"):
            peak = m.tensor16
        elif problem.get("math") == "tf32":
            peak = m.tf32
        else:
            peak = m.fp32
        comp_us = (flops / (peak * 1e12)) * 1e6 if peak > 0 else 0.0
    est = max(bw_us, comp_us)
    return round(est, 3) if est > 0 else None


class PerfDB:
    """In-memory index over one or more ``tilefish.perf.v1`` JSONL sources (files, directories, or static URLs)."""

    def __init__(
        self,
        records: "Sequence[Mapping[str, Any]]",
        *,
        max_jitter: float = DEFAULT_MAX_JITTER,
        health_bw_ratio: float = DEFAULT_HEALTH_BW_RATIO,
    ) -> None:
        self.records: "tuple[dict[str, Any], ...]" = tuple(validate_record(r) for r in records)
        self.max_jitter = max_jitter
        self.health_bw_ratio = health_bw_ratio
        # Compute median copy_GBps per (arch, gpu, sm_count) to detect throttled/anomalous hosts
        bw_groups: "dict[tuple[Any, Any, Any], list[float]]" = {}
        for r in self.records:
            env = r["env"]
            if env.get("copy_GBps") is not None:
                bw_groups.setdefault((env["arch"], env.get("gpu"), env.get("sm_count")), []).append(float(env["copy_GBps"]))
        self._group_median_bw: "dict[tuple[Any, Any, Any], float]" = {
            k: statistics.median(v) for k, v in bw_groups.items() if len(v) >= 2
        }

    @classmethod
    def load(
        cls,
        sources: "str | pathlib.Path | Sequence[str | pathlib.Path]",
        *,
        refresh: bool = False,
        max_jitter: float = DEFAULT_MAX_JITTER,
        health_bw_ratio: float = DEFAULT_HEALTH_BW_RATIO,
    ) -> "PerfDB":
        items = [sources] if isinstance(sources, (str, pathlib.Path)) else list(sources)
        all_recs: "list[dict[str, Any]]" = []
        for src in items:
            s = str(src)
            if s.startswith(("http://", "https://")):
                all_recs.extend(_read_jsonl(_fetch_url(s, refresh=refresh)))
                continue
            p = pathlib.Path(s)
            if p.is_dir():
                files = sorted(p.rglob("*.jsonl"))
                for f in files:
                    all_recs.extend(_read_jsonl(f))
            elif p.is_file():
                all_recs.extend(_read_jsonl(p))
            else:
                raise TilefishPerfError(f"perf db source {s!r} does not exist")
        return cls(all_recs, max_jitter=max_jitter, health_bw_ratio=health_bw_ratio)

    def _health_problem(self, rec: "Mapping[str, Any]") -> "str | None":
        jr = _jitter_ratio(rec)
        if jr is not None and jr > self.max_jitter:
            return "jitter"
        env = rec["env"]
        bw = env.get("copy_GBps")
        if bw is not None:
            med = self._group_median_bw.get((env["arch"], env.get("gpu"), env.get("sm_count")))
            if med is not None and float(bw) < self.health_bw_ratio * med:
                return "throttled_bw"
        return None

    def stats(self) -> "dict[str, Any]":
        """Summary statistics of the database."""
        arches: "dict[str, int]" = {}
        backends: "dict[str, int]" = {}
        op_classes: "dict[str, int]" = {}
        unhealthy = 0
        for r in self.records:
            a = r["env"]["arch"]
            arches[a] = arches.get(a, 0) + 1
            b = r["impl"]["backend"]
            backends[b] = backends.get(b, 0) + 1
            c = r["problem"]["op_class"]
            op_classes[c] = op_classes.get(c, 0) + 1
            if self._health_problem(r) is not None:
                unhealthy += 1
        return {
            "total_records": len(self.records),
            "healthy_records": len(self.records) - unhealthy,
            "unhealthy_records": unhealthy,
            "by_arch": dict(sorted(arches.items())),
            "by_backend": dict(sorted(backends.items())),
            "by_op_class": dict(sorted(op_classes.items())),
        }

    def query_problem(
        self,
        problem: "Mapping[str, Any]",
        target: TargetEnv,
        *,
        numerics: "NumericsReq | None" = None,
        mode: "str | None" = None,
        top_k: int = 3,
        include_unhealthy: bool = False,
        max_shape_dist: float = DEFAULT_MAX_SHAPE_DIST,
    ) -> QueryResult:
        """Four-level lookup (L1 ``exact`` -> L2 ``near_version`` -> L3 ``interpolated`` -> L4 ``roofline``)."""
        req = numerics or NumericsReq()
        skipped: "dict[str, int]" = {}

        def bump(reason: str) -> None:
            skipped[reason] = skipped.get(reason, 0) + 1

        pool: "list[dict[str, Any]]" = []
        for r in self.records:
            if r["env"]["arch"] != target.arch:
                continue
            if not _structural_match(problem, r["problem"]):
                continue
            if mode is not None and r["measurement"]["mode"] != mode:
                bump("mode")
                continue
            if not include_unhealthy:
                hp = self._health_problem(r)
                if hp is not None:
                    bump(hp)
                    continue
            np = _is_numerics_compatible(r, req)
            if np is not None:
                bump(np)
                continue
            pool.append(r)

        # L1: exact arch + sm_count + critical toolchain + exact shape
        l1 = [
            r
            for r in pool
            if _exact_shape_match(problem, r["problem"])
            and (target.sm_count is None or r["env"].get("sm_count") == target.sm_count)
            and _toolchain_exact(r, target)
        ]
        if l1:
            cands = _rank_candidates(l1, confidence="exact", needs_reverify=False, top_k=top_k)
            return QueryResult("exact", cands[0].net_us, cands, skipped, note=f"{len(l1)} exact record(s)")

        # L2: exact arch + sm_count + exact shape, different library/compiler/driver version
        l2 = [
            r
            for r in pool
            if _exact_shape_match(problem, r["problem"])
            and (target.sm_count is None or r["env"].get("sm_count") == target.sm_count)
        ]
        if l2:
            cands = _rank_candidates(l2, confidence="near_version", needs_reverify=True, top_k=top_k)
            return QueryResult(
                "near_version",
                cands[0].net_us,
                cands,
                skipped,
                note=f"{len(l2)} near-version record(s); re-verify library pins on target toolchain",
            )

        # L3: same arch, nearest shapes in log-space + SM/bandwidth efficiency scaling
        neighbors: "list[tuple[float, dict[str, Any]]]" = []
        for r in pool:
            dist = _shape_distance(problem, r["problem"])
            if dist is not None and dist <= max_shape_dist:
                neighbors.append((dist, r))
        if neighbors:
            neighbors.sort(key=lambda x: x[0])
            nearest = neighbors[: max(6, top_k * 2)]
            est_us = self._interpolate_us(problem, target, nearest)
            cands = _rank_candidates([r for _, r in nearest], confidence="interpolated", needs_reverify=True, top_k=top_k)
            return QueryResult(
                "interpolated",
                est_us,
                cands,
                skipped,
                note=f"interpolated from {len(nearest)} neighboring shape(s) on {target.arch} (min log-dist {nearest[0][0]:.2f})",
            )

        # L4: roofline fallback
        est_us = _roofline_estimate(problem, target)
        return QueryResult("roofline", est_us, (), skipped, note=f"no matching records on {target.arch}; roofline fallback")

    def _interpolate_us(
        self,
        problem: "Mapping[str, Any]",
        target: TargetEnv,
        neighbors: "Sequence[tuple[float, Mapping[str, Any]]]",
    ) -> "float | None":
        """Estimate target ``net_us`` from neighboring shapes.

        When neighbors bracket the query's work size (both smaller and larger shapes exist), uses piecewise linear interpolation on
        ``(work, scaled_us)``, which preserves fixed kernel launch overhead ``t0`` exactly under an affine ``t0 + a * W`` cost model.
        Otherwise falls back to inverse-distance weighted achieved throughput scaled by SM count / copy bandwidth.
        """
        nbytes = problem.get("bytes") or 0
        flops = problem.get("flops") or 0
        if nbytes <= 0 and flops <= 0:
            return None

        use_flops = flops > 0 and all((r["problem"].get("flops") or 0) > 0 for _, r in neighbors)
        q_work = float(flops if use_flops else nbytes)

        def _scale_time(r: "Mapping[str, Any]") -> float:
            env = r["env"]
            t = float(r["measurement"]["net_us"])
            if use_flops and target.sm_count and env.get("sm_count"):
                return t * (float(env["sm_count"]) / float(target.sm_count))
            if target.copy_GBps and env.get("copy_GBps"):
                return t * (float(env["copy_GBps"]) / float(target.copy_GBps))
            if target.sm_count and env.get("sm_count"):
                return t * (float(env["sm_count"]) / float(target.sm_count))
            return t

        below: "list[tuple[float, float, float]]" = []
        above: "list[tuple[float, float, float]]" = []
        for dist, r in neighbors:
            w_r = float(r["problem"].get("flops") if use_flops else r["problem"].get("bytes") or 0)
            if w_r <= 0:
                continue
            t_s = _scale_time(r)
            if w_r < q_work:
                below.append((dist, w_r, t_s))
            elif w_r > q_work:
                above.append((dist, w_r, t_s))

        if below and above:
            below.sort(key=lambda x: x[0])
            above.sort(key=lambda x: x[0])
            # Average the closest lower bracket points (same work) and upper bracket points
            lo_w = below[0][1]
            hi_w = above[0][1]
            lo_t = statistics.median(t for _, w, t in below if w == lo_w)
            hi_t = statistics.median(t for _, w, t in above if w == hi_w)
            if hi_w > lo_w:
                frac = (q_work - lo_w) / (hi_w - lo_w)
                pred = lo_t + frac * (hi_t - lo_t)
                if pred > 0:
                    return round(pred, 3)

        weighted_us = 0.0
        total_w = 0.0
        for dist, r in neighbors:
            w = 1.0 / (dist + 0.05)
            env = r["env"]
            meas = r["measurement"]
            bw_scale = 1.0
            if target.copy_GBps and env.get("copy_GBps"):
                bw_scale = float(target.copy_GBps) / float(env["copy_GBps"])
            elif target.sm_count and env.get("sm_count"):
                bw_scale = float(target.sm_count) / float(env["sm_count"])
            sm_scale = (float(target.sm_count) / float(env["sm_count"])) if (target.sm_count and env.get("sm_count")) else bw_scale

            bw_us = 0.0
            if nbytes > 0 and meas.get("achieved_GBps"):
                scaled_gbps = float(meas["achieved_GBps"]) * bw_scale
                if scaled_gbps > 0:
                    bw_us = (nbytes / (scaled_gbps * 1e9)) * 1e6
            comp_us = 0.0
            if flops > 0 and meas.get("achieved_TFLOPS"):
                scaled_tflops = float(meas["achieved_TFLOPS"]) * sm_scale
                if scaled_tflops > 0:
                    comp_us = (flops / (scaled_tflops * 1e12)) * 1e6
            pred = max(bw_us, comp_us)
            if pred > 0:
                weighted_us += w * pred
                total_w += w
        return round(weighted_us / total_w, 3) if total_w > 0 else None

    def query_export(
        self,
        directory: "str | pathlib.Path",
        target: "TargetEnv | None" = None,
        *,
        graph: "str | None" = None,
        bucket: "str | Mapping[str, int] | None" = None,
        contract: "str | None" = None,
        top_k: int = 3,
        mode: "str | None" = None,
        op_classes: "Mapping[str, str] | None" = None,
    ) -> "dict[str, Any]":
        """Pre-fetch query for every step of a plan in an export directory."""
        from . import _advise

        adv = _advise.advise(directory, graph, bucket=bucket)
        plan_doc = adv.plan
        ex = adv.ex
        arch = target.arch if target is not None else str(plan_doc.get("arch") or "sm_103")
        tgt = target or TargetEnv(arch=arch)
        sel_by_stem = _selection_lookup(pathlib.Path(directory), plan_doc.get("arch"))

        rk = _advise._key(adv.rank_bucket)
        costs = adv.costs[rk]
        steps_out: "list[dict[str, Any]]" = []
        counts: "dict[str, int]" = {k: 0 for k in CONFIDENCE_LEVELS}

        for info, cost in zip(adv.infos, costs):
            entry = ex.library.get(info.entry) if info.kind == "library" else ex.kernels.get(info.entry)
            sel_pair = sel_by_stem.get(info.entry or "")
            sel_group = sel_pair[1] if sel_pair is not None else None
            problem, impl_doc, numerics = _problem_and_impl_for_entry(info, cost, entry, sel_group, op_classes=op_classes)
            eff_contract = contract or (numerics.get("contract") if numerics.get("contract") in ("exact", "measured-exact") else None)
            req = NumericsReq(
                contract=eff_contract,
                allow_reduced_reduction=bool(numerics.get("allow_reduced_reduction")),
                tf32=bool(numerics.get("tf32")),
                workspace_bytes=impl_doc.get("workspace_bytes") if isinstance(impl_doc.get("workspace_bytes"), int) else None,
            )
            res = self.query_problem(problem, tgt, numerics=req, mode=mode, top_k=top_k)
            counts[res.confidence] = counts.get(res.confidence, 0) + 1
            steps_out.append(
                {
                    "index": info.index,
                    "entry": info.entry,
                    "op": info.op,
                    "class": info.cls,
                    "label": info.label,
                    "problem": problem,
                    "current_backend": impl_doc["backend"],
                    "result": res.to_dict(),
                }
            )
        return {
            "schema": "tilefish.perf-query.v1",
            "graph": plan_doc.get("graph"),
            "bucket": dict(adv.rank_bucket.get("values") or {}),
            "target": dataclasses.asdict(tgt),
            "summary": counts,
            "steps": steps_out,
        }


# -- codegen: draft AlgoTable / CudnnTable from exact hits -------------------------------------------------------------------------------------


def emit_algo_tables(query_report: "Mapping[str, Any]") -> str:
    """Format draft ``tilefish.AlgoTable`` / ``tilefish.CudnnTable`` Python snippets from exact library hits."""
    tgt = query_report["target"]
    gemm_rows: "dict[tuple[Any, ...], dict[str, Any]]" = {}
    conv_rows: "dict[tuple[Any, ...], Any]" = {}
    cublaslt_ver = tgt.get("cublaslt")
    cudnn_ver = tgt.get("cudnn")

    for st in query_report.get("steps") or []:
        res = st["result"]
        if res["confidence"] != "exact" or not res["candidates"]:
            continue
        top = res["candidates"][0]
        prob = st["problem"]
        if top["backend"] in ("cublaslt.gemm", "cublaslt.gemm_bias") and isinstance(top.get("config"), dict):
            bias = prob.get("epilogue") == "bias"
            layout = prob.get("layout", "TN")
            key = (prob["m"], prob["n"], prob["k"], bias) if layout == "TN" else (prob["m"], prob["n"], prob["k"], bias, layout)
            gemm_rows[key] = top["config"]
        elif top["backend"] == "cudnn.conv_fwd" and top.get("config") is not None:
            key = (
                prob["n"], prob["c"], prob["k"], tuple(prob["input"]), tuple(prob["filter"]),
                tuple(prob["stride"]), tuple(prob["padding"]), tuple(prob["dilation"]), prob["groups"],
            )
            conv_rows[key] = top["config"]

    lines: "list[str]" = []
    if gemm_rows:
        sm = tgt.get("sm_count") or "<SM_COUNT>"
        ver = cublaslt_ver or "<CUBLASLT_VERSION>"
        lines.append(f"# Draft AlgoTable from exact perf DB hits (verify on target GPU before write_lock)")
        lines.append(f"tuned_gemm = tilefish.AlgoTable({tgt['arch']!r}, {sm}, {ver}, {{")
        for k, cfg in sorted(gemm_rows.items()):
            lines.append(f"    {k!r}: {cfg!r},")
        lines.append("})")
    if conv_rows:
        sm = tgt.get("sm_count") or "<SM_COUNT>"
        ver = cudnn_ver or "<CUDNN_VERSION>"
        if lines:
            lines.append("")
        lines.append(f"# Draft CudnnTable from exact perf DB hits (verify on target GPU before write_lock)")
        lines.append(f"tuned_conv = tilefish.CudnnTable({tgt['arch']!r}, {sm}, {ver}, {{")
        for k, pin in sorted(conv_rows.items()):
            lines.append(f"    {k!r}: {pin!r},")
        lines.append("})")
    return "\n".join(lines) if lines else "# No exact cublaslt.gemm / cudnn.conv_fwd hits available for table emission."


def format_query_text(report: "Mapping[str, Any]") -> str:
    """Human-readable pre-fetch report for ``tilefish-perf query``."""
    tgt = report["target"]
    tparts = [tgt["arch"]]
    if tgt.get("sm_count") is not None:
        tparts.append(f"{tgt['sm_count']} SMs")
    if tgt.get("cublaslt") is not None:
        tparts.append(f"cublaslt={tgt['cublaslt']}")
    if tgt.get("cudnn") is not None:
        tparts.append(f"cudnn={tgt['cudnn']}")
    s = report["summary"]
    lines = [
        f"tilefish perf query: graph '{report['graph']}' at {report['bucket']} -> target {', '.join(tparts)}",
        f"  hits: exact={s.get('exact', 0)}, near_version={s.get('near_version', 0)}, interpolated={s.get('interpolated', 0)}, roofline={s.get('roofline', 0)}",
        "",
    ]
    for st in report["steps"]:
        res = st["result"]
        est = f"{res['est_us']:.2f} us" if res["est_us"] is not None else "n/a"
        lines.append(f"step {st['index']:<3} [{res['confidence']:<12}] est {est:>9}  {st['label']} ({st['entry'] or st['class']})")
        for rank, c in enumerate(res["candidates"], 1):
            extra = []
            if c.get("achieved_TFLOPS") is not None:
                extra.append(f"{c['achieved_TFLOPS']:.1f} TF/s")
            if c.get("achieved_GBps") is not None:
                extra.append(f"{c['achieved_GBps']:.0f} GB/s")
            if c.get("contract"):
                extra.append(f"contract={c['contract']}")
            if c.get("needs_reverify"):
                extra.append("re-verify")
            cfg = c.get("pin_text") or (
                f"id={c['config']['id']} tile={c['config']['tile_id']} splitk={c['config']['splitk_num']}"
                if isinstance(c.get("config"), dict) and "id" in c["config"]
                else (c.get("config") or c.get("kernel_id") or "")
            )
            tail = f" ({', '.join(extra)})" if extra else ""
            lines.append(f"    #{rank} {c['net_us']:7.2f} us  {c['backend']:<18} {cfg}{tail}  [{c['env_summary']}]")
        if res["skipped"]:
            sk = ", ".join(f"{k}={v}" for k, v in sorted(res["skipped"].items()))
            lines.append(f"    filtered out: {sk}")
    return "\n".join(lines) + "\n"


# -- CLI entrypoint (tilefish-perf) ------------------------------------------------------------------------------------------------------------


def _parse_kv(items: "Sequence[str]", flag: str) -> "dict[str, str]":
    out: "dict[str, str]" = {}
    for item in items:
        k, eq, v = item.partition("=")
        if not eq or not k.strip() or not v.strip():
            raise TilefishPerfError(f"{flag} takes KEY=VALUE, got {item!r}")
        out[k.strip()] = v.strip()
    return out


def main(argv: "list[str] | None" = None) -> int:
    """CLI entrypoint (``tilefish-perf``): ``ingest``, ``query``, and ``stats``."""
    ap = argparse.ArgumentParser(prog="tilefish-perf", description="Ingest, query, and inspect tilefish performance prior databases (tilefish.perf.v1).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("ingest", help="Ingest a step-timing.v1 file + export directory into a perf JSONL database.")
    p_in.add_argument("directory", help="Export directory (manifest.json, plan.json, optional selection.json).")
    p_in.add_argument("--timing", required=True, help="Path to a tilefish.step-timing.v1 JSON file.")
    p_in.add_argument("--out", required=True, help="Output .jsonl path (created or appended with deduplication).")
    p_in.add_argument("--graph", help="Graph name when the export directory is a plan set.")
    p_in.add_argument("--l2", choices=L2_STATES, default="warm", help="L2 cache state during measurement (default: warm).")
    p_in.add_argument("--provenance", choices=PROVENANCES, default="local", help="Record provenance tag (default: local).")
    p_in.add_argument("--cuda-driver", help="NVIDIA driver version string (e.g. 575.57.08).")
    p_in.add_argument("--cuda-runtime", type=int, help="CUDA runtime integer version (e.g. 13010).")
    p_in.add_argument("--op-class", action="append", default=[], metavar="OP=CLASS", help="Map an extern/kernel op name to a canonical op_class (repeatable).")
    p_in.add_argument("--library-only", action="store_true", help="Only ingest @tilefish.library steps (skip kernels/copies).")

    p_q = sub.add_parser("query", help="Pre-fetch historical best backends & pruning candidates for an export directory.")
    p_q.add_argument("directory", help="Export directory to query against the perf database.")
    p_q.add_argument("--db", action="append", required=True, help="Perf DB .jsonl file, directory, or static URL (repeatable).")
    p_q.add_argument("--graph", help="Graph name when the export directory is a plan set.")
    p_q.add_argument("--bucket", help="Bucket to query (e.g. M=128).")
    p_q.add_argument("--arch", help="Target GPU architecture (e.g. sm_103; default: the plan's arch).")
    p_q.add_argument("--sm-count", type=int, help="Target SM count (e.g. 30 for MIG slice, 148 for full B300).")
    p_q.add_argument("--cublaslt", type=int, help="Target cuBLASLt version integer (e.g. 130100).")
    p_q.add_argument("--cudnn", type=int, help="Target cuDNN version integer (e.g. 91002).")
    p_q.add_argument("--triton", help="Target Triton version string (e.g. 3.5.1).")
    p_q.add_argument("--ptxas", help="Target ptxas version string (e.g. 12.9.86).")
    p_q.add_argument("--cuda-driver", help="Target NVIDIA driver version string.")
    p_q.add_argument("--copy-gbps", type=float, help="Target measured copy bandwidth in GB/s (improves L3 scaling).")
    p_q.add_argument("--contract", choices=("exact", "measured-exact"), help="Enforce a minimum numerical contract.")
    p_q.add_argument("--mode", choices=MODES, help="Restrict lookup to one measurement mode.")
    p_q.add_argument("--top", type=int, default=3, help="Top-K candidates per step (default: 3).")
    p_q.add_argument("--op-class", action="append", default=[], metavar="OP=CLASS", help="Map an extern/kernel op name to a canonical op_class (repeatable).")
    p_q.add_argument("--emit-algo-table", action="store_true", help="Emit draft AlgoTable/CudnnTable Python snippets from exact hits.")
    p_q.add_argument("--refresh", action="store_true", help="Re-fetch remote URL perf DBs ignoring local cache.")
    p_q.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    p_st = sub.add_parser("stats", help="Print summary statistics of one or more perf JSONL sources.")
    p_st.add_argument("--db", action="append", required=True, help="Perf DB .jsonl file, directory, or static URL (repeatable).")
    p_st.add_argument("--refresh", action="store_true", help="Re-fetch remote URL perf DBs ignoring local cache.")
    p_st.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "ingest":
            op_map = _parse_kv(args.op_class, "--op-class")
            recs = ingest_export(
                args.directory,
                args.timing,
                graph=args.graph,
                l2_state=args.l2,
                provenance=args.provenance,
                cuda_driver=args.cuda_driver,
                cuda_runtime=args.cuda_runtime,
                op_classes=op_map,
                include_non_library=not args.library_only,
            )
            total = write_records(args.out, recs, append=True, dedup=True)
            print(f"{args.out}: ingested {len(recs)} record(s) ({total} unique total)")
            return 0
        if args.cmd == "query":
            db = PerfDB.load(args.db, refresh=args.refresh)
            op_map = _parse_kv(args.op_class, "--op-class")
            target = None
            if any(
                v is not None
                for v in (args.arch, args.sm_count, args.cublaslt, args.cudnn, args.triton, args.ptxas, args.cuda_driver, args.copy_gbps)
            ):
                from . import _advise

                plan_arch = _advise._plan_doc(pathlib.Path(args.directory), args.graph).get("arch") or "sm_103"
                target = TargetEnv(
                    arch=args.arch or plan_arch,
                    sm_count=args.sm_count,
                    cublaslt=args.cublaslt,
                    cudnn=args.cudnn,
                    triton=args.triton,
                    ptxas=args.ptxas,
                    cuda_driver=args.cuda_driver,
                    copy_GBps=args.copy_gbps,
                )
            rep = db.query_export(
                args.directory,
                target=target,
                graph=args.graph,
                bucket=args.bucket,
                contract=args.contract,
                top_k=args.top,
                mode=args.mode,
                op_classes=op_map,
            )
            if args.emit_algo_table:
                print(emit_algo_tables(rep))
            elif args.json:
                print(json.dumps(rep, indent=1))
            else:
                sys.stdout.write(format_query_text(rep))
            return 0
        if args.cmd == "stats":
            db = PerfDB.load(args.db, refresh=args.refresh)
            st = db.stats()
            if args.json:
                print(json.dumps(st, indent=1))
            else:
                print(f"records: {st['total_records']} total ({st['healthy_records']} healthy, {st['unhealthy_records']} unhealthy)")
                print(f"arches: {st['by_arch']}")
                print(f"op_classes: {st['by_op_class']}")
                print(f"backends: {st['by_backend']}")
            return 0
    except TilefishError as e:
        print(f"tilefish-perf: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CONFIDENCE_LEVELS",
    "CONTRACTS",
    "L2_STATES",
    "MODES",
    "PERF_SCHEMA",
    "PROVENANCES",
    "CandidateResult",
    "NumericsReq",
    "PerfDB",
    "QueryResult",
    "TargetEnv",
    "TilefishPerfError",
    "emit_algo_tables",
    "format_query_text",
    "ingest_export",
    "main",
    "record_fingerprint",
    "validate_record",
    "write_records",
]
