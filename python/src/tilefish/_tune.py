"""Cross-backend auto-racing and candidate selection (:mod:`tilefish._tune`, ``tilefish tune``).

Given multiple heterogeneous backend implementations for a logical operator or fused subgraph (e.g. ``cuBLASLt`` vs ``Triton`` vs ``Gluon``
vs ``cuDNN`` vs ``CuTe DSL`` vs a fused ``@tilefish.graph``), :func:`tune` runs a four-stage pipeline per shape bucket:

1. **Static & contract filter**: drops candidates incompatible with the target architecture or :class:`~tilefish._perf.NumericsReq`
   (numerical contract, TF32, reduced reduction, workspace limit).
2. **PerfDB prior ranking & pruning**: queries :class:`~tilefish._perf.PerfDB` (when supplied) to rank candidates by L1/L2/L3 priors and
   prune to ``top_k`` (keeping unmeasured candidates eligible by default so new backends get tried). In ``dry_run=True`` mode, stops here
   on CPU with zero GPU usage.
3. **Measurement & numerical gate**: benchmarks surviving candidates (via CUDA events on GPU or an injectable ``benchmark_fn``), verifies
   each candidate against the numerical contract (``exact=True`` bit-identity or ``atol``/``rtol`` / custom ``verify_fn``), and selects the
   fastest passing winner per bucket.
4. **PerfDB feedback loop**: appends every valid measurement as a validated ``tilefish.perf.v1`` JSONL record (deduplicated) to
   ``out_perf_db`` when requested, and returns a serializable :class:`TuneResult` (``tilefish.tune.v1``) with per-bucket dispatch winners.

Nothing here imports torch, Triton, or CUDA drivers at import time.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import pathlib
import statistics
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from ._perf import (
    CONTRACTS,
    PERF_SCHEMA,
    NumericsReq,
    PerfDB,
    TargetEnv,
    validate_record,
    write_records,
)
from .decorators import ExternOp, GraphOp, KernelOp, LibraryOp
from .errors import TilefishError

TUNE_SCHEMA = "tilefish.tune.v1"


class TilefishTuneError(TilefishError, ValueError):
    """Invalid race specification, candidate configuration, or tuning execution error."""


def _norm_arch(arch: str) -> str:
    s = str(arch).strip()
    return s if s.startswith("sm_") else f"sm_{s}"


def _bucket_key(bucket: "Mapping[str, int]") -> str:
    if not bucket:
        return "static"
    return ",".join(f"{k}={int(v)}" for k, v in sorted(bucket.items()))


def _infer_backend(op: Any) -> str:
    if isinstance(op, LibraryOp):
        return op.impl or "library"
    if isinstance(op, KernelOp):
        return "lowered"
    if isinstance(op, ExternOp):
        if op.binary is not None:
            return f"extern.{op.binary.kind}"
        return f"extern.{op.kind}" if getattr(op, "kind", None) else "extern.triton"
    if isinstance(op, GraphOp):
        return "graph"
    return "custom"


def _infer_contract(op: Any) -> str:
    if isinstance(op, LibraryOp):
        c = getattr(op, "contract", None)
        return c if c in CONTRACTS else "library"
    if isinstance(op, KernelOp):
        return "exact"
    if isinstance(op, ExternOp):
        return "binary-defined"
    if isinstance(op, GraphOp):
        return "exact"
    return "binary-defined"


@dataclass(frozen=True)
class Candidate:
    """One backend implementation competing in a :class:`BackendRace`."""

    name: str
    op: Any
    backend: "str | None" = None
    contract: "str | None" = None
    workspace_bytes: "int | None" = None
    arches: "tuple[str, ...] | None" = None
    config: "Mapping[str, Any] | None" = None
    tf32: bool = False
    allow_reduced_reduction: bool = False
    fp_fusion: "bool | None" = None
    kernel_id: "str | None" = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TilefishTuneError("Candidate.name must be a non-empty string")
        resolved_backend = self.backend if self.backend is not None else _infer_backend(self.op)
        resolved_contract = self.contract if self.contract is not None else _infer_contract(self.op)
        if resolved_contract not in CONTRACTS:
            raise TilefishTuneError(f"Candidate '{self.name}': contract must be one of {CONTRACTS}, got {resolved_contract!r}")
        if self.workspace_bytes is not None and (isinstance(self.workspace_bytes, bool) or not isinstance(self.workspace_bytes, int) or self.workspace_bytes < 0):
            raise TilefishTuneError(f"Candidate '{self.name}': workspace_bytes must be a non-negative int")
        norm_arches = None if self.arches is None else tuple(_norm_arch(a) for a in self.arches)
        object.__setattr__(self, "backend", resolved_backend)
        object.__setattr__(self, "contract", resolved_contract)
        object.__setattr__(self, "arches", norm_arches)

    @property
    def resolved_backend(self) -> str:
        assert self.backend is not None
        return self.backend

    @property
    def resolved_contract(self) -> str:
        assert self.contract is not None
        return self.contract

    def filter_reason(self, env: TargetEnv, req: NumericsReq) -> "str | None":
        """Return a skip reason if this candidate is statically ineligible for ``(env, req)``, else ``None``."""
        if self.arches is not None and env.arch not in self.arches:
            return f"arch ({env.arch} not in {list(self.arches)})"
        if req.contract == "measured-exact" and self.resolved_contract != "measured-exact":
            return f"contract ({self.resolved_contract} != measured-exact)"
        if req.contract == "exact" and self.resolved_contract == "binary-defined":
            return "contract (binary-defined rejected by exact)"
        if not req.allow_reduced_reduction and self.allow_reduced_reduction:
            return "reduced_reduction"
        if not req.tf32 and self.tf32:
            return "tf32"
        if req.workspace_bytes is not None and self.workspace_bytes is not None and self.workspace_bytes > req.workspace_bytes:
            return f"workspace ({self.workspace_bytes} > {req.workspace_bytes})"
        return None


@dataclass(frozen=True)
class TuneMeasurement:
    """Timing and numerical accuracy outcome for one candidate at one bucket."""

    median_us: float
    p10_us: "float | None" = None
    p90_us: "float | None" = None
    trimmed_us: "float | None" = None
    reps: int = 1
    mode: str = "isolated"
    l2_state: str = "warm"
    bitwise_equal: "bool | None" = None
    max_abs_err: "float | None" = None
    max_rel_err: "float | None" = None
    error: "str | None" = None

    @property
    def score_us(self) -> float:
        return float(self.trimmed_us if self.trimmed_us is not None else self.median_us)


@dataclass(frozen=True)
class CandidateOutcome:
    """Full evaluation record for one candidate at one bucket."""

    name: str
    backend: str
    contract: str
    status: str  # "winner" | "passed" | "dry_run_selected" | "pruned" | "filtered" | "accuracy_rejected" | "failed"
    prior_us: "float | None" = None
    prior_confidence: "str | None" = None
    measured_us: "float | None" = None
    p10_us: "float | None" = None
    p90_us: "float | None" = None
    bitwise_equal: "bool | None" = None
    max_abs_err: "float | None" = None
    max_rel_err: "float | None" = None
    reason: "str | None" = None

    def to_dict(self) -> "dict[str, Any]":
        d = dataclasses.asdict(self)
        return {k: v for k, v in d.items() if v is not None}


@dataclass(frozen=True)
class BucketTuneResult:
    """Racing result for one shape bucket."""

    bucket: "dict[str, int]"
    bucket_key: str
    winner: "str | None"
    winner_backend: "str | None"
    winner_us: "float | None"
    runner_up: "str | None"
    speedup_vs_runner_up: "float | None"
    speedup_vs_baseline: "float | None"
    outcomes: "tuple[CandidateOutcome, ...]"

    def to_dict(self) -> "dict[str, Any]":
        return {
            "bucket": dict(self.bucket),
            "bucket_key": self.bucket_key,
            "winner": self.winner,
            "winner_backend": self.winner_backend,
            "winner_us": None if self.winner_us is None else round(self.winner_us, 3),
            "runner_up": self.runner_up,
            "speedup_vs_runner_up": None if self.speedup_vs_runner_up is None else round(self.speedup_vs_runner_up, 3),
            "speedup_vs_baseline": None if self.speedup_vs_baseline is None else round(self.speedup_vs_baseline, 3),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class TuneResult:
    """Complete result of :func:`tune` (``tilefish.tune.v1``)."""

    race_name: str
    op_class: str
    arch: str
    sm_count: "int | None"
    dry_run: bool
    buckets: "tuple[BucketTuneResult, ...]"
    perf_records_written: int = 0
    _candidates_by_name: "Mapping[str, Candidate]" = dataclasses.field(default_factory=dict, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return bool(self.buckets) and all(b.winner is not None for b in self.buckets)

    def winner_name(self, bucket: "Mapping[str, int]") -> "str | None":
        key = _bucket_key(bucket)
        for b in self.buckets:
            if b.bucket_key == key:
                return b.winner
        return None

    def winner_op(self, bucket: "Mapping[str, int]") -> Any:
        name = self.winner_name(bucket)
        if name is None:
            raise TilefishTuneError(f"race '{self.race_name}' has no winning candidate for bucket {_bucket_key(bucket)!r}")
        if name not in self._candidates_by_name:
            raise TilefishTuneError(f"winning candidate '{name}' is not bound to an in-memory op (loaded from JSON?)")
        return self._candidates_by_name[name].op

    def dispatch_map(self) -> "dict[str, str]":
        """Map ``bucket_key -> winning_candidate_name`` for every bucket with a winner."""
        return {b.bucket_key: b.winner for b in self.buckets if b.winner is not None}

    def to_dict(self) -> "dict[str, Any]":
        return {
            "schema": TUNE_SCHEMA,
            "race": self.race_name,
            "op_class": self.op_class,
            "arch": self.arch,
            "sm_count": self.sm_count,
            "dry_run": self.dry_run,
            "ok": self.ok,
            "dispatch": self.dispatch_map(),
            "perf_records_written": self.perf_records_written,
            "buckets": [b.to_dict() for b in self.buckets],
        }

    def save(self, path: "str | pathlib.Path") -> pathlib.Path:
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: "str | pathlib.Path") -> "TuneResult":
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema") != TUNE_SCHEMA:
            raise TilefishTuneError(f"{str(path)!r} is not a {TUNE_SCHEMA} file")
        buckets = []
        for b in raw["buckets"]:
            outcomes = tuple(
                CandidateOutcome(
                    name=o["name"],
                    backend=o["backend"],
                    contract=o["contract"],
                    status=o["status"],
                    prior_us=o.get("prior_us"),
                    prior_confidence=o.get("prior_confidence"),
                    measured_us=o.get("measured_us"),
                    p10_us=o.get("p10_us"),
                    p90_us=o.get("p90_us"),
                    bitwise_equal=o.get("bitwise_equal"),
                    max_abs_err=o.get("max_abs_err"),
                    max_rel_err=o.get("max_rel_err"),
                    reason=o.get("reason"),
                )
                for o in b["outcomes"]
            )
            buckets.append(
                BucketTuneResult(
                    bucket=dict(b["bucket"]),
                    bucket_key=b["bucket_key"],
                    winner=b["winner"],
                    winner_backend=b["winner_backend"],
                    winner_us=b["winner_us"],
                    runner_up=b["runner_up"],
                    speedup_vs_runner_up=b["speedup_vs_runner_up"],
                    speedup_vs_baseline=b["speedup_vs_baseline"],
                    outcomes=outcomes,
                )
            )
        return cls(
            race_name=raw["race"],
            op_class=raw["op_class"],
            arch=raw["arch"],
            sm_count=raw.get("sm_count"),
            dry_run=bool(raw.get("dry_run", False)),
            buckets=tuple(buckets),
            perf_records_written=int(raw.get("perf_records_written", 0)),
        )

    def summary_text(self) -> str:
        mode_tag = "DRY-RUN (PerfDB priors)" if self.dry_run else "MEASURED"
        lines = [f"tilefish tune [{mode_tag}] {self.race_name} ({self.op_class}) on {self.arch}" + (f" ({self.sm_count} SMs)" if self.sm_count else "")]
        for b in self.buckets:
            if b.winner is None:
                lines.append(f"  [{b.bucket_key}] NO WINNER")
            else:
                us = f"{b.winner_us:.2f} us" if b.winner_us is not None else "unmeasured"
                sp = f" ({b.speedup_vs_runner_up:.2f}x vs {b.runner_up})" if b.speedup_vs_runner_up and b.runner_up else ""
                lines.append(f"  [{b.bucket_key}] winner={b.winner} ({b.winner_backend}) {us}{sp}")
            for o in b.outcomes:
                val = (
                    f"measured={o.measured_us:.2f}us"
                    if o.measured_us is not None
                    else f"prior={o.prior_us:.2f}us({o.prior_confidence})"
                    if o.prior_us is not None
                    else "no-prior"
                )
                extra = f" [{o.reason}]" if o.reason else ""
                lines.append(f"    - {o.name:<18} {o.backend:<18} {o.status:<18} {val}{extra}")
        if self.perf_records_written:
            lines.append(f"perf_db: wrote {self.perf_records_written} record(s)")
        return "\n".join(lines)


class BackendRace:
    """A logical operator or subgraph with multiple heterogeneous :class:`Candidate` backends to race."""

    def __init__(
        self,
        name: str,
        candidates: "Sequence[Candidate]",
        *,
        op_class: str = "extern",
        buckets: "Sequence[Mapping[str, int]] | None" = None,
        problem_builder: "Callable[[Mapping[str, int]], Mapping[str, Any]] | None" = None,
        input_factory: "Callable[[Mapping[str, int]], tuple[Any, ...]] | None" = None,
        reference: Any = None,
        baseline: "str | None" = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise TilefishTuneError("BackendRace.name must be a non-empty string")
        if not candidates:
            raise TilefishTuneError(f"BackendRace '{name}' requires at least one Candidate")
        seen: "set[str]" = set()
        for c in candidates:
            if not isinstance(c, Candidate):
                raise TilefishTuneError(f"BackendRace '{name}' expects Candidate instances, got {type(c).__name__}")
            if c.name in seen:
                raise TilefishTuneError(f"BackendRace '{name}' has duplicate candidate name {c.name!r}")
            seen.add(c.name)
        if baseline is not None and baseline not in seen:
            raise TilefishTuneError(f"BackendRace '{name}': baseline {baseline!r} is not one of the candidates {sorted(seen)}")
        self.name = name
        self.candidates: "tuple[Candidate, ...]" = tuple(candidates)
        self.op_class = op_class
        self.buckets: "tuple[dict[str, int], ...]" = (
            tuple({str(k): int(v) for k, v in b.items()} for b in buckets) if buckets is not None else ({},)
        )
        self.problem_builder = problem_builder
        self.input_factory = input_factory
        self.reference = reference
        self.baseline = baseline or self.candidates[0].name

    def problem_for(self, bucket: "Mapping[str, int]") -> "dict[str, Any]":
        if self.problem_builder is not None:
            prob = dict(self.problem_builder(bucket))
            prob.setdefault("op_class", self.op_class)
            return prob
        prob: "dict[str, Any]" = {"op_class": self.op_class, "op": self.name}
        if bucket:
            prob["shape"] = [int(bucket[k]) for k in sorted(bucket)]
            prob["dims"] = {str(k): int(v) for k, v in sorted(bucket.items())}
        return prob


def race(
    name: str,
    candidates: "Sequence[Candidate]",
    *,
    op_class: str = "extern",
    buckets: "Sequence[Mapping[str, int]] | None" = None,
    problem_builder: "Callable[[Mapping[str, int]], Mapping[str, Any]] | None" = None,
    input_factory: "Callable[[Mapping[str, int]], tuple[Any, ...]] | None" = None,
    reference: Any = None,
    baseline: "str | None" = None,
) -> BackendRace:
    """Convenience constructor for :class:`BackendRace`."""
    return BackendRace(
        name,
        candidates,
        op_class=op_class,
        buckets=buckets,
        problem_builder=problem_builder,
        input_factory=input_factory,
        reference=reference,
        baseline=baseline,
    )


def _prior_for_candidate(
    db: "PerfDB | None",
    problem: "Mapping[str, Any]",
    cand: Candidate,
    env: TargetEnv,
    req: NumericsReq,
) -> "tuple[float | None, str | None]":
    if db is None:
        return None, None
    res = db.query_problem(problem, env, numerics=req, top_k=32)
    best_us: "float | None" = None
    best_conf: "str | None" = None
    for item in res.candidates:
        if item.backend != cand.resolved_backend:
            continue
        if cand.kernel_id is not None and item.kernel_id is not None and item.kernel_id != cand.kernel_id:
            continue
        if best_us is None or item.net_us < best_us:
            best_us = float(item.net_us)
            best_conf = item.confidence
    if best_us is None and res.confidence == "interpolated" and res.est_us is not None:
        return None, None
    return best_us, best_conf


def _check_accuracy(
    m: TuneMeasurement,
    *,
    exact: bool,
    atol: "float | None",
    rtol: "float | None",
) -> "str | None":
    if m.error is not None:
        return f"error: {m.error}"
    if not (math.isfinite(m.score_us) and m.score_us > 0):
        return f"invalid timing {m.score_us!r}"
    if exact:
        if m.bitwise_equal is False:
            return f"not bitwise equal (max_abs_err={m.max_abs_err})"
        if m.bitwise_equal is None and m.max_abs_err is not None and m.max_abs_err > 0.0:
            return f"exact required, max_abs_err={m.max_abs_err}"
        return None
    if atol is not None and m.max_abs_err is not None and m.max_abs_err > atol:
        if rtol is None or m.max_rel_err is None or m.max_rel_err > rtol:
            return f"max_abs_err {m.max_abs_err:.3e} > atol {atol:.3e}"
    if rtol is not None and m.max_rel_err is not None and m.max_rel_err > rtol:
        if atol is None or m.max_abs_err is None or m.max_abs_err > atol:
            return f"max_rel_err {m.max_rel_err:.3e} > rtol {rtol:.3e}"
    return None


def _make_perf_record(
    race_obj: BackendRace,
    cand: Candidate,
    bucket: "Mapping[str, int]",
    problem: "Mapping[str, Any]",
    env: TargetEnv,
    m: TuneMeasurement,
    *,
    provenance: str,
) -> "dict[str, Any]":
    from . import __version__

    env_doc: "dict[str, Any]" = {"arch": env.arch}
    for k in ("gpu", "sm_count", "copy_GBps", "cublaslt", "cudnn", "triton", "ptxas", "cuda_driver", "cuda_runtime"):
        val = getattr(env, k, None)
        if val is not None:
            env_doc[k] = val
    impl_doc: "dict[str, Any]" = {
        "backend": cand.resolved_backend,
        "source": f"tune:{cand.name}",
    }
    if cand.workspace_bytes is not None:
        impl_doc["workspace_bytes"] = cand.workspace_bytes
    if cand.config is not None:
        impl_doc["config"] = dict(cand.config)
    if cand.kernel_id is not None:
        impl_doc["kernel_id"] = cand.kernel_id

    meas_doc: "dict[str, Any]" = {
        "mode": m.mode,
        "l2_state": m.l2_state,
        "reps": max(1, int(m.reps)),
        "net_us": round(m.score_us, 4),
        "median_us": round(float(m.median_us), 4),
    }
    if m.trimmed_us is not None:
        meas_doc["trimmed_us"] = round(float(m.trimmed_us), 4)
    if m.p10_us is not None:
        meas_doc["p10_us"] = round(float(m.p10_us), 4)
    if m.p90_us is not None:
        meas_doc["p90_us"] = round(float(m.p90_us), 4)

    rec: "dict[str, Any]" = {
        "schema": PERF_SCHEMA,
        "env": env_doc,
        "problem": dict(problem),
        "impl": impl_doc,
        "numerics": {
            "contract": cand.resolved_contract,
            "allow_reduced_reduction": cand.allow_reduced_reduction,
            "tf32": cand.tf32,
            **({"fp_fusion": cand.fp_fusion} if cand.fp_fusion is not None else {}),
        },
        "measurement": meas_doc,
        "meta": {
            "tilefish": __version__,
            "provenance": provenance,
            "recorded_at": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "source_graph": race_obj.name,
            "source_stem": f"{cand.name}@{_bucket_key(bucket)}",
        },
    }
    return validate_record(rec)


def _default_gpu_benchmark(
    race_obj: BackendRace,
    cand: Candidate,
    bucket: "Mapping[str, int]",
    *,
    reps: int,
    warmup: int,
    ref_outputs: Any,
) -> "tuple[TuneMeasurement, Any]":
    """Live GPU benchmarker (lazy-imports torch only when executed on a GPU)."""
    try:
        import torch
    except ImportError as e:
        raise TilefishTuneError(
            "live GPU tuning requires torch and a CUDA device (or pass benchmark_fn=... / dry_run=True)"
        ) from e
    if not torch.cuda.is_available():
        raise TilefishTuneError("live GPU tuning requires a CUDA device (or pass benchmark_fn=... / dry_run=True)")
    if race_obj.input_factory is None:
        raise TilefishTuneError(
            f"BackendRace '{race_obj.name}' needs input_factory= for live GPU tuning (or pass benchmark_fn=... / dry_run=True)"
        )
    from .runtime import run as tf_run

    inputs = race_obj.input_factory(bucket)
    if not isinstance(inputs, tuple):
        inputs = (inputs,)

    def invoke() -> Any:
        if isinstance(cand.op, (KernelOp, ExternOp, LibraryOp, GraphOp)):
            return tf_run(cand.op, *inputs, mode="jit")
        return cand.op(*inputs)

    for _ in range(max(1, warmup)):
        out = invoke()
    torch.cuda.synchronize()

    times_us: "list[float]" = []
    for _ in range(max(1, reps)):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = invoke()
        end.record()
        torch.cuda.synchronize()
        times_us.append(float(start.elapsed_time(end)) * 1000.0)

    times_us.sort()
    n = len(times_us)
    med = statistics.median(times_us)
    p10 = times_us[max(0, int(0.1 * (n - 1)))]
    p90 = times_us[min(n - 1, int(0.9 * (n - 1)))]
    trim_k = max(0, n // 10)
    trimmed = statistics.mean(times_us[trim_k : n - trim_k] or times_us)

    bitwise: "bool | None" = None
    max_abs: "float | None" = None
    max_rel: "float | None" = None
    if ref_outputs is not None and isinstance(out, torch.Tensor) and isinstance(ref_outputs, torch.Tensor):
        bitwise = bool(out.dtype == ref_outputs.dtype and out.shape == ref_outputs.shape and torch.equal(out.view(torch.uint8), ref_outputs.view(torch.uint8)))
        diff = (out.float() - ref_outputs.float()).abs()
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        denom = ref_outputs.float().abs().clamp_min(1e-8)
        max_rel = float((diff / denom).max().item()) if diff.numel() else 0.0

    return (
        TuneMeasurement(
            median_us=med,
            p10_us=p10,
            p90_us=p90,
            trimmed_us=trimmed,
            reps=reps,
            mode="isolated",
            l2_state="warm",
            bitwise_equal=bitwise,
            max_abs_err=max_abs,
            max_rel_err=max_rel,
        ),
        out,
    )


def tune(
    race_obj: BackendRace,
    env: TargetEnv,
    *,
    perf_db: "PerfDB | str | pathlib.Path | None" = None,
    numerics: "NumericsReq | None" = None,
    top_k: int = 3,
    include_unmeasured: bool = True,
    exact: bool = False,
    atol: "float | None" = 1e-3,
    rtol: "float | None" = 1e-3,
    reps: int = 50,
    warmup: int = 10,
    dry_run: bool = False,
    out_perf_db: "str | pathlib.Path | None" = None,
    provenance: str = "local",
    benchmark_fn: "Callable[[Candidate, Mapping[str, int]], TuneMeasurement] | None" = None,
) -> TuneResult:
    """Race heterogeneous candidates in ``race_obj`` across its buckets and return a :class:`TuneResult`.

    * ``perf_db``: optional :class:`PerfDB` (or JSONL path/dir/URL) used for prior ranking & pruning to ``top_k``.
    * ``dry_run=True``: CPU-only mode that filters & ranks via ``PerfDB`` without invoking any GPU benchmark.
    * ``benchmark_fn``: optional custom benchmarker ``(candidate, bucket) -> TuneMeasurement`` (used in tests or custom harnesses).
    * ``out_perf_db``: optional JSONL path where valid measured timings are appended (deduplicated) as ``tilefish.perf.v1`` records.
    """
    if top_k < 1:
        raise TilefishTuneError(f"top_k must be >= 1, got {top_k}")
    req = numerics or NumericsReq()
    db: "PerfDB | None"
    if perf_db is None or isinstance(perf_db, PerfDB):
        db = perf_db
    else:
        db = PerfDB.load(perf_db)

    bucket_results: "list[BucketTuneResult]" = []
    perf_records: "list[dict[str, Any]]" = []
    by_name = {c.name: c for c in race_obj.candidates}

    for bucket in race_obj.buckets:
        bkey = _bucket_key(bucket)
        problem = race_obj.problem_for(bucket)
        filtered_outcomes: "list[CandidateOutcome]" = []
        eligible: "list[tuple[Candidate, float | None, str | None]]" = []

        # Stage 1 + 2: Static filter and PerfDB prior lookup
        for cand in race_obj.candidates:
            why = cand.filter_reason(env, req)
            if why is not None:
                filtered_outcomes.append(
                    CandidateOutcome(
                        name=cand.name,
                        backend=cand.resolved_backend,
                        contract=cand.resolved_contract,
                        status="filtered",
                        reason=why,
                    )
                )
                continue
            prior_us, prior_conf = _prior_for_candidate(db, problem, cand, env, req)
            eligible.append((cand, prior_us, prior_conf))

        # Rank eligible candidates: known priors fastest-first, followed by unmeasured candidates in declaration order.
        with_prior = sorted([e for e in eligible if e[1] is not None], key=lambda e: e[1])  # type: ignore[arg-type,return-value]
        without_prior = [e for e in eligible if e[1] is None]

        if include_unmeasured:
            selected = with_prior[:top_k] + without_prior
            pruned = with_prior[top_k:]
        else:
            ranked_all = with_prior + without_prior
            selected = ranked_all[:top_k]
            pruned = ranked_all[top_k:]

        pruned_outcomes = [
            CandidateOutcome(
                name=cand.name,
                backend=cand.resolved_backend,
                contract=cand.resolved_contract,
                status="pruned",
                prior_us=p_us,
                prior_confidence=p_conf,
                reason=f"pruned by PerfDB top_k={top_k}",
            )
            for cand, p_us, p_conf in pruned
        ]

        if dry_run:
            ranked_sel = sorted(selected, key=lambda e: (e[1] is None, e[1] if e[1] is not None else float("inf")))
            outcomes: "list[CandidateOutcome]" = []
            for idx, (cand, p_us, p_conf) in enumerate(ranked_sel):
                outcomes.append(
                    CandidateOutcome(
                        name=cand.name,
                        backend=cand.resolved_backend,
                        contract=cand.resolved_contract,
                        status="winner" if idx == 0 else "dry_run_selected",
                        prior_us=p_us,
                        prior_confidence=p_conf,
                    )
                )
            outcomes.extend(pruned_outcomes)
            outcomes.extend(filtered_outcomes)
            winner_c = ranked_sel[0] if ranked_sel else None
            runner_c = ranked_sel[1] if len(ranked_sel) >= 2 else None
            sp_runner = (
                (runner_c[1] / winner_c[1])
                if (winner_c and runner_c and winner_c[1] and runner_c[1])
                else None
            )
            base_us = next((p_us for c, p_us, _ in ranked_sel if c.name == race_obj.baseline), None)
            sp_base = (base_us / winner_c[1]) if (winner_c and winner_c[1] and base_us) else None
            bucket_results.append(
                BucketTuneResult(
                    bucket=dict(bucket),
                    bucket_key=bkey,
                    winner=winner_c[0].name if winner_c else None,
                    winner_backend=winner_c[0].resolved_backend if winner_c else None,
                    winner_us=winner_c[1] if winner_c else None,
                    runner_up=runner_c[0].name if runner_c else None,
                    speedup_vs_runner_up=sp_runner,
                    speedup_vs_baseline=sp_base,
                    outcomes=tuple(outcomes),
                )
            )
            continue

        # Stage 3: Live benchmark & numerical gate
        ref_outputs: Any = None
        if benchmark_fn is None and race_obj.reference is not None and race_obj.input_factory is not None:
            ref_in = race_obj.input_factory(bucket)
            ref_outputs = race_obj.reference(*(ref_in if isinstance(ref_in, tuple) else (ref_in,)))

        passed: "list[tuple[Candidate, float | None, str | None, TuneMeasurement]]" = []
        rejected_outcomes: "list[CandidateOutcome]" = []

        for cand, p_us, p_conf in selected:
            try:
                if benchmark_fn is not None:
                    meas = benchmark_fn(cand, bucket)
                else:
                    meas, out = _default_gpu_benchmark(race_obj, cand, bucket, reps=reps, warmup=warmup, ref_outputs=ref_outputs)
                    if ref_outputs is None:
                        ref_outputs = out
            except Exception as e:
                rejected_outcomes.append(
                    CandidateOutcome(
                        name=cand.name,
                        backend=cand.resolved_backend,
                        contract=cand.resolved_contract,
                        status="failed",
                        prior_us=p_us,
                        prior_confidence=p_conf,
                        reason=str(e),
                    )
                )
                continue

            bad = _check_accuracy(meas, exact=exact, atol=atol, rtol=rtol)
            if bad is not None:
                rejected_outcomes.append(
                    CandidateOutcome(
                        name=cand.name,
                        backend=cand.resolved_backend,
                        contract=cand.resolved_contract,
                        status="failed" if meas.error is not None else "accuracy_rejected",
                        prior_us=p_us,
                        prior_confidence=p_conf,
                        measured_us=meas.score_us if math.isfinite(meas.score_us) and meas.score_us > 0 else None,
                        p10_us=meas.p10_us,
                        p90_us=meas.p90_us,
                        bitwise_equal=meas.bitwise_equal,
                        max_abs_err=meas.max_abs_err,
                        max_rel_err=meas.max_rel_err,
                        reason=bad,
                    )
                )
                continue

            passed.append((cand, p_us, p_conf, meas))
            perf_records.append(_make_perf_record(race_obj, cand, bucket, problem, env, meas, provenance=provenance))

        passed.sort(key=lambda item: item[3].score_us)
        live_outcomes: "list[CandidateOutcome]" = []
        for idx, (cand, p_us, p_conf, meas) in enumerate(passed):
            live_outcomes.append(
                CandidateOutcome(
                    name=cand.name,
                    backend=cand.resolved_backend,
                    contract=cand.resolved_contract,
                    status="winner" if idx == 0 else "passed",
                    prior_us=p_us,
                    prior_confidence=p_conf,
                    measured_us=meas.score_us,
                    p10_us=meas.p10_us,
                    p90_us=meas.p90_us,
                    bitwise_equal=meas.bitwise_equal,
                    max_abs_err=meas.max_abs_err,
                    max_rel_err=meas.max_rel_err,
                )
            )
        live_outcomes.extend(rejected_outcomes)
        live_outcomes.extend(pruned_outcomes)
        live_outcomes.extend(filtered_outcomes)

        win = passed[0] if passed else None
        run2 = passed[1] if len(passed) >= 2 else None
        base_m = next((m.score_us for c, _, _, m in passed if c.name == race_obj.baseline), None)
        bucket_results.append(
            BucketTuneResult(
                bucket=dict(bucket),
                bucket_key=bkey,
                winner=win[0].name if win else None,
                winner_backend=win[0].resolved_backend if win else None,
                winner_us=win[3].score_us if win else None,
                runner_up=run2[0].name if run2 else None,
                speedup_vs_runner_up=(run2[3].score_us / win[3].score_us) if (win and run2) else None,
                speedup_vs_baseline=(base_m / win[3].score_us) if (win and base_m) else None,
                outcomes=tuple(live_outcomes),
            )
        )

    written = 0
    if out_perf_db is not None and perf_records:
        written = write_records(out_perf_db, perf_records, append=True, dedup=True)

    return TuneResult(
        race_name=race_obj.name,
        op_class=race_obj.op_class,
        arch=env.arch,
        sm_count=env.sm_count,
        dry_run=dry_run,
        buckets=tuple(bucket_results),
        perf_records_written=written,
        _candidates_by_name=by_name,
    )


def _load_race(spec: str) -> BackendRace:
    import importlib

    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr:
        raise TilefishTuneError(f"--load expects MODULE:ATTR, got {spec!r}")
    if "" not in sys.path and str(pathlib.Path.cwd()) not in sys.path:
        sys.path.insert(0, str(pathlib.Path.cwd()))
    try:
        obj: Any = importlib.import_module(module)
        for part in attr.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as e:
        raise TilefishTuneError(f"--load {spec}: {e}") from e
    if callable(obj) and not isinstance(obj, BackendRace):
        obj = obj()
    if not isinstance(obj, BackendRace):
        raise TilefishTuneError(f"--load {spec} returned {type(obj).__name__}, expected tilefish.BackendRace")
    return obj


def main(argv: "Sequence[str] | None" = None) -> int:
    """CLI entrypoint for ``tilefish tune``."""
    ap = argparse.ArgumentParser(
        prog="tilefish tune",
        description="Race heterogeneous operator backends per bucket with PerfDB pruning, numerical gates, and PerfDB feedback.",
    )
    ap.add_argument("--load", required=True, metavar="MODULE:ATTR", help="BackendRace instance (or zero-arg factory) to tune.")
    ap.add_argument("--arch", required=True, help="Target GPU architecture (e.g. sm_90, sm_103, sm_120).")
    ap.add_argument("--sm-count", type=int, default=None, help="Target SM count (optional).")
    ap.add_argument("--cublaslt", type=int, default=None, help="Target cuBLASLt version (optional).")
    ap.add_argument("--cudnn", type=int, default=None, help="Target cuDNN version (optional).")
    ap.add_argument("--perf-db", default=None, metavar="PATH", help="PerfDB JSONL file/dir/URL for candidate pruning.")
    ap.add_argument("--out-perf", default=None, metavar="FILE", help="Append measured timings to this PerfDB JSONL file.")
    ap.add_argument("--out", "-o", default=None, metavar="FILE", help="Write structured tilefish.tune.v1 result JSON.")
    ap.add_argument("--top-k", type=int, default=3, help="Keep top-K candidates from PerfDB priors (default: 3).")
    ap.add_argument("--strict-prune", action="store_true", help="Exclude unmeasured candidates when PerfDB already has top-K priors.")
    ap.add_argument("--contract", choices=CONTRACTS, default=None, help="Numerical contract filter.")
    ap.add_argument("--workspace-bytes", type=int, default=None, help="Maximum candidate workspace in bytes.")
    ap.add_argument("--allow-tf32", action="store_true", help="Allow TF32 candidates.")
    ap.add_argument("--exact", action="store_true", help="Require bitwise-identical outputs against reference.")
    ap.add_argument("--atol", type=float, default=1e-3, help="Absolute tolerance when --exact is not set (default: 1e-3).")
    ap.add_argument("--rtol", type=float, default=1e-3, help="Relative tolerance when --exact is not set (default: 1e-3).")
    ap.add_argument("--reps", type=int, default=50, help="Benchmark repetitions (default: 50).")
    ap.add_argument("--warmup", type=int, default=10, help="Warmup iterations (default: 10).")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only planning using PerfDB priors without running on a GPU.")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON result.")
    args = ap.parse_args(argv)

    try:
        race_obj = _load_race(args.load)
        env = TargetEnv(arch=args.arch, sm_count=args.sm_count, cublaslt=args.cublaslt, cudnn=args.cudnn)
        req = NumericsReq(contract=args.contract, tf32=args.allow_tf32, workspace_bytes=args.workspace_bytes)
        res = tune(
            race_obj,
            env,
            perf_db=args.perf_db,
            numerics=req,
            top_k=args.top_k,
            include_unmeasured=not args.strict_prune,
            exact=args.exact,
            atol=args.atol,
            rtol=args.rtol,
            reps=args.reps,
            warmup=args.warmup,
            dry_run=args.dry_run,
            out_perf_db=args.out_perf,
        )
        if args.out:
            res.save(args.out)
        if args.json:
            print(json.dumps(res.to_dict(), indent=1, sort_keys=True))
        else:
            print(res.summary_text())
        return 0 if res.ok else 1
    except (TilefishError, OSError, ValueError) as e:
        if args.json:
            print(json.dumps({"ok": False, "error": str(e)}, indent=1, sort_keys=True))
        else:
            print(f"tilefish tune: {e}", file=sys.stderr)
        return 2


__all__ = [
    "BackendRace",
    "BucketTuneResult",
    "Candidate",
    "CandidateOutcome",
    "TUNE_SCHEMA",
    "TilefishTuneError",
    "TuneMeasurement",
    "TuneResult",
    "main",
    "race",
    "tune",
]
