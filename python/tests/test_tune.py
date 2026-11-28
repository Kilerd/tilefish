"""CPU unit tests for cross-backend racing (:mod:`tilefish._tune` & ``tilefish tune``)."""

import json
import sys

import pytest

import tilefish
from tilefish import (
    BackendRace,
    Candidate,
    NumericsReq,
    PerfDB,
    TargetEnv,
    TilefishTuneError,
    TuneMeasurement,
    TuneResult,
    cli,
    race,
    tune,
)


def _sample_race():
    c_cudnn = Candidate("cudnn", "op_cudnn", backend="cudnn.conv_fwd", contract="exact", arches=("sm_90", "sm_103"))
    c_triton = Candidate("triton", "op_triton", backend="extern.triton", contract="exact")
    c_gluon = Candidate("gluon", "op_gluon", backend="extern.gluon", contract="exact", arches=("sm_103", "sm_120"))
    c_fast_bad = Candidate("fast_bad", "op_bad", backend="extern.ptx", contract="binary-defined")
    return race(
        "conv1d_block",
        [c_cudnn, c_triton, c_gluon, c_fast_bad],
        op_class="conv_fwd",
        buckets=[{"T": 64}, {"T": 512}],
        problem_builder=lambda b: {"op_class": "conv_fwd", "n": 1, "c": 128, "k": 128, "input": [b["T"]], "filter": [7]},
        baseline="cudnn",
    )


def test_cross_backend_race_picks_fastest_valid_per_bucket_and_feeds_perf_db(tmp_path):
    r = _sample_race()
    env = TargetEnv(arch="sm_103", sm_count=30, cudnn=91002, triton="3.5.1")
    perf_out = tmp_path / "team.perf.jsonl"

    # At T=64: triton is fastest valid (fast_bad is faster but fails exact check).
    # At T=512: gluon is fastest valid; cudnn throws runtime error.
    timings = {
        ("cudnn", 64): TuneMeasurement(median_us=42.0, p10_us=41.0, p90_us=43.0, reps=50, bitwise_equal=True, max_abs_err=0.0),
        ("triton", 64): TuneMeasurement(median_us=18.5, p10_us=18.0, p90_us=19.2, reps=50, bitwise_equal=True, max_abs_err=0.0),
        ("gluon", 64): TuneMeasurement(median_us=25.0, p10_us=24.5, p90_us=26.0, reps=50, bitwise_equal=True, max_abs_err=0.0),
        ("fast_bad", 64): TuneMeasurement(median_us=9.0, p10_us=8.8, p90_us=9.2, reps=50, bitwise_equal=False, max_abs_err=0.25),
        ("triton", 512): TuneMeasurement(median_us=120.0, p10_us=118.0, p90_us=123.0, reps=50, bitwise_equal=True, max_abs_err=0.0),
        ("gluon", 512): TuneMeasurement(median_us=74.0, p10_us=72.0, p90_us=76.0, reps=50, bitwise_equal=True, max_abs_err=0.0),
        ("fast_bad", 512): TuneMeasurement(median_us=50.0, p10_us=49.0, p90_us=51.0, reps=50, bitwise_equal=False, max_abs_err=0.5),
    }

    def bench(cand: Candidate, bucket):
        if cand.name == "cudnn" and bucket["T"] == 512:
            raise RuntimeError("cuDNN unsupported tile at T=512")
        return timings[(cand.name, bucket["T"])]

    res = tune(r, env, exact=True, out_perf_db=perf_out, benchmark_fn=bench)
    assert res.ok is True
    assert res.dispatch_map() == {"T=64": "triton", "T=512": "gluon"}
    assert res.winner_op({"T": 64}) == "op_triton"
    assert res.winner_op({"T": 512}) == "op_gluon"
    assert res.buckets[0].speedup_vs_runner_up == pytest.approx(25.0 / 18.5)
    assert res.buckets[0].speedup_vs_baseline == pytest.approx(42.0 / 18.5)
    # fast_bad rejected on accuracy, cudnn failed on T=512
    statuses_64 = {o.name: o.status for o in res.buckets[0].outcomes}
    assert statuses_64["fast_bad"] == "accuracy_rejected"
    statuses_512 = {o.name: o.status for o in res.buckets[1].outcomes}
    assert statuses_512["cudnn"] == "failed"

    # PerfDB feedback wrote 5 valid records and round-trips through PerfDB.load
    assert res.perf_records_written == 5
    db = PerfDB.load(perf_out)
    assert len(db.records) == 5

    # Next run with dry_run=True + PerfDB predicts the exact same winners on CPU with zero GPU!
    dry = tune(r, env, perf_db=db, numerics=NumericsReq(contract="exact"), top_k=2, include_unmeasured=False, dry_run=True)
    assert dry.ok is True and dry.dry_run is True
    assert dry.dispatch_map() == {"T=64": "triton", "T=512": "gluon"}
    # fast_bad was statically filtered out by contract="exact", and cudnn was pruned at T=64 by top_k=2
    dry_64 = {o.name: o.status for o in dry.buckets[0].outcomes}
    assert dry_64["fast_bad"] == "filtered"
    assert dry_64["cudnn"] == "pruned"

    # Save & load JSON round-trip
    saved = res.save(tmp_path / "tune.json")
    loaded = TuneResult.load(saved)
    assert loaded.to_dict() == res.to_dict()
    assert "winner=triton" in loaded.summary_text()


def test_arch_and_workspace_filtering_and_validation():
    c1 = Candidate("sm90_only", "op1", backend="cudnn.conv_fwd", arches=("sm_90",), workspace_bytes=1024)
    c2 = Candidate("big_ws", "op2", backend="extern.triton", workspace_bytes=1 << 30)
    r = race("f", [c1, c2], buckets=[{"M": 32}])
    res = tune(
        r,
        TargetEnv(arch="sm_120"),
        numerics=NumericsReq(workspace_bytes=4096),
        dry_run=True,
    )
    assert res.ok is False
    assert {o.name: o.status for o in res.buckets[0].outcomes} == {"sm90_only": "filtered", "big_ws": "filtered"}

    with pytest.raises(TilefishTuneError):
        BackendRace("dup", [Candidate("a", 1), Candidate("a", 2)])


def test_tilefish_tune_cli_dry_run_json(tmp_path, monkeypatch, capsys):
    mod_file = tmp_path / "demo_race_mod.py"
    mod_file.write_text(
        "import tilefish\n"
        "DEMO = tilefish.race(\n"
        "    'demo_gemm',\n"
        "    [tilefish.Candidate('cublaslt', 'op1', backend='cublaslt.gemm', contract='exact'),\n"
        "     tilefish.Candidate('triton', 'op2', backend='extern.triton', contract='exact')],\n"
        "    op_class='gemm',\n"
        "    buckets=[{'M': 64}],\n"
        ")\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("demo_race_mod", None)
    out_file = tmp_path / "out_tune.json"
    rc = cli.main(["tune", "--load", "demo_race_mod:DEMO", "--arch", "sm_103", "--dry-run", "--out", str(out_file), "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "tilefish.tune.v1"
    assert doc["ok"] is True and doc["dry_run"] is True
    assert out_file.is_file()
