"""Tests for the performance prior & candidate-pruning database (:mod:`tilefish._perf`, ``tilefish-perf``) and ``--perf-db`` in ``tilefish.advise``.

All tests run without a GPU, torch, or Triton.
"""

from __future__ import annotations

import json
import pathlib

import pytest

import tilefish
from tilefish import NumericsReq, PerfDB, TargetEnv, TilefishPerfError, _advise, _perf, explain

HERE = pathlib.Path(__file__).resolve().parent
GOLDEN_BLOCK = HERE / "golden" / "plans" / "block"


def _gemm_record(
    *,
    arch: str = "sm_103",
    gpu: str = "NVIDIA B300",
    sm_count: int = 30,
    copy_gbps: float = 1614.0,
    cublaslt: int | None = 130100,
    triton: str | None = None,
    ptxas: str | None = None,
    cuda_driver: str | None = "575.57.08",
    m: int = 128,
    n: int = 1024,
    k: int = 256,
    layout: str = "TN",
    in_dtype: str = "bf16",
    out_dtype: str = "bf16",
    epilogue: str = "none",
    beta: int = 0,
    backend: str = "cublaslt.gemm",
    source: str = "heuristic:tilefish",
    workspace_bytes: int = 8_519_680,
    config: object = None,
    contract: str | None = "measured-exact",
    allow_reduced: bool = False,
    tf32: bool = False,
    mode: str = "plan_graph",
    l2_state: str = "warm",
    net_us: float = 2.88,
    p10_us: float | None = 2.80,
    p90_us: float | None = 3.00,
    provenance: str = "ci",
) -> dict:
    item = 2 if in_dtype in ("bf16", "f16") else 4
    nbytes = (m * k + n * k + m * n) * item
    flops = 2 * m * n * k
    gbps = round(nbytes / (net_us * 1e-6) / 1e9, 2)
    tflops = round(flops / (net_us * 1e-6) / 1e12, 3)
    if config is None and backend.startswith("cublaslt"):
        config = {
            "id": 66, "tile_id": 59, "stages_id": 35, "splitk_num": 1,
            "reduction_scheme": 0, "cta_swizzling": 0, "custom_option": 0,
            "inner_shape_id": 0, "cluster_shape_id": 4,
        }
    return {
        "schema": _perf.PERF_SCHEMA,
        "env": {
            "arch": arch,
            "gpu": gpu,
            "sm_count": sm_count,
            "sm_count_target": None,
            "clock_khz": 1980000,
            "copy_GBps": copy_gbps,
            "cuda_driver": cuda_driver,
            "cuda_runtime": 13010,
            "cublaslt": cublaslt,
            "cudnn": None,
            "triton": triton,
            "ptxas": ptxas,
        },
        "problem": {
            "op_class": "gemm",
            "layout": layout,
            "m": m,
            "n": n,
            "k": k,
            "in_dtype": in_dtype,
            "out_dtype": out_dtype,
            "acc_dtype": "f32",
            "epilogue": epilogue,
            "beta": beta,
            "bytes": nbytes,
            "flops": flops,
        },
        "impl": {
            "backend": backend,
            "source": source,
            "workspace_bytes": workspace_bytes,
            "config": config,
        },
        "numerics": {
            "contract": contract,
            "allow_reduced_reduction": allow_reduced,
            "tf32": tf32,
            "fp_fusion": None,
        },
        "measurement": {
            "mode": mode,
            "l2_state": l2_state,
            "reps": 50,
            "net_us": net_us,
            "trimmed_us": net_us,
            "median_us": net_us,
            "p10_us": p10_us,
            "p90_us": p90_us,
            "achieved_GBps": gbps,
            "achieved_TFLOPS": tflops,
            "bw_util": round(gbps / copy_gbps, 4) if copy_gbps else None,
        },
        "meta": {
            "tilefish": tilefish.__version__,
            "provenance": provenance,
            "recorded_at": "2026-11-28T06:00:00Z",
        },
    }


def _block_timing(bucket_m: int = 128, *, net_scale: float = 1.0) -> dict:
    plan_doc = json.loads((GOLDEN_BLOCK / "plan.json").read_text(encoding="utf-8"))
    b = next(x for x in plan_doc["buckets"] if x["values"] == {"M": bucket_m})
    # Realistic net times matching docs/zh-CN/advise.md §6 (B300 MIG 30SM)
    base_us = [1.72, 2.91, 46.00, 2.74, 1.28, 2.88, 2.87, 2.88, 0.83]
    steps = []
    for i, (st, t) in enumerate(zip(b["steps"], base_us)):
        v = round(t * net_scale, 3)
        steps.append({
            "index": i,
            "kind": st["kind"],
            "entry": st.get("entry"),
            "us": {"median": v + 3.0, "mean": v + 3.0, "trimmed": v + 3.0, "min": v + 2.8, "p10": v + 2.9, "p90": v + 3.2, "net": v},
        })
    return {
        "schema": _advise.TIMING_SCHEMA,
        "tilefish": tilefish.__version__,
        "graph": "block",
        "plan_digest": plan_doc["plan_digest"],
        "manifest_digest": plan_doc["manifest_digest"],
        "arch": "sm_103",
        "bucket": {"M": bucket_m},
        "method": "graph",
        "reps": 50,
        "warmup": 5,
        "device": {"name": "NVIDIA B300", "arch": "sm_103", "sm_count": 30, "clock_khz": 1980000, "copy_GBps": 1614.0},
        "steps": steps,
        "sum_us": round(sum(s["us"]["trimmed"] for s in steps), 3),
        "plan_us": {"median": round(sum(base_us) * net_scale, 3), "trimmed": round(sum(base_us) * net_scale, 3)},
        "event_us": 3.0,
        "overhead": 0.45,
    }


def test_ingest_from_golden_block_and_dedup_write(tmp_path):
    timing_path = tmp_path / "t128.json"
    timing_path.write_text(json.dumps(_block_timing(128)), encoding="utf-8")
    recs = _perf.ingest_export(GOLDEN_BLOCK, timing_path, cuda_driver="575.57.08", cuda_runtime=13010, provenance="ci")
    assert len(recs) == 9
    gemms = [r for r in recs if r["problem"]["op_class"] == "gemm"]
    assert len(gemms) == 4
    assert all(r["env"]["arch"] == "sm_103" and r["env"]["sm_count"] == 30 and r["env"]["copy_GBps"] == 1614.0 for r in recs)
    assert all(r["measurement"]["achieved_GBps"] > 0 for r in recs)
    assert all(r["measurement"]["achieved_TFLOPS"] > 0 for r in gemms)

    db_path = tmp_path / "perf.jsonl"
    assert _perf.write_records(db_path, recs) == 9
    # Re-ingesting the exact same records deduplicates cleanly
    assert _perf.write_records(db_path, recs, append=True, dedup=True) == 9
    loaded = PerfDB.load(db_path)
    assert len(loaded.records) == 9
    st = loaded.stats()
    assert st["total_records"] == 9 and st["healthy_records"] == 9 and st["by_arch"] == {"sm_103": 9}


def test_hard_filters_numerical_contract_workspace_and_hygiene():
    good_fast = _gemm_record(net_us=2.50, contract="measured-exact", config={"id": 66, "tile_id": 59, "stages_id": 35, "splitk_num": 1, "reduction_scheme": 0, "cta_swizzling": 0, "custom_option": 0, "inner_shape_id": 0, "cluster_shape_id": 4})
    binary_faster = _gemm_record(net_us=1.90, contract="binary-defined", config={"id": 21, "tile_id": 12, "stages_id": 20, "splitk_num": 1, "reduction_scheme": 0, "cta_swizzling": 0, "custom_option": 0, "inner_shape_id": 0, "cluster_shape_id": 0})
    reduced_faster = _gemm_record(net_us=1.80, contract="measured-exact", allow_reduced=True, config={"id": 22, "tile_id": 12, "stages_id": 20, "splitk_num": 3, "reduction_scheme": 1, "cta_swizzling": 0, "custom_option": 0, "inner_shape_id": 0, "cluster_shape_id": 0})
    huge_ws = _gemm_record(net_us=1.70, contract="measured-exact", workspace_bytes=64 << 20, config={"id": 23, "tile_id": 12, "stages_id": 20, "splitk_num": 1, "reduction_scheme": 0, "cta_swizzling": 0, "custom_option": 0, "inner_shape_id": 0, "cluster_shape_id": 0})
    jittery = _gemm_record(net_us=1.60, p10_us=1.0, p90_us=2.5, contract="measured-exact", config={"id": 24, "tile_id": 12, "stages_id": 20, "splitk_num": 1, "reduction_scheme": 0, "cta_swizzling": 0, "custom_option": 0, "inner_shape_id": 0, "cluster_shape_id": 0})
    throttled = _gemm_record(net_us=1.50, copy_gbps=600.0, contract="measured-exact", config={"id": 25, "tile_id": 12, "stages_id": 20, "splitk_num": 1, "reduction_scheme": 0, "cta_swizzling": 0, "custom_option": 0, "inner_shape_id": 0, "cluster_shape_id": 0})
    triton_alt = _gemm_record(net_us=3.20, backend="extern.triton", source="by_arch", cublaslt=None, triton="3.5.1", ptxas="12.9.86", config="8 warps, 4 stages", contract="measured-exact")

    db = PerfDB([good_fast, binary_faster, reduced_faster, huge_ws, jittery, throttled, triton_alt])
    problem = good_fast["problem"]
    target = TargetEnv(arch="sm_103", sm_count=30, cublaslt=130100, triton="3.5.1", ptxas="12.9.86", cuda_driver="575.57.08")
    req = NumericsReq(contract="measured-exact", allow_reduced_reduction=False, tf32=False, workspace_bytes=8_519_680)

    res = db.query_problem(problem, target, numerics=req, top_k=3)
    assert res.confidence == "exact"
    assert [c.backend for c in res.candidates] == ["cublaslt.gemm", "extern.triton"]
    assert res.candidates[0].net_us == 2.50
    assert res.candidates[0].needs_reverify is False
    assert res.skipped == {"contract": 1, "reduced_reduction": 1, "workspace": 1, "jitter": 1, "throttled_bw": 1}


def test_four_level_fallback_exact_near_version_interpolated_roofline():
    r64 = _gemm_record(m=64, n=1024, k=256, sm_count=30, copy_gbps=1614.0, cublaslt=120804, net_us=2.10)
    r256 = _gemm_record(m=256, n=1024, k=256, sm_count=30, copy_gbps=1614.0, cublaslt=120804, net_us=4.20)
    db = PerfDB([r64, r256])

    # L1: exact match
    t_exact = TargetEnv(arch="sm_103", sm_count=30, cublaslt=120804, cuda_driver="575.57.08")
    res1 = db.query_problem(r64["problem"], t_exact)
    assert res1.confidence == "exact" and res1.est_us == 2.10 and not res1.candidates[0].needs_reverify

    # L2: same shape & SM count, newer cuBLASLt version -> near_version + needs_reverify
    t_new = TargetEnv(arch="sm_103", sm_count=30, cublaslt=130100)
    res2 = db.query_problem(r64["problem"], t_new)
    assert res2.confidence == "near_version" and res2.est_us == 2.10 and res2.candidates[0].needs_reverify is True

    # L3: intermediate shape M=128 on full 148-SM GPU -> interpolated and scaled faster than 30-SM slice
    p128 = _gemm_record(m=128, n=1024, k=256)["problem"]
    t_full = TargetEnv(arch="sm_103", sm_count=148, copy_GBps=7200.0, cublaslt=130100)
    res3 = db.query_problem(p128, t_full)
    assert res3.confidence == "interpolated"
    assert res3.est_us is not None and 0.2 < res3.est_us < 2.0

    # L4: unseen architecture sm_90 -> roofline fallback
    t_h100 = TargetEnv(arch="sm_90", sm_count=132)
    res4 = db.query_problem(p128, t_h100)
    assert res4.confidence == "roofline" and res4.est_us is not None and res4.est_us > 0 and res4.candidates == ()


def test_cli_ingest_query_emit_algo_table_and_advise_perf_db(tmp_path, capsys):
    timing_path = tmp_path / "t128.json"
    timing_path.write_text(json.dumps(_block_timing(128)), encoding="utf-8")
    db_path = tmp_path / "perf.jsonl"

    assert _perf.main(["ingest", str(GOLDEN_BLOCK), "--timing", str(timing_path), "--out", str(db_path), "--provenance", "ci"]) == 0
    out = capsys.readouterr().out
    assert "ingested 9 record(s) (9 unique total)" in out

    # Add a config-equipped record for gemm_up (128x1024x256, TN, bf16, no bias) to test AlgoTable emission
    cfg_rec = _gemm_record(m=128, n=1024, k=256, sm_count=30, cublaslt=120804, cuda_driver=None, net_us=2.40)
    _perf.write_records(db_path, [cfg_rec], append=True, dedup=True)

    assert _perf.main(["stats", "--db", str(db_path), "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["total_records"] == 10

    assert _perf.main([
        "query", str(GOLDEN_BLOCK), "--db", str(db_path), "--bucket", "M=128",
        "--arch", "sm_103", "--sm-count", "30", "--cublaslt", "120804", "--json",
    ]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["summary"]["exact"] >= 4
    # gemm_up step (index 5) should pick the faster 2.40 us config first
    step5 = rep["steps"][5]
    assert step5["result"]["confidence"] == "exact"
    assert step5["result"]["candidates"][0]["net_us"] == 2.40

    # Emit draft AlgoTable snippet
    assert _perf.main([
        "query", str(GOLDEN_BLOCK), "--db", str(db_path), "--bucket", "M=128",
        "--arch", "sm_103", "--sm-count", "30", "--cublaslt", "120804", "--emit-algo-table",
    ]) == 0
    snippet = capsys.readouterr().out
    assert "tilefish.AlgoTable('sm_103', 30, 120804" in snippet and "(128, 1024, 256, False)" in snippet

    # Offline advise with --perf-db (no --timing): default machine is full 148-SM B300 (8000 GB/s),
    # so 30-SM MIG (1614 GB/s) records scale via L3 interpolation (attention: 46 us * 1614/8000 ~= 9.28 us, vs ~0.03 us naive roofline)
    assert explain.main([str(GOLDEN_BLOCK), "--graph", "block", "--advise", "--bucket", "M=128", "--json"]) == 0
    roof_doc = json.loads(capsys.readouterr().out)
    assert explain.main([str(GOLDEN_BLOCK), "--graph", "block", "--advise", "--bucket", "M=128", "--perf-db", str(db_path), "--json"]) == 0
    adv_doc = json.loads(capsys.readouterr().out)
    assert adv_doc["estimate"] == "perf_db"
    assert adv_doc["perf_db"]["matched_steps"] == 9
    assert adv_doc["steps"][2]["prior"]["confidence"] == "interpolated"
    assert adv_doc["steps"][2]["est_us"] == pytest.approx(46.0 * 1614.0 / 8000.0, rel=0.05)
    assert adv_doc["steps"][2]["est_us"] > 50 * roof_doc["steps"][2]["est_us"]

    # Text output mentions perf-db priors
    assert explain.main([str(GOLDEN_BLOCK), "--graph", "block", "--advise", "--bucket", "M=128", "--perf-db", str(db_path)]) == 0
    assert "perf-db priors" in capsys.readouterr().out


def test_cudnn_conv_lookup_and_table_emission(tmp_path):
    pin = {"api": "backend", "engine": 22, "knobs": [[2, 7], [13, 0], [14, 4]]}
    conv_rec = {
        "schema": _perf.PERF_SCHEMA,
        "env": {
            "arch": "sm_120", "gpu": "RTX 5090", "sm_count": 170, "sm_count_target": None,
            "clock_khz": 2407000, "copy_GBps": 1580.0, "cuda_driver": "570.124", "cuda_runtime": 12080,
            "cublaslt": None, "cudnn": 91002, "triton": None, "ptxas": None,
        },
        "problem": {
            "op_class": "conv_fwd", "layout": "NHWC", "n": 4, "c": 64, "k": 128, "groups": 1,
            "input": [32, 32], "filter": [3, 3], "output": [32, 32], "stride": [1, 1], "padding": [1, 1], "dilation": [1, 1],
            "in_dtype": "bf16", "out_dtype": "bf16", "acc_dtype": "f32", "math": "tensor_op",
            "bytes": 1_720_320, "flops": 603_979_776,
        },
        "impl": {"backend": "cudnn.conv_fwd", "source": "heuristic:instant", "workspace_bytes": 64 << 20, "config": pin, "pin_text": "engine 22"},
        "numerics": {"contract": "library", "allow_reduced_reduction": False, "tf32": False, "fp_fusion": None},
        "measurement": {
            "mode": "plan_graph", "l2_state": "warm", "reps": 50, "net_us": 5.4,
            "trimmed_us": 6.5, "median_us": 6.5, "p10_us": 6.2, "p90_us": 6.8,
            "achieved_GBps": 318.6, "achieved_TFLOPS": 111.8, "bw_util": 0.2016,
        },
        "meta": {"tilefish": tilefish.__version__, "provenance": "ci", "recorded_at": "2026-11-28T06:00:00Z"},
    }
    sub = tmp_path / "db_dir"
    _perf.write_records(sub / "rtx5090.jsonl", [conv_rec])
    db = PerfDB.load(sub)
    res = db.query_problem(conv_rec["problem"], TargetEnv(arch="sm_120", sm_count=170, cudnn=91002))
    assert res.confidence == "exact" and res.candidates[0].config == pin

    report = {
        "target": {"arch": "sm_120", "sm_count": 170, "cublaslt": None, "cudnn": 91002},
        "steps": [{"problem": conv_rec["problem"], "result": res.to_dict()}],
    }
    code = _perf.emit_algo_tables(report)
    assert "tilefish.CudnnTable('sm_120', 170, 91002" in code and "(4, 64, 128, (32, 32), (3, 3)" in code


def test_ptxas_parsing_and_bracketing_l3_interpolation():
    assert _perf._extract_ptxas_version("Cuda compilation tools, release 12.9, V12.9.86; Build cuda_12.9.r12.9/compiler.36037853_0") == "12.9.86"
    # Affine cost model: t(M) = 2.0 + 0.02 * M (launch floor 2.0 us + linear work)
    # At M=64 -> 3.28 us, M=256 -> 7.12 us => at M=128 exact affine prediction is 4.56 us
    r64 = _gemm_record(arch="sm_90", sm_count=132, copy_gbps=4090.0, cublaslt=130100, m=64, n=1024, k=256, net_us=3.28)
    r256 = _gemm_record(arch="sm_90", sm_count=132, copy_gbps=4090.0, cublaslt=130100, m=256, n=1024, k=256, net_us=7.12)
    db = PerfDB([r64, r256])
    p128 = _gemm_record(arch="sm_90", m=128, n=1024, k=256)["problem"]
    res = db.query_problem(p128, TargetEnv(arch="sm_90", sm_count=132, copy_GBps=4090.0, cublaslt=130100))
    assert res.confidence == "interpolated"
    assert res.est_us == pytest.approx(4.56, abs=0.05)


def test_validation_rejects_malformed_jsonl(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"schema": "wrong"}\n', encoding="utf-8")
    with pytest.raises(TilefishPerfError, match="bad.jsonl:1"):
        PerfDB.load(bad)
    with pytest.raises(TilefishPerfError, match="does not exist"):
        PerfDB.load(tmp_path / "missing.jsonl")
