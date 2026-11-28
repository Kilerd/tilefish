# Performance prior database (`tilefish perf`)

**English** | [简体中文](../zh-CN/perf.md)

`tilefish perf` (also available as `tilefish-perf`) records measured operator timings (`tilefish.perf.v1`, canonical JSONL) indexed by hardware and toolchain environment, canonical operator problem, backend/implementation configuration, and numerical contract. It lives outside every manifest, plan, and lock digest: it is strictly advisory — used to prune candidate backends and library algorithms before running on a target GPU, emit draft `AlgoTable` / `CudnnTable` snippets from exact contract-compatible hits, and supply offline timing priors to `tilefish advise --perf-db` (alias `tilefish-explain --advise --perf-db`).

Code lives in `tilefish._perf` (`PerfDB`, `TargetEnv`, `NumericsReq`, `ingest_export`, `emit_algo_tables`). It imports neither torch nor Triton and requires no GPU.

```console
# 1. Ingest a measured tilefish.step-timing.v1 file + export directory into a JSONL database
tilefish perf ingest build/sm_90 --timing t.json --out perf/h200.jsonl \
  --cuda-driver 595.91.07 --cuda-runtime 13000 --provenance ci

# 2. Pre-fetch ranked candidates on a CPU-only machine (local file, directory, or static URL)
tilefish perf query build/sm_90 --db perf/ --bucket M=128 \
  --arch sm_90 --sm-count 132 --cublaslt 130100 --contract measured-exact

# 3. Emit draft AlgoTable / CudnnTable snippets from exact library hits
tilefish perf query build/sm_90 --db perf/ --bucket M=128 \
  --arch sm_90 --sm-count 132 --cublaslt 130100 --emit-algo-table

# 4. Feed offline performance priors into `tilefish advise` (no --timing needed)
tilefish advise build/sm_90 --graph block --bucket M=128 --perf-db perf/

# 5. Inspect database coverage and health statistics
tilefish perf stats --db perf/
```

## 1. Record schema (`tilefish.perf.v1`)

Each line of a `.jsonl` database is one canonical JSON object with six sections:

* **`env`**: `arch` (`sm_90`, `sm_103`, `sm_120`), `gpu`, `sm_count`, `sm_count_target`, `clock_khz`, `copy_GBps` (measured device-to-device bandwidth from `tilefish.profile_plan`, used as a host health baseline), `cuda_driver`, `cuda_runtime`, `cublaslt`, `cudnn`, `triton`, and `ptxas`.
* **`problem`**: canonical operator descriptor — `op_class` (`gemm`, `conv_fwd`, `extern`, `elementwise`, `row`, `copy`, or a user-supplied canonical tag via `--op-class OP=CLASS`), shapes/layout/dtypes/epilogue, `bytes`, and `flops`.
* **`impl`**: `backend` (`cublaslt.gemm`, `cublaslt.gemm_bias`, `cublaslt.matmul`, `cudnn.conv_fwd`, `extern.triton`, `lowered.row`, ...), `source` (`chosen_by` from `selection.json`), `workspace_bytes`, and configuration (cuBLASLt nine-attribute `config`, cuDNN `pin`, or kernel launch config).
* **`numerics`**: `contract` (`exact`, `measured-exact`, `binary-defined`, `library`), `allow_reduced_reduction`, `tf32`, and `fp_fusion`.
* **`measurement`**: `mode` (`plan_graph`, `plan_events`, `isolated`), `l2_state` (`warm`, `cold`, `unknown`), `reps`, `net_us`, `trimmed_us`, `median_us`, `p10_us`, `p90_us`, `achieved_GBps`, `achieved_TFLOPS`, and `bw_util`.
* **`meta`**: `tilefish`, `provenance` (`official`, `ci`, `local`), `recorded_at`, `source_graph`, and `source_stem`.

Repeated ingests deduplicate by content fingerprint `(env, problem, impl, numerics, mode, l2_state)`.

## 2. Hard filtering and four-level lookup

Every query first enforces hard compatibility and hygiene filters:

* **Numerical contract**: requesting `contract="measured-exact"` rejects `binary-defined` records; disabling `allow_reduced_reduction` or `tf32` rejects records that enabled them; `workspace_bytes` respects the requested upper bound.
* **Data hygiene**: records with excessive timing jitter (`p90_us / p10_us > 1.35`) or severely throttled host bandwidth (`copy_GBps < 70%` of the median for the same `(arch, gpu, sm_count)`) are excluded by default.

Eligible records are then queried in four ordered tiers:

| Tier | Confidence | Match condition | Intended use |
|---|---|---|---|
| **L1** | `exact` | Same `arch`, `sm_count`, critical toolchain version, and exact shape | Rank Top-K backends/configs; emit draft `AlgoTable` / `CudnnTable` |
| **L2** | `near_version` | Same `arch`, `sm_count`, and exact shape, different library/compiler/driver version | Cross-backend pruning; library pins are marked `re-verify` |
| **L3** | `interpolated` | Same `arch` and operator family, nearest shapes in log-space (piecewise linear bracketing when bounded, else SM/bandwidth-scaled throughput) | Offline timing prior for `tilefish advise` and regime hints |
| **L4** | `roofline` | No matching records | Fallback to `tilefish._advise.MACHINES` roofline |

## 3. Remote static datasets and trust boundary

`PerfDB.load` and `--db` / `--perf-db` accept local `.jsonl` files, directories (recursively loading `*.jsonl`), and read-only `http://` / `https://` URLs cached under `~/.cache/tilefish/perf/` (override with `TILEFISH_PERF_CACHE`; pass `--refresh` to re-fetch).

Performance records never bypass real-GPU locking or runtime verification: `tilefish.lock.v3` still requires locking on a GPU of the target device so that `canary` digests, `cublaslt.matmul` verification, and exact library pins are anchored to that hardware and build.
