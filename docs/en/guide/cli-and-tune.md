# Unified CLI, backend racing, and fusion advisor

**English** | [简体中文](../../zh-CN/guide/cli-and-tune.md)

tilefish ships a single `tilefish` command-line interface that unifies model onboarding, export verification, lock management, GPU profiling, fusion pattern matching, and heterogeneous backend racing.

## Unified `tilefish` CLI

All standalone entry points remain available, and every workflow is accessible under `tilefish <subcommand>`:

| Command | Purpose | Requires GPU? |
|---|---|---|
| `tilefish version` | Print package version, supported schemas (`manifest.v3`, `plan.v1`, `lock.v3`, `perf.v1`), and native runtime capabilities | No |
| `tilefish from-torch` | Import a PyTorch `nn.Module` (`--load`) or serialized IR (`--ir`) into a runnable `@tilefish.graph` skeleton + static fusion report | Only for CUDA `--load` |
| `tilefish profile DIR` | Measure per-step GPU latency (CUDA graph or events) and write `tilefish.step-timing.v1` JSON | Yes |
| `tilefish advise DIR` | Rank fusion opportunities with roofline / measured timings and Fusion Pattern Matcher recommendations | No |
| `tilefish tune` | Race heterogeneous backend candidates per bucket with PerfDB pruning and numerical gates | Yes (or `--dry-run`) |
| `tilefish lock write\|inspect\|diff` | Write, inspect, and semantically diff `tilefish.lock.v3` files | No |
| `tilefish verify DIR` | Verify manifest, plan/plan-set digests, cubin ELF/hashes, and optional `--pin` / `--lock` on CPU | No |
| `tilefish perf` | Inspect or query `tilefish.perf.v1` prior databases | No |
| `tilefish explain DIR` | Trace SASS lines, check SASS assertions, or inspect probe traces | No |

Typical end-to-end flow:

```bash
# 1. Generate a runnable tilefish skeleton from a PyTorch nn.Module
tilefish from-torch --load model:make_model --shape 128x512:bf16 --name swiglu --out swiglu_tf.py

# 2. Export the plan and profile every step on the target GPU
tilefish profile dist/ --load swiglu_tf:swiglu --out timing.json --warmup 5 --reps 50 --trust-directory

# 3. Get ranked fusion opportunities + pattern matches (text or structured JSON)
tilefish advise dist/ --timing timing.json --json

# 4. Write the compact tilefish.lock.v3 lockfile and verify the bundle on CPU
tilefish lock write dist/ dist/tilefish.lock.json
tilefish lock inspect dist/tilefish.lock.json
tilefish verify dist/
```

## Heterogeneous backend racing (`tilefish tune`)

tilefish does not lock you into one kernel compiler. For any heavy operator (GEMM, attention, convolution, block-scaled matmul), you can register multiple heterogeneous implementations — `cublaslt.gemm`, `cublaslt.scaled_gemm`, `cudnn.conv`, Triton, Gluon, CuTe DSL, or prebuilt PTX/cubin — and let `tilefish.tune` / `tilefish tune` benchmark them per shape bucket under a numerical tolerance gate:

```python
import tilefish
from tilefish import Candidate, NumericsReq, PerfDB, TargetEnv

result = tilefish.tune(
    candidates=[
        Candidate("cublaslt", op_cublaslt, backend="cublaslt"),
        Candidate("cute_fp8", op_cute, backend="cute"),
        Candidate("triton_hook", op_triton, backend="triton"),
    ],
    buckets=[{"M": 32}, {"M": 128}, {"M": 512}],
    inputs_fn=make_inputs,
    reference=op_ref,
    numerics=NumericsReq(max_abs=1e-2, rtol=1e-2),
    perf_db=PerfDB.load("priors.jsonl"),
    target=TargetEnv(arch="sm_120", sm_count=170),
)
print(result.winners)  # per-bucket winning candidate + latency + PerfDB record
```

How `tilefish.tune` works:

1. **PerfDB pruning**: if a `PerfDB` prior shows a candidate is decisively slower than the current best on the same `(arch, sm_count, bucket)`, it can be pruned before spending GPU compile/benchmark time.
2. **Numerical gate**: every candidate is checked against `reference` (`NumericsReq`: exact bit match, ULP bound, or `max_abs` / `rtol`); candidates failing numerics are rejected even if faster.
3. **Bucket-level winner selection**: the fastest numerically valid candidate wins each bucket independently and is recorded into `selection.json` / `tilefish.lock.v3`.

## Fusion Pattern Matcher in `tilefish advise`

`tilefish advise` combines measured step timings (`--timing`, from `tilefish profile`) or hardware roofline estimates with a 7-pattern **Fusion Pattern Matcher** (`tilefish._advise.match_fusion_pattern`). Every fusion candidate emits a structured `matched_pattern` object (both in human text and `--json` for CI / agent loops):

| Pattern ID | Matched step pair | Recommended backend / action |
|---|---|---|
| `norm_quant_glue` | Normalization + Quantization | `@tilefish.kernel` / `tilefish.fusion(version=2)` single-pass glue kernel |
| `residual_norm_glue` | Residual add + Normalization | `@tilefish.kernel` / `tilefish.fusion(version=2)` single-pass glue kernel |
| `gemm_cublaslt_epilogue` | GEMM + bias / ReLU / residual add | `cublaslt.matmul` via `tilefish.fusion(epilogues="library")` |
| `gemm_hook_epilogue` | GEMM + activation (SiLU, GELU, ...) | `@tilefish.extern` + `tilefish.hook` raced via `tilefish tune` |
| `quant_scaled_gemm` | Quantize + scaled GEMM | `cublaslt.scaled_gemm` / `@tilefish.extern` FP8/NVFP4 path |
| `conv_epilogue` | Convolution + bias / activation | `cudnn.conv` epilogue or fused `@tilefish.extern` |
| `swiglu_gate_glue` | SiLU/GELU + elementwise multiply | `tilefish.fusion(version=2)` automatic glue fusion |
| `elementwise_chain_glue` | Consecutive elementwise ops | `tilefish.fusion(version=2)` automatic glue fusion |

Example JSON output measured on an RTX 5090 (`sm_120`) for a SwiGLU block:

```json
{
  "rank": 1,
  "shape": "epilogue",
  "saved_bytes": {"-": 524288},
  "saved_us": {"-": 1.97},
  "launches_removed": 1,
  "matched_pattern": {
    "id": "gemm_hook_epilogue",
    "summary": "GEMM + Activation -> Triton/CuTe GEMM with tilefish.hook epilogue",
    "backend": "@tilefish.extern + tilefish.hook",
    "how": "Race a custom Triton/CuTe GEMM exposing a tilefish.hook epilogue against cuBLASLt + separate activation via `tilefish tune`."
  }
}
```
