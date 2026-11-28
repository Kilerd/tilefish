# 统一 CLI、异构后端竞速与融合建议器

[English](../../en/guide/cli-and-tune.md) | **简体中文**

tilefish 提供统一的 `tilefish` 命令行入口，将模型导入、产物校验、锁文件管理、GPU 性能采集、融合模式匹配与异构后端竞速串成闭环。

## 统一 `tilefish` CLI

所有旧版独立命令仍保留兼容，同时所有工作流均可通过 `tilefish <子命令>` 调用：

| 命令 | 用途 | 是否需要 GPU？ |
|---|---|---|
| `tilefish version` | 输出版本号、支持的 schema（`manifest.v3`、`plan.v1`、`lock.v3`、`perf.v1`）及 native 运行时能力 | 否 |
| `tilefish from-torch` | 将 PyTorch `nn.Module`（`--load`）或序列化 IR（`--ir`）转为可运行的 `@tilefish.graph` 骨架 + 静态融合报告 | 仅 CUDA `--load` |
| `tilefish profile DIR` | 在目标 GPU 上采集每步耗时（CUDA graph 或 events）并输出 `tilefish.step-timing.v1` JSON | 是 |
| `tilefish advise DIR` | 基于 roofline 或实测耗时排序融合机会，并输出融合模式匹配建议 | 否 |
| `tilefish tune` | 按 bucket 对异构后端候选竞速，结合 PerfDB 剪枝与数值精度门禁选出最优实现 | 是（或 `--dry-run`） |
| `tilefish lock write\|inspect\|diff` | 写出、查看与语义对比 `tilefish.lock.v3` 锁文件 | 否 |
| `tilefish verify DIR` | 在 CPU 上离线校验 manifest、plan/plan-set 摘要、cubin ELF/哈希以及可选 `--pin` / `--lock` | 否 |
| `tilefish perf` | 查看或查询 `tilefish.perf.v1` 性能先验数据库 | 否 |
| `tilefish explain DIR` | 追踪 SASS 行号、校验 SASS 断言或分析 probe 插桩轨迹 | 否 |

典型端到端闭环：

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

## 异构后端竞速（`tilefish tune`）

tilefish 不将你绑定到单一 kernel 编译器。对于任意重算子（GEMM、Attention、卷积、分块缩放矩阵乘），你可以注册多个异构候选——`cublaslt.gemm`、`cublaslt.scaled_gemm`、`cudnn.conv`、Triton、Gluon、CuTe DSL 或预编译 PTX/cubin——交由 `tilefish.tune` / `tilefish tune` 在数值精度门禁下按 shape bucket 逐一竞速：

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

`tilefish.tune` 的执行流程：

1. **PerfDB 剪枝**：若 `PerfDB` 历史先验显示某候选在同一 `(arch, sm_count, bucket)` 上明显慢于当前最优解，则在编译/测速前直接剪枝。
2. **数值门禁**：所有候选都必须通过与 `reference` 的数值校验（`NumericsReq`：逐字节一致、ULP 界限或 `max_abs` / `rtol`）；不达标的候选即使更快也会被淘汰。
3. **分 bucket 胜出锁定**：每个 bucket 独立选出通过门禁的最快后端，写入 `selection.json` 与 `tilefish.lock.v3`。

## `tilefish advise` 中的融合模式匹配器

`tilefish advise` 将实测耗时（`--timing`，来自 `tilefish profile`）或硬件 roofline 估算与内置的 **融合模式匹配器**（`tilefish._advise.match_fusion_pattern`）结合。每条融合建议在终端文本与 `--json` 输出中都附带结构化 `matched_pattern` 字段，便于人工与 CI/Agent 自动化消费：

| 模式 ID | 匹配的算子对 | 推荐后端 / 动作 |
|---|---|---|
| `norm_quant_glue` | 归一化 + 量化 | `@tilefish.kernel` / `tilefish.fusion(version=2)` 单趟胶水融合 |
| `residual_norm_glue` | 残差加 + 归一化 | `@tilefish.kernel` / `tilefish.fusion(version=2)` 单趟胶水融合 |
| `gemm_cublaslt_epilogue` | GEMM + bias / ReLU / 残差加 | 通过 `tilefish.fusion(epilogues="library")` 重写为 `cublaslt.matmul` |
| `gemm_hook_epilogue` | GEMM + 激活（SiLU、GELU 等） | `@tilefish.extern` + `tilefish.hook`，交由 `tilefish tune` 竞速 |
| `quant_scaled_gemm` | 量化 + 缩放 GEMM | `cublaslt.scaled_gemm` / `@tilefish.extern` FP8/NVFP4 路径 |
| `conv_epilogue` | 卷积 + bias / 激活 | `cudnn.conv` epilogue 或融合 `@tilefish.extern` |
| `swiglu_gate_glue` | SiLU/GELU + 逐元素乘 | `tilefish.fusion(version=2)` 自动胶水融合 |
| `elementwise_chain_glue` | 连续逐元素算子 | `tilefish.fusion(version=2)` 自动胶水融合 |

RTX 5090（`sm_120`）上实测 SwiGLU 模块的 `--json` 输出示例：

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
