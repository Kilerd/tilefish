# 性能先验数据库（`tilefish perf`）

[English](../en/perf.md) | **简体中文**

`tilefish perf`（兼容别名 `tilefish-perf`）以规范化 JSONL（`tilefish.perf.v1`）记录实测算子耗时，按硬件与工具链环境、规范化算子问题、后端/实现配置和数值契约建立索引。它位于所有 manifest、plan 和 lock digest 之外，严格仅作建议用途：用于在目标 GPU 上实测前做后端与库算法候选剪枝、从精确且数值兼容的命中中导出 `AlgoTable` / `CudnnTable` 草案，以及在无 GPU 环境下给 `tilefish advise --perf-db`（兼容别名 `tilefish-explain --advise --perf-db`）提供离线耗时先验。

实现位于 `tilefish._perf`（`PerfDB`、`TargetEnv`、`NumericsReq`、`ingest_export`、`emit_algo_tables`），不导入 torch 或 Triton，也不需要 GPU。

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

## 1. 记录格式（`tilefish.perf.v1`）

`.jsonl` 数据库的每一行都是一个包含六个字段的规范化 JSON 对象：

* **`env`**：`arch`（`sm_90`、`sm_103`、`sm_120`）、`gpu`、`sm_count`、`sm_count_target`、`clock_khz`、`copy_GBps`（由 `tilefish.profile_plan` 实测的设备拷贝带宽，用于衡量机器健康度基线）、`cuda_driver`、`cuda_runtime`、`cublaslt`、`cudnn`、`triton` 与 `ptxas`。
* **`problem`**：规范化算子描述——`op_class`（`gemm`、`conv_fwd`、`extern`、`elementwise`、`row`、`copy`，或通过 `--op-class OP=CLASS` 指定的规范类别）、形状/布局/dtype/epilogue、`bytes` 与 `flops`。
* **`impl`**：`backend`（`cublaslt.gemm`、`cublaslt.gemm_bias`、`cublaslt.matmul`、`cudnn.conv_fwd`、`extern.triton`、`lowered.row` 等）、`source`（取自 `selection.json` 的 `chosen_by`）、`workspace_bytes` 与配置（cuBLASLt 九属性 `config`、cuDNN `pin` 或 kernel 启动配置）。
* **`numerics`**：`contract`（`exact`、`measured-exact`、`binary-defined`、`library`）、`allow_reduced_reduction`、`tf32` 与 `fp_fusion`。
* **`measurement`**：`mode`（`plan_graph`、`plan_events`、`isolated`）、`l2_state`（`warm`、`cold`、`unknown`）、`reps`、`net_us`、`trimmed_us`、`median_us`、`p10_us`、`p90_us`、`achieved_GBps`、`achieved_TFLOPS` 与 `bw_util`。
* **`meta`**：`tilefish`、`provenance`（`official`、`ci`、`local`）、`recorded_at`、`source_graph` 与 `source_stem`。

重复采集会按内容指纹 `(env, problem, impl, numerics, mode, l2_state)` 自动去重。

## 2. 硬过滤与四级召回

每次查询都会先执行硬性的数值契约与数据健康度过滤：

* **数值契约**：要求 `contract="measured-exact"` 时会过滤 `binary-defined` 记录；未开启 `allow_reduced_reduction` 或 `tf32` 时会过滤开启了这些选项的记录；同时遵守 `workspace_bytes` 上限。
* **数据健康度**：默认排除抖动过大（`p90_us / p10_us > 1.35`）或明显降频/异常（`copy_GBps` 低于同 `(arch, gpu, sm_count)` 中位数 `70%`）的样本。

通过过滤的样本按四个层级依次召回：

| 层级 | 置信度 | 匹配条件 | 典型用途 |
|---|---|---|---|
| **L1** | `exact` | `arch`、`sm_count`、关键工具链版本与形状全部精确匹配 | 排 Top-K 后端/配置；导出 `AlgoTable` / `CudnnTable` 草案 |
| **L2** | `near_version` | `arch`、`sm_count` 与形状精确匹配，但库/编译器/驱动版本不同 | 跨后端剪枝；库 pin 会标注 `re-verify` 提示上机复核 |
| **L3** | `interpolated` | 同 `arch` 与算子类别，在对数空间取最近邻形状（有上下包络点时按工作量分段线性插值以保留启动开销，否则按 SM 数/带宽缩放吞吐率） | 为 `tilefish advise` 提供离线耗时先验与区间建议 |
| **L4** | `roofline` | 无匹配样本 | 自动回落到 `tilefish._advise.MACHINES` 理论 roofline |

## 3. 静态远程数据集与信任边界

`PerfDB.load` 以及 `--db` / `--perf-db` 同时支持本地 `.jsonl` 文件、目录（递归加载 `*.jsonl`）以及只读 `http://` / `https://` URL，远程文件默认缓存于 `~/.cache/tilefish/perf/`（可通过 `TILEFISH_PERF_CACHE` 指定目录，加 `--refresh` 强制重新拉取）。

性能记录绝不会绕过真机锁定或运行时校验：`tilefish.lock.v3` 仍需在目标设备的 GPU 上生成，以确保 `canary` 摘要、`cublaslt.matmul` 数值验证和精确的库 pin 都锚定在目标硬件与构建上。
