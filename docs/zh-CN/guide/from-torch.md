# 将 PyTorch 模型迁入 tilefish（`tilefish from-torch`）

[English](../../en/guide/from-torch.md) | **简体中文**

`tilefish from-torch` 用来消除从 PyTorch `nn.Module` 到锁定版高性能 `tilefish` 运行时的冷启动悬崖，结合了两条路径：

1. **路径 1（5 分钟骨架降落）**：`tilefish.from_torch(model, example_inputs)` 通过 `torch.fx` + `ShapeProp` 追踪 PyTorch 模型，直接生成可运行的 `@tilefish.graph` + `@tilefish.library` 骨架、列出 `WeightArena` 权重清单、为不支持的算子生成带精确签名的 `@tilefish.extern` 占位声明，并立即给出静态 `A + B -> C` 融合机会报告。
2. **路径 2（AI 辅助迭代闭环）**：由 AI Agent（或工程师）接手骨架，在 GPU 上通过统一 CLI 跑通确定性优化与锁定闭环：

```console
# 1. Generate a runnable tilefish skeleton + static A+B->C report
tilefish from-torch --load my_model:SwiGLUBlock --shape 64x1024:bf16 \
  --dynamic-dim M --buckets 32,64,128 --out swiglu_tf.py --json

# 2. Export on the target GPU and rank real bottlenecks / fusion savings
tilefish profile build/ --out timing.json --load swiglu_tf:swiglu_block --bucket M=64 --trust-directory
tilefish advise build/ --timing timing.json --perf-db perf/ --json

# 3. Race heterogeneous backends (cuBLASLt / cuDNN / Triton / Gluon / CuTe) and feed PerfDB
tilefish tune --load swiglu_race:RACE --arch sm_103 --perf-db perf/ --out-perf perf/team.jsonl --json

# 4. Lock the winning export for byte-identical CPU rebuilds
tilefish lock write build/ locks/sm_103.lock.json --json
tilefish verify build/ --lock locks/sm_103.lock.json --json
```

在未安装 PyTorch 的纯 CPU 机器上，可使用 `tilefish from-torch --ir graph.json` 直接将纯 Python `TorchGraphIR` JSON 降落为可运行的 `tilefish` 图骨架。
