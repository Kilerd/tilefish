# Migrating a PyTorch model to tilefish (`tilefish from-torch`)

**English** | [简体中文](../../zh-CN/guide/from-torch.md)

`tilefish from-torch` removes the cold-start cliff between a PyTorch `nn.Module` and a locked, high-performance `tilefish` runtime by combining:

1. **Path 1 (5-minute drop-in skeleton)**: `tilefish.from_torch(model, example_inputs)` traces your PyTorch module via `torch.fx` + `ShapeProp`, emits a runnable `@tilefish.graph` + `@tilefish.library` skeleton, lists every weight for `WeightArena`, flags any unsupported ops as typed `@tilefish.extern` stubs, and immediately reports high-leverage `A + B -> C` fusion candidates.
2. **Path 2 (AI-assisted optimization loop)**: An AI agent (or engineer) takes the generated skeleton and drives a deterministic CLI loop on a GPU:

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

On CPU-only machines without PyTorch installed, `tilefish from-torch --ir graph.json` lowers a pure-Python `TorchGraphIR` JSON directly into a runnable `tilefish` graph skeleton.
