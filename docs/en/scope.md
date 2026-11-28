# What tilefish is, and what it is not

**English** | [简体中文](../zh-CN/scope.md)

tilefish is a typed DSL for GPU inference. You describe tensors and operators with types (shape, dtype, layout,
quantization format), build a model once into GPU binaries plus a manifest, and run that same artifact from Python,
Rust or C/C++.

## The core

1. **Types.** Every tensor carries its shape, dtype, layout and quantization format; operators have typed signatures.
2. **Four declarations.**
   - `@tilefish.kernel`: small memory-bound glue kernels (elementwise, row norms, activation/quantize prologues & epilogues) that tilefish lowers and fuses itself.
   - `@tilefish.extern`: heavy kernels written elsewhere. Triton, Gluon, CuTe DSL, CUTLASS, and prebuilt PTX or cubin all come in this way.
   - `@tilefish.library`: pinned library calls (cuBLASLt GEMMs, cuDNN convolutions).
   - `@tilefish.graph`: a model step as a plan over these operators.
3. **Pick the fastest backend, build once, lock the result.** Cubins, the manifest and the plans are exported once, verified by digests, and locked (`tilefish.lock.v3`) for deterministic CPU rebuilds.
4. **Zero-overhead hosts.** Python (via `tilefish-py`) and Rust (`crates/tilefish`, enabling `forbid(unsafe_code)` in downstream engines) load the same artifact and launch it the same way. C++ host (`tilefish-capi`) is deferred until a concrete production consumer needs it.
5. **Numerics written down.** Rounding points, accumulation types, reduction orders and what "exact" means are part
   of the contract — enabling safe byte-identical migration as a verification step while keeping performance and maintainability as the long-term goal.

See [`goal.md`](../../goal.md) for the full north star and phased roadmap.

Supporting tools sit around the core: `tilefish-explain` with SASS checks, probes, the fusion advisor, and the exact
fusion of graph-body arithmetic.

## Not goals

- **Competing with cuBLASLt, cuDNN or CUTLASS on kernel speed.** Write high-performance kernels in Triton, Gluon or
  CuTe DSL and bring them in as externs. tilefish types them, pins them and runs them. Example kernels in
  `python/examples/` (for instance the persistent GEMM) are examples, not supported features.
- **A general optimizing compiler.** Fusion is limited to what can be proven exact, or to what a graph explicitly
  declares.
- **Benchmark suites.** Correctness gates (bytes and digests) are required for every change. Speed is measured end to
  end on a real model when a decision depends on it.

## How features are added

From 0.0.13 on, new features are added when a real model migration needs them, not ahead of that need.
