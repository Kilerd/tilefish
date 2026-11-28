# tilefish Goal & Roadmap

This document is the north star for `tilefish`. Every RFC, PR, and milestone must align with the positioning, hard boundaries, and phased roadmap below so the project never drifts off course.

---

## 1. Core Positioning

**`tilefish` is a deterministic multi-backend selector, fusion advisor, lockfile system, and zero-overhead cross-language runtime for GPU inference.**

What `tilefish` **does**:
1. **Pick the fastest operator backend and lock it down.** Given multiple candidate implementations for a logical operator (`cuBLASLt`, `cuDNN`, `Triton`, `Gluon`, `CuTe DSL`, `CUTLASS`, prebuilt `PTX`/`cubin`, etc.), `tilefish` uses `PerfDB` priors + target-GPU measurement + numerical-contract gates to pick the fastest valid implementation and pin it reproducibly in a lockfile (`tilefish.lock.v3`) rebuildable on CPU.
2. **Surface high-leverage fusion opportunities (`A + B -> C` where `speed(C) >> speed(A) + speed(B)`).** Give engineers and AI agents concrete, measured / `PerfDB`-backed savings (in microseconds and HBM traffic) for fusible regions, followed by pattern matching to known fused implementations.
3. **Run the pinned artifact with zero overhead across Python and Rust (and later C++).** One static-arena `LaunchPlan` / `PlanSet` artifact, one Rust runtime core (`crates/tilefish`, `forbid(unsafe_code)` for downstream users via safe `GreenContext`, `WeightArena`, `PinnedHostBuffer`, and self-contained `CapturedPlan`), exposed to Python via `tilefish-py`.
4. **Make PyTorch -> `tilefish` migration low-friction.** Let teams start from a PyTorch model, drop quickly into a `tilefish` graph skeleton to see bottlenecks and fusion advice immediately, and then iterate (manually or with AI agents) toward locked production performance.
5. **Be AI-agent-native from the CLI up.** One unified `tilefish` CLI with structured `--json` outputs and clear exit codes so AI agents can profile, advise, tune, lock, and verify directly on GPU machines.
6. **Build for the open-source ecosystem.** Fish Audio production workloads (`vocoder`, `aligner`, and larger models) are our seed users proving real-world rigor; the long-term goal is a public, general-purpose inference infrastructure.

What `tilefish` **does NOT do**:
- **Do NOT build a competing heavy-operator kernel backend.** Never try to out-engineer `cuBLASLt`, `cuDNN`, `CUTLASS`, `CuTe`, or `Triton` on GEMM / Conv / Attention / MoE kernels. Register them as backends, type-check their contracts, race them, and lock the winner.
- **Keep `@tilefish.kernel` strictly bounded to glue fusion.** The built-in lowering/fusion engine (`lower.py`, `_fusion.py`) exists solely for small memory-bound glue kernels (elementwise, row norms, activation/quantize prologues & epilogues) where hand-writing CuTe is not worth the effort but separate launches waste HBM bandwidth.
- **Byte-identical migration is a verification tool, not the end product.** Exact numerical contracts and bit-for-bit parity are how we safely migrate existing engines (e.g. dual-run rollout); the lasting product value is **speed, memory efficiency, maintainability, and deterministic locking**.
- **Defer C++ host (`tilefish-capi`) for now.** Focus engineering bandwidth on the unified **Python compiler + Rust runtime (`crates/tilefish` + `crates/tilefish-py`)** stack until there is a concrete C++ production consumer.

---

## 2. Hard Technical Requirements

1. **First-class low-precision & block-scaled types: `FP8`, `MXFP8`, `MXFP4`, `NVFP4`.**
   - `BlockScaled` must move from declaration-only to full end-to-end support: compile-time scale-layout contracts (e.g. `cuBLASLt` 128x4 swizzled scales vs Triton/CUTLASS layouts), paired `(data, scale)` buffers in `Plan` arenas for dynamic activation quantization (`RMSNorm + Quant` fusion), and native `crates/tilefish` execution.
2. **Lock stability decoupled from runtime version bumps.**
   - `tilefish.lock.v3` verification must key on compiler/schema recipe rather than the package `__version__` string so pure runtime / patch releases never invalidate physical-GPU lockfiles.
3. **Zero-copy read-only `WeightArena` sharing across same-device `GreenContext`s.**
   - Primary contexts and SM-partitioned `GreenContext`s on the same physical GPU share device virtual address space; read-only weights must be uploadable once and shared across partitions without duplicating VRAM.
4. **Unified, agent-friendly `tilefish` CLI + team-shared `PerfDB`.**
   - Start with local/team-shared `tilefish.perf.v1` (`.jsonl`) files (PR #14) feeding candidate pruning and offline advisor priors; grow toward automated benchmark collection and community-sharable priors.

---

## 3. Phased Roadmap

### Stage 1 (`0.0.19`) — Rock-Solid Core, Decoupled Locks & Unified CLI
- [x] **PerfDB Phase 1** (PR #14): `tilefish.perf.v1` schema, `tilefish-perf`, offline `--perf-db` advisor integration.
- [x] **Decouple `lock.v3` from `__version__`** (PR #15): Key lock file verification on `compiler_recipe` instead of package version string; align `README.md` and `docs/en/scope.md` with `goal.md`.
- [x] **Cross-`GreenContext` zero-copy `WeightArena`** (PR #16): Allow read-only `WeightArena` sharing across contexts on the same physical `CUdevice`.
- [x] **Unified `tilefish` CLI + runtime cleanup** (PR #17): Single `tilefish` entrypoint (`lock`, `perf`, `explain`, `advise`, `profile`, `verify`) with consistent `--json` output for AI agents (keeping legacy `tilefish-*` aliases); audited `_planrun.py` (`mode="replay"` runs exclusively via Rust `tilefish._native`).

### Stage 2 (`0.0.20`) — Multi-Backend Racing & PyTorch Onboarding
- [x] **Cross-backend auto-racing (`tilefish tune`)** (PR #18): Race heterogeneous backends (`cuBLASLt` / `cuDNN` / `Triton` / `Gluon` / `CuTe` / prebuilt) per logical operator using `PerfDB` pruning + GPU measurement + numerical contract checks, writing winners back to `PerfDB` and `tilefish.tune.v1`.
- [x] **PyTorch -> `tilefish` onboarding (Path 1 + Path 2)** (PR #19):
  - Path 1 (fast drop-in): Lightweight `tilefish.from_torch(model, example_inputs)` via `torch.fx` / pure-Python IR emitting a runnable `@tilefish.graph` skeleton + static `A + B -> C` fusion opportunities.
  - Path 2 (AI-assisted optimization): `tilefish from-torch --json` + `docs/en/guide/from-torch.md` playbook driving the `from-torch -> profile -> advise -> tune -> lock -> verify` loop.
- [ ] **Second seed workload validation**: Validate the full workflow across `vocoder` and `aligner` (and push downstream boilerplate like multi-profile bundle selection into `tilefish` where general).

### Stage 3 (`0.1.0`) — Quantization End-to-End & Public Ecosystem Launch
- [x] **End-to-end `FP8` / `MXFP8` / `MXFP4` / `NVFP4` (`BlockScaled`)** (PR #20, #21, #22): Unified Rust `ScalarFormat` + Python `MXFP8`/`MXFP4`/`NVFP4` presets and compile-time `scale_layout` contracts, paired `(data, __scale[, __global_scale])` AOT & static-arena `LaunchPlan` lowering, safe `WeightArenaBuilder::push_block_scaled` (auto 128x4 swizzle via Rust single source of truth), and end-to-end `cublaslt.scaled_gemm` (`scalar_32f`, `vec32_ue8m0`, `vec16_ue4m3`) across Python and Rust.
- [x] **Fusion pattern matcher** (PR #23): Augment `tilefish advise` diagnostics ("saves X us") with matched ready-made fused backend patterns (`norm_quant_glue`, `residual_norm_glue`, `gemm_cublaslt_epilogue`, `gemm_hook_epilogue`, `quant_scaled_gemm`, `conv_epilogue`, `swiglu_gate_glue`, `elementwise_chain_glue`).
- [ ] **Public ecosystem polish & quantized seed benchmark**: Modern 10-line Python-export -> safe-Rust-runtime quickstart & updated READMEs landed (PR #23); remaining: end-to-end real-GPU benchmark on quantized seed model and `aligner`.
