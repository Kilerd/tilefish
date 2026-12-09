# Rust host

[English](../../en/guide/rust.md) | **简体中文**

`tilefish` crate（`crates/tilefish`，版本 0.0.19）是 manifest（清单）目录的 host（宿主），不需要 Python 或 Triton：它把 manifest 作为严格 JSON 读取，以与 Python 完全相同的方式重新计算各个 digest（摘要；每个 cubin 的 `sha256`、其机器码的 `sha256_code`，以及整个 manifest 的 digest），并拒绝 digest 与给定 pin（固定）不符的目录（`Pin::Digest`；`Pin::TrustDirectory` 需要显式指定）。它构建在 cudarc 的安全层之上，任何地方都不直接调用驱动：`Manifest::kernel(&ctx, ...)` 把一个 cubin 加载到一个 `CudaContext` 中，此后 kernel（核函数）会让该 context 保持存活；kernel 在 cudarc 的 `CudaStream` 上启动（`Kernel::launch`，安全：会检查 stream 是否属于 kernel 的 context），或者用 `unsafe` 的 `Kernel::launch_raw` 在原始 `CUstream` 上启动（调用期间它把 kernel 的 context 设为当前 context，结束后恢复原来的）。张量由 cudarc 的 `CudaSlice` 或其视图构成（`from_cuda`：不需要 `unsafe`；它借用该 slice，因此 slice 不会在它之下被释放，而且创建它不会在 slice 上记录任何东西），或由 host 担保的一块内存区域构成（`unsafe DevicePtr::from_raw`，有生命周期，没有追踪）。启动时把 slice 交给 cudarc 在启动所用 stream 上的 launch builder，这会把启动排在该 slice 之前的写入之后，并让 slice 自己的 stream 等待该 kernel，因此无论有多少其他 stream 读取它，释放 slice（或其 stream 上任何后续工作）都在 kernel 之后执行；从另一个 stream 写入 slice 的 kernel 会先等待 slice 自己的 stream 上已排队的所有工作，因此它在所有更早的读取者之后运行。（另一个 stream 上写入者之后的读取者由 cudarc 自己的追踪负责，这需要一个已创建了自己的 stream 的 context；启动返回 `Err` 并不保证什么都没有启动，crate 会把释放排在可能已经运行的 kernel 之后。）CUDA graph（CUDA 图）用 `launch_raw`（或 `launch`）和内存区域来 capture（捕获）：图只保存地址，不持有任何让内存保持存活的东西，因此内存释放后不得再 replay（回放）它；无论 cudarc context 如何，在正在 capture 的 stream 上启动 slice 都是一个错误，而不会得到图。对于 programmatic dependent launch（`launch_pdl=True`），在 Rust 的 eager 单算子路径上传入 `CudaSlice`（`from_cuda`）时，cudarc 0.19.10 会在每次启动前对 slice 的 write event 调用 `cuStreamWaitEvent`，导致下游 PDL kernel 等待上游 kernel 完全结束（结果正确，但没有重叠收益）；要在 Rust 侧拿到 PDL 重叠收益，需要使用 `unsafe DevicePtr::from_raw` region（eager 启动或基于 region 的 CUDA graph 捕获），或者使用 plan（`PlanRun::launch` / `PlanRun::capture`）。加载出的函数的参数大小会与 manifest 的 ABI 比较（`cuFuncGetParamInfo`，与 Python 的 `replay` 一样），ELF 头中写的架构与其条目不同的 cubin 会被拒绝。没有 NVIDIA 驱动时 `cudarc` 会 panic，所以先用 `tilefish::driver_available()` 判断。

manifest（schema（模式）3）携带了 host 独立检查一次启动所需的信息：每个指针参数记录其声明的形状，静态轴记为大小（`["Rows", 1024]`），每个条目记录其具名维度的约束（`divisible_by`、`buckets`，以及该二进制文件为哪个 bucket（分桶）构建）。一次启动只接受它的张量。crate 由张量的大小绑定维度（带步长的视图的步长维度由其规范步长绑定；先用 kernel 读取的张量，再用 `Out` 张量绑定只有它才有的维度），并检查：维度在各参数之间以及与静态大小是否一致，bucket 是否完全匹配以及 `divisible_by`，每个张量的 dtype 和秩（设备标量是一个元素），`max_elements` 以及视图的 `max_extent`，运行时标量（由维度、由其所计数张量的元素个数或由步长推导而来）能否放进它们传递时所用的 32 或 64 位，别名，每个指针承诺的对齐（16 字节，或带步长指针的元素大小），为非带步长参数给出的张量是否连续，以及 grid 是否在设备限制之内；它还根据 grid 的表达式求出 grid。没有办法告诉一次启动某个维度是多少。更旧 schema 的 manifest 会被两个 host 都拒绝：请重新导出。

**Schema 3 与 crate。** crate 完整读取 manifest schema 3（`docs/zh-CN/manifest-schema-3.md`），并能启动它描述的一切：Triton kernel 和预构建的 PTX 与 cubin 二进制文件（严格按其参数，没有 scratch 槽位，`fixed` 参数在各自的槽位上），带步长的视图（`TensorRef::from_cuda_strided`，或用 `new_strided` 基于一块内存区域；任意元素步长和任意偏移），设备标量（形状为 `[]` 或 `[1]` 的张量），`i64` 步长，以及 `library` 部分中已 pin 的 cuBLASLt GEMM（通用矩阵乘；`Manifest::gemm`、`Gemm::launch`，以及用于 CUDA graph 的 `unsafe Gemm::launch_raw`）。GEMM 通过 cudarc 的 `cublaslt::result` 运行 manifest pin 的那个 64 字节算法：如果进程中的 cuBLASLt 不是选出它的那一个，如果该算法不是 cuBLASLt 本会产生的，或者如果库不认可它用于该问题，它都会被拒绝。它的 workspace（工作区）是调用方的最后一个张量（`Gemm::alloc_workspace` 按条目给出的大小分配），因此启动不分配任何内存，可以被 capture；GEMM 的 slice 与 kernel 的一样排序。crate 0.0.19 读取 manifest schema 3（并拒绝更旧的）和 plan（计划）schema 1（`tilefish.plan.v1`）。`emit` 为这一切写出类型化的启动器；crate 中提交的测试夹具都是 schema 3 的 manifest。

```python
from tilefish.hosts import rust
rust.emit(m, "launchers.rs")   # m = tilefish.runtime.export(...); ops=[...] cross-checks the declarations
rust.emit("build/", "launchers.rs", pin=m.digest)   # a directory is read only with its pin
```

`emit` 接受一个已 pin 的 manifest（`export` 返回的那个、`Manifest.load(path, pin=...)`，或带 `pin=` 的目录：它写出的文件会被编译和运行，因此没有人担保的 manifest 不会写出它，而且进入该文件的每个字段都经过校验），并写出一个 Rust 模块，每个二进制文件（每个 bucket）一个 struct，其 `launch` 接受类型化的张量（`TensorRef<'a, Bf16>`、`TensorMut<'a, F32>`：对 cudarc slice 的借用，或 host 用 `unsafe DevicePtr::from_raw` 担保的一块带长度的设备内存区域；需要的字节数超过内存大小的形状会被拒绝，在另一个 context 的 stream 上启动或使用另一个 context 的张量也会被拒绝），并为该二进制文件生成文档：它的张量、它的维度及其约束、编译进去的内容。它还嵌入生成时所用 manifest 的 digest，并拒绝其他任何 manifest；使用 `embed=True` 时，还会嵌入 manifest 和 cubin 本身。输出是确定性的。`ops=` 是可选的：其中列出的每个声明都必须与 manifest 条目所写的完全一致，并为文档提供 tilefish 签名。

逐字节一致门禁（`python/tests/rust_gate.py` 配合 `crates/tilefish/tests/gpu_gate.rs`）在 GPU 上检查 Rust host 与 `replay` 是否逐字节一致：基于一次全新的导出，分别使用 manifest 目录和嵌入的 manifest，覆盖五个 golden、在每个 bucket 上运行的分桶行 kernel、手写的 kernel（输出和原地更新的张量）、需要超过 48 KiB 动态共享内存的 `tl.dot` kernel、带步长的视图（融合的 qkv、任意元素偏移、对齐与不对齐、转置和扩展的视图、64 位步长）、设备标量、预构建的 PTX 与 cubin 二进制文件（Triton 构建产生的 PTX，以及带 `fixed` 参数的手写 PTX），以及在每个 bucket 上带和不带 bias 的已 pin cuBLASLt GEMM；它还检查 schema 3 的各种拒绝、被 capture 到 CUDA graph 中的带步长 kernel 和 GEMM，以及它们的 slice 释放相对于其他 stream 的顺序。在任何机器上，`cargo test` 和 `pytest` 都会检查：Rust 从一个已提交的 manifest 目录（`sm_103`，以及一个交叉编译的 `sm_120` 目录）算出的 digest 与 Python 算出的相同，Rust 在一千次调用上的判定与 Python 相同，并且 Rust 拒绝 Python 所拒绝的。

## 零 `unsafe` 生产推理原语（`forbid(unsafe_code)`）

从 `0.0.18`–`0.0.19` 起，下游 Rust 推理服务可以开启 `#![forbid(unsafe_code)]`，直接通过 `tilefish` 的安全原语覆盖完整生产部署链路：

* **`GreenContext`**（`GreenContext::split`、`split_disjoint`、`split_with_remainder`）：安全封装 CUDA 12.4+ 硬件 SM 分区，自带确定性的 `cuGreenCtxDestroy` 生命周期管理（原生 `Send + Sync`）。
* **跨 `GreenContext` 零拷贝 `WeightArena`**：在主 context 上一次性上传 256 字节对齐的只读权重池（`WeightArenaBuilder::upload` 或 `WeightArena::from_packed`），即可零拷贝绑定到主 context 以及同一物理 GPU 上任意多个 `GreenContext` SM 分区的 `PlanRun` / `CapturedPlan<'static>`。在 RTX 5090 生产 Vocoder 权重配置（decode 466 MiB + encode 401 MiB，跨越主 context + dyn + 双 encode GreenContext）实测中，冷启动显存从 `1762 MiB` 降至 `930 MiB`（**节省 832 MiB / -47.2%**），输出 100% 逐字节一致。
* **跨 `GreenContext` 同卡缓存共享**：运行在同一物理 GPU 不同 `GreenContext` SM 分区（以及主 context）上的多个 worker 会自动共享已编译的 CUDA 12 `CUlibrary` cubin 模块（`Kernel::shares_library`）、不可变 cuBLASLt 问题描述符，以及按 SM 分区隔离的纯元数据缓存（已校验 cuBLASLt 算法、已校验 legacy cuDNN 卷积元数据与 GEMM/卷积语义金丝雀结果，通过 `cuCtxGetDevResource` 按设备序号与有效 SM 数键控；若无法查询有效 SM 数则保守回退至逐 context 隔离）。每个 `GreenContext` 严格保持各自独立的 `CUfunction`、`cublasLtHandle_t`、`cudnnHandle_t`（不同 context 间 `Conv::shares_cudnn_handle` 为 `false`）以及各自的 cuDNN 执行计划（`Conv::shares_compiled_plan` 仅在同一 `CUcontext` 内共享），避免多线程并发调用 `cudnnBackendExecute` 时在共享执行计划内部状态上发生竞态；传统的 `cuCtxCreate` 隔离 context 继续保持完全独立。
* **分块量化权重支持**：`WeightArenaBuilder::push_block_scaled`（从逻辑行主序自动重排 `cublaslt_128x4`）与 `push_block_scaled_preswizzled` 将 `MXFP8`、`MXFP4`、`NVFP4` 打包为标准配对缓冲区；`TensorArg::reborrow` 可将 `'static` 权重池张量缩短生命周期，与局部 `TensorMut` 共同传入 `Gemm::launch` / `Kernel::launch`。
* **自有缓冲 CUDA Graph 捕获与页锁定异步 DMA**：`TensorArg::from_owned` 配合 `CapturedPlan<'static>::external` / `external_mut` 实现无自引用生命周期的 `Send` CUDA graph；`PinnedHostBuffer` 提供安全的 write-combined H2D 与可缓存 D2H 异步传输。

```rust
use std::sync::Arc;
use tilefish::{GreenContext, LaunchPlan, Pin, WeightArenaBuilder};

let (gc1, gc2) = GreenContext::split_with_remainder(0, 64)?;
let gc2 = gc2.expect("remainder SM partition");

// Upload weights ONCE on the primary context, share zero-copy across both SM partitions
let shared_weights = Arc::new(weight_builder.upload(&primary_stream)?);
let plan = LaunchPlan::load("dist/", Pin::Digest(PLAN_DIGEST))?;
let run1 = plan.instantiate(&gc1.new_stream()?, &[])?;
let run2 = plan.instantiate(&gc2.new_stream()?, &[])?;
let weighted1 = shared_weights.bind(&run1)?;
let weighted2 = shared_weights.bind(&run2)?;
```
