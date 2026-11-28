# 文档

[English](../en/README.md) | **简体中文**

* [`guide/tutorial.md`](guide/tutorial.md)：**从这里开始**：入门教程，从安装到一个小模型在 Python、Rust 和 C++ 中运行，一步一步来。
* [`guide/migrate.md`](guide/migrate.md)：迁移已有模型（一个 torch 模型，或手写的 CUDA、C++ 或 Rust 引擎），以 GPT-2 作为完整示例。
* [`guide/glossary.md`](guide/glossary.md)：这两页用到的术语（bucket、plan、arena、pin、lock、tap 等），每个用几行话讲清楚。
* [`scope.md`](scope.md)：tilefish 是什么、不是什么，以及如何添加功能。
* [`../../README.zh-CN.md`](../../README.zh-CN.md)：概览、安装，以及每种 host（宿主）的快速上手。
* [`../en/README.md`](../en/README.md)：本索引的英文版，列出英文页面。

## 指南

先是入门教程和迁移指南，然后是从声明到在 host 中启动，每个阶段的参考文档：

* [`guide/tutorial.md`](guide/tutorial.md)：入门教程：类型与类型错误、一个生成的 kernel（核函数）、一个 Triton extern（外部 kernel）、一个已 pin（固定）的 cuBLASLt GEMM、一个 graph（计算图）以及哪种算子该用哪种声明、与 torch 对照运行、按 bucket（分桶）导出并 replay、在 Rust 和 C++ 中运行同一个 plan（计划）、lock（锁定表）以及不用 GPU 的导出，最后是一个带视图和 tap（观测点）的 attention 层。
* [`guide/migrate.md`](guide/migrate.md)：迁移已有模型：清单形式的方法（原模型的算子、为每个算子选实现、graph、逐层验证、用影子运行部署、最后才是性能）、常见陷阱、以 transformers 的 GPT-2 为完整示例（`python/examples/gpt2/`），以及手写引擎的情形。
* [`guide/from-torch.md`](guide/from-torch.md)：PyTorch 快速导入（`tilefish from-torch`）：将 PyTorch `nn.Module`（或序列化 IR）转为可运行的 `@tilefish.graph` 骨架与静态融合报告。
* [`guide/glossary.md`](guide/glossary.md)：入门教程和迁移指南的术语表。
* [`guide/build.md`](guide/build.md)：构建如何工作：它的步骤，`jit`、`reference` 和 `replay` 三种模式，pin（固定）与可复现的导出，什么标识一个二进制文件（它的 Triton IR），构建缓存，`replay` 拒绝什么，TF32 防护，信任，以及 CI 在 GPU 上检查什么。
* [`guide/operators.md`](guide/operators.md)：视图、设备标量、预构建的二进制文件和已 pin 的库调用：带步长的视图与共享的步长，起始地址不在 16 字节边界上的视图，设备标量，只有 `Out` 张量才有的维度，预构建的 PTX 和 cubin，空指针与 64 位维度标量，Gluon kernel（核函数），每个架构一个实现，TMA 描述符，warp（线程束）特化的 kernel，启动形状，已 pin 的 cuBLASLt GEMM（通用矩阵乘；f16、关闭 TF32 的 f32、四种布局、SM（流式多处理器）分区、cuBLASLt epilogue（尾部）），已 pin 的 cuDNN 卷积，以及 CuTe DSL kernel。
* [`guide/quantization.md`](guide/quantization.md)：量化与分块缩放 GEMM（`FP8`、`MXFP8`、`MXFP4`、`NVFP4`、`scale_layout`、`swizzle_scales_128x4`、`WeightArenaBuilder::push_block_scaled`、`cublaslt.scaled_gemm` 以及真卡硬件支持矩阵）。
* [`guide/cli-and-tune.md`](guide/cli-and-tune.md)：统一 `tilefish` CLI、异构后端竞速（`tilefish tune`）与 `tilefish advise` 中的融合模式匹配器。
* [`guide/lowering.md`](guide/lowering.md)：下沉（lowering）生成的 `@kernel` 中的掩码、索引、gather 和复制，以及它们的数值语义：比较与 select，`iota`，`argmax`，`gather_rows` 与 `scatter_rows`，整数类型转换，IEEE 数学函数，复现一个 CUDA kernel 所需的原语，CUDA 数学函数防护，有序求和，广播，`contiguous`，`im2col`、`im2col1d` 和 `col2im1d`。
* [`guide/plans.md`](guide/plans.md)：launch plan（启动计划）：graph（计算图）作为基于同一个 arena（内存池）的一份静态启动列表，CUDA graph（CUDA 图），写在自身输入之上的 `Out`，copy 和 memset 步骤，返回的视图，具名的输出、输入和权重，plan set（plan 集），一个 plan set 中各个 plan（计划）共享的 arena，carried buffer（携带缓冲区），调试 tap（观测点），以及单独运行一个步骤。
* [`guide/locked-export.md`](guide/locked-export.md)：锁定导出（locked export）：在目标设备的一块 GPU 上生成一次的 lock（锁定表）文件，以及在一台没有 GPU 的机器（CI、镜像构建）上按它进行、逐字节一致地写出同样文件的导出；设备提供了什么、lock 的格式、是什么选择了每个实现（`selections`）、什么在哪里检查。
* [`guide/fusion.md`](guide/fusion.md)：graph 函数体中算术运算的融合、它的几种模式、extern（外部 kernel）上的 epilogue hook（钩子），以及 cuBLASLt epilogue。
* [`guide/rewrites.md`](guide/rewrites.md)：感知舍入的重写：精确（exact）规则与改变数值语义的规则，`num_warps` 与 FMA（乘加融合）收缩（contraction）。
* [`guide/sass.md`](guide/sass.md)：SASS 的解释与断言：trace（追踪记录）、`tilefish-explain`、SASS 断言，以及 advisor（建议器）和 probe（探针）的简介。
* [`guide/rust.md`](guide/rust.md)：Rust host、`tilefish.hosts.rust.emit` 和逐字节一致门禁。
* [`guide/cpp.md`](guide/cpp.md)：C++ host（C ABI 和 `tilefish.hpp`）、`tilefish.hosts.cpp`，以及门禁中 C++ 的那一半。

## 参考

* host 读取的格式：
  * [`manifest-schema-3.md`](manifest-schema-3.md)：manifest（清单；kernel 条目、ABI、预构建的二进制文件、已 pin 的库调用）；
  * [`plan-schema-1.md`](plan-schema-1.md)：launch plan 与 plan set。
* [`numerics.md`](numerics.md)：数值语义契约所依赖的东西，以及 CUDA 或 torch 变更后如何重新检查它。
* [`cute.md`](cute.md)：作为 extern 的 CuTe DSL kernel（`nvidia-cutlass-dsl` 的 pin 及其许可证）。
* 工具：
  * [`explain.md`](explain.md)：trace、`tilefish-explain` 与 SASS 断言；
  * [`instrument.md`](instrument.md)：probe 与插桩变体；
  * [`advise.md`](advise.md)：融合 advisor；
  * [`perf.md`](perf.md)：性能先验数据库（`tilefish-perf`）与 `--perf-db`。
* Rust crate 自己的页面：[`../../crates/tilefish/README.zh-CN.md`](../../crates/tilefish/README.zh-CN.md)。

## 设计记录与历史

* [`rfcs/`](rfcs)：[0001，plan 融合](rfcs/0001-plan-fusion.md)；[0002，C++ host](rfcs/0002-cpp-host.md)；[0003，epilogue 与 prologue（头部）融合](rfcs/0003-epilogue-fusion.md)。
* [`../../CHANGELOG.md`](../../CHANGELOG.md)：每个版本改了什么。
