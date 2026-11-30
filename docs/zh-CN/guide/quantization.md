# 量化与分块缩放 GEMM

[English](../../en/guide/quantization.md) | **简体中文**

tilefish 在 Python 与 Rust 两端为量化张量与分块缩放矩阵乘（block-scaled GEMM）提供统一的类型契约，且完全兼容 manifest schema 3 与 `tilefish.plan.v1`。每个量化操作数在声明时即固定元素编码、缩放因子编码、块大小以及物理缩放布局，并在下沉阶段展开为标准的配对缓冲区（`data`、`name__scale` 以及可选的 `name__global_scale`），直接复用现有 arena 与 `WeightArena` 管线。

## 格式与内置预设

量化张量可以使用普通低精度 `DType`（`e4m3`、`e5m2`），或使用 `BlockScaled` 描述符显式声明：

* `elem`：逻辑元素格式（`e4m3`、`e5m2`，或每字节打包 2 个元素的 4-bit `e2m1`，低 4 位为偶数索引、高 4 位为奇数索引）；
* `scale`：每个块的缩放因子格式（`ue8m0` 8-bit 无符号指数、`e4m3` 或 `f32`）；
* `block`：沿 `axis`（默认 `-1`）共享同一个缩放因子的连续元素个数；
* `global_scale`：可选的逐张量 `f32` 全局缩放因子（如 `NVFP4`）；
* `scale_layout`：缩放因子张量的物理内存布局——`"row_major"`（默认）或 `"cublaslt_128x4"`（NVIDIA cuBLASLt 的 128×4 填充重排布局）。

Python（`tilefish`）与 Rust（`tilefish::BlockScaledFormat`）内置预设：

| 预设 | 元素（`elem`） | 缩放因子（`scale`） | 块大小 | 全局缩放 | 物理数据 dtype | 物理缩放 dtype |
|---|---|---|---:|---|---|---|
| 逐张量 FP8 | `e4m3` | `f32`（`[1]`） | 全张量 | 无 | `e4m3`（`[M, K]`） | `f32`（`[1]`） |
| `MXFP8` | `e4m3` | `ue8m0` | 32 | 无 | `e4m3`（`[M, K]`） | `u8`（`[M, K/32]` 或 128×4 填充） |
| `MXFP4` | `e2m1`（打包） | `ue8m0` | 32 | 无 | `u8`（`[M, K/2]`） | `u8`（`[M, K/32]` 或 128×4 填充） |
| `NVFP4` | `e2m1`（打包） | `e4m3` | 16 | `f32`（`[1]`） | `u8`（`[M, K/2]`） | `e4m3`（`[M, K/16]` 或 128×4 填充） |

在 Rust 侧，所有标量格式统一由数据驱动的 `tilefish::ScalarFormat` 描述（与 Python `DType` 一一对应），`BlockScaledFormat` 负责计算精确的物理存储形状（`data_storage_shape`、`scale_storage_shape`）与重排维度。自定义量化格式（如 `int4` group-128 或任意微缩放格式）可直接在 Python 用 `BlockScaled(...)`、在 Rust 用 `BlockScaledFormat` 构造。

## 缩放因子布局与配对缓冲区下沉

当 `scale_layout="cublaslt_128x4"` 时，cuBLASLt 要求缩放因子行维度向上填充到 `128` 的倍数、K 块维度向上填充到 `4` 的倍数，并按 `32×4×4` 内部 tile 重排。tilefish 在 Rust 侧维护单一权威实现，并通过 PyO3（`tilefish._native`）导出给 Python：

```python
import tilefish
from tilefish import BlockScaled, MXFP8, NVFP4, e2m1, e4m3

# Switch a preset to cuBLASLt's 128x4 swizzled scale layout at declaration time
MXFP8_LT = MXFP8.with_layout("cublaslt_128x4")
NVFP4_LT = BlockScaled(e2m1, e4m3, 16, scale_layout="cublaslt_128x4")

# Single-source-of-truth Rust swizzle / unswizzle helpers (exposed via tilefish._native)
swizzled = tilefish.swizzle_scales_128x4(raw_row_major_scales, rows=160, k_blocks=8)
restored = tilefish.unswizzle_scales_128x4(swizzled, rows=160, k_blocks=8)
assert restored == raw_row_major_scales
```

当 `@tilefish.extern`、`@tilefish.library` 或 `@tilefish.graph` 接收一个 `BlockScaled` 参数 `w` 时，tilefish 确定性地将其下沉为标准 manifest 与 plan 缓冲区，无需修改任何 schema：

* `w`：打包后的物理数据张量（`e4m3` 或 `u8`）；
* `w__scale`：符合声明 `scale_layout` 的物理缩放张量（`u8` 或 `e4m3`）；
* `w__global_scale`：当声明了 `global_scale` 时附加的标量 `Tensor[1, f32]`。

因为所有伴随缓冲区在 `tilefish.plan.v1` 中都是常规具名类型张量，`WeightArena::bind` 可以零额外分支直接绑定量化权重。

## 已 pin 的 `cublaslt.scaled_gemm`

`@tilefish.library(..., acc=f32, impl="cublaslt.scaled_gemm")` 为 FP8 与分块缩放 GEMM 固定 64 字节 cuBLASLt 算法，具备与 `cublaslt.gemm` 同等的版本、SM 数量、对齐与 workspace 校验：

```python
import tilefish
from tilefish import BlockScaled, MXFP8, Tensor, bf16, e2m1, e4m3, f32

M, N, K = 160, 256, 256
MXFP8_LT = MXFP8.with_layout("cublaslt_128x4")
NVFP4_LT = BlockScaled(e2m1, e4m3, 16, scale_layout="cublaslt_128x4")

@tilefish.library("gemm_fp8", acc=f32, impl="cublaslt.scaled_gemm")
def gemm_fp8(
    a: Tensor[M, K, e4m3],
    a__scale: Tensor[1, f32],
    b: Tensor[N, K, e4m3],
    b__scale: Tensor[1, f32],
) -> Tensor[M, N, bf16]: ...

@tilefish.library("gemm_mxfp8", acc=f32, impl="cublaslt.scaled_gemm")
def gemm_mxfp8(
    a: Tensor[M, K, MXFP8_LT],
    b: Tensor[N, K, MXFP8_LT],
) -> Tensor[M, N, bf16]: ...

@tilefish.library("gemm_nvfp4", acc=f32, impl="cublaslt.scaled_gemm")
def gemm_nvfp4(
    a: Tensor[M, K, NVFP4_LT],
    b: Tensor[N, K, NVFP4_LT],
) -> Tensor[M, N, bf16]: ...
```

支持的输出类型包括 `bf16`、`f16`、`f32` 与 `e4m3`（均以 `f32` 累加）。注意 `cublaslt.scaled_gemm` 直接接收块缩放指针，因此 `NVFP4` 声明需省略 `global_scale`（外层全局缩放可放在邻接胶水算子或 epilogue 中）。

## Rust 侧打包与启动

在 Rust（`crates/tilefish`）中，`WeightArenaBuilder::push_block_scaled` 将数据与**逻辑行主序** `[rows, k_blocks]` 缩放因子按 256 字节对齐打包进同一份 `WeightArena`；当 `format.scale_layout == ScaleLayout::CublasLt128x4` 时，**总是**自动执行 `swizzle_scales_128x4`（即使 `rows % 128 == 0 && k_blocks % 4 == 0` 导致原始与重排字节长度相同也不会误跳过）。若缩放因子已离线预重排，请显式调用 `push_block_scaled_preswizzled`。

```rust
use tilefish::{
    Arch, Bf16, BlockScaledFormat, Manifest, Pin, ScaleLayout, TensorMut, U8, WeightArenaBuilder,
};

let fmt = BlockScaledFormat::MXFP8.with_layout(ScaleLayout::CublasLt128x4);
let mut wb = WeightArenaBuilder::new();
wb.push_block_scaled("a", fmt, &[160, 256], &a_data, &a_scales_row_major, None)?;
wb.push_block_scaled("b", fmt, &[256, 256], &b_data, &b_scales_row_major, None)?;
let arena = wb.upload(&stream)?;

let manifest = Manifest::load("dist/scaled_manifest", Pin::Digest(DIGEST))?;
let gemm = manifest.gemm(&ctx, "gemm_mxfp8", &[], Arch::of_context(&ctx)?)?;
let mut ws = gemm.alloc_workspace(&stream)?;
let (mut a, mut sa) = (arena.tensor("a")?, arena.tensor("a__scale")?);
let (mut b, mut sb) = (arena.tensor("b")?, arena.tensor("b__scale")?);
let ws_shape = [gemm.workspace_bytes() as usize];
let mut args = [
    a.reborrow(),
    sa.reborrow(),
    b.reborrow(),
    sb.reborrow(),
    TensorMut::<Bf16>::from_cuda(&mut out_dev, &[160, 256])?.into_arg(),
    TensorMut::<U8>::from_cuda(&mut ws, &ws_shape)?.into_arg(),
];
gemm.launch(&stream, &mut args)?;
```

## 硬件支持矩阵（真卡实测）

已在 **NVIDIA GeForce RTX 5090（`sm_120`，Blackwell）** + **cuBLASLt 13.4（`130401`）** + **CUDA 13.2** 上使用非均匀动态块缩放（`M=160, N=256, K=256`）完成真卡端到端校验：

| 格式 | `scale_mode` | `sm_89` / `sm_90` | `sm_100` / `sm_120`（Blackwell） | RTX 5090（`sm_120`）实测结果 |
|---|---|---|---|---|
| FP8（`e4m3 × e4m3`） | `scalar_32f` | 支持（CUDA ≥ 12.4） | 支持 | **PASS** — Python 与 Rust 100% 逐字节一致 |
| MXFP8（`e4m3 × e4m3`，块 32） | `vec32_ue8m0` | cuBLASLt 不支持 | 支持（CUDA ≥ 12.8） | **PASS** — 与 f32 参考 100.00% bit-exact，Rust == Python |
| NVFP4（`e2m1 × e2m1`，块 16） | `vec16_ue4m3` | cuBLASLt 不支持 | 支持（CUDA ≥ 12.8） | **PASS** — 与 f32 参考 100.00% bit-exact，Rust == Python |
| MXFP4（`e2m1 × e2m1`，块 32） | `vec32_ue8m0` | 不支持 | cuBLASLt 13.4 在 `sm_120` 拒绝 | 使用 `@tilefish.extern`（CUTLASS / CuTe / Triton）；类型 IR 与 `WeightArenaBuilder` 完整支持 |

CUDA 13 环境注意事项：

* `crates/tilefish` 默认启用 `cuda-12080` 驱动绑定，在 Unix 上其动态加载器按显式 `preload_cuda_lib` 句柄 → `RTLD_DEFAULT` → `RTLD_NOLOAD` 带版本 SONAME → 版本优先回退的顺序解析 `libcublasLt` / `libcudnn`（Python 预加载同时支持发现 `nvidia.cu13.lib` wheel）。因此默认的 `cuda-12080` 预编译 wheel 可直接与 PyTorch `cu130`/`cu132`（`libcublasLt.so.13` 与 `libcudnn.so.9`）顺畅协同，不会双重加载冲突的系统 CUDA Toolkit 动态库；仅在 Rust/C++ 中明确需要 CUDA 13 驱动 API 绑定时才需使用 `--no-default-features --features cuda-13000` 或 `cuda-13020`。
* `e5m2 × e5m2` 不是 cuBLASLt 支持的 Tensor Core 操作数组合（推理标准组合为 `e4m3 × e4m3`）。
