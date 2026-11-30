# Quantization and block-scaled GEMMs

**English** | [简体中文](../../zh-CN/guide/quantization.md)

tilefish types quantized tensors and block-scaled matrix multiplications across both Python and Rust without breaking manifest schema 3 or `tilefish.plan.v1`. Every quantized operand declares its element encoding, scale encoding, block size, and physical scale layout at declaration time, and lowers to explicit paired buffers (`data`, `name__scale`, and optional `name__global_scale`) that both hosts check and bind through the standard arena and `WeightArena` pipelines.

## Formats and presets

A quantized tensor uses either a plain low-precision `DType` (`e4m3`, `e5m2`) or a `BlockScaled` descriptor specifying:

* `elem`: logical element format (`e4m3`, `e5m2`, or 4-bit packed `e2m1` with 2 elements per byte, low nibble = even index, high nibble = odd index);
* `scale`: per-block scale format (`ue8m0` 8-bit unsigned exponent, `e4m3`, or `f32`);
* `block`: number of contiguous elements along `axis` (default `-1`) sharing one scale factor;
* `global_scale`: optional per-tensor `f32` scale (used by `NVFP4`);
* `scale_layout`: physical memory layout of the scale buffer — `"row_major"` (default) or `"cublaslt_128x4"` (NVIDIA cuBLASLt's 128×4 padded/swizzled tile layout).

Built-in presets in Python (`tilefish`) and Rust (`tilefish::BlockScaledFormat`):

| Preset | Element (`elem`) | Scale (`scale`) | Block | Global scale | Physical data dtype | Physical scale dtype |
|---|---|---|---:|---|---|---|
| Per-tensor FP8 | `e4m3` | `f32` (`[1]`) | tensor | none | `e4m3` (`[M, K]`) | `f32` (`[1]`) |
| `MXFP8` | `e4m3` | `ue8m0` | 32 | none | `e4m3` (`[M, K]`) | `u8` (`[M, K/32]` or padded 128×4) |
| `MXFP4` | `e2m1` (packed) | `ue8m0` | 32 | none | `u8` (`[M, K/2]`) | `u8` (`[M, K/32]` or padded 128×4) |
| `NVFP4` | `e2m1` (packed) | `e4m3` | 16 | `f32` (`[1]`) | `u8` (`[M, K/2]`) | `e4m3` (`[M, K/16]` or padded 128×4) |

In Rust, all scalar formats share one data-driven `tilefish::ScalarFormat` descriptor (matching Python's `DType` 1:1), and `BlockScaledFormat` computes exact physical storage shapes (`data_storage_shape`, `scale_storage_shape`) and swizzled scale dimensions. Custom formats (such as `int4` group-128 or custom microscaling) are constructed directly with `BlockScaled(...)` in Python and `BlockScaledFormat` in Rust.

## Scale layout and paired buffer lowering

For `scale_layout="cublaslt_128x4"`, cuBLASLt expects block scales padded to multiples of `128` rows and `4` K-blocks and permuted into `32×4×4` inner tiles. tilefish provides a single Rust implementation exposed to Python via PyO3 (`tilefish._native`):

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

When a `@tilefish.extern`, `@tilefish.library`, or `@tilefish.graph` takes a `BlockScaled` parameter `w`, tilefish lowers it deterministically into standard manifest and plan buffers with zero schema changes:

* `w`: physical packed data tensor (`e4m3` or `u8`);
* `w__scale`: physical scale tensor (`u8` or `e4m3`) in the declared `scale_layout`;
* `w__global_scale`: scalar `Tensor[1, f32]` when `global_scale` is declared.

Because every companion buffer is a regular typed buffer in `tilefish.plan.v1`, `WeightArena::bind` binds quantized weights with no special runtime path.

## Pinned `cublaslt.scaled_gemm`

`@tilefish.library(..., acc=f32, impl="cublaslt.scaled_gemm")` pins a 64-byte cuBLASLt algorithm for FP8 and block-scaled GEMMs with the same strict version, SM-count, alignment, and workspace checks as `cublaslt.gemm`:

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

Supported output dtypes are `bf16`, `f16`, `f32`, and `e4m3` (accumulated in `f32`). Note that `cublaslt.scaled_gemm` takes block-scale pointers directly, so `NVFP4` declarations omit `global_scale` (apply any outer `global_scale` in a surrounding glue op or epilogue).

## Packing and launching in Rust

In Rust (`crates/tilefish`), `WeightArenaBuilder::push_block_scaled` packs data and logical row-major `[rows, k_blocks]` scales into 256-byte aligned entries and **always** applies `swizzle_scales_128x4` when `format.scale_layout == ScaleLayout::CublasLt128x4` (including when `rows % 128 == 0 && k_blocks % 4 == 0`, where raw and swizzled byte lengths coincide). If your scales are already pre-swizzled offline, call `push_block_scaled_preswizzled` instead.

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

## Hardware support matrix (real-GPU verified)

Verified on **NVIDIA GeForce RTX 5090 (`sm_120`, Blackwell)** with **cuBLASLt 13.4 (`130401`)** and **CUDA 13.2** across non-uniform varying block scales (`M=160, N=256, K=256`):

| Format | `scale_mode` | `sm_89` / `sm_90` | `sm_100` / `sm_120` (Blackwell) | RTX 5090 (`sm_120`) result |
|---|---|---|---|---|
| FP8 (`e4m3 × e4m3`) | `scalar_32f` | Supported (CUDA ≥ 12.4) | Supported | **PASS** — Python & Rust 100% byte-identical |
| MXFP8 (`e4m3 × e4m3`, block 32) | `vec32_ue8m0` | Not supported by cuBLASLt | Supported (CUDA ≥ 12.8) | **PASS** — 100.00% bit-exact vs f32 ref, Rust == Python |
| NVFP4 (`e2m1 × e2m1`, block 16) | `vec16_ue4m3` | Not supported by cuBLASLt | Supported (CUDA ≥ 12.8) | **PASS** — 100.00% bit-exact vs f32 ref, Rust == Python |
| MXFP4 (`e2m1 × e2m1`, block 32) | `vec32_ue8m0` | Not supported | Refused by cuBLASLt 13.4 on `sm_120` | Use `@tilefish.extern` (CUTLASS / CuTe / Triton); type IR & `WeightArenaBuilder` fully supported |

Notes for CUDA 13 environments:

* `crates/tilefish` defaults to `cuda-12080` driver bindings, and on Unix its dynamic loader resolves `libcublasLt` / `libcudnn` via explicit `preload_cuda_lib` handles → `RTLD_DEFAULT` → `RTLD_NOLOAD` versioned SONAMEs → versioned-first fallback (while Python preloading also discovers `nvidia.cu13.lib` wheels). Default `cuda-12080` prebuilt wheels therefore interoperate cleanly with PyTorch `cu130`/`cu132` (`libcublasLt.so.13` and `libcudnn.so.9`) without dual-loading conflicting system CUDA Toolkit libraries; `--no-default-features --features cuda-13000` or `cuda-13020` is only needed if you explicitly want CUDA 13 driver-API bindings in Rust/C++.
* `e5m2 × e5m2` is not a valid Tensor Core operand pair in cuBLASLt (`e4m3 × e4m3` is the standard inference pairing).
