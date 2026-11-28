//! Safe low-precision & block-scaled quantization formats (`FP8`, `MXFP8`, `MXFP4`, `NVFP4`).
//!
//! Matches Python's `tilefish.dtypes` (`MXFP8`, `MXFP4`, `NVFP4`, `BlockScaled`) and `tilefish._quant` bit-for-bit:
//!
//! * **Scale layout contracts** ([`ScaleLayout::RowMajor`] vs NVIDIA cuBLASLt's [`ScaleLayout::CublasLt128x4`] tiled layout).
//! * **Exact storage lowering** from logical `[..., K]` block-scaled tensors into physical [`DType`] storage tensors (`e4m3` / packed `u8`
//!   data, `u8` / `e4m3` scales, optional `f32` per-tensor global scale) compatible with [`crate::WeightArena`] and launch plans.
//! * **Zero-`unsafe` layout transforms** ([`swizzle_scales_128x4`], [`unswizzle_scales_128x4`], [`pack_e2m1`], [`unpack_e2m1`]).

use crate::error::{Error, Result};
use crate::tensor::{DType, TensorArg};

/// Physical memory layout of a block-scaled format's scale factor tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleLayout {
    /// Linear row-major `[..., K / block]` scale tensor (Triton / reference kernels).
    RowMajor,
    /// NVIDIA cuBLASLt 128x4 tiled/swizzled block-scale layout (`VEC16_UE4M3` for NVFP4, `VEC32_UE8M0` for MXFP8/MXFP4), padded to
    /// multiples of `(128, 4)` bytes.
    CublasLt128x4,
}

impl ScaleLayout {
    /// Canonical string name matching Python `tilefish.SCALE_LAYOUTS`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RowMajor => "row_major",
            Self::CublasLt128x4 => "cublaslt_128x4",
        }
    }

    /// Parse from canonical name (`"row_major"` or `"cublaslt_128x4"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "row_major" => Some(Self::RowMajor),
            "cublaslt_128x4" => Some(Self::CublasLt128x4),
            _ => None,
        }
    }
}

/// High-level numeric family of a [`ScalarFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    /// Floating-point encoding (IEEE, FP8, FP4, exponent-only microscaling `ue8m0`, etc.).
    Float,
    /// Signed two's-complement integer (e.g. `i4`, `i8`, `i32`, `i64`).
    Int,
    /// Unsigned integer (e.g. `u4`, `u8`).
    Uint,
}

/// Data-driven descriptor of any scalar numeric encoding (byte-addressable [`DType`]s as well as sub-byte / packed quantization formats
/// such as `e2m1`, `ue8m0`, or custom formats like `int4`).
///
/// Mirrors Python's `tilefish.dtypes.DType` (`name`, `bits`, `kind`, `exp_bits`, `man_bits`, `signed`) and lowers every logical scalar
/// format to its physical byte-addressable [`DType`] buffer type (`storage_dtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScalarFormat {
    /// Canonical lowercase name (e.g. `"e4m3"`, `"e2m1"`, `"ue8m0"`, `"bf16"`, `"f32"`).
    pub name: &'static str,
    /// Bit width of one logical element (`4`, `8`, `16`, `32`, `64`, ...).
    pub bits: u8,
    /// Numeric family ([`ScalarKind::Float`], [`ScalarKind::Int`], or [`ScalarKind::Uint`]).
    pub kind: ScalarKind,
    /// Explicit exponent bit count (`0` for integer formats).
    pub exp_bits: u8,
    /// Explicit mantissa bit count (`0` for integer and exponent-only formats like `ue8m0`).
    pub man_bits: u8,
    /// Whether the encoding carries a sign bit.
    pub signed: bool,
    /// Physical byte-addressable [`DType`] of the underlying GPU storage buffer (`DType::U8` for packed sub-byte / `ue8m0` formats).
    pub storage_dtype: DType,
}

impl ScalarFormat {
    /// 16-bit bfloat16 (`bf16`).
    pub const BF16: Self = Self {
        name: "bf16",
        bits: 16,
        kind: ScalarKind::Float,
        exp_bits: 8,
        man_bits: 7,
        signed: true,
        storage_dtype: DType::Bf16,
    };

    /// 16-bit IEEE float16 (`f16`).
    pub const F16: Self = Self {
        name: "f16",
        bits: 16,
        kind: ScalarKind::Float,
        exp_bits: 5,
        man_bits: 10,
        signed: true,
        storage_dtype: DType::F16,
    };

    /// 32-bit IEEE float32 (`f32`).
    pub const F32: Self = Self {
        name: "f32",
        bits: 32,
        kind: ScalarKind::Float,
        exp_bits: 8,
        man_bits: 23,
        signed: true,
        storage_dtype: DType::F32,
    };

    /// 32-bit signed integer (`i32`).
    pub const I32: Self = Self {
        name: "i32",
        bits: 32,
        kind: ScalarKind::Int,
        exp_bits: 0,
        man_bits: 0,
        signed: true,
        storage_dtype: DType::I32,
    };

    /// 64-bit signed integer (`i64`).
    pub const I64: Self = Self {
        name: "i64",
        bits: 64,
        kind: ScalarKind::Int,
        exp_bits: 0,
        man_bits: 0,
        signed: true,
        storage_dtype: DType::I64,
    };

    /// 8-bit unsigned integer (`u8`).
    pub const U8: Self = Self {
        name: "u8",
        bits: 8,
        kind: ScalarKind::Uint,
        exp_bits: 0,
        man_bits: 0,
        signed: false,
        storage_dtype: DType::U8,
    };

    /// 8-bit FP8 E4M3FN (`e4m3`, 1 element per byte).
    pub const E4M3: Self = Self {
        name: "e4m3",
        bits: 8,
        kind: ScalarKind::Float,
        exp_bits: 4,
        man_bits: 3,
        signed: true,
        storage_dtype: DType::E4m3,
    };

    /// 8-bit FP8 E5M2 (`e5m2`, 1 element per byte).
    pub const E5M2: Self = Self {
        name: "e5m2",
        bits: 8,
        kind: ScalarKind::Float,
        exp_bits: 5,
        man_bits: 2,
        signed: true,
        storage_dtype: DType::E5m2,
    };

    /// 4-bit OCP/NVIDIA FP4 E2M1 (`e2m1`, 2 elements packed per `u8` byte: low nibble = even index, high nibble = odd index).
    pub const E2M1: Self = Self {
        name: "e2m1",
        bits: 4,
        kind: ScalarKind::Float,
        exp_bits: 2,
        man_bits: 1,
        signed: true,
        storage_dtype: DType::U8,
    };

    /// 8-bit unsigned exponent-only power-of-two scale (`ue8m0`, stored in a `u8` buffer).
    pub const UE8M0: Self = Self {
        name: "ue8m0",
        bits: 8,
        kind: ScalarKind::Float,
        exp_bits: 8,
        man_bits: 0,
        signed: false,
        storage_dtype: DType::U8,
    };

    /// All built-in scalar formats (matching Python `tilefish.dtypes.ALL_DTYPES`).
    pub const ALL: &'static [Self] = &[
        Self::BF16,
        Self::F16,
        Self::F32,
        Self::I32,
        Self::I64,
        Self::U8,
        Self::E4M3,
        Self::E5M2,
        Self::E2M1,
        Self::UE8M0,
    ];

    /// Convert a physical buffer [`DType`] to its [`ScalarFormat`] descriptor.
    pub const fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::Bf16 => Self::BF16,
            DType::F16 => Self::F16,
            DType::F32 => Self::F32,
            DType::I32 => Self::I32,
            DType::I64 => Self::I64,
            DType::U8 => Self::U8,
            DType::E4m3 => Self::E4M3,
            DType::E5m2 => Self::E5M2,
        }
    }

    /// Look up a built-in scalar format by canonical name (`"bf16"`, `"e4m3"`, `"e2m1"`, `"ue8m0"`, ...).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|f| f.name == name)
    }

    /// Number of logical elements packed into one storage byte (`2` for 4-bit formats like `e2m1`, `1` for `>= 8`-bit formats).
    pub const fn elems_per_byte(self) -> usize {
        if self.bits > 0 && self.bits < 8 { (8 / self.bits) as usize } else { 1 }
    }

    /// Storage bit width of one unit (`8` for sub-byte formats, `self.bits` otherwise).
    pub const fn storage_bits(self) -> u8 {
        if self.bits < 8 { 8 } else { self.bits }
    }

    /// Whether multiple elements are bit-packed into one byte (`bits < 8`).
    pub const fn is_sub_byte(self) -> bool {
        self.bits < 8
    }

    /// Physical [`DType`] of the underlying storage buffer.
    pub const fn storage_dtype(self) -> DType {
        self.storage_dtype
    }
}

impl From<DType> for ScalarFormat {
    fn from(dtype: DType) -> Self {
        Self::from_dtype(dtype)
    }
}

/// Complete compile-time / runtime contract of a block-scaled quantized tensor format.
///
/// Mirrors Python's `tilefish.BlockScaled(elem, scale, block, scale_layout=..., global_scale=...)` 1:1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockScaledFormat {
    /// Element representation (e.g. [`ScalarFormat::E4M3`], [`ScalarFormat::E2M1`], or a custom [`ScalarFormat`]).
    pub elem: ScalarFormat,
    /// Per-block scale factor representation (e.g. [`ScalarFormat::UE8M0`], [`ScalarFormat::E4M3`], [`ScalarFormat::BF16`]).
    pub scale: ScalarFormat,
    /// Number of consecutive elements along the last axis sharing one scale factor (`32` for MX, `16` for NVFP4).
    pub block: usize,
    /// Physical layout of the scale tensor ([`ScaleLayout::RowMajor`] or [`ScaleLayout::CublasLt128x4`]).
    pub scale_layout: ScaleLayout,
    /// Optional per-tensor global scale scalar format (`Some(ScalarFormat::F32)` for `NVFP4`).
    pub global_scale: Option<ScalarFormat>,
}

impl BlockScaledFormat {
    /// OCP Microscaling FP8 (`e4m3` elements, `ue8m0` scales, block=32, linear row-major scales).
    pub const MXFP8: Self = Self {
        elem: ScalarFormat::E4M3,
        scale: ScalarFormat::UE8M0,
        block: 32,
        scale_layout: ScaleLayout::RowMajor,
        global_scale: None,
    };

    /// OCP Microscaling FP4 (`e2m1` packed 2-per-byte elements, `ue8m0` scales, block=32, linear row-major scales).
    pub const MXFP4: Self = Self {
        elem: ScalarFormat::E2M1,
        scale: ScalarFormat::UE8M0,
        block: 32,
        scale_layout: ScaleLayout::RowMajor,
        global_scale: None,
    };

    /// NVIDIA Blackwell NVFP4 (`e2m1` packed 2-per-byte elements, `e4m3` block scales, block=16, `f32` global scale).
    pub const NVFP4: Self = Self {
        elem: ScalarFormat::E2M1,
        scale: ScalarFormat::E4M3,
        block: 16,
        scale_layout: ScaleLayout::RowMajor,
        global_scale: Some(ScalarFormat::F32),
    };

    /// Return the same format with a specific [`ScaleLayout`] contract.
    pub const fn with_layout(mut self, scale_layout: ScaleLayout) -> Self {
        self.scale_layout = scale_layout;
        self
    }

    /// Physical [`DType`] of the packed data buffer.
    pub const fn data_storage_dtype(self) -> DType {
        self.elem.storage_dtype
    }

    /// Physical [`DType`] of the scale buffer.
    pub const fn scale_storage_dtype(self) -> DType {
        self.scale.storage_dtype
    }

    /// Physical [`DType`] of the optional per-tensor global scale buffer (`Some(DType::F32)` for `NVFP4`).
    pub const fn global_scale_storage_dtype(self) -> Option<DType> {
        match self.global_scale {
            Some(gs) => Some(gs.storage_dtype),
            None => None,
        }
    }

    /// Whether this format carries a per-tensor global scale scalar.
    pub const fn has_global_scale(self) -> bool {
        self.global_scale.is_some()
    }

    /// Validate `logical_shape` and compute the concrete physical storage shape of the packed data buffer.
    pub fn data_storage_shape(self, logical_shape: &[usize]) -> Result<Vec<usize>> {
        self.check_logical_shape(logical_shape)?;
        let mut out = logical_shape.to_vec();
        let last = out.len() - 1;
        out[last] /= self.elem.elems_per_byte();
        Ok(out)
    }

    /// Validate `logical_shape` and compute the concrete physical storage shape of the scale buffer (linear or padded 128x4).
    pub fn scale_storage_shape(self, logical_shape: &[usize]) -> Result<Vec<usize>> {
        self.check_logical_shape(logical_shape)?;
        let last = logical_shape.len() - 1;
        let k_blocks = logical_shape[last] / self.block;
        match self.scale_layout {
            ScaleLayout::RowMajor => {
                let mut out = logical_shape.to_vec();
                out[last] = k_blocks;
                Ok(out)
            }
            ScaleLayout::CublasLt128x4 => {
                if self.scale.bits != 8 || self.scale.storage_dtype.size() != 1 {
                    return Err(Error::Launch(format!(
                        "cublaslt_128x4 scale layout requires an 8-bit 1-byte scale format, got '{}' ({} bits)",
                        self.scale.name, self.scale.bits
                    )));
                }
                if logical_shape.len() < 2 {
                    return Err(Error::Launch(format!(
                        "cublaslt_128x4 scale layout requires rank >= 2, got shape {logical_shape:?}"
                    )));
                }
                let rows = logical_shape[..last]
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| Error::Launch(format!("row count overflow for shape {logical_shape:?}")))?;
                let padded_rows = rows
                    .div_ceil(128)
                    .checked_mul(128)
                    .ok_or_else(|| Error::Launch(format!("padded row count overflow for shape {logical_shape:?}")))?;
                let padded_cols = k_blocks
                    .div_ceil(4)
                    .checked_mul(4)
                    .ok_or_else(|| Error::Launch(format!("padded k_blocks overflow for shape {logical_shape:?}")))?;
                Ok(vec![padded_rows, padded_cols])
            }
        }
    }

    /// Logical unpadded `(rows, k_blocks)` dimensions of the scale tensor for a rank >= 2 tensor.
    pub fn logical_scale_dims(self, logical_shape: &[usize]) -> Result<(usize, usize)> {
        self.check_logical_shape(logical_shape)?;
        if logical_shape.len() < 2 {
            return Err(Error::Launch(format!("block-scaled matrix requires rank >= 2, got {logical_shape:?}")));
        }
        let last = logical_shape.len() - 1;
        let rows = logical_shape[..last]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Launch(format!("row count overflow for shape {logical_shape:?}")))?;
        Ok((rows, logical_shape[last] / self.block))
    }

    fn check_logical_shape(self, logical_shape: &[usize]) -> Result<()> {
        if logical_shape.is_empty() {
            return Err(Error::Launch("block-scaled tensor cannot be a rank-0 scalar".to_owned()));
        }
        if self.elem.bits == 0 || (self.elem.bits < 8 && !8u8.is_multiple_of(self.elem.bits)) {
            return Err(Error::Launch(format!(
                "unsupported element bit width {} in ScalarFormat '{}'",
                self.elem.bits, self.elem.name
            )));
        }
        if self.scale.bits < 8 {
            return Err(Error::Launch(format!(
                "sub-byte scale format '{}' ({} bits) is not supported",
                self.scale.name, self.scale.bits
            )));
        }
        if self.block == 0 || !self.block.is_multiple_of(self.elem.elems_per_byte()) {
            return Err(Error::Launch(format!(
                "invalid block size {} for {} elems/byte",
                self.block,
                self.elem.elems_per_byte()
            )));
        }
        let k = *logical_shape.last().unwrap();
        if !k.is_multiple_of(self.block) {
            return Err(Error::Launch(format!(
                "block-scaled tensor last dimension {k} is not divisible by block size {}",
                self.block
            )));
        }
        Ok(())
    }
}

/// Paired read-only [`TensorArg`] handles for one block-scaled weight stored in a [`crate::WeightArena`].
#[derive(Debug)]
pub struct BlockScaledTensors<'a> {
    /// Packed element tensor (`e4m3`, `e5m2`, or `u8` for packed 4-bit `e2m1`).
    pub data: TensorArg<'a>,
    /// Block scale factor tensor (`u8` for `ue8m0`, `e4m3` for `NVFP4`, in its declared [`ScaleLayout`]).
    pub scale: TensorArg<'a>,
    /// Optional scalar `f32` global scale tensor (`Some` for `NVFP4`).
    pub global_scale: Option<TensorArg<'a>>,
}

/// Canonical buffer name of the block scale tensor associated with weight `name`.
pub fn scale_buffer_name(name: &str) -> String {
    format!("{name}__scale")
}

/// Canonical buffer name of the scalar `f32` global scale tensor associated with weight `name`.
pub fn global_scale_buffer_name(name: &str) -> String {
    format!("{name}__global_scale")
}

/// Swizzle a row-major `[rows, k_blocks]` 1-byte scale matrix into NVIDIA cuBLASLt's 128x4 tiled layout.
///
/// Exact inverse is [`unswizzle_scales_128x4`]; bit-identical to Python `tilefish.swizzle_scales_128x4`.
pub fn swizzle_scales_128x4(scales: &[u8], rows: usize, k_blocks: usize) -> Result<Vec<u8>> {
    if rows == 0 || k_blocks == 0 {
        return Err(Error::Launch(format!("swizzle_scales_128x4 requires positive dims, got ({rows}, {k_blocks})")));
    }
    let expected = rows.checked_mul(k_blocks).ok_or_else(|| Error::Launch("scale matrix size overflow".to_owned()))?;
    if scales.len() != expected {
        return Err(Error::Launch(format!("swizzle_scales_128x4 expected {expected} bytes, got {}", scales.len())));
    }
    let row_tiles = rows.div_ceil(128);
    let k_tiles = k_blocks.div_ceil(4);
    let total = row_tiles
        .checked_mul(k_tiles)
        .and_then(|t| t.checked_mul(512))
        .ok_or_else(|| Error::Launch("swizzled scale buffer size overflow".to_owned()))?;
    let mut out = vec![0u8; total];
    for r in 0..rows {
        let rt = r / 128;
        let r_in_tile = r % 128;
        let r_lane = r_in_tile % 32;
        let r_sub = r_in_tile / 32;
        let row_off = r * k_blocks;
        for c in 0..k_blocks {
            let kt = c / 4;
            let dst = (rt * k_tiles + kt) * 512 + r_lane * 16 + r_sub * 4 + (c % 4);
            out[dst] = scales[row_off + c];
        }
    }
    Ok(out)
}

/// Inverse of [`swizzle_scales_128x4`], recovering the unpadded row-major `[rows, k_blocks]` scale matrix.
pub fn unswizzle_scales_128x4(swizzled: &[u8], rows: usize, k_blocks: usize) -> Result<Vec<u8>> {
    if rows == 0 || k_blocks == 0 {
        return Err(Error::Launch(format!("unswizzle_scales_128x4 requires positive dims, got ({rows}, {k_blocks})")));
    }
    let row_tiles = rows.div_ceil(128);
    let k_tiles = k_blocks.div_ceil(4);
    let expected = row_tiles
        .checked_mul(k_tiles)
        .and_then(|t| t.checked_mul(512))
        .ok_or_else(|| Error::Launch("swizzled scale buffer size overflow".to_owned()))?;
    if swizzled.len() != expected {
        return Err(Error::Launch(format!("unswizzle_scales_128x4 expected {expected} bytes, got {}", swizzled.len())));
    }
    let mut out = vec![0u8; rows * k_blocks];
    for r in 0..rows {
        let rt = r / 128;
        let r_in_tile = r % 128;
        let r_lane = r_in_tile % 32;
        let r_sub = r_in_tile / 32;
        let row_off = r * k_blocks;
        for c in 0..k_blocks {
            let kt = c / 4;
            let src = (rt * k_tiles + kt) * 512 + r_lane * 16 + r_sub * 4 + (c % 4);
            out[row_off + c] = swizzled[src];
        }
    }
    Ok(out)
}

const E2M1_MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Encode one finite `f32` to its 4-bit OCP/NVFP4 E2M1 nibble (round-to-nearest-even, saturating at `+/-6.0`).
pub fn encode_e2m1_nibble(value: f32) -> u8 {
    if value.is_nan() {
        return 0;
    }
    let sign: u8 = if value.is_sign_negative() { 0x8 } else { 0 };
    let mag = value.abs();
    if mag >= 6.0 {
        return sign | 7;
    }
    let mut best_idx: u8 = 0;
    let mut best_dist = f32::INFINITY;
    for (idx, &ref_v) in E2M1_MAGS.iter().enumerate() {
        let dist = (mag - ref_v).abs();
        if dist < best_dist || (dist == best_dist && idx % 2 == 0) {
            best_dist = dist;
            best_idx = idx as u8;
        }
    }
    sign | best_idx
}

/// Decode one 4-bit E2M1 nibble (`0..=15`) back to `f32`.
pub fn decode_e2m1_nibble(code: u8) -> f32 {
    let mag = E2M1_MAGS[(code & 0x7) as usize];
    if mag == 0.0 {
        0.0
    } else if (code & 0x8) != 0 {
        -mag
    } else {
        mag
    }
}

/// Pack an even-length slice of `f32` values into packed E2M1 bytes (low nibble = even index, high nibble = odd index).
pub fn pack_e2m1(values: &[f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(2) {
        return Err(Error::Launch(format!("pack_e2m1 requires an even number of elements, got {}", values.len())));
    }
    let mut out = Vec::with_capacity(values.len() / 2);
    let (pairs, _) = values.as_chunks::<2>();
    for &[a, b] in pairs {
        let lo = encode_e2m1_nibble(a);
        let hi = encode_e2m1_nibble(b);
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

/// Unpack E2M1 bytes back into `f32` values (2 values per byte).
pub fn unpack_e2m1(packed: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(packed.len() * 2);
    for &b in packed {
        out.push(decode_e2m1_nibble(b & 0xF));
        out.push(decode_e2m1_nibble((b >> 4) & 0xF));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_storage_shapes_match_spec() {
        assert_eq!(BlockScaledFormat::MXFP8.data_storage_shape(&[64, 128]).unwrap(), vec![64, 128]);
        assert_eq!(BlockScaledFormat::MXFP8.scale_storage_shape(&[64, 128]).unwrap(), vec![64, 4]);
        assert_eq!(
            BlockScaledFormat::MXFP8.with_layout(ScaleLayout::CublasLt128x4).scale_storage_shape(&[64, 128]).unwrap(),
            vec![128, 4]
        );

        assert_eq!(BlockScaledFormat::MXFP4.data_storage_shape(&[64, 128]).unwrap(), vec![64, 64]);
        assert_eq!(BlockScaledFormat::MXFP4.data_storage_dtype(), DType::U8);

        assert_eq!(BlockScaledFormat::NVFP4.data_storage_shape(&[200, 144]).unwrap(), vec![200, 72]);
        assert_eq!(BlockScaledFormat::NVFP4.scale_storage_dtype(), DType::E4m3);
        assert_eq!(BlockScaledFormat::NVFP4.global_scale_storage_dtype(), Some(DType::F32));
        assert!(BlockScaledFormat::NVFP4.has_global_scale());
        assert!(!BlockScaledFormat::MXFP8.has_global_scale());
        assert_eq!(
            BlockScaledFormat::NVFP4.with_layout(ScaleLayout::CublasLt128x4).scale_storage_shape(&[200, 144]).unwrap(),
            vec![256, 12]
        );
        assert!(BlockScaledFormat::NVFP4.data_storage_shape(&[64, 10]).is_err());
    }

    #[test]
    fn scalar_format_unifies_dtype_and_supports_custom_formats() {
        for &fmt in ScalarFormat::ALL {
            assert_eq!(ScalarFormat::from_name(fmt.name), Some(fmt));
        }
        assert_eq!(DType::E4m3.format(), ScalarFormat::E4M3);
        assert_eq!(ScalarFormat::from(DType::Bf16), ScalarFormat::BF16);
        assert_eq!(ScalarFormat::E2M1.elems_per_byte(), 2);
        assert!(ScalarFormat::E2M1.is_sub_byte());
        assert!(!ScalarFormat::E4M3.is_sub_byte());

        // Custom INT4 + BF16 groupwise format works without modifying any enum.
        const INT4: ScalarFormat = ScalarFormat {
            name: "i4",
            bits: 4,
            kind: ScalarKind::Int,
            exp_bits: 0,
            man_bits: 0,
            signed: true,
            storage_dtype: DType::U8,
        };
        let int4_bf16 = BlockScaledFormat {
            elem: INT4,
            scale: ScalarFormat::BF16,
            block: 128,
            scale_layout: ScaleLayout::RowMajor,
            global_scale: None,
        };
        assert_eq!(int4_bf16.data_storage_shape(&[64, 256]).unwrap(), vec![64, 128]);
        assert_eq!(int4_bf16.scale_storage_shape(&[64, 256]).unwrap(), vec![64, 2]);
        assert_eq!(int4_bf16.scale_storage_dtype(), DType::Bf16);
        // 128x4 swizzle is strictly an 8-bit scale layout and refuses 16-bit bf16 scales.
        assert!(int4_bf16.with_layout(ScaleLayout::CublasLt128x4).scale_storage_shape(&[64, 256]).is_err());
    }

    #[test]
    fn swizzle_128x4_roundtrips_and_matches_exact_index_formula() {
        let rows = 135usize;
        let k_blocks = 6usize;
        let raw: Vec<u8> = (0..rows * k_blocks).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let swizzled = swizzle_scales_128x4(&raw, rows, k_blocks).unwrap();
        assert_eq!(swizzled.len(), 2 * 2 * 512);
        // Spot-check exact tile indices: (r=33, c=2) -> rt=0, kt=0, r_lane=1, r_sub=1, col=2 => 1*16 + 1*4 + 2 = 22
        assert_eq!(swizzled[22], raw[33 * k_blocks + 2]);
        let back = unswizzle_scales_128x4(&swizzled, rows, k_blocks).unwrap();
        assert_eq!(back, raw);
    }

    #[test]
    fn e2m1_pack_and_unpack_roundtrips_all_representable_values() {
        let vals = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0];
        let packed = pack_e2m1(&vals).unwrap();
        assert_eq!(packed.len(), 8);
        assert_eq!(unpack_e2m1(&packed), vals);
        // Tie-to-even check: 0.75 -> 1.0 (idx 2, even), 1.25 -> 1.0 (idx 2, even)
        assert_eq!(unpack_e2m1(&pack_e2m1(&[0.75, 1.25]).unwrap()), vec![1.0, 1.0]);
    }
}
