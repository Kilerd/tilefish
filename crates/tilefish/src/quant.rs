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

/// Element encoding inside a [`BlockScaledFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantElem {
    /// 8-bit FP8 E4M3FN (`e4m3`, 1 element per byte).
    E4m3,
    /// 8-bit FP8 E5M2 (`e5m2`, 1 element per byte).
    E5m2,
    /// 4-bit OCP/NVIDIA FP4 E2M1 (`e2m1`, 2 elements packed per `u8` byte: low nibble = even index, high nibble = odd index).
    E2m1,
}

impl QuantElem {
    /// Number of elements packed into one storage byte (`2` for `E2m1`, `1` for `E4m3`/`E5m2`).
    pub const fn elems_per_byte(self) -> usize {
        match self {
            Self::E2m1 => 2,
            Self::E4m3 | Self::E5m2 => 1,
        }
    }

    /// Physical [`DType`] of the underlying storage buffer.
    pub const fn storage_dtype(self) -> DType {
        match self {
            Self::E4m3 => DType::E4m3,
            Self::E5m2 => DType::E5m2,
            Self::E2m1 => DType::U8,
        }
    }
}

/// Scale factor encoding inside a [`BlockScaledFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantScale {
    /// 8-bit unsigned exponent-only power-of-two scale (`ue8m0`, stored as `u8`).
    Ue8m0,
    /// 8-bit FP8 E4M3FN block scale (`e4m3`, used by Blackwell NVFP4).
    E4m3,
}

impl QuantScale {
    /// Physical [`DType`] of the underlying scale buffer.
    pub const fn storage_dtype(self) -> DType {
        match self {
            Self::Ue8m0 => DType::U8,
            Self::E4m3 => DType::E4m3,
        }
    }
}

/// Complete compile-time / runtime contract of a block-scaled quantized tensor format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockScaledFormat {
    /// Element representation (`e4m3`, `e5m2`, or packed 4-bit `e2m1`).
    pub elem: QuantElem,
    /// Per-block scale factor representation (`ue8m0` or `e4m3`).
    pub scale: QuantScale,
    /// Number of consecutive elements along the last axis sharing one scale factor (`32` for MX, `16` for NVFP4).
    pub block: usize,
    /// Physical layout of the scale tensor (`RowMajor` or `CublasLt128x4`).
    pub scale_layout: ScaleLayout,
    /// Whether the format carries an additional scalar `f32` per-tensor global scale (true for `NVFP4`).
    pub has_global_scale: bool,
}

impl BlockScaledFormat {
    /// OCP Microscaling FP8 (`e4m3` elements, `ue8m0` scales, block=32, linear row-major scales).
    pub const MXFP8: Self = Self {
        elem: QuantElem::E4m3,
        scale: QuantScale::Ue8m0,
        block: 32,
        scale_layout: ScaleLayout::RowMajor,
        has_global_scale: false,
    };

    /// OCP Microscaling FP4 (`e2m1` packed 2-per-byte elements, `ue8m0` scales, block=32, linear row-major scales).
    pub const MXFP4: Self = Self {
        elem: QuantElem::E2m1,
        scale: QuantScale::Ue8m0,
        block: 32,
        scale_layout: ScaleLayout::RowMajor,
        has_global_scale: false,
    };

    /// NVIDIA Blackwell NVFP4 (`e2m1` packed 2-per-byte elements, `e4m3` block scales, block=16, `f32` global scale).
    pub const NVFP4: Self = Self {
        elem: QuantElem::E2m1,
        scale: QuantScale::E4m3,
        block: 16,
        scale_layout: ScaleLayout::RowMajor,
        has_global_scale: true,
    };

    /// Return the same format with a specific [`ScaleLayout`] contract.
    pub const fn with_layout(mut self, scale_layout: ScaleLayout) -> Self {
        self.scale_layout = scale_layout;
        self
    }

    /// Physical [`DType`] of the packed data buffer.
    pub const fn data_storage_dtype(self) -> DType {
        self.elem.storage_dtype()
    }

    /// Physical [`DType`] of the scale buffer.
    pub const fn scale_storage_dtype(self) -> DType {
        self.scale.storage_dtype()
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
                if logical_shape.len() < 2 {
                    return Err(Error::Launch(format!(
                        "cublaslt_128x4 scale layout requires rank >= 2, got shape {logical_shape:?}"
                    )));
                }
                let rows = logical_shape[..last]
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| Error::Launch(format!("row count overflow for shape {logical_shape:?}")))?;
                let padded_rows = rows.div_ceil(128).checked_mul(128).ok_or_else(|| {
                    Error::Launch(format!("padded row count overflow for shape {logical_shape:?}"))
                })?;
                let padded_cols = k_blocks.div_ceil(4).checked_mul(4).ok_or_else(|| {
                    Error::Launch(format!("padded k_blocks overflow for shape {logical_shape:?}"))
                })?;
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
        assert_eq!(
            BlockScaledFormat::NVFP4.with_layout(ScaleLayout::CublasLt128x4).scale_storage_shape(&[200, 144]).unwrap(),
            vec![256, 12]
        );
        assert!(BlockScaledFormat::NVFP4.data_storage_shape(&[64, 10]).is_err());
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
