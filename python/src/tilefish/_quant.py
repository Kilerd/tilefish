"""Pure-Python reference codecs and layout transforms for FP8 / MXFP8 / MXFP4 / NVFP4 (:mod:`tilefish._quant`).

All functions here are zero-dependency (no torch or Triton required) and bit-exact with the Rust implementation in
``crates/tilefish/src/quant.rs``:

* **FP4 E2M1 nibble packing** (:func:`pack_e2m1`, :func:`unpack_e2m1`): two 4-bit E2M1 values per byte (low nibble = even index, high
  nibble = odd index), following OCP MX / NVIDIA NVFP4 convention.
* **cuBLASLt 128x4 block-scale swizzle** (:func:`swizzle_scales_128x4`, :func:`unswizzle_scales_128x4`): packs a row-major
  ``[rows, k_blocks]`` scale matrix into NVIDIA cuBLASLt's 128x4 tiled layout (``(row // 128, col // 4, row % 32, (row % 128) // 32, col % 4)``),
  zero-padding partial tiles to multiples of ``(128, 4)``.
* **Block-scaled reference quantization / dequantization** (:func:`quantize_block_scaled`, :func:`dequantize_block_scaled`) for
  :data:`~tilefish.dtypes.MXFP8`, :data:`~tilefish.dtypes.MXFP4`, and :data:`~tilefish.dtypes.NVFP4`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .dtypes import BlockScaled, e2m1, e4m3, ue8m0
from .errors import TilefishTypeError

# IEEE/OCP FP4 E2M1 representable magnitudes (index = 3-bit unsigned code 0..7; bit 3 is sign).
_E2M1_MAGS: "tuple[float, ...]" = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0


def encode_e2m1_nibble(value: float) -> int:
    """Round a finite float to the nearest 4-bit OCP E2M1 code (round-to-nearest-even, saturating at +/-6.0)."""
    sign = 1 if math.copysign(1.0, value) < 0 else 0
    mag = abs(value)
    if math.isnan(mag):
        return 0
    if mag >= _E2M1_MAX:
        return (sign << 3) | 7
    best_idx = 0
    best_dist = float("inf")
    for idx, ref in enumerate(_E2M1_MAGS):
        dist = abs(mag - ref)
        if dist < best_dist or (dist == best_dist and (idx % 2 == 0)):
            best_dist = dist
            best_idx = idx
    return (sign << 3) | best_idx


def decode_e2m1_nibble(code: int) -> float:
    """Decode one 4-bit E2M1 code (0..15) to Python float."""
    sign = -1.0 if (code & 0x8) else 1.0
    mag = _E2M1_MAGS[code & 0x7]
    return sign * mag if mag != 0.0 else 0.0


def pack_e2m1(values: "Sequence[float]") -> bytes:
    """Pack an even-length sequence of floats into E2M1 bytes (low nibble = even index, high nibble = odd index)."""
    n = len(values)
    if n % 2 != 0:
        raise TilefishTypeError(f"pack_e2m1 requires an even number of elements, got {n}")
    out = bytearray(n // 2)
    for i in range(0, n, 2):
        lo = encode_e2m1_nibble(float(values[i]))
        hi = encode_e2m1_nibble(float(values[i + 1]))
        out[i // 2] = (hi << 4) | lo
    return bytes(out)


def unpack_e2m1(packed: "bytes | bytearray | memoryview") -> "list[float]":
    """Unpack E2M1 bytes back to floats (2 floats per byte)."""
    out: "list[float]" = []
    for b in packed:
        out.append(decode_e2m1_nibble(b & 0xF))
        out.append(decode_e2m1_nibble((b >> 4) & 0xF))
    return out


def encode_ue8m0(scale: float) -> int:
    """Encode a positive scale factor as 8-bit unsigned power-of-two UE8M0 (biased exponent, bias=127)."""
    if scale <= 0.0 or not math.isfinite(scale):
        return 0
    exp = math.ceil(math.log2(scale))
    biased = max(0, min(254, exp + 127))
    return biased


def decode_ue8m0(code: int) -> float:
    """Decode an 8-bit UE8M0 exponent code (0..254) to ``2 ** (code - 127)`` (255 = NaN -> 0.0)."""
    if code >= 255:
        return 0.0
    return math.ldexp(1.0, int(code) - 127)


def encode_e4m3(value: float) -> int:
    """Round a float to 8-bit FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, no inf, 0x7f/0xff = NaN)."""
    if math.isnan(value):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, value) < 0 else 0
    mag = abs(value)
    if mag == 0.0:
        return sign
    if mag >= _E4M3_MAX:
        return sign | 0x7E
    # Exhaustive nearest-even over the 126 non-NaN positive E4M3FN values (fast & bit-exact).
    best_code = 0
    best_dist = float("inf")
    for code in range(0x7F):
        ref = decode_e4m3(code)
        dist = abs(mag - ref)
        if dist < best_dist or (dist == best_dist and (code & 1) == 0):
            best_dist = dist
            best_code = code
    return sign | best_code


def decode_e4m3(code: int) -> float:
    """Decode one 8-bit FP8 E4M3FN byte to float."""
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0xF
    man = code & 0x7
    if exp == 0xF and man == 0x7:
        return float("nan")
    if exp == 0:
        return sign * math.ldexp(man / 8.0, -6)
    return sign * math.ldexp(1.0 + man / 8.0, exp - 7)


def swizzle_scales_128x4(scales: "bytes | bytearray | memoryview", rows: int, k_blocks: int) -> bytes:
    """Swizzle a row-major ``[rows, k_blocks]`` 1-byte scale matrix into NVIDIA cuBLASLt's 128x4 tiled layout.

    Each 128x4 tile covers 128 rows and 4 K-blocks (512 bytes) ordered as ``[32_lane_rows, 4_sub_blocks_of_32, 4_k_cols]``:
    ``dst_idx = ((r // 128) * k_tiles + (c // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)``.
    Out-of-bounds padded entries are zeroed.
    """
    if rows < 1 or k_blocks < 1:
        raise TilefishTypeError(f"swizzle_scales_128x4 requires positive dims, got ({rows}, {k_blocks})")
    if len(scales) != rows * k_blocks:
        raise TilefishTypeError(f"swizzle_scales_128x4 expected {rows * k_blocks} scale bytes, got {len(scales)}")
    row_tiles = (rows + 127) // 128
    k_tiles = (k_blocks + 3) // 4
    out = bytearray(row_tiles * k_tiles * 512)
    for r in range(rows):
        rt = r // 128
        r_in_tile = r % 128
        r_lane = r_in_tile % 32
        r_sub = r_in_tile // 32
        row_off = r * k_blocks
        for c in range(k_blocks):
            kt = c // 4
            dst = (rt * k_tiles + kt) * 512 + r_lane * 16 + r_sub * 4 + (c % 4)
            out[dst] = scales[row_off + c]
    return bytes(out)


def unswizzle_scales_128x4(swizzled: "bytes | bytearray | memoryview", rows: int, k_blocks: int) -> bytes:
    """Inverse of :func:`swizzle_scales_128x4`, recovering the unpadded row-major ``[rows, k_blocks]`` scale bytes."""
    if rows < 1 or k_blocks < 1:
        raise TilefishTypeError(f"unswizzle_scales_128x4 requires positive dims, got ({rows}, {k_blocks})")
    row_tiles = (rows + 127) // 128
    k_tiles = (k_blocks + 3) // 4
    expected = row_tiles * k_tiles * 512
    if len(swizzled) != expected:
        raise TilefishTypeError(f"unswizzle_scales_128x4 expected {expected} swizzled bytes, got {len(swizzled)}")
    out = bytearray(rows * k_blocks)
    for r in range(rows):
        rt = r // 128
        r_in_tile = r % 128
        r_lane = r_in_tile % 32
        r_sub = r_in_tile // 32
        row_off = r * k_blocks
        for c in range(k_blocks):
            kt = c // 4
            src = (rt * k_tiles + kt) * 512 + r_lane * 16 + r_sub * 4 + (c % 4)
            out[row_off + c] = swizzled[src]
    return bytes(out)


@dataclass(frozen=True)
class QuantizedTensor:
    """Host-side quantized representation of a 2-D ``[rows, cols]`` matrix in a :class:`BlockScaled` format."""

    fmt: BlockScaled
    shape: "tuple[int, int]"
    data: bytes
    scales: bytes
    global_scale: "float | None" = None


def quantize_block_scaled(values: "Sequence[float]", rows: int, cols: int, fmt: BlockScaled) -> QuantizedTensor:
    """Reference block-scaled quantizer for 2-D ``[rows, cols]`` data in MXFP8, MXFP4, or NVFP4."""
    if len(values) != rows * cols:
        raise TilefishTypeError(f"quantize_block_scaled expected {rows * cols} floats, got {len(values)}")
    if cols % fmt.block != 0:
        raise TilefishTypeError(f"{fmt!r}: cols={cols} must be divisible by block={fmt.block}")
    k_blocks = cols // fmt.block

    # Global per-tensor scale (NVFP4: maps tensor amax into E4M3_MAX * E2M1_MAX range)
    global_scale: "float | None" = None
    inv_global = 1.0
    if fmt.global_scale is not None:
        amax_all = max((abs(float(v)) for v in values), default=0.0)
        global_scale = amax_all / (_E4M3_MAX * _E2M1_MAX) if amax_all > 0 else 1.0
        inv_global = 1.0 / global_scale if global_scale > 0 else 1.0

    elem_max = _E2M1_MAX if fmt.elem == e2m1 else _E4M3_MAX
    raw_scales = bytearray(rows * k_blocks)
    scaled_vals: "list[float]" = []

    for r in range(rows):
        row_off = r * cols
        for kb in range(k_blocks):
            blk = [float(values[row_off + kb * fmt.block + j]) * inv_global for j in range(fmt.block)]
            amax = max((abs(v) for v in blk), default=0.0)
            raw_s = amax / elem_max if amax > 0 else 1.0
            if fmt.scale == ue8m0:
                s_code = encode_ue8m0(raw_s)
                s_val = decode_ue8m0(s_code)
            elif fmt.scale == e4m3:
                s_code = encode_e4m3(raw_s)
                s_val = decode_e4m3(s_code)
            else:
                raise TilefishTypeError(f"unsupported scale dtype {fmt.scale} in reference quantizer")
            raw_scales[r * k_blocks + kb] = s_code
            inv_s = (1.0 / s_val) if s_val > 0 else 0.0
            scaled_vals.extend(v * inv_s for v in blk)

    if fmt.elem == e2m1:
        data_bytes = pack_e2m1(scaled_vals)
    elif fmt.elem == e4m3:
        data_bytes = bytes(encode_e4m3(v) for v in scaled_vals)
    else:
        raise TilefishTypeError(f"unsupported element dtype {fmt.elem} in reference quantizer")

    scales_bytes = (
        swizzle_scales_128x4(raw_scales, rows, k_blocks) if fmt.scale_layout == "cublaslt_128x4" else bytes(raw_scales)
    )
    return QuantizedTensor(fmt=fmt, shape=(rows, cols), data=data_bytes, scales=scales_bytes, global_scale=global_scale)


def dequantize_block_scaled(qt: QuantizedTensor) -> "list[float]":
    """Reference dequantizer inverting :func:`quantize_block_scaled` back to ``[rows * cols]`` floats."""
    rows, cols = qt.shape
    fmt = qt.fmt
    k_blocks = cols // fmt.block
    raw_scales = (
        unswizzle_scales_128x4(qt.scales, rows, k_blocks) if fmt.scale_layout == "cublaslt_128x4" else qt.scales
    )
    if fmt.elem == e2m1:
        elems = unpack_e2m1(qt.data)
    elif fmt.elem == e4m3:
        elems = [decode_e4m3(b) for b in qt.data]
    else:
        raise TilefishTypeError(f"unsupported element dtype {fmt.elem} in reference dequantizer")
    g_scale = qt.global_scale if qt.global_scale is not None else 1.0
    out: "list[float]" = []
    for r in range(rows):
        for kb in range(k_blocks):
            s_code = raw_scales[r * k_blocks + kb]
            s_val = decode_ue8m0(s_code) if fmt.scale == ue8m0 else decode_e4m3(s_code)
            base = r * cols + kb * fmt.block
            for j in range(fmt.block):
                out.append(elems[base + j] * s_val * g_scale)
    return out


__all__ = [
    "QuantizedTensor",
    "decode_e2m1_nibble",
    "decode_e4m3",
    "decode_ue8m0",
    "dequantize_block_scaled",
    "encode_e2m1_nibble",
    "encode_e4m3",
    "encode_ue8m0",
    "pack_e2m1",
    "quantize_block_scaled",
    "swizzle_scales_128x4",
    "unpack_e2m1",
    "unswizzle_scales_128x4",
]
