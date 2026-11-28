"""CPU tests for FP8 / MXFP8 / MXFP4 / NVFP4 block-scaled formats, layouts, and reference codecs."""

import math
import pytest

import tilefish
from tilefish import (
    BlockScaled,
    Dim,
    MXFP4,
    MXFP8,
    NVFP4,
    SCALE_LAYOUTS,
    Tensor,
    TilefishDeclarationError,
    TilefishTypeError,
    e2m1,
    e4m3,
    f32,
    u8,
    ue8m0,
    dequantize_block_scaled,
    pack_e2m1,
    quantize_block_scaled,
    swizzle_scales_128x4,
    unpack_e2m1,
    unswizzle_scales_128x4,
)


def test_presets_and_compile_time_scale_layout_contracts():
    assert SCALE_LAYOUTS == ("row_major", "cublaslt_128x4")
    assert MXFP8 == BlockScaled(e4m3, ue8m0, 32)
    assert MXFP4 == BlockScaled(e2m1, ue8m0, 32)
    assert NVFP4 == BlockScaled(e2m1, e4m3, 16, global_scale=f32)

    mx_swizzled = MXFP8.with_layout("cublaslt_128x4")
    assert mx_swizzled != MXFP8
    assert str(MXFP8) == "blockscaled(e4m3, ue8m0, 32)"
    assert str(mx_swizzled) == "blockscaled(e4m3, ue8m0, 32, layout=cublaslt_128x4)"

    # Compile-time type check refuses passing row_major scales to a cublaslt_128x4 operator!
    M = Dim("M", buckets=[64])

    @tilefish.extern(triton=lambda: None, grid=lambda M: (M,))
    def scaled_gemm(a: Tensor[M, 128, MXFP8.with_layout("cublaslt_128x4")], b: Tensor[256, 128, MXFP8.with_layout("cublaslt_128x4")]): ...

    with pytest.raises(TilefishTypeError, match="layout=cublaslt_128x4"):
        @tilefish.graph
        def bad_layout(a: Tensor[M, 128, MXFP8], b: Tensor[256, 128, MXFP8.with_layout("cublaslt_128x4")]):
            return scaled_gemm(a, b)

    with pytest.raises(TilefishDeclarationError, match="scale_layout"):
        MXFP8.with_layout("unknown_layout")


def test_storage_shapes_and_128x4_swizzle_matches_rust_vectors():
    assert MXFP8.data_storage_dtype == e4m3 and MXFP8.scale_storage_dtype == u8
    assert MXFP8.data_storage_shape((64, 128)) == (64, 128)
    assert MXFP8.scale_storage_shape((64, 128)) == (64, 4)
    assert MXFP8.with_layout("cublaslt_128x4").scale_storage_shape((64, 128)) == (128, 4)

    assert NVFP4.data_storage_dtype == u8 and NVFP4.scale_storage_dtype == e4m3
    assert NVFP4.data_storage_shape((200, 144)) == (200, 72)
    assert NVFP4.with_layout("cublaslt_128x4").scale_storage_shape((200, 144)) == (256, 12)

    # Exact cross-language vector matching crates/tilefish/src/quant.rs
    rows, k_blocks = 135, 6
    raw = bytes(((i * 37 + 11) % 251) for i in range(rows * k_blocks))
    swizzled = swizzle_scales_128x4(raw, rows, k_blocks)
    assert len(swizzled) == 2 * 2 * 512
    assert swizzled[22] == raw[33 * k_blocks + 2]
    assert unswizzle_scales_128x4(swizzled, rows, k_blocks) == raw


def test_e2m1_and_block_scaled_quantize_dequantize_roundtrip():
    vals = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0]
    packed = pack_e2m1(vals)
    assert len(packed) == 8
    assert unpack_e2m1(packed) == vals
    assert unpack_e2m1(pack_e2m1([0.75, 1.25])) == [1.0, 1.0]

    rows, cols = 4, 64
    src = [math.sin(i * 0.13) * 3.5 for i in range(rows * cols)]
    for fmt, max_err_bound in (
        (MXFP8, 0.35),
        (MXFP8.with_layout("cublaslt_128x4"), 0.35),
        (MXFP4, 0.85),
        (NVFP4, 0.65),
        (NVFP4.with_layout("cublaslt_128x4"), 0.65),
    ):
        qt = quantize_block_scaled(src, rows, cols, fmt)
        assert len(qt.data) == math.prod(fmt.data_storage_shape((rows, cols)))
        assert len(qt.scales) == math.prod(fmt.scale_storage_shape((rows, cols)))
        assert (qt.global_scale is not None) == (fmt.global_scale is not None)
        rec = dequantize_block_scaled(qt)
        max_err = max(abs(a - b) for a, b in zip(src, rec))
        assert max_err <= max_err_bound, f"{fmt}: max_err={max_err}"
