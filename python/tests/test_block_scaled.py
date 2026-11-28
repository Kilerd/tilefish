"""CPU tests for FP8 / MXFP8 / MXFP4 / NVFP4 block-scaled formats, compile-time scale layouts, and Rust-backed 128x4 swizzle."""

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
    TilefishRuntimeError,
    TilefishTypeError,
    e2m1,
    e4m3,
    f32,
    swizzle_scales_128x4,
    u8,
    ue8m0,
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

    # Compile-time type check refuses passing row_major scales to a cublaslt_128x4 operator.
    M = Dim("M", buckets=[64])

    @tilefish.extern(triton=lambda: None, grid=lambda M: (M,))
    def scaled_gemm(
        a: Tensor[M, 128, MXFP8.with_layout("cublaslt_128x4")],
        b: Tensor[256, 128, MXFP8.with_layout("cublaslt_128x4")],
    ): ...

    with pytest.raises(TilefishTypeError, match="layout=cublaslt_128x4"):
        @tilefish.graph
        def bad_layout(a: Tensor[M, 128, MXFP8], b: Tensor[256, 128, MXFP8.with_layout("cublaslt_128x4")]):
            return scaled_gemm(a, b)

    with pytest.raises(TilefishDeclarationError, match="scale_layout"):
        MXFP8.with_layout("unknown_layout")


def test_storage_shapes_and_native_128x4_swizzle():
    assert MXFP8.data_storage_dtype == e4m3 and MXFP8.scale_storage_dtype == u8
    assert MXFP8.data_storage_shape((64, 128)) == (64, 128)
    assert MXFP8.scale_storage_shape((64, 128)) == (64, 4)
    assert MXFP8.with_layout("cublaslt_128x4").scale_storage_shape((64, 128)) == (128, 4)

    assert NVFP4.data_storage_dtype == u8 and NVFP4.scale_storage_dtype == e4m3
    assert NVFP4.data_storage_shape((200, 144)) == (200, 72)
    assert NVFP4.with_layout("cublaslt_128x4").scale_storage_shape((200, 144)) == (256, 12)

    # Single-source-of-truth Rust swizzle via tilefish._native.
    rows, k_blocks = 135, 6
    raw = bytes(((i * 37 + 11) % 251) for i in range(rows * k_blocks))
    swizzled = swizzle_scales_128x4(raw, rows, k_blocks)
    assert len(swizzled) == 2 * 2 * 512
    assert swizzled[22] == raw[33 * k_blocks + 2]
    assert unswizzle_scales_128x4(swizzled, rows, k_blocks) == raw

    with pytest.raises(TilefishRuntimeError):
        swizzle_scales_128x4(b"short", rows, k_blocks)


def test_aot_compile_specs_expand_nvfp4_and_mxfp8_with_128x4_layout():
    M = Dim("M", buckets=[64, 200])
    nvfp4_lt = NVFP4.with_layout("cublaslt_128x4")

    # Dynamic-M extern: one binary serves all buckets with symbolic 128x4 scale shape.
    @tilefish.extern(triton="my_kernels:nvfp4_gemm", grid=lambda M: (tilefish.cdiv(M, 64),))
    def nvfp4_gemm_dyn(
        a: Tensor[M, 144, nvfp4_lt],
        b: Tensor[256, 144, nvfp4_lt],
        out: tilefish.Out[Tensor[M, 256, tilefish.bf16]],
        m_dim: tilefish.i32[M],
    ): ...

    (dyn_spec,) = tilefish.aot.compile_specs(nvfp4_gemm_dyn)
    assert [(a.index, a.name, a.kind, a.type) for a in dyn_spec.args] == [
        (0, "a", "pointer", "*u8"),
        (1, "a__scale", "pointer", "*fp8e4nv"),
        (2, "a__global_scale", "pointer", "*fp32"),
        (3, "b", "pointer", "*u8"),
        (4, "b__scale", "pointer", "*fp8e4nv"),
        (5, "b__global_scale", "pointer", "*fp32"),
        (6, "out", "pointer", "*bf16"),
        (7, "m_dim", "scalar", "i32"),
    ]
    assert dyn_spec.args[0].shape == ("M", "72")
    assert dyn_spec.args[1].shape == ("128*cdiv(M, 128)", "12")
    assert dyn_spec.args[2].shape == ("1",)
    assert dyn_spec.args[3].shape == ("256", "72")
    assert dyn_spec.args[4].shape == ("256", "12")

    # Bucket-specialized extern: folds exact per-bucket 128x4 padded scale shapes.
    @tilefish.extern(triton="my_kernels:nvfp4_gemm_b", grid=lambda M: (tilefish.cdiv(M, 64),))
    def nvfp4_gemm_bucketed(
        a: Tensor[M, 144, nvfp4_lt],
        b: Tensor[256, 144, nvfp4_lt],
        out: tilefish.Out[Tensor[M, 256, tilefish.bf16]],
        BM: tilefish.const[tilefish.i32] = M,
    ): ...

    s64, s200 = tilefish.aot.compile_specs(nvfp4_gemm_bucketed)
    assert s64.args[0].shape == ("64", "72")
    assert s64.args[1].shape == ("128", "12")
    assert s200.args[0].shape == ("200", "72")
    assert s200.args[1].shape == ("256", "12")
    assert s64.constants == {(7,): 64}
    assert s200.constants == {(7,): 200}


def test_plan_allocates_paired_block_scaled_weights_intermediates_and_reuses_arena():
    M = Dim("M", buckets=[64, 200])
    nvfp4_lt = NVFP4.with_layout("cublaslt_128x4")

    @tilefish.extern(triton="q:quant", grid=lambda M: (M,))
    def quant_nvfp4(x: Tensor[M, 256, tilefish.bf16], y: tilefish.Out[Tensor[M, 256, nvfp4_lt]]): ...

    @tilefish.extern(triton="q:gemm", grid=lambda M: (M,))
    def gemm_nvfp4(
        a: Tensor[M, 256, nvfp4_lt],
        w: Tensor[256, 256, nvfp4_lt],
        out: tilefish.Out[Tensor[M, 256, tilefish.bf16]],
    ): ...

    @tilefish.graph(inputs=("x",), weights=("w1", "w2"), outputs=("y",))
    def two_layer_nvfp4(
        x: Tensor[M, 256, tilefish.bf16],
        w1: Tensor[256, 256, nvfp4_lt],
        w2: Tensor[256, 256, nvfp4_lt],
    ) -> Tensor[M, 256, tilefish.bf16]:
        q1 = quant_nvfp4(x)
        h = gemm_nvfp4(q1, w1)
        q2 = quant_nvfp4(h)
        return gemm_nvfp4(q2, w2)

    p = tilefish.plan(two_layer_nvfp4)
    by_name = {b["name"]: b for b in p.buffers}

    # Weight buffers match Rust WeightArenaBuilder::push_block_scaled naming & shapes 1:1.
    assert p.weights == ["w1", "w1__scale", "w1__global_scale", "w2", "w2__scale", "w2__global_scale"]
    assert (by_name["w1"]["dtype"], by_name["w1"]["shape"]) == ("u8", [256, 128])
    assert (by_name["w1__scale"]["dtype"], by_name["w1__scale"]["shape"]) == ("e4m3", [256, 16])
    assert (by_name["w1__global_scale"]["dtype"], by_name["w1__global_scale"]["shape"]) == ("f32", [1])

    # Dynamic intermediates (q1 -> t0, h -> t1, q2 -> t2) get paired scale buffers & reuse arena memory!
    assert "t0" in by_name and "t0__scale" in by_name and "t0__global_scale" in by_name
    assert "t2" in by_name and "t2__scale" in by_name and "t2__global_scale" in by_name
    assert p.shape_of("t0", M=64) == (64, 128)
    assert p.shape_of("t0__scale", M=64) == (128, 16)
    assert p.shape_of("t0__scale", M=200) == (256, 16)
    assert p.shape_of("t0__global_scale", M=200) == (1,)
    assert p.arena_bytes_with_reuse < p.arena_bytes_without_reuse

    # Step bindings wire all 3 pointers for each NVFP4 operand cleanly.
    s0 = p.steps(M=64)[0]
    assert [(a["name"], a["binding"]) for a in s0["args"]] == [
        ("x", "x"),
        ("y", "t0"),
        ("y__scale", "t0__scale"),
        ("y__global_scale", "t0__global_scale"),
    ]
    s1 = p.steps(M=64)[1]
    assert [(a["name"], a["binding"]) for a in s1["args"]] == [
        ("a", "t0"),
        ("a__scale", "t0__scale"),
        ("a__global_scale", "t0__global_scale"),
        ("w", "w1"),
        ("w__scale", "w1__scale"),
        ("w__global_scale", "w1__global_scale"),
        ("out", "t1"),
    ]

    # Rust _native plan_digest validates the emitted tilefish.plan.v1 JSON document.
    from tilefish import _native

    doc = p.doc
    digest = doc.pop("plan_digest")
    assert _native.plan_digest(doc) == digest


def test_plan_returning_block_scaled_output_names_paired_outputs():
    M = Dim("M", buckets=[64])
    mx = MXFP8.with_layout("cublaslt_128x4")

    @tilefish.extern(triton="q:quant_mx", grid=lambda M: (M,))
    def quant_mx(x: Tensor[M, 128, tilefish.bf16], y: tilefish.Out[Tensor[M, 128, mx]]): ...

    @tilefish.graph(inputs=("x",), outputs=("q",))
    def only_quant(x: Tensor[M, 128, tilefish.bf16]) -> Tensor[M, 128, mx]:
        return quant_mx(x)

    p = tilefish.plan(only_quant)
    assert p.outputs == ["q", "q__scale"]
    assert p.shape_of("q", M=64) == (64, 128)
    assert p.shape_of("q__scale", M=64) == (128, 4)


def test_cublaslt_scaled_gemm_specs_validate_in_rust_and_plan_end_to_end():
    from tilefish._library import library_specs, validate_entry

    M = Dim("M", buckets=[64, 200])
    mx8 = MXFP8.with_layout("cublaslt_128x4")
    mx4 = MXFP4.with_layout("cublaslt_128x4")
    nv4 = BlockScaled(e2m1, e4m3, 16, scale_layout="cublaslt_128x4")

    # row_major scales are refused at declaration time for cublaslt.scaled_gemm.
    with pytest.raises(TilefishDeclarationError, match="cublaslt_128x4"):
        @tilefish.library("bad_row_major", acc=f32, impl="cublaslt.scaled_gemm")
        def bad_rm(a: Tensor[M, 128, MXFP8], b: Tensor[256, 128, MXFP8]) -> Tensor[M, 256, tilefish.bf16]: ...

    @tilefish.library("mm_mxfp8", acc=f32, impl="cublaslt.scaled_gemm")
    def mm_mxfp8(a: Tensor[M, 128, mx8], b: Tensor[256, 128, mx8]) -> Tensor[M, 256, tilefish.bf16]: ...

    @tilefish.library("mm_mxfp4", acc=f32, impl="cublaslt.scaled_gemm")
    def mm_mxfp4(a: Tensor[M, 128, mx4], b: Tensor[256, 128, mx4]) -> Tensor[M, 256, tilefish.bf16]: ...

    @tilefish.library("mm_nvfp4", acc=f32, impl="cublaslt.scaled_gemm")
    def mm_nvfp4(a: Tensor[M, 144, nv4], b: Tensor[256, 144, nv4]) -> Tensor[M, 256, tilefish.bf16]: ...

    @tilefish.library("mm_fp8", acc=f32, impl="cublaslt.scaled_gemm")
    def mm_fp8(
        a: Tensor[M, 128, e4m3],
        a__scale: Tensor[1, f32],
        b: Tensor[256, 128, e4m3],
        b__scale: Tensor[1, f32],
    ) -> Tensor[M, 256, tilefish.bf16]: ...

    dummy_algo = "00" * 64
    for op, want_mode, want_elem, want_scale_dt in (
        (mm_mxfp8, "vec32_ue8m0", "e4m3", "u8"),
        (mm_mxfp4, "vec32_ue8m0", "e2m1", "u8"),
        (mm_nvfp4, "vec16_ue4m3", "e2m1", "e4m3"),
        (mm_fp8, "scalar_32f", "e4m3", "f32"),
    ):
        specs = library_specs(op)
        assert len(specs) == 2
        for spec in specs:
            entry = spec.entry(sm_count=148)
            entry.update({"arch": "sm_103", "algo": dummy_algo, "cublaslt_version": 120804})
            assert entry["scale_mode"] == want_mode
            assert entry["dtypes"] == {
                "a": want_elem,
                "a__scale": want_scale_dt,
                "b": want_elem,
                "b__scale": want_scale_dt,
                "out": "bf16",
            }
            # Validate through Rust single-source-of-truth validator!
            validate_entry(entry, 0)

    # Full end-to-end @tilefish.graph: quant_mxfp8 -> cublaslt.scaled_gemm(MXFP8) -> LaunchPlan!
    @tilefish.extern(triton="q:quant_mx8", grid=lambda M: (M,))
    def quant_mx8(x: Tensor[M, 128, tilefish.bf16], y: tilefish.Out[Tensor[M, 128, mx8]]): ...

    @tilefish.graph(inputs=("x",), weights=("w",), outputs=("y",))
    def mxfp8_linear(x: Tensor[M, 128, tilefish.bf16], w: Tensor[256, 128, mx8]) -> Tensor[M, 256, tilefish.bf16]:
        xq = quant_mx8(x)
        return mm_mxfp8(xq, w)

    p = tilefish.plan(mxfp8_linear)
    assert p.weights == ["w", "w__scale"]
    s1 = p.steps(M=200)[1]
    assert s1["kind"] == "library"
    assert s1["entry"] == "mm_mxfp8.M200"
    assert [(a["name"], a["binding"]) for a in s1["args"]] == [
        ("a", "t0"),
        ("a__scale", "t0__scale"),
        ("b", "w"),
        ("b__scale", "w__scale"),
        ("out", "y"),
    ]
    assert "workspace" in s1
