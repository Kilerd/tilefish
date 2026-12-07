"""GPU end-to-end tests for `tilefish.runtime.prepare_op` (`OpRunner`).

Covers Triton externs, multi-bucket externs, `@tilefish.kernel`, prebuilt PTX externs with `given`
scalars, `InOut`/`MayAlias`, `Strided` views, precondition negative cases, CUDA graph capture, and
staleness detection.
"""

import importlib
import linecache
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("cuda.bindings.driver")

import gpu_kernels_p6 as kp6  # noqa: E402
import tilefish  # noqa: E402
from tilefish import (  # noqa: E402
    Dim,
    InOut,
    MayAlias,
    Out,
    StrideOf,
    Strided,
    Tensor,
    TilefishManifestError,
    TilefishPreconditionError,
    TilefishRuntimeError,
    TilefishTypeError,
    _native,
    bf16,
    const,
    f32,
    i32,
    runtime,
)

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("no CUDA device available", allow_module_level=True)


# -- test kernels --------------------------------------------------------------------------------------------

N_DYN = Dim("N", divisible_by=16)
M_BKT = Dim("M", buckets=[16, 32, 64])
D_FIX = Dim("D", 64)


@tilefish.kernel
def k_add_scale(x: Tensor[N_DYN, f32], y: Tensor[N_DYN, f32]) -> Tensor[N_DYN, f32]:
    return (x + y) * 2.0


@tilefish.extern(
    triton="op_runner_test_kernels:scale_kernel",
    grid=lambda M: (tilefish.cdiv(M * 64, 128),),
    by_bucket=lambda M: tilefish.config(num_warps=2 if M == 16 else 4),
)
def ext_multi_bucket(
    x: Tensor[M_BKT, D_FIX, f32],
    y: Out[Tensor[M_BKT, D_FIX, f32]],
    n: M_BKT * D_FIX,
    BLOCK: const = 128,
): ...


@tilefish.extern(
    triton="op_runner_test_kernels:scale_kernel",
    grid=lambda N: (tilefish.cdiv(N, 128),),
    num_warps=4,
)
def ext_may_alias(
    x: Tensor[N_DYN, f32],
    y: Out[Tensor[N_DYN, f32], MayAlias("x")],
    n: N_DYN,
    BLOCK: const = 128,
): ...


@tilefish.extern(
    triton="op_runner_test_kernels:add_inplace_kernel",
    grid=lambda N: (tilefish.cdiv(N, 128),),
    num_warps=4,
)
def ext_inout(
    x: InOut[Tensor[N_DYN, f32]],
    y: Tensor[N_DYN, f32],
    n: N_DYN,
    BLOCK: const = 128,
): ...


R_DIM = Dim("R")
C_DIM = Dim("C", divisible_by=16)


@tilefish.extern(
    triton="op_runner_test_kernels:strided_copy_kernel",
    grid=lambda R: (R,),
    num_warps=4,
)
def ext_strided(
    x: Strided[Tensor[R_DIM, C_DIM, f32]],
    y: Out[Tensor[R_DIM, C_DIM, f32]],
    sx0: StrideOf("x", 0),
    c: C_DIM,
    BLOCK: const = 64,
): ...


@pytest.fixture
def helper_mod(tmp_path, monkeypatch):
    src = """
import triton
import triton.language as tl

@triton.jit
def scale_kernel(x, y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x + offs, mask=m, other=0.0)
    tl.store(y + offs, v * 3.0, mask=m)

@triton.jit
def add_inplace_kernel(x, y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(x + offs, mask=m, other=0.0)
    b = tl.load(y + offs, mask=m, other=0.0)
    tl.store(x + offs, a + b, mask=m)

@triton.jit
def strided_copy_kernel(x, y, sx0, c, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < c
    v = tl.load(x + row * sx0 + offs, mask=m, other=0.0)
    tl.store(y + row * c + offs, v + 1.0, mask=m)
"""
    mod_dir = tmp_path / "op_runner_mods"
    mod_dir.mkdir(exist_ok=True)
    mod_file = mod_dir / "op_runner_test_kernels.py"
    mod_file.write_text(src)
    monkeypatch.syspath_prepend(str(mod_dir))
    sys.modules.pop("op_runner_test_kernels", None)
    importlib.invalidate_caches()
    linecache.clearcache()
    importlib.import_module("op_runner_test_kernels")
    yield mod_file
    sys.modules.pop("op_runner_test_kernels", None)


# -- tests ---------------------------------------------------------------------------------------------------


def test_owned_tensor_cuda_dtypes_and_views():
    for td, canonical, itemsize in (
        (torch.bfloat16, "bf16", 2),
        (torch.float16, "f16", 2),
        (torch.float32, "f32", 4),
        (torch.int32, "i32", 4),
        (torch.int64, "i64", 8),
        (torch.uint8, "u8", 1),
        (torch.float8_e4m3fn, "e4m3", 1),
        (torch.float8_e5m2, "e5m2", 1),
    ):
        t = torch.empty((4, 8), dtype=td, device="cuda")
        addr, nbytes, dev, dt, shape, strides, offset = _native._tensor_meta(t)
        assert (addr, nbytes, dev, dt, shape, strides, offset) == (
            int(t.data_ptr()),
            32 * itemsize,
            t.get_device(),
            canonical,
            [4, 8],
            None,
            0,
        )
    # 0D DevScalar on CUDA
    s0 = torch.tensor(5, dtype=torch.int32, device="cuda")
    assert _native._tensor_meta(s0)[3:] == ("i32", [], None, 0)
    # Slice with non-zero offset uses slow path
    base = torch.arange(16, dtype=torch.float32, device="cuda")
    sl = base[4:12]
    addr, nbytes, _, dt, shape, strides, offset = _native._tensor_meta(sl)
    assert (addr, nbytes, dt, shape, strides, offset) == (
        int(base.untyped_storage().data_ptr()),
        int(base.untyped_storage().nbytes()),
        "f32",
        [8],
        [1],
        4,
    )
    # Complex conjugated view's .imag is a real negated view
    z = torch.zeros(4, dtype=torch.complex64, device="cuda")
    with pytest.raises(TilefishTypeError, match="negated view"):
        _native._tensor_meta(z.conj().imag)


def test_prepare_op_kernel_and_multi_bucket_extern_match_replay(tmp_path, helper_mod):
    m_dir = tmp_path / "manifest"
    m = runtime.export([k_add_scale, ext_multi_bucket], m_dir)

    # @tilefish.kernel
    k_runner = runtime.prepare_op(k_add_scale, manifest=m_dir, pin=m.digest)
    x = torch.randn(128, dtype=torch.float32, device="cuda")
    y = torch.randn(128, dtype=torch.float32, device="cuda")
    ref = tilefish.run(k_add_scale, x, y, mode="replay", manifest=m_dir, pin=m.digest)
    out_alloc = k_runner(x, y)
    assert torch.equal(out_alloc, ref)
    out_pre = torch.empty_like(ref)
    ret = k_runner(x, y, outputs=out_pre)
    assert ret is out_pre and torch.equal(out_pre, ref)
    # Keyword args + explicit stream object and raw handle
    s = torch.cuda.Stream()
    out_kw = torch.empty_like(ref)
    k_runner(y=y, x=x, outputs=out_kw, stream=s)
    s.synchronize()
    assert torch.equal(out_kw, ref)
    out_raw = torch.empty_like(ref)
    k_runner(x, y, outputs=out_raw, stream=int(s.cuda_stream))
    s.synchronize()
    assert torch.equal(out_raw, ref)

    # Multi-bucket @tilefish.extern
    b_runner = runtime.prepare_op(ext_multi_bucket, manifest=m_dir, pin=m.digest)
    assert len(b_runner.buckets) == 3
    for rows in (16, 32, 64):
        inp = torch.randn((rows, 64), dtype=torch.float32, device="cuda")
        ref_b = tilefish.run(ext_multi_bucket, inp, mode="replay", manifest=m_dir, pin=m.digest)
        assert torch.equal(b_runner(inp), ref_b)
        out_b = torch.empty_like(ref_b)
        b_runner(inp, outputs=out_b)
        assert torch.equal(out_b, ref_b)

    # Bucket subset loading
    sub_runner = runtime.prepare_op(ext_multi_bucket, manifest=m_dir, pin=m.digest, buckets=[{"M": 32}])
    assert sub_runner.buckets == ({"M": 32},)
    inp32 = torch.randn((32, 64), dtype=torch.float32, device="cuda")
    assert torch.equal(sub_runner(inp32), inp32 * 3.0)
    with pytest.raises(TilefishPreconditionError) as exc:
        sub_runner(torch.randn((16, 64), dtype=torch.float32, device="cuda"))
    assert exc.value.kind == "bucket"


def test_prepare_op_inout_may_alias_strided_and_given_ptx(tmp_path, helper_mod):
    ops = [ext_may_alias, ext_inout, ext_strided, kp6.scale_add]
    m_dir = tmp_path / "manifest2"
    m = runtime.export(ops, m_dir)

    # MayAlias allows exact in-place aliasing, rejects partial overlap
    ma_runner = runtime.prepare_op(ext_may_alias, manifest=m_dir, pin=m.digest)
    buf = torch.randn(128, dtype=torch.float32, device="cuda")
    expected = buf * 3.0
    ma_runner(buf, outputs=buf)
    assert torch.equal(buf, expected)
    big = torch.randn(256, dtype=torch.float32, device="cuda")
    with pytest.raises(TilefishPreconditionError) as exc:
        ma_runner(big[:128], outputs=big[64:192])
    assert exc.value.kind == "alias"

    # InOut (0 results -> returns None)
    io_runner = runtime.prepare_op(ext_inout, manifest=m_dir, pin=m.digest)
    a = torch.randn(64, dtype=torch.float32, device="cuda")
    b = torch.randn(64, dtype=torch.float32, device="cuda")
    exp_ab = a + b
    assert io_runner(a, b) is None
    assert torch.equal(a, exp_ab)

    # Strided view (exercises OwnedTensor::from_py slow path with offset > 0 and non-contiguous strides)
    st_runner = runtime.prepare_op(ext_strided, manifest=m_dir, pin=m.digest)
    base = torch.randn((8, 64), dtype=torch.float32, device="cuda")
    view = base[1:5, :32]  # non-zero storage_offset and non-contiguous row stride
    ref_st = tilefish.run(ext_strided, view, mode="replay", manifest=m_dir, pin=m.digest)
    assert torch.equal(st_runner(view), ref_st)

    # Prebuilt PTX with `given` scalars (i32 and i64)
    g_runner = runtime.prepare_op(kp6.scale_add, manifest=m_dir, pin=m.digest)
    xf = torch.randn(256, dtype=torch.float32, device="cuda")
    ref_g = tilefish.run(kp6.scale_add, xf, k=3, c=-7, mode="replay", manifest=m_dir, pin=m.digest)
    assert torch.equal(g_runner(xf, k=3, c=-7), ref_g)
    out_g = torch.empty_like(ref_g)
    g_runner(xf, 3, -7, outputs=out_g)
    assert torch.equal(out_g, ref_g)


def test_prepare_op_precondition_and_memory_safety_errors(tmp_path, helper_mod):
    m_dir = tmp_path / "manifest3"
    m = runtime.export([ext_multi_bucket, k_add_scale], m_dir)
    runner = runtime.prepare_op(ext_multi_bucket, manifest=m_dir, pin=m.digest)

    # Wrong bucket
    with pytest.raises(TilefishPreconditionError) as exc:
        runner(torch.randn((24, 64), dtype=torch.float32, device="cuda"))
    assert exc.value.kind == "bucket"

    # Wrong dtype
    with pytest.raises(TilefishPreconditionError) as exc:
        runner(torch.randn((16, 64), dtype=torch.bfloat16, device="cuda"))
    assert exc.value.kind == "dtype"

    # Wrong rank
    with pytest.raises(TilefishPreconditionError) as exc:
        runner(torch.randn((16 * 64,), dtype=torch.float32, device="cuda"))
    assert exc.value.kind == "rank"

    # Unaligned pointer (offset by 1 float32 = 4 bytes)
    base = torch.randn(16 * 64 + 4, dtype=torch.float32, device="cuda")
    unaligned = base[1 : 1 + 16 * 64].view(16, 64)
    out = torch.empty((16, 64), dtype=torch.float32, device="cuda")
    with pytest.raises(TilefishPreconditionError) as exc:
        runner(unaligned, outputs=out)
    assert exc.value.kind == "pointer_alignment"

    # Non-contiguous when dense required
    nc = torch.randn((64, 16), dtype=torch.float32, device="cuda").t()
    with pytest.raises(TilefishPreconditionError) as exc:
        runner(nc, outputs=out)
    assert exc.value.kind == "contiguous"

    # Alias conflict (without MayAlias)
    x = torch.randn((16, 64), dtype=torch.float32, device="cuda")
    with pytest.raises(TilefishPreconditionError) as exc:
        runner(x, outputs=x)
    assert exc.value.kind == "alias"

    # Negated view refused
    with pytest.raises(TilefishTypeError, match="negated view"):
        runner(torch._neg_view(x), outputs=out)

    # Resized-to-0 storage refused
    freed = torch.empty((16, 64), dtype=torch.float32, device="cuda")
    freed.untyped_storage().resize_(0)
    with pytest.raises(TilefishTypeError, match="data pointer is 0"):
        runner(freed, outputs=out)

    # Wrong const value refused
    with pytest.raises(TilefishTypeError, match="constexpr"):
        runner(x, BLOCK=256, outputs=out)


def test_prepare_op_cuda_graph_capture(tmp_path, helper_mod):
    m_dir = tmp_path / "manifest_graph"
    m = runtime.export(ext_multi_bucket, m_dir)
    runner = runtime.prepare_op(ext_multi_bucket, manifest=m_dir, pin=m.digest)

    x = torch.randn((32, 64), dtype=torch.float32, device="cuda")
    out = torch.empty_like(x)
    # Warmup
    runner(x, outputs=out)
    torch.cuda.synchronize()
    out.zero_()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner(x, outputs=out)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, x * 3.0)


def test_prepare_op_detects_stale_source_on_prepare(tmp_path, helper_mod):
    m_dir = tmp_path / "manifest_stale"
    m = runtime.export(ext_multi_bucket, m_dir)
    # Modify kernel body and reload
    helper_mod.write_text(helper_mod.read_text().replace("v * 3.0", "v * 5.0"))
    sys.modules.pop("op_runner_test_kernels", None)
    importlib.invalidate_caches()
    linecache.clearcache()
    importlib.import_module("op_runner_test_kernels")

    with pytest.raises(TilefishManifestError, match="stale"):
        runtime.prepare_op(ext_multi_bucket, manifest=m_dir, pin=m.digest)
