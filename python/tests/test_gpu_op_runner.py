"""GPU end-to-end tests for `tilefish.runtime.prepare_op` (`OpRunner`).

Covers Triton externs, multi-bucket externs, `@tilefish.kernel`, prebuilt PTX externs with `given`
scalars, `InOut`/`MayAlias`, `Strided` views, precondition negative cases, CUDA graph capture, and
staleness detection.
"""

import importlib
import linecache
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("cuda.bindings.driver")

import gpu_kernels_p6 as kp6  # noqa: E402
import launch_kernels as lk  # noqa: E402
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


def test_prepare_op_refuses_shrunk_non_zero_storage_without_overwriting_neighbors(tmp_path, helper_mod):
    """Shrunk non-zero storage must be refused as both output and input without corrupting neighbor tensors."""
    m_dir = tmp_path / "manifest_shrink"
    m = runtime.export([ext_multi_bucket, ext_strided], m_dir)
    runner = runtime.prepare_op(ext_multi_bucket, manifest=m_dir, pin=m.digest)
    strided_runner = runtime.prepare_op(ext_strided, manifest=m_dir, pin=m.digest)

    x = torch.randn((16, 64), dtype=torch.float32, device="cuda")
    victims_before = [torch.full((128,), 7.0, dtype=torch.float32, device="cuda") for _ in range(32)]
    shrunk_out = torch.empty((16, 64), dtype=torch.float32, device="cuda")
    shrunk_out.untyped_storage().resize_(16)
    victims_after = [torch.full((128,), 7.0, dtype=torch.float32, device="cuda") for _ in range(32)]
    torch.cuda.synchronize()

    # Fast path: contiguous offset-0 shrunk output must be refused with 0 neighbor corruption.
    with pytest.raises(TilefishTypeError, match=r"reaches 4096 bytes into its storage.*holds 16 bytes"):
        runner(x, outputs=shrunk_out)
    torch.cuda.synchronize()
    assert all(bool(torch.equal(v, torch.full_like(v, 7.0))) for v in victims_before + victims_after)

    # Fast path: contiguous offset-0 shrunk input must also be refused.
    valid_out = torch.full((16, 64), 5.0, dtype=torch.float32, device="cuda")
    shrunk_in = torch.empty((16, 64), dtype=torch.float32, device="cuda")
    shrunk_in.untyped_storage().resize_(16)
    with pytest.raises(TilefishTypeError, match=r"reaches 4096 bytes into its storage.*holds 16 bytes"):
        runner(shrunk_in, outputs=valid_out)
    torch.cuda.synchronize()
    assert bool(torch.equal(valid_out, torch.full_like(valid_out, 5.0)))

    # Slow path: strided/offset view whose storage was shrunk must also be refused.
    base = torch.randn((8, 64), dtype=torch.float32, device="cuda")
    view = base[1:5, :32]
    base.untyped_storage().resize_(64)
    with pytest.raises(TilefishTypeError, match=r"reaches .* bytes into its storage.*holds 64 bytes"):
        strided_runner(view)


def test_prepare_op_stream_allocates_outputs_and_scratch_on_target_stream(tmp_path, helper_mod):
    """`runner(x, stream=s)` with `outputs=None` allocates on `s` so freeing `y` cannot corrupt default-stream allocations."""
    m_dir = tmp_path / "manifest_stream"
    m = runtime.export([ext_may_alias, lk.desc_scale], m_dir)
    runner = runtime.prepare_op(ext_may_alias, manifest=m_dir, pin=m.digest)
    scratch_runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    n = 1 << 20
    x = torch.ones(n, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    s = torch.cuda.Stream()

    for pass_raw in (False, True):
        for _ in range(5):
            with torch.cuda.stream(s):
                torch.cuda._sleep(300_000_000)
            y = runner(x, stream=int(s.cuda_stream) if pass_raw else s)
            del y
            z = torch.zeros(n, dtype=torch.float32, device="cuda")
            torch.cuda.synchronize()
            assert int((z != 0).sum()) == 0, f"allocator reused output block on wrong stream (raw={pass_raw})"

    # Global-scratch path with explicit stream= also matches reference and stays clean.
    xs = torch.randn((100, 64), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    ys = scratch_runner(xs, stream=s)
    s.synchronize()
    assert torch.equal(ys, xs * 2.0)


@pytest.mark.parametrize("mode", ["A", "B", "C"])
def test_prepare_op_and_run_shared_scratch_cross_stream_lifetime(tmp_path, mode):
    """Shared `kernel_scratch` must defer reuse across default-stream and `stream=` launches in both OpRunner and `run`."""
    import numpy as np
    from cuda.bindings import driver as drv

    from tilefish import _native_runtime

    m_dir = tmp_path / f"manifest_scratch_{mode}"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)
    s = torch.cuda.Stream()
    x_med = torch.randn((1000, 64), dtype=torch.float32, device="cuda")
    x_big = torch.randn((4000, 64), dtype=torch.float32, device="cuda")

    if mode == "C":
        tilefish.run(lk.desc_scale, torch.randn((100, 64), dtype=torch.float32, device="cuda"), mode="replay", manifest=m_dir, pin=m.digest)
    torch.cuda.synchronize()

    if mode == "A":
        runner(x_med)
        torch.cuda.synchronize()
        alloc_stream = torch.cuda.current_stream()
    else:
        runner(x_med, stream=s)
        s.synchronize()
        alloc_stream = s

    ws = _native_runtime._workspaces[(0, "kernel_scratch")]
    wptr, wn = ws.data_ptr(), ws.numel()
    del ws

    if mode == "A":
        with torch.cuda.stream(s):
            torch.cuda._sleep(800_000_000)
        y = runner(x_med, stream=s)
        runner(x_big)
    else:
        torch.cuda._sleep(800_000_000)
        if mode == "B":
            y = runner(x_med)
        else:
            y = tilefish.run(lk.desc_scale, x_med, mode="replay", manifest=m_dir, pin=m.digest)
        runner(x_big, stream=s)

    alloc_stream.synchronize()
    held = []
    v = None
    with torch.cuda.stream(alloc_stream):
        for _ in range(64):
            t = torch.empty(64 << 10, dtype=torch.uint8, device="cuda")
            held.append(t)
            if t.data_ptr() <= wptr and wptr + wn <= t.data_ptr() + t.numel():
                v = t[wptr - t.data_ptr() : wptr - t.data_ptr() + wn]
                break
    if v is None:
        v = held[-1][:wn]

    err, h = drv.cuStreamCreate(drv.CUstream_flags.CU_STREAM_NON_BLOCKING.value)
    assert err == drv.CUresult.CUDA_SUCCESS
    try:
        (e1,) = drv.cuMemsetD8Async(v.data_ptr(), 0x5A, wn, h)
        (e2,) = drv.cuStreamSynchronize(h)
        host = np.empty(wn, dtype=np.uint8)
        (e3,) = drv.cuMemcpyDtoHAsync(host.ctypes.data, v.data_ptr(), wn, h)
        (e4,) = drv.cuStreamSynchronize(h)
        assert all(e == drv.CUresult.CUDA_SUCCESS for e in (e1, e2, e3, e4))
        assert bool((host == 0x5A).all())

        torch.cuda.synchronize()
        host2 = np.empty(wn, dtype=np.uint8)
        (e5,) = drv.cuMemcpyDtoH(host2.ctypes.data, v.data_ptr(), wn)
        assert e5 == drv.CUresult.CUDA_SUCCESS
    finally:
        drv.cuStreamDestroy(h)

    assert v.data_ptr() != wptr, f"mode {mode}: allocator reused old workspace while another stream was still using it"
    assert int((host2 != 0x5A).sum()) == 0, f"mode {mode}: new tensor bytes were overwritten by queued scratch user"
    assert torch.equal(y, x_med * 2.0)


def test_prepare_op_scratch_growth_on_target_stream_does_not_reuse_busy_current_stream_block(tmp_path):
    """Allocating/growing scratch for `runner(..., stream=s2)` must not steal a freed-but-in-flight block from current stream `s1`."""
    from tilefish import _native_runtime

    m_dir = tmp_path / "manifest_scratch_d"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    x_med = torch.randn((1000, 64), dtype=torch.float32, device="cuda")
    y_pre = torch.empty_like(x_med)

    # Warm both streams so neither launch triggers a synchronizing cudaMalloc, then drop cached scratch.
    runner(x_med, outputs=y_pre, stream=s2)
    s2.synchronize()
    _native_runtime._workspaces.clear()
    _native_runtime._workspace_streams.clear()

    with torch.cuda.stream(s1):
        tmp = torch.ones(1024, dtype=torch.float32, device="cuda")  # 4096 bytes, matching x_med scratch block size
        out0 = torch.empty_like(tmp)
        torch.mul(tmp, 2.0, out=out0)
        s1.synchronize()
        tptr = tmp.data_ptr()

        torch.cuda._sleep(800_000_000)
        ev1 = torch.cuda.Event()
        ev1.record(s1)
        torch.mul(tmp, 2.0, out=out0)
        del tmp

        # Launching on idle non-blocking stream `s2` must allocate `kernel_scratch` on `s2` (never stealing `tmp`'s block).
        runner(x_med, outputs=y_pre, stream=s2)

    wptr = _native_runtime._workspaces[(0, "kernel_scratch")].data_ptr()
    s2.synchronize()
    assert not ev1.query(), "current stream s1 finished before s2 completed; sleep was too short to test the race"
    torch.cuda.synchronize()
    assert wptr != tptr, "scratch allocation on stream=s2 reused an in-flight block from current stream s1"
    assert torch.equal(out0, torch.full_like(out0, 2.0))
    assert torch.equal(y_pre, x_med * 2.0)


def test_prepare_op_succeeds_before_torch_cuda_init_in_fresh_process(tmp_path, helper_mod):
    """`prepare_op` and `NativeManifest.kernel` must succeed in a cold process before any torch CUDA tensor/init."""
    m_dir = tmp_path / "manifest_cold"
    m = runtime.export(ext_multi_bucket, m_dir)
    mod_dir = str(helper_mod.parent)
    this_dir = str(pathlib.Path(__file__).resolve().parent)

    # 1. Direct NativeManifest.kernel WITHOUT torch.cuda.init() (exercises Rust context binding in crates/tilefish).
    code_native = f"""
from cuda.bindings import driver as drv
import tilefish
from tilefish import _native
nm = _native.NativeManifest.load({str(m_dir)!r}, pin={m.digest!r})
ctx = _native.NativeContext.primary(0)
nk = nm.kernel(ctx, "ext_multi_bucket", buckets={{"M": 16}})
assert nk.stem.startswith("ext_multi_bucket")
err, cur = drv.cuCtxGetCurrent()
assert err == drv.CUresult.CUDA_SUCCESS and int(cur) == 0, f"expected no current ctx, got {{cur!r}}"
print("NATIVE_COLD_OK")
"""
    res_native = subprocess.run([sys.executable, "-c", code_native], capture_output=True, text=True, check=False)
    assert res_native.returncode == 0, f"NativeManifest.kernel cold load failed:\nstdout={res_native.stdout}\nstderr={res_native.stderr}"
    assert "NATIVE_COLD_OK" in res_native.stdout

    # 2. Public `prepare_op` in a fresh process before any torch CUDA tensor is created.
    code_prepare = f"""
import sys
sys.path.insert(0, {mod_dir!r})
sys.path.insert(0, {this_dir!r})
import torch
import tilefish
from tilefish import Dim, Out, Tensor, const, f32, runtime

M_BKT = Dim("M", buckets=[16, 32, 64])
D_FIX = Dim("D", 64)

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

assert not torch.cuda.is_initialized()
runner = runtime.prepare_op(ext_multi_bucket, manifest={str(m_dir)!r}, pin={m.digest!r})
x = torch.randn((16, 64), dtype=torch.float32, device="cuda")
y = runner(x)
torch.cuda.synchronize()
assert torch.equal(y, x * 3.0)
print("PREPARE_OP_COLD_OK")
"""
    res_prep = subprocess.run([sys.executable, "-c", code_prepare], capture_output=True, text=True, check=False)
    assert res_prep.returncode == 0, f"prepare_op cold load failed:\nstdout={res_prep.stdout}\nstderr={res_prep.stderr}"
    assert "PREPARE_OP_COLD_OK" in res_prep.stdout


def test_prepare_op_enforces_sm_partition_and_pinned_sm_count(tmp_path):
    """OpRunner binds its prepare-time `sm_partition` and refuses calls under a different partition."""
    m_dir = tmp_path / "manifest_part"
    m = runtime.export([lk.persistent_scale, lk.persistent_pinned], m_dir)
    pin = m.digest

    x = torch.randn((70000,), dtype=torch.float32, device="cuda")
    r_whole = runtime.prepare_op(lk.persistent_scale, manifest=m_dir, pin=pin)
    assert r_whole.sm_partition is None
    with runtime.sm_partition(8):
        r_part8 = runtime.prepare_op(lk.persistent_scale, manifest=m_dir, pin=pin)
        assert r_part8.sm_partition == 8
        # Prepared outside sm_partition(8) -> refused inside sm_partition(8)
        with pytest.raises(TilefishRuntimeError, match=r"sm_partition=None.*current sm_partition is 8"):
            r_whole(x)
        # Prepared inside sm_partition(8) -> runs inside sm_partition(8) and matches `run`
        y_part8 = r_part8(x)
        ref_part8 = tilefish.run(lk.persistent_scale, x, mode="replay", manifest=m_dir, pin=pin)
        torch.cuda.synchronize()
        assert torch.equal(y_part8, ref_part8)

    # Prepared inside sm_partition(8) -> refused on whole device
    with pytest.raises(TilefishRuntimeError, match=r"sm_partition=8.*current sm_partition is None"):
        r_part8(x)
    # Prepared on whole device -> runs on whole device and matches `run`
    y_whole = r_whole(x)
    ref_whole = tilefish.run(lk.persistent_scale, x, mode="replay", manifest=m_dir, pin=pin)
    torch.cuda.synchronize()
    assert torch.equal(y_whole, ref_whole)

    # persistent(sm_count=30): prepared inside sm_partition(30) cannot be called outside to bypass SM-count check.
    with runtime.sm_partition(30):
        r_pinned = runtime.prepare_op(lk.persistent_pinned, manifest=m_dir, pin=pin)
        assert r_pinned.sm_partition == 30
        y_pin = r_pinned(x)
        torch.cuda.synchronize()
        assert torch.equal(y_pin, x * 2.0 + 0.25)
    with pytest.raises(TilefishRuntimeError, match=r"sm_partition=30.*current sm_partition is None"):
        r_pinned(x)
