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


def _reset_workspace_cache() -> None:
    """Clear `_native_runtime._workspaces` and reset `_workspace_mru_key` together."""
    from tilefish import _native_runtime

    with _native_runtime._lock:
        _native_runtime._workspaces.clear()
        _native_runtime._workspace_mru_key = None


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
    """Per-stream `kernel_scratch` buffers stay isolated across default-stream and `stream=` launches in OpRunner and `run`."""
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
        other_stream = s
    else:
        runner(x_med, stream=s)
        s.synchronize()
        alloc_stream = s
        other_stream = torch.cuda.current_stream()

    ws = _native_runtime._workspaces[(0, "kernel_scratch", int(alloc_stream.cuda_stream))]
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

    ws_other = _native_runtime._workspaces[(0, "kernel_scratch", int(other_stream.cuda_stream))]
    assert ws_other.data_ptr() != wptr, f"mode {mode}: other stream must not share alloc_stream's scratch buffer"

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
    _reset_workspace_cache()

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

    wptr = _native_runtime._workspaces[(0, "kernel_scratch", int(s2.cuda_stream))].data_ptr()
    s2.synchronize()
    assert not ev1.query(), "current stream s1 finished before s2 completed; sleep was too short to test the race"
    torch.cuda.synchronize()
    assert wptr != tptr, "scratch allocation on stream=s2 reused an in-flight block from current stream s1"
    assert torch.equal(out0, torch.full_like(out0, 2.0))
    assert torch.equal(y_pre, x_med * 2.0)


@pytest.mark.parametrize("api", ["runner", "run"])
def test_prepare_op_and_run_concurrent_streams_scratch_isolated(tmp_path, api):
    """Two streams launching global-scratch kernels concurrently must use disjoint scratch buffers and match exact outputs."""
    from tilefish import _native_runtime

    m_dir = tmp_path / f"manifest_scratch_conc_{api}"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    n = 60 if api == "runner" else 20
    rows = 64 * 680
    xa = torch.randn((rows, 64), dtype=torch.float32, device="cuda")
    xb = torch.randn((rows, 64), dtype=torch.float32, device="cuda") + 100.0
    ya = [torch.full_like(xa, float("nan")) for _ in range(n)]
    yb = [torch.full_like(xb, float("nan")) for _ in range(n)]

    def _launch(x, out, st=None):
        if api == "runner":
            return runner(x, outputs=out, stream=st)
        if st is None:
            return tilefish.run(lk.desc_scale, x, mode="replay", manifest=m_dir, pin=m.digest, outputs=out)
        with torch.cuda.stream(st):
            return tilefish.run(lk.desc_scale, x, mode="replay", manifest=m_dir, pin=m.digest, outputs=out)

    _launch(xa, ya[0])
    torch.cuda.synchronize()

    s_left, s_right, gate_stream = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(gate_stream):
        torch.cuda._sleep(3_000_000_000 if api == "run" else 1_200_000_000)
        gate = torch.cuda.Event()
        gate.record(gate_stream)
    s_left.wait_event(gate)
    s_right.wait_event(gate)

    for i in range(n):
        _launch(xa, ya[i], s_left)
        _launch(xb, yb[i], s_right)
    assert not gate.query(), f"api={api}: launches drained before gate opened"

    wl = _native_runtime._workspaces[(0, "kernel_scratch", int(s_left.cuda_stream))]
    wr = _native_runtime._workspaces[(0, "kernel_scratch", int(s_right.cuda_stream))]
    assert wl.data_ptr() != wr.data_ptr()

    torch.cuda.synchronize()
    ea, eb = xa * 2.0, xb * 2.0
    assert sum(not bool(torch.equal(t, ea)) for t in ya) == 0
    assert sum(not bool(torch.equal(t, eb)) for t in yb) == 0


@pytest.mark.parametrize("api", ["runner", "run"])
def test_prepare_op_and_run_scratch_two_step_cross_stream_isolation(tmp_path, api):
    """Scratch allocated on busy stream L (reusing a freed block with a queued read) must never be used by idle stream M."""
    from tilefish import _native_runtime

    m_dir = tmp_path / f"manifest_scratch_k_{api}"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    s_left, s_right = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.randn((1000, 64), dtype=torch.float32, device="cuda")
    y1, y2 = torch.empty_like(x), torch.empty_like(x)

    def _launch(out, st=None):
        if api == "runner":
            return runner(x, outputs=out, stream=st)
        if st is None:
            return tilefish.run(lk.desc_scale, x, mode="replay", manifest=m_dir, pin=m.digest, outputs=out)
        with torch.cuda.stream(st):
            return tilefish.run(lk.desc_scale, x, mode="replay", manifest=m_dir, pin=m.digest, outputs=out)

    _launch(y1, s_right)
    s_right.synchronize()
    _launch(y1, s_left)
    s_left.synchronize()
    _reset_workspace_cache()

    with torch.cuda.stream(s_left):
        tmp = torch.ones(1024, dtype=torch.float32, device="cuda")
        out0 = torch.empty_like(tmp)
        torch.mul(tmp, 2.0, out=out0)
        s_left.synchronize()
        tptr = tmp.data_ptr()

        torch.cuda._sleep(1_200_000_000)
        ev1 = torch.cuda.Event()
        ev1.record(s_left)
        torch.mul(tmp, 2.0, out=out0)
        del tmp
        _launch(y1)  # current stream s_left: allocates s_left's scratch buffer (FIFO-safe on s_left)

    _launch(y2, s_right)  # idle s_right must allocate its own scratch buffer, never touching s_left's
    w_right = _native_runtime._workspaces[(0, "kernel_scratch", int(s_right.cuda_stream))].data_ptr()
    s_right.synchronize()
    assert not ev1.query(), f"api={api}: s_left finished before s_right completed"
    torch.cuda.synchronize()
    assert w_right != tptr
    assert torch.equal(out0, torch.full_like(out0, 2.0))
    assert torch.equal(y1, x * 2.0) and torch.equal(y2, x * 2.0)


def test_prepare_op_ptds_per_thread_scratch_and_clear_caches_sync(tmp_path):
    """Per-thread default stream (0x2) isolates scratch per thread; `clear_caches()` waits for every thread's 0x2 before freeing those (torch pools
    them under one stream), and frees the scratch of another stream without waiting: torch hands it out again only on that stream, after its work."""
    import threading

    from tilefish import _native_runtime

    m_dir = tmp_path / "manifest_ptds_clear"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    x1 = torch.randn((1000, 64), dtype=torch.float32, device="cuda")
    x2 = torch.randn((1000, 64), dtype=torch.float32, device="cuda") + 5.0
    y1, y2 = torch.empty_like(x1), torch.empty_like(x2)
    torch.cuda.synchronize()

    barrier = threading.Barrier(2)
    tids: list[int] = [0, 0]
    ptrs: list[int] = [0, 0]

    def _run_ptds(idx, x, y):
        tids[idx] = threading.get_ident()
        barrier.wait()
        runner(x, outputs=y, stream=2)
        ptrs[idx] = _native_runtime._workspaces[(0, "kernel_scratch", (2, tids[idx]))].data_ptr()

    t0 = threading.Thread(target=_run_ptds, args=(0, x1, y1))
    t1 = threading.Thread(target=_run_ptds, args=(1, x2, y2))
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    torch.cuda.synchronize()
    assert tids[0] != tids[1] and ptrs[0] != ptrs[1]
    assert torch.equal(y1, x1 * 2.0) and torch.equal(y2, x2 * 2.0)

    # `clear_caches()` waits for the work queued on any thread's 0x2 before it releases the scratch of 0x2.
    queued: dict = {}
    is_queued, cleared = threading.Event(), threading.Event()

    def _queue_ptds():
        ptds = torch.cuda.ExternalStream(2)
        with torch.cuda.stream(ptds):
            torch.cuda._sleep(500_000_000)
            queued["y"] = runner(x1, stream=2)
            queued["ev"] = torch.cuda.Event()
            queued["ev"].record(ptds)
        is_queued.set()
        cleared.wait(60)

    t = threading.Thread(target=_queue_ptds)
    t.start()
    assert is_queued.wait(60)
    assert not queued["ev"].query()
    _native_runtime.clear_caches()
    assert queued["ev"].query(), "clear_caches() returned before the work queued on a per-thread default stream ran"
    cleared.set()
    t.join()
    assert _native_runtime._workspaces == {}
    assert torch.equal(queued["y"], x1 * 2.0)

    # The scratch of another stream is released without a wait: the block goes back to that stream's pool, and what reuses it is queued after.
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        torch.cuda._sleep(500_000_000)
    y3 = runner(x1, stream=s)
    scratch = _native_runtime._workspaces[(0, "kernel_scratch", int(s.cuda_stream))]
    nbytes = scratch.numel()
    del scratch
    _native_runtime.clear_caches()
    assert _native_runtime._workspaces == {}
    with torch.cuda.stream(s):
        reused = torch.empty(nbytes, dtype=torch.uint8, device="cuda")  # (the freed block, when torch picks it: written after the kernel ran)
        reused.fill_(0xFF)
    s.synchronize()
    assert torch.equal(y3, x1 * 2.0)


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


# -- CUDA graph capture workspace isolation regressions ------------------------------------------------------


def _global_scratch_slot(manifest, op_name: str = "desc_scale") -> int:
    """Locate the ``kernelParams`` slot index of ``global_scratch`` dynamically from the manifest ABI."""
    entries = [k for k in manifest.doc["kernels"] if k.get("op") == op_name]
    assert entries, f"no manifest kernel entry found for op {op_name!r}"
    slots: set[int] = set()
    for entry in entries:
        matches = [int(p["slot"]) for p in entry["abi"]["scratch"] if p.get("name") == "global_scratch"]
        assert len(matches) == 1, f"expected 1 global_scratch ABI slot for {op_name!r}, got {matches!r}"
        slots.add(matches[0])
    assert len(slots) == 1, f"inconsistent global_scratch ABI slots for {op_name!r}: {slots!r}"
    return next(iter(slots))


def _segment_pool_of(ptr: int) -> tuple[int, int]:
    """Return the PyTorch caching-allocator ``segment_pool_id`` containing ``ptr``, failing if not a live CUDA segment."""
    assert ptr != 0, "expected non-null CUDA pointer"
    for seg in torch.cuda.memory_snapshot():
        base = int(seg["address"])
        size = int(seg["total_size"])
        if base <= ptr < base + size:
            pid = seg.get("segment_pool_id", (0, 0))
            return (int(pid[0]), int(pid[1]))
    raise AssertionError(f"pointer {ptr:#x} does not fall inside any live PyTorch CUDA allocator segment")


def _graph_kernel_scratch_ptrs(
    graph,
    manifest,
    op_name: str = "desc_scale",
    *,
    expected_nodes: int | None = None,
    exclude_ptrs: tuple[int, ...] = (),
) -> list[int]:
    """Read and self-check the baked ``global_scratch`` pointer from every kernel node in a ``keep_graph=True`` CUDAGraph."""
    import ctypes

    from cuda.bindings import driver as drv

    from tilefish import _cuda

    scratch_slot = _global_scratch_slot(manifest, op_name)
    cu_g = drv.CUgraph(graph.raw_cuda_graph())
    _, count = _cuda._check(drv.cuGraphGetNodes(cu_g, 0), "cuGraphGetNodes(count)")
    nodes, _ = _cuda._check(drv.cuGraphGetNodes(cu_g, count), "cuGraphGetNodes")
    excluded = {int(p) for p in exclude_ptrs}
    ptrs: list[int] = []
    for node in nodes:
        (ntype,) = _cuda._check(drv.cuGraphNodeGetType(node), "cuGraphNodeGetType")
        if ntype == drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            (params,) = _cuda._check(drv.cuGraphKernelNodeGetParams(node), "cuGraphKernelNodeGetParams")
            kp = params.kernelParams
            assert kp, "kernel node has null kernelParams"
            arr = ctypes.cast(kp, ctypes.POINTER(ctypes.c_void_p))
            ptr = int(ctypes.cast(arr[scratch_slot], ctypes.POINTER(ctypes.c_uint64)).contents.value)
            assert ptr not in excluded, (
                f"kernelParams[{scratch_slot}]={ptr:#x} matched an input/output tensor pointer instead of global_scratch"
            )
            _segment_pool_of(ptr)
            ptrs.append(ptr)
    if expected_nodes is not None:
        assert len(ptrs) == expected_nodes, f"expected {expected_nodes} kernel node(s), found {len(ptrs)}"
    return ptrs


def _launch_desc_scale(api: str, runner, manifest_dir, pin: str, x, out, stream=None):
    if api == "runner":
        return runner(x, outputs=out, stream=stream)
    if stream is None:
        return tilefish.run(lk.desc_scale, x, mode="replay", manifest=manifest_dir, pin=pin, outputs=out)
    with torch.cuda.stream(stream):
        return tilefish.run(lk.desc_scale, x, mode="replay", manifest=manifest_dir, pin=pin, outputs=out)


@pytest.mark.parametrize("api", ["runner", "run"])
def test_cuda_graph_scratch_warm_growth_no_uaf(tmp_path, api):
    """Warming stream s, capturing a CUDA graph on s, then growing scratch on s must not cause replay UAF."""
    from tilefish import _native_runtime

    m_dir = tmp_path / f"manifest_graph_warm_{api}"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    s = torch.cuda.Stream()
    x64 = torch.randn((64, 64), dtype=torch.float32, device="cuda")
    y64 = torch.empty_like(x64)
    _launch_desc_scale(api, runner, m_dir, m.digest, x64, y64, stream=s)
    torch.cuda.synchronize()
    cached_ptr = _native_runtime._workspaces[(0, "kernel_scratch", int(s.cuda_stream))].data_ptr()

    g = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(g, stream=s):
            _launch_desc_scale(api, runner, m_dir, m.digest, x64, y64, stream=s if api == "runner" else None)
        torch.cuda.synchronize()
        baked = _graph_kernel_scratch_ptrs(g, m, expected_nodes=1, exclude_ptrs=(x64.data_ptr(), y64.data_ptr()))

        # Grow stream s's eager scratch buffer so the old warmed buffer is returned to the allocator.
        x4000 = torch.randn((4000, 64), dtype=torch.float32, device="cuda")
        y4000 = torch.empty_like(x4000)
        _launch_desc_scale(api, runner, m_dir, m.digest, x4000, y4000, stream=s)
        torch.cuda.synchronize()

        with torch.cuda.stream(s):
            victims = [torch.full((64,), 7.0, dtype=torch.float32, device="cuda") for _ in range(256)]
        y64.fill_(float("nan"))
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
    finally:
        g.reset()

    bad_victims = sum(bool((v != 7.0).any()) for v in victims)
    assert baked[0] != cached_ptr and bad_victims == 0, (
        f"api={api}: graph capture reused warm scratch buffer and replay overwrote freed memory "
        f"(baked_eq_cached={baked[0] == cached_ptr}, bad_victims={bad_victims})"
    )
    assert torch.equal(y64, x64 * 2.0)


@pytest.mark.parametrize("api", ["runner", "run"])
def test_cuda_graph_scratch_pooled_stream_alias_isolated(tmp_path, api):
    """A pooled stream aliasing torch's default_capture_stream must stay isolated from bare torch.cuda.graph captures."""
    from tilefish import _native_runtime

    m_dir = tmp_path / f"manifest_graph_alias_{api}"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    # Ensure torch.cuda.graphs.graph.default_capture_stream is initialized, then deterministically
    # obtain a pooled stream with the identical underlying CUstream handle (PyTorch pool size is 32).
    dummy = torch.empty(1, dtype=torch.float32, device="cuda")
    g_init = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_init):
            dummy.zero_()
    finally:
        g_init.reset()
    del g_init, dummy
    cs = torch.cuda.graphs.graph.default_capture_stream
    pool = [torch.cuda.Stream() for _ in range(64)]
    aliased = next(p for p in pool if int(p.cuda_stream) == int(cs.cuda_stream))

    x64 = torch.randn((64, 64), dtype=torch.float32, device="cuda")
    y64 = torch.empty_like(x64)

    # Part A (eager-before-capture UAF): warm on aliased -> bare capture -> grow on aliased -> victims -> replay.
    _reset_workspace_cache()
    _launch_desc_scale(api, runner, m_dir, m.digest, x64, y64, stream=aliased)
    torch.cuda.synchronize()
    p_ptr = _native_runtime._workspaces[(0, "kernel_scratch", int(aliased.cuda_stream))].data_ptr()

    g = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(g):
            _launch_desc_scale(api, runner, m_dir, m.digest, x64, y64)
        torch.cuda.synchronize()
        baked_a = _graph_kernel_scratch_ptrs(g, m, expected_nodes=1, exclude_ptrs=(x64.data_ptr(), y64.data_ptr()))

        x4000 = torch.randn((4000, 64), dtype=torch.float32, device="cuda")
        y4000 = torch.empty_like(x4000)
        _launch_desc_scale(api, runner, m_dir, m.digest, x4000, y4000, stream=aliased)
        torch.cuda.synchronize()

        with torch.cuda.stream(aliased):
            victims = [torch.full((64,), 7.0, dtype=torch.float32, device="cuda") for _ in range(256)]
        y64.fill_(float("nan"))
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
    finally:
        g.reset()
    bad_victims = sum(bool((v != 7.0).any()) for v in victims)
    ok_a = bool(torch.equal(y64, x64 * 2.0))

    # Part B (capture-before-eager pool isolation): cold bare capture must not write to _workspaces or share with aliased eager.
    _reset_workspace_cache()
    y64_b = torch.empty_like(x64)
    g2 = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(g2):
            _launch_desc_scale(api, runner, m_dir, m.digest, x64, y64_b)
        torch.cuda.synchronize()
        baked_b = _graph_kernel_scratch_ptrs(g2, m, expected_nodes=1, exclude_ptrs=(x64.data_ptr(), y64_b.data_ptr()))
        cached_by_cap = (0, "kernel_scratch", int(cs.cuda_stream)) in _native_runtime._workspaces

        _launch_desc_scale(api, runner, m_dir, m.digest, x64, y64_b, stream=aliased)
        torch.cuda.synchronize()
        eager_p_ptr = _native_runtime._workspaces[(0, "kernel_scratch", int(aliased.cuda_stream))].data_ptr()
        ok_b = bool(torch.equal(y64_b, x64 * 2.0))
    finally:
        g2.reset()

    assert (
        baked_a[0] != p_ptr
        and bad_victims == 0
        and ok_a
        and not cached_by_cap
        and baked_b[0] != eager_p_ptr
        and ok_b
    ), (
        f"api={api}: pooled stream alias not isolated "
        f"(A: baked_eq_P={baked_a[0] == p_ptr}, bad_victims={bad_victims}, ok_a={ok_a}; "
        f"B: cached_by_cap={cached_by_cap}, baked_eq_eagerP={baked_b[0] == eager_p_ptr}, ok_b={ok_b})"
    )


@pytest.mark.parametrize("api", ["runner", "run"])
def test_cuda_graph_scratch_two_graphs_same_capture_stream_isolated(tmp_path, api):
    """Two graphs captured sequentially on the same capture stream must bake distinct scratch pointers and replay concurrently."""
    from tilefish import _native_runtime

    m_dir = tmp_path / f"manifest_graph_two_{api}"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    rows = 64 * 680
    xa = torch.randn((rows, 64), dtype=torch.float32, device="cuda")
    ya = torch.empty_like(xa)
    xb = torch.randn((rows, 64), dtype=torch.float32, device="cuda") + 100.0
    yb = torch.empty_like(xb)

    g1, g2 = torch.cuda.CUDAGraph(keep_graph=True), torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(g1):
            _launch_desc_scale(api, runner, m_dir, m.digest, xa, ya)
        with torch.cuda.graph(g2):
            _launch_desc_scale(api, runner, m_dir, m.digest, xb, yb)
        torch.cuda.synchronize()

        p1 = _graph_kernel_scratch_ptrs(g1, m, expected_nodes=1, exclude_ptrs=(xa.data_ptr(), ya.data_ptr()))
        p2 = _graph_kernel_scratch_ptrs(g2, m, expected_nodes=1, exclude_ptrs=(xb.data_ptr(), yb.data_ptr()))
        cache_empty = len(_native_runtime._workspaces) == 0

        n = 15
        r1, r2, gate_stream = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(gate_stream):
            torch.cuda._sleep(1_200_000_000)
            gate = torch.cuda.Event()
            gate.record(gate_stream)
        r1.wait_event(gate)
        r2.wait_event(gate)
        sa, sb = [], []
        for _ in range(n):
            with torch.cuda.stream(r1):
                g1.replay()
                sa.append(ya.clone())
            with torch.cuda.stream(r2):
                g2.replay()
                sb.append(yb.clone())
        torch.cuda.synchronize()
    finally:
        g1.reset()
        g2.reset()
    bad_a = sum(not bool(torch.equal(t, xa * 2.0)) for t in sa)
    bad_b = sum(not bool(torch.equal(t, xb * 2.0)) for t in sb)

    assert p1[0] != p2[0] and cache_empty and bad_a == 0 and bad_b == 0, (
        f"api={api}: two graphs on same capture stream shared scratch "
        f"(ptrs_distinct={p1[0] != p2[0]}, cache_empty={cache_empty}, bad={bad_a}/{n},{bad_b}/{n})"
    )


def test_cuda_graph_scratch_multistream_raw_stream_and_lib_workspaces(tmp_path):
    """Multi-stream fork/join capture, raw int stream handles, and replay_gemm/replay_conv all bypass workspace cache during capture."""
    from tilefish import _native_runtime, f16

    m_dir = tmp_path / "manifest_graph_multi"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)
    failures: list[str] = []

    # 1. Multi-stream fork/join inside one CUDA graph capture (both OpRunner and tilefish.run).
    s_main = torch.cuda.Stream()
    s_side = torch.cuda.Stream()
    while int(s_side.cuda_stream) == int(s_main.cuda_stream):
        s_side = torch.cuda.Stream()

    rows = 64 * 680
    xa = torch.randn((rows, 64), dtype=torch.float32, device="cuda")
    ya = torch.empty_like(xa)
    xb = torch.randn((rows, 64), dtype=torch.float32, device="cuda") + 100.0
    yb = torch.empty_like(xb)

    for api in ("runner", "run"):
        _reset_workspace_cache()
        g_fork = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            with torch.cuda.graph(g_fork, stream=s_main):
                ev_fork = torch.cuda.Event()
                ev_fork.record(s_main)
                s_side.wait_event(ev_fork)
                _launch_desc_scale(api, runner, m_dir, m.digest, xa, ya, stream=s_main if api == "runner" else None)
                _launch_desc_scale(api, runner, m_dir, m.digest, xb, yb, stream=s_side)
                ev_join = torch.cuda.Event()
                ev_join.record(s_side)
                s_main.wait_event(ev_join)
            torch.cuda.synchronize()
            baked_fork = _graph_kernel_scratch_ptrs(
                g_fork, m, expected_nodes=2, exclude_ptrs=(xa.data_ptr(), ya.data_ptr(), xb.data_ptr(), yb.data_ptr())
            )
            fork_cache_empty = len(_native_runtime._workspaces) == 0
            bad_a = bad_b = 0
            for _ in range(20):
                ya.fill_(float("nan"))
                yb.fill_(float("nan"))
                g_fork.replay()
                torch.cuda.synchronize()
                if not torch.equal(ya, xa * 2.0):
                    bad_a += 1
                if not torch.equal(yb, xb * 2.0):
                    bad_b += 1
        finally:
            g_fork.reset()
        if not (len(baked_fork) == 2 and baked_fork[0] != baked_fork[1] and fork_cache_empty and bad_a == 0 and bad_b == 0):
            failures.append(
                f"multistream/{api}: len={len(baked_fork)}, distinct={len(set(baked_fork)) == 2}, "
                f"cache_empty={fork_cache_empty}, bad={bad_a}/20,{bad_b}/20"
            )

    # 2. Raw int stream handle passed to OpRunner (both cur_stream == s and cur_stream != s).
    _reset_workspace_cache()
    x64 = torch.randn((64, 64), dtype=torch.float32, device="cuda")
    y64 = torch.empty_like(x64)
    runner(x64, outputs=y64, stream=s_main)
    torch.cuda.synchronize()
    cached_ptr = _native_runtime._workspaces[(0, "kernel_scratch", int(s_main.cuda_stream))].data_ptr()

    g_raw1 = torch.cuda.CUDAGraph(keep_graph=True)
    g_raw2 = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(g_raw1, stream=s_main):
            runner(x64, outputs=y64, stream=int(s_main.cuda_stream))
        with torch.cuda.graph(g_raw2, stream=s_main):
            with torch.cuda.stream(s_side):
                runner(x64, outputs=y64, stream=int(s_main.cuda_stream))
        torch.cuda.synchronize()
        p_raw1 = _graph_kernel_scratch_ptrs(g_raw1, m, expected_nodes=1, exclude_ptrs=(x64.data_ptr(), y64.data_ptr()))
        p_raw2 = _graph_kernel_scratch_ptrs(g_raw2, m, expected_nodes=1, exclude_ptrs=(x64.data_ptr(), y64.data_ptr()))
        side_polluted = (0, "kernel_scratch", int(s_side.cuda_stream)) in _native_runtime._workspaces

        x4000 = torch.randn((4000, 64), dtype=torch.float32, device="cuda")
        y4000 = torch.empty_like(x4000)
        runner(x4000, outputs=y4000, stream=s_main)
        torch.cuda.synchronize()
        with torch.cuda.stream(s_main):
            victims = [torch.full((64,), 7.0, dtype=torch.float32, device="cuda") for _ in range(256)]
        ok_raw = True
        for gr in (g_raw1, g_raw2):
            y64.fill_(float("nan"))
            torch.cuda.synchronize()
            gr.replay()
            torch.cuda.synchronize()
            ok_raw = ok_raw and bool(torch.equal(y64, x64 * 2.0))
    finally:
        g_raw1.reset()
        g_raw2.reset()
    raw_bad_victims = sum(bool((v != 7.0).any()) for v in victims)
    if not (
        p_raw1[0] != cached_ptr
        and p_raw2[0] != cached_ptr
        and not side_polluted
        and raw_bad_victims == 0
        and ok_raw
    ):
        failures.append(
            f"raw_int_stream: p1_eq_cached={p_raw1[0] == cached_ptr}, p2_eq_cached={p_raw2[0] == cached_ptr}, "
            f"side_polluted={side_polluted}, bad_victims={raw_bad_victims}, ok={ok_raw}"
        )

    # 3. replay_gemm ('gemm' workspace): capture must not overwrite warm cache or pollute cold capture stream cache.
    gm_m = Dim("M", buckets=[64, 1024])
    gm_k = Dim("K", 1024)
    gm_n = Dim("N", 3072)

    @tilefish.library("gemm", acc=f32, impl="cublaslt.gemm")
    def g_small(a: Tensor[gm_m, gm_k, bf16], b: Tensor[gm_n, gm_k, bf16]) -> Tensor[gm_m, gm_n, bf16]: ...

    @tilefish.library("gemm", acc=f32, impl="cublaslt.gemm", workspace_bytes=16 * 1024 * 1024)
    def g_big(a: Tensor[gm_m, gm_k, bf16], b: Tensor[gm_n, gm_k, bf16]) -> Tensor[gm_m, gm_n, bf16]: ...

    d_g1, d_g2 = tmp_path / "m_gemm1", tmp_path / "m_gemm2"
    mg1 = runtime.export(g_small, d_g1)
    mg2 = runtime.export(g_big, d_g2)
    a_g = torch.randn((64, 1024), dtype=torch.bfloat16, device="cuda")
    b_g = torch.randn((3072, 1024), dtype=torch.bfloat16, device="cuda")

    # Pre-load NativeGemm handles before capture, then test workspace cache isolation.
    with torch.cuda.stream(s_side):
        ref_g_big = tilefish.run(g_big, a_g, b_g, mode="replay", manifest=d_g2, pin=mg2.digest)
        ref_g_small = tilefish.run(g_small, a_g, b_g, mode="replay", manifest=d_g1, pin=mg1.digest)
    torch.cuda.synchronize()
    _reset_workspace_cache()

    with torch.cuda.stream(s_main):
        tilefish.run(g_small, a_g, b_g, mode="replay", manifest=d_g1, pin=mg1.digest)
    torch.cuda.synchronize()
    g_ws0 = _native_runtime._workspaces[(0, "gemm", int(s_main.cuda_stream))]
    g_ptr0, g_n0 = g_ws0.data_ptr(), g_ws0.numel()
    del g_ws0

    gg_big, gg_small, gg_cold = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(gg_big, stream=s_main):
            out_g_big = tilefish.run(g_big, a_g, b_g, mode="replay", manifest=d_g2, pin=mg2.digest)
        torch.cuda.synchronize()
        g_ws_after_cap = _native_runtime._workspaces[(0, "gemm", int(s_main.cuda_stream))]
        gemm_warm_preserved = g_ws_after_cap.data_ptr() == g_ptr0 and g_ws_after_cap.numel() == g_n0
        del g_ws_after_cap

        with torch.cuda.graph(gg_small, stream=s_main):
            out_g_small = tilefish.run(g_small, a_g, b_g, mode="replay", manifest=d_g1, pin=mg1.digest)
        torch.cuda.synchronize()
        with torch.cuda.stream(s_main):
            tilefish.run(g_big, a_g, b_g, mode="replay", manifest=d_g2, pin=mg2.digest)
        torch.cuda.synchronize()
        out_g_small.zero_()
        out_g_big.zero_()
        gg_small.replay()
        gg_big.replay()
        torch.cuda.synchronize()

        _reset_workspace_cache()
        with torch.cuda.graph(gg_cold):
            out_g_cold = tilefish.run(g_small, a_g, b_g, mode="replay", manifest=d_g1, pin=mg1.digest)
        torch.cuda.synchronize()
        cs = torch.cuda.graphs.graph.default_capture_stream
        gemm_cold_clean = (0, "gemm", int(cs.cuda_stream)) not in _native_runtime._workspaces
        out_g_cold.zero_()
        gg_cold.replay()
        torch.cuda.synchronize()
        gemm_ok = (
            gemm_warm_preserved
            and gemm_cold_clean
            and bool(torch.equal(out_g_small, ref_g_small))
            and bool(torch.equal(out_g_big, ref_g_big))
            and bool(torch.equal(out_g_cold, ref_g_small))
        )
        gemm_diag = (
            f"replay_gemm: warm_preserved={gemm_warm_preserved}, cold_clean={gemm_cold_clean}, "
            f"eq_small={bool(torch.equal(out_g_small, ref_g_small))}, "
            f"eq_big={bool(torch.equal(out_g_big, ref_g_big))}, "
            f"eq_cold={bool(torch.equal(out_g_cold, ref_g_small))}"
        )
    finally:
        gg_big.reset()
        gg_small.reset()
        gg_cold.reset()
    if not gemm_ok:
        failures.append(gemm_diag)

    # 4. replay_conv ('conv' workspace): same cache isolation under CUDA graph capture.
    cv_n = Dim("N", buckets=[1])
    cv_l = Dim("L", buckets=[64])
    cv_c = Dim("C", 32)
    cv_k = Dim("K", 32)

    @tilefish.library("conv", acc=f32, impl="cudnn.conv_fwd", stride=1, padding=1, dilation=1, workspace_bytes=4 * 1024 * 1024)
    def c_small(x: Tensor[cv_n, cv_c, cv_l, f16], w: Tensor[cv_k, cv_c, 3, f16]) -> Tensor[cv_n, cv_k, cv_l, f16]: ...

    @tilefish.library("conv", acc=f32, impl="cudnn.conv_fwd", stride=1, padding=1, dilation=1, workspace_bytes=16 * 1024 * 1024)
    def c_big(x: Tensor[cv_n, cv_c, cv_l, f16], w: Tensor[cv_k, cv_c, 3, f16]) -> Tensor[cv_n, cv_k, cv_l, f16]: ...

    d_c1, d_c2 = tmp_path / "m_conv1", tmp_path / "m_conv2"
    mc1 = runtime.export(c_small, d_c1)
    mc2 = runtime.export(c_big, d_c2)
    x_c = torch.randn((1, 32, 64), dtype=torch.float16, device="cuda")
    w_c = torch.randn((32, 32, 3), dtype=torch.float16, device="cuda")

    with torch.cuda.stream(s_side):
        ref_c_big = tilefish.run(c_big, x_c, w_c, mode="replay", manifest=d_c2, pin=mc2.digest)
        ref_c_small = tilefish.run(c_small, x_c, w_c, mode="replay", manifest=d_c1, pin=mc1.digest)
    torch.cuda.synchronize()
    _reset_workspace_cache()

    with torch.cuda.stream(s_main):
        tilefish.run(c_small, x_c, w_c, mode="replay", manifest=d_c1, pin=mc1.digest)
    torch.cuda.synchronize()
    c_ws0 = _native_runtime._workspaces[(0, "conv", int(s_main.cuda_stream))]
    c_ptr0, c_n0 = c_ws0.data_ptr(), c_ws0.numel()
    del c_ws0

    gc_big, gc_small, gc_cold = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(gc_big, stream=s_main):
            out_c_big = tilefish.run(c_big, x_c, w_c, mode="replay", manifest=d_c2, pin=mc2.digest)
        torch.cuda.synchronize()
        c_ws_after_cap = _native_runtime._workspaces[(0, "conv", int(s_main.cuda_stream))]
        conv_warm_preserved = c_ws_after_cap.data_ptr() == c_ptr0 and c_ws_after_cap.numel() == c_n0
        del c_ws_after_cap

        with torch.cuda.graph(gc_small, stream=s_main):
            out_c_small = tilefish.run(c_small, x_c, w_c, mode="replay", manifest=d_c1, pin=mc1.digest)
        torch.cuda.synchronize()
        with torch.cuda.stream(s_main):
            tilefish.run(c_big, x_c, w_c, mode="replay", manifest=d_c2, pin=mc2.digest)
        torch.cuda.synchronize()
        out_c_small.zero_()
        out_c_big.zero_()
        gc_small.replay()
        gc_big.replay()
        torch.cuda.synchronize()

        _reset_workspace_cache()
        with torch.cuda.graph(gc_cold):
            out_c_cold = tilefish.run(c_small, x_c, w_c, mode="replay", manifest=d_c1, pin=mc1.digest)
        torch.cuda.synchronize()
        conv_cold_clean = (0, "conv", int(cs.cuda_stream)) not in _native_runtime._workspaces
        out_c_cold.zero_()
        gc_cold.replay()
        torch.cuda.synchronize()
        conv_ok = (
            conv_warm_preserved
            and conv_cold_clean
            and bool(torch.equal(out_c_small, ref_c_small))
            and bool(torch.equal(out_c_big, ref_c_big))
            and bool(torch.equal(out_c_cold, ref_c_small))
        )
        conv_diag = (
            f"replay_conv: warm_preserved={conv_warm_preserved}, cold_clean={conv_cold_clean}, "
            f"eq_small={bool(torch.equal(out_c_small, ref_c_small))}, "
            f"eq_big={bool(torch.equal(out_c_big, ref_c_big))}, "
            f"eq_cold={bool(torch.equal(out_c_cold, ref_c_small))}"
        )
    finally:
        gc_big.reset()
        gc_small.reset()
        gc_cold.reset()
    if not conv_ok:
        failures.append(conv_diag)

    assert not failures, "CUDA graph workspace capture regressions:\n  " + "\n  ".join(failures)


def test_cuda_graph_scratch_ptds_fresh_thread_and_blocking_capture(tmp_path):
    """Stream 0x2 capture check binds primary context without touching legacy stream 0, and supports capture on 0x2."""
    import threading

    from cuda.bindings import driver as drv

    from tilefish import _cuda, _native_runtime

    m_dir = tmp_path / "manifest_graph_ptds"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    x = torch.randn((64 * 40, 64), dtype=torch.float32, device="cuda")
    ref = x * 2.0
    torch.cuda.synchronize()

    # 1. Fresh thread with no bound CUDA context: stream_is_capturing(2, 0) succeeds without mutating thread context,
    #    while stream_is_capturing(2) without device reports INVALID_CONTEXT; runner(..., stream=2) succeeds.
    fresh_res: dict[str, object] = {}
    out_fresh = torch.full_like(x, float("nan"))

    def _fresh_worker():
        try:
            err0, ctx_before = drv.cuCtxGetCurrent()
            fresh_res["ctx_before"] = (err0 == drv.CUresult.CUDA_SUCCESS, int(ctx_before))
            try:
                _native.stream_is_capturing(2)
                fresh_res["no_dev_raised"] = False
            except TilefishRuntimeError as exc:
                fresh_res["no_dev_raised"] = "CUDA_ERROR_INVALID_CONTEXT" in str(exc)
            fresh_res["with_dev"] = _native.stream_is_capturing(2, 0)
            err1, ctx_after = drv.cuCtxGetCurrent()
            fresh_res["ctx_after"] = (err1 == drv.CUresult.CUDA_SUCCESS, int(ctx_after))
            runner(x, outputs=out_fresh, stream=2)
            torch.cuda.synchronize()
            fresh_res["ok"] = bool(torch.equal(out_fresh, ref))
        except Exception as exc:  # noqa: BLE001
            fresh_res["exc"] = f"{type(exc).__name__}: {exc}"

    t_fresh = threading.Thread(target=_fresh_worker)
    t_fresh.start()
    t_fresh.join()
    assert "exc" not in fresh_res, f"fresh thread stream=2 failed: {fresh_res}"
    assert fresh_res["ctx_before"] == (True, 0)
    assert fresh_res["no_dev_raised"] is True
    assert fresh_res["with_dev"] is False
    assert fresh_res["ctx_after"] == (True, 0), f"stream_is_capturing leaked thread context: {fresh_res['ctx_after']}"
    assert fresh_res["ok"] is True

    # 2. Fresh thread calling runner(..., stream=2) while another thread captures a blocking stream
    #    in thread_local or relaxed mode must succeed and must not invalidate the capture.
    for mode in ("thread_local", "relaxed"):
        # Pre-seed torch's 0x2 pool with a free block so T2's first 0x2 scratch needs no cudaMalloc.
        with torch.cuda.stream(torch.cuda.ExternalStream(2)):
            seed_blk = torch.empty(4 << 20, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        del seed_blk

        err_s, raw_blk = drv.cuStreamCreate(int(drv.CUstream_flags.CU_STREAM_DEFAULT))
        assert err_s == drv.CUresult.CUDA_SUCCESS
        sb = torch.cuda.ExternalStream(int(raw_blk))
        started, finished = threading.Event(), threading.Event()
        t1_res: dict[str, object] = {}
        t2_res: dict[str, object] = {}
        y_cap = torch.full_like(x, float("nan"))
        pre = [torch.full_like(x, float("nan")) for _ in range(10)]
        torch.cuda.synchronize()

        def _capturer():
            g_blk = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_blk, stream=sb, capture_error_mode=mode):
                    started.set()
                    finished.wait(30.0)
                    runner(x, outputs=y_cap, stream=sb)
                torch.cuda.synchronize()
                y_cap.fill_(float("nan"))
                g_blk.replay()
                torch.cuda.synchronize()
                t1_res["replay_ok"] = bool(torch.equal(y_cap, ref))
            except Exception as exc:  # noqa: BLE001
                t1_res["exc"] = f"{type(exc).__name__}: {exc}"
                started.set()
            finally:
                g_blk.reset()

        def _fresh_ptds():
            started.wait(30.0)
            try:
                for out_t in pre:
                    runner(x, outputs=out_t, stream=2)
                t2_res["launched"] = True
            except Exception as exc:  # noqa: BLE001
                t2_res["exc"] = f"{type(exc).__name__}: {exc}"
            finally:
                finished.set()

        try:
            t1 = threading.Thread(target=_capturer)
            t2 = threading.Thread(target=_fresh_ptds)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            torch.cuda.synchronize()
        finally:
            _cuda._check(drv.cuStreamDestroy(raw_blk), "cuStreamDestroy")

        assert "exc" not in t2_res and t2_res.get("launched") is True, f"mode={mode}: T2 fresh stream=2 failed: {t2_res}"
        assert sum(bool(torch.equal(o, ref)) for o in pre) == len(pre), f"mode={mode}: T2 outputs mismatched"
        assert "exc" not in t1_res and t1_res.get("replay_ok") is True, f"mode={mode}: T1 capture failed: {t1_res}"

    # 3. Direct CUDA graph capture on 0x2 (ExternalStream(2)) bypasses the eager 0x2 cache and allocates from the graph pool.
    _reset_workspace_cache()
    ptds = torch.cuda.ExternalStream(2)
    y_ptds = torch.full_like(x, float("nan"))
    runner(x, outputs=y_ptds, stream=ptds)
    torch.cuda.synchronize()
    ptds_key = (0, "kernel_scratch", (2, threading.get_ident()))
    cached_ptds_ptr = _native_runtime._workspaces[ptds_key].data_ptr()

    g_ptds = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(g_ptds, stream=ptds):
            runner(x, outputs=y_ptds, stream=ptds)
        torch.cuda.synchronize()
        baked_ptds = _graph_kernel_scratch_ptrs(g_ptds, m, expected_nodes=1, exclude_ptrs=(x.data_ptr(), y_ptds.data_ptr()))
        assert baked_ptds[0] != cached_ptds_ptr
        assert _segment_pool_of(baked_ptds[0]) == tuple(g_ptds.pool())
        assert _native_runtime._workspaces[ptds_key].data_ptr() == cached_ptds_ptr
        y_ptds.fill_(float("nan"))
        g_ptds.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_ptds, ref)
    finally:
        g_ptds.reset()


@pytest.mark.parametrize("api", ["runner", "run"])
def test_cuda_graph_scratch_no_private_pool_leak_on_destroy(tmp_path, api):
    """Destroying captured graphs must release all graph private-pool segments with zero workspace-cache growth."""
    import gc

    from tilefish import _native_runtime

    m_dir = tmp_path / f"manifest_graph_leak_{api}"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    s = torch.cuda.Stream()
    ios = []
    for rows in (64, 4000, 64 * 680):
        x = torch.randn((rows, 64), dtype=torch.float32, device="cuda")
        y = torch.empty_like(x)
        _launch_desc_scale(api, runner, m_dir, m.digest, x, y, stream=s)
        ios.append((x, y))
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    def _private_pool_segments() -> list[dict]:
        return [seg for seg in torch.cuda.memory_snapshot() if tuple(seg.get("segment_pool_id", (0, 0))) != (0, 0)]

    r0 = torch.cuda.memory_reserved()
    a0 = torch.cuda.memory_allocated()
    w0 = len(_native_runtime._workspaces)
    priv0 = len(_private_pool_segments())

    for i in range(30):
        g = torch.cuda.CUDAGraph()
        try:
            cap_stream = s if i % 2 else None
            x, y = ios[i % len(ios)]
            with torch.cuda.graph(g, stream=cap_stream):
                _launch_desc_scale(
                    api,
                    runner,
                    m_dir,
                    m.digest,
                    x,
                    y,
                    stream=cap_stream if api == "runner" else None,
                )
            y.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(y, x * 2.0)
        finally:
            g.reset()
        del g

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    priv_after = _private_pool_segments()
    assert len(priv_after) == priv0, f"api={api}: private pool segments leaked: {len(priv_after)} (before={priv0})"
    assert torch.cuda.memory_reserved() == r0, f"api={api}: reserved memory grew by {torch.cuda.memory_reserved() - r0} B"
    assert torch.cuda.memory_allocated() == a0, f"api={api}: allocated memory grew by {torch.cuda.memory_allocated() - a0} B"
    assert len(_native_runtime._workspaces) == w0, f"api={api}: _workspaces grew from {w0} to {len(_native_runtime._workspaces)}"

    if api == "run":
        gm_m = Dim("M", buckets=[64, 1024])
        gm_k = Dim("K", 1024)
        gm_n = Dim("N", 3072)

        @tilefish.library("gemm", acc=f32, impl="cublaslt.gemm", workspace_bytes=16 * 1024 * 1024)
        def g_leak(a: Tensor[gm_m, gm_k, bf16], b: Tensor[gm_n, gm_k, bf16]) -> Tensor[gm_m, gm_n, bf16]: ...

        d_gl = tmp_path / "m_gemm_leak"
        m_gl = runtime.export(g_leak, d_gl)
        a_g = torch.randn((64, 1024), dtype=torch.bfloat16, device="cuda")
        b_g = torch.randn((3072, 1024), dtype=torch.bfloat16, device="cuda")
        with torch.cuda.stream(s):
            ref_g = tilefish.run(g_leak, a_g, b_g, mode="replay", manifest=d_gl, pin=m_gl.digest)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        rg0 = torch.cuda.memory_reserved()
        ag0 = torch.cuda.memory_allocated()
        wg0 = len(_native_runtime._workspaces)
        priv_g0 = len(_private_pool_segments())

        for i in range(10):
            gg = torch.cuda.CUDAGraph()
            out_g = None
            try:
                with torch.cuda.graph(gg, stream=s if i % 2 else None):
                    out_g = tilefish.run(g_leak, a_g, b_g, mode="replay", manifest=d_gl, pin=m_gl.digest)
                out_g.zero_()
                gg.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_g, ref_g)
            finally:
                gg.reset()
                del out_g
            del gg

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert len(_private_pool_segments()) == priv_g0
        assert torch.cuda.memory_reserved() == rg0
        assert torch.cuda.memory_allocated() == ag0
        assert len(_native_runtime._workspaces) == wg0


def test_prepare_op_and_run_accept_plan_set_digest_gpu(tmp_path):
    """`prepare_op` and `tilefish.run` accept `PlanSet.digest` for an exported plan set directory,
    keep accepting the inner `Manifest.digest`, and reject bad pins or tampered files."""
    import json

    ps_dir = tmp_path / "plan_set"
    ps = runtime.export([kp6.TILES[1], kp6.TILES[2]], ps_dir)
    assert ps.digest != ps.manifest_digest

    x = torch.randn((128,), dtype=torch.float32, device="cuda")
    ref_scale_add = x * 3.0 + 7.0
    ref_halve = x * 0.5

    # 1. PlanSet.digest works for both extern and kernel ops via prepare_op and tilefish.run.
    r_ext = runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=ps.digest)
    assert r_ext.manifest_digest == ps.manifest_digest
    assert torch.equal(r_ext(x, k=3, c=7), ref_scale_add)

    r_ker = runtime.prepare_op(kp6.halve, manifest=ps_dir, pin=ps.digest)
    assert r_ker.manifest_digest == ps.manifest_digest
    assert torch.equal(r_ker(x), ref_halve)

    y_run = tilefish.run(kp6.halve, x, mode="replay", manifest=ps_dir, pin=ps.digest)
    assert torch.equal(y_run, ref_halve)

    # 2. Inner manifest digest still works.
    r_inner = runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=ps.manifest_digest)
    assert r_inner.manifest_digest == ps.manifest_digest
    assert torch.equal(r_inner(x, k=3, c=7), ref_scale_add)

    # 3. Unknown digest and single-plan digest are rejected.
    with pytest.raises(TilefishManifestError, match="not the manifest that was pinned"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin="0" * 64)
    with pytest.raises(TilefishManifestError, match="not the manifest that was pinned"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=ps["tiles1"].digest)
    with pytest.raises(TilefishManifestError, match="not the manifest that was pinned"):
        tilefish.run(kp6.halve, x, mode="replay", manifest=ps_dir, pin="0" * 64)

    # 4. Tampered manifest.json (replaced with another valid export) is rejected under PlanSet.digest.
    other_dir = tmp_path / "other_manifest"
    runtime.export(kp6.halve, other_dir)
    saved_manifest = (ps_dir / "manifest.json").read_bytes()
    (ps_dir / "manifest.json").write_bytes((other_dir / "manifest.json").read_bytes())
    runtime.clear_caches()
    with pytest.raises(TilefishManifestError, match="pins manifest digest"):
        runtime.prepare_op(kp6.halve, manifest=ps_dir, pin=ps.digest)
    with pytest.raises(TilefishManifestError, match="pins manifest digest"):
        tilefish.run(kp6.halve, x, mode="replay", manifest=ps_dir, pin=ps.digest)
    (ps_dir / "manifest.json").write_bytes(saved_manifest)
    runtime.clear_caches()

    # 5. Tampered plans.json is rejected under PlanSet.digest.
    saved_plans = (ps_dir / "plans.json").read_bytes()
    edited = json.loads(saved_plans)
    edited["arch"] = "sm_90"
    (ps_dir / "plans.json").write_text(json.dumps(edited))
    with pytest.raises(TilefishManifestError, match="was edited"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=ps.digest)
    (ps_dir / "plans.json").write_bytes(saved_plans)

    # 6. Relative manifest path cached before chdir still accepts PlanSet.digest via absolute path.
    import os

    orig_cwd = os.getcwd()
    try:
        runtime.clear_caches()
        os.chdir(tmp_path)
        r_rel = runtime.prepare_op(kp6.halve, manifest="plan_set", pin=ps.digest)
        assert torch.equal(r_rel(x), ref_halve)
        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir(exist_ok=True)
        os.chdir(other_cwd)
        r_abs = runtime.prepare_op(kp6.halve, manifest=str(ps_dir), pin=ps.digest)
        assert r_abs.manifest_digest == ps.manifest_digest
        assert torch.equal(r_abs(x), ref_halve)
        y_abs = tilefish.run(kp6.halve, x, mode="replay", manifest=str(ps_dir), pin=ps.digest)
        assert torch.equal(y_abs, ref_halve)
    finally:
        os.chdir(orig_cwd)

    # 7. Tampered cubin is rejected under PlanSet.digest.
    cubin = next(ps_dir.glob("*.cubin"))
    cubin.write_bytes(cubin.read_bytes() + b"\x00")
    runtime.clear_caches()
    with pytest.raises(TilefishManifestError):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=ps.digest)


def test_op_runner_raw_stream_lazy_cached_and_handle_reuse_gpu(tmp_path, monkeypatch):
    """Raw int stream handles avoid ExternalStream construction when outputs= is given (no scratch),
    cache non-owning wrappers on allocation/scratch paths, and remain clean across stream destruction
    and raw handle reuse (including CUDA graph capture)."""
    from cuda.bindings import driver as drv
    from tilefish import _cuda, _native_runtime

    m_dir = tmp_path / "manifest_raw_stream"
    m = runtime.export([k_add_scale, lk.desc_scale], m_dir)
    runner = runtime.prepare_op(k_add_scale, manifest=m_dir, pin=m.digest)
    srunner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    x = torch.randn((256,), dtype=torch.float32, device="cuda")
    y = torch.randn((256,), dtype=torch.float32, device="cuda")
    out = torch.empty_like(x)
    ref = (x + y) * 2.0

    orig_ext = torch.cuda.ExternalStream
    ext_calls: list[int] = []

    def _counting_ext(ptr, *a, **kw):
        ext_calls.append(int(ptr))
        return orig_ext(ptr, *a, **kw)

    monkeypatch.setattr(torch.cuda, "ExternalStream", _counting_ext)

    s = torch.cuda.Stream()
    raw = int(s.cuda_stream)

    # 1. Pre-allocated outputs + raw int handle: zero ExternalStream allocations.
    for _ in range(5):
        runner(x, y, outputs=out, stream=raw)
    s.synchronize()
    assert torch.equal(out, ref)
    assert ext_calls == []

    # 2. Auto-allocated outputs on current stream (same raw handle): zero ExternalStream allocations.
    with torch.cuda.stream(s):
        out_same = runner(x, y, stream=raw)
    s.synchronize()
    assert torch.equal(out_same, ref)
    assert ext_calls == []

    # 3. Auto-allocated outputs on non-current raw handle: ExternalStream constructed once and cached.
    prev_stream = int(torch.cuda.current_stream().cuda_stream)
    for _ in range(5):
        out_other = runner(x, y, stream=raw)
    s.synchronize()
    assert torch.equal(out_other, ref)
    assert int(torch.cuda.current_stream().cuda_stream) == prev_stream
    assert ext_calls == [raw]

    # 4. Scratch kernel with raw int handle: ExternalStream constructed once and cached.
    xs = torch.randn((64, 64), dtype=torch.float32, device="cuda")
    ys = torch.empty_like(xs)
    ext_calls.clear()
    for _ in range(4):
        srunner(xs, outputs=ys, stream=raw)
    s.synchronize()
    assert torch.equal(ys, xs * 2.0)
    assert ext_calls == [raw]

    # 5. Unconditional CUDA graph capture with raw int handle bypasses eager workspace cache.
    monkeypatch.setattr(torch.cuda, "ExternalStream", orig_ext)
    ws_before = dict(_native_runtime._workspaces)
    ys.fill_(float("nan"))
    g_raw = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_raw, stream=s):
            srunner(xs, outputs=ys, stream=raw)
        assert set(_native_runtime._workspaces) == set(ws_before)
        assert all(_native_runtime._workspaces[k] is ws_before[k] for k in ws_before)
        ys.fill_(float("nan"))
        g_raw.replay()
        s.synchronize()
        assert torch.equal(ys, xs * 2.0)
    finally:
        g_raw.reset()

    # 6. Stream destruction and raw handle reuse (hitting cached ExternalStream) leave no stale state
    #    for eager launches or CUDA graph capture. Pre-warm 32 handles (<= cache cap) so none are
    #    evicted, destroy them, then probe cuStreamCreate until one of those cached handles is reused.
    cached_ptrs: set[int] = set()
    batch_handles = []
    try:
        for _ in range(32):
            err_s, raw_h = drv.cuStreamCreate(int(drv.CUstream_flags.CU_STREAM_NON_BLOCKING))
            assert err_s == drv.CUresult.CUDA_SUCCESS
            batch_handles.append(raw_h)
            ptr = int(raw_h)
            cached_ptrs.add(ptr)
            out_a = runner(x, y, stream=ptr)
            srunner(xs, outputs=ys, stream=ptr)
            _cuda._check(drv.cuStreamSynchronize(raw_h), "cuStreamSynchronize")
            assert torch.equal(out_a, ref)
            assert torch.equal(ys, xs * 2.0)
    finally:
        for raw_h in batch_handles:
            _cuda._check(drv.cuStreamDestroy(raw_h), "cuStreamDestroy")
    torch.cuda.synchronize()

    reused_captured = False
    probe_handles = []
    try:
        # Keep non-matching handles open during the probe so LIFO free-lists drain past recent entries
        # into the 32 destroyed handles still held in `_ext_streams`.
        for _ in range(256):
            err_s, raw_h = drv.cuStreamCreate(int(drv.CUstream_flags.CU_STREAM_NON_BLOCKING))
            assert err_s == drv.CUresult.CUDA_SUCCESS
            probe_handles.append(raw_h)
            ptr = int(raw_h)
            if ptr not in cached_ptrs:
                continue
            assert ptr in runner._ext_streams and ptr in srunner._ext_streams
            out_r = runner(x, y, stream=ptr)
            srunner(xs, outputs=ys, stream=ptr)
            _cuda._check(drv.cuStreamSynchronize(raw_h), "cuStreamSynchronize")
            assert torch.equal(out_r, ref)
            assert torch.equal(ys, xs * 2.0)

            ws_snap = dict(_native_runtime._workspaces)
            ext_reused = torch.cuda.ExternalStream(ptr)
            ys.fill_(float("nan"))
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g, stream=ext_reused):
                    srunner(xs, outputs=ys, stream=ptr)
                assert set(_native_runtime._workspaces) == set(ws_snap)
                assert all(_native_runtime._workspaces[k] is ws_snap[k] for k in ws_snap)
                ys.fill_(float("nan"))
                g.replay()
                _cuda._check(drv.cuStreamSynchronize(raw_h), "cuStreamSynchronize")
                assert torch.equal(ys, xs * 2.0)
            finally:
                g.reset()
            reused_captured = True
            break
    finally:
        for raw_h in probe_handles:
            _cuda._check(drv.cuStreamDestroy(raw_h), "cuStreamDestroy")

    # 7. Bounded cache eviction keeps _ext_streams <= _MAX_EXT_STREAM_CACHE.
    evict_streams = [torch.cuda.Stream() for _ in range(runtime._MAX_EXT_STREAM_CACHE + 16)]
    for es in evict_streams:
        out_e = runner(x, y, stream=int(es.cuda_stream))
        es.synchronize()
        assert torch.equal(out_e, ref)
    assert len(runner._ext_streams) <= runtime._MAX_EXT_STREAM_CACHE
    assert len(srunner._ext_streams) <= runtime._MAX_EXT_STREAM_CACHE
    _native_runtime.clear_caches()

    if not reused_captured:
        pytest.skip("CUDA driver did not reuse any of 32 destroyed CUstream handles within 256 concurrent allocations")


def _distinct_cuda_streams(n: int) -> list:
    """Allocate ``n`` ``torch.cuda.Stream`` objects with strictly distinct raw CUDA stream handles."""
    streams = []
    seen: set[int] = set()
    for _ in range(n * 4):
        s = torch.cuda.Stream()
        h = int(s.cuda_stream)
        if h not in seen:
            seen.add(h)
            streams.append(s)
            if len(streams) == n:
                return streams
    raise AssertionError(f"could not obtain {n} distinct torch.cuda.Stream handles (got {len(streams)})")


def test_workspace_lru_bounds_entries_and_memory_and_reuses_evicted_streams(tmp_path):
    """Per-(device, kind) LRU caps cached workspaces at 8 streams, bounds VRAM, reuses evicted streams safely,
    and preserves CUDA graph capture bypass when the cache is full."""
    import gc

    from cuda.bindings import driver as drv
    from tilefish import _cuda, _native_runtime, f16

    m_dir = tmp_path / "manifest_ws_lru"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    streams = _distinct_cuda_streams(16)
    handles = [int(s.cuda_stream) for s in streams]

    # 1. kernel_scratch: 8-stream LRU cap, LRU promotion on hit, and exact results when evicted streams run again.
    x = torch.randn((1000, 64), dtype=torch.float32, device="cuda")
    ref = x * 2.0
    y = torch.empty_like(x)
    for i in range(8):
        runner(x, outputs=y, stream=streams[i])
    torch.cuda.synchronize()
    ks_keys = [k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]
    assert len(ks_keys) == 8

    # Touch streams[0] so streams[1] is the LRU entry; adding streams[8] must evict streams[1], keeping streams[0].
    runner(x, outputs=y, stream=streams[0])
    runner(x, outputs=y, stream=streams[8])
    torch.cuda.synchronize()
    assert (0, "kernel_scratch", handles[0]) in _native_runtime._workspaces
    assert (0, "kernel_scratch", handles[1]) not in _native_runtime._workspaces
    assert (0, "kernel_scratch", handles[8]) in _native_runtime._workspaces
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8

    # Run streams[9..15], then re-run all evicted streams[0..7] and verify exact results + constant cap of 8.
    for i in range(9, 16):
        y.fill_(float("nan"))
        runner(x, outputs=y, stream=streams[i])
        streams[i].synchronize()
        assert torch.equal(y, ref)
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8
    for i in range(8):
        y.fill_(float("nan"))
        runner(x, outputs=y, stream=streams[i])
        streams[i].synchronize()
        assert torch.equal(y, ref)
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8

    # Destroyed raw streams must not accumulate past the 8-stream cap.
    for _ in range(32):
        err_s, raw_h = drv.cuStreamCreate(int(drv.CUstream_flags.CU_STREAM_NON_BLOCKING))
        assert err_s == drv.CUresult.CUDA_SUCCESS
        try:
            y.fill_(float("nan"))
            runner(x, outputs=y, stream=int(raw_h))
            _cuda._check(drv.cuStreamSynchronize(raw_h), "cuStreamSynchronize")
            assert torch.equal(y, ref)
        finally:
            _cuda._check(drv.cuStreamDestroy(raw_h), "cuStreamDestroy")
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8

    # 2. CUDA graph capture on both a cold 9th stream and a cached stream leaves a full 8-entry cache untouched.
    _reset_workspace_cache()
    for i in range(8):
        runner(x, outputs=y, stream=streams[i])
    torch.cuda.synchronize()
    full_snap = list(_native_runtime._workspaces.items())
    for cap_stream in (streams[8], streams[0]):
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, stream=cap_stream):
                runner(x, outputs=y, stream=cap_stream)
            assert list(_native_runtime._workspaces.items()) == full_snap
            y.fill_(float("nan"))
            g.replay()
            cap_stream.synchronize()
            assert torch.equal(y, ref)
        finally:
            g.reset()

    # 3. GEMM + Conv workspaces (16 MiB each): 16 streams stay capped at 8 buffers per kind and bounded VRAM.
    gm_m = Dim("M", buckets=[64])
    gm_k = Dim("K", 1024)
    gm_n = Dim("N", 3072)

    @tilefish.library("gemm_lru", acc=f32, impl="cublaslt.gemm", workspace_bytes=16 * 1024 * 1024)
    def g_lru(a: Tensor[gm_m, gm_k, bf16], b: Tensor[gm_n, gm_k, bf16]) -> Tensor[gm_m, gm_n, bf16]: ...

    cv_n = Dim("N", buckets=[1])
    cv_l = Dim("L", buckets=[64])
    cv_c = Dim("C", 32)
    cv_k = Dim("K", 32)

    @tilefish.library("conv_lru", acc=f32, impl="cudnn.conv_fwd", stride=1, padding=1, dilation=1, workspace_bytes=16 * 1024 * 1024)
    def c_lru(x: Tensor[cv_n, cv_c, cv_l, f16], w: Tensor[cv_k, cv_c, 3, f16]) -> Tensor[cv_n, cv_k, cv_l, f16]: ...

    d_lib = tmp_path / "m_lib_lru"
    m_lib = runtime.export([g_lru, c_lru], d_lib)
    a_g = torch.randn((64, 1024), dtype=torch.bfloat16, device="cuda")
    b_g = torch.randn((3072, 1024), dtype=torch.bfloat16, device="cuda")
    x_c = torch.randn((1, 32, 64), dtype=torch.float16, device="cuda")
    w_c = torch.randn((32, 32, 3), dtype=torch.float16, device="cuda")

    # Warm native handles and references, then drop workspaces to measure steady-state workspace VRAM growth.
    ref_g = tilefish.run(g_lru, a_g, b_g, mode="replay", manifest=d_lib, pin=m_lib.digest)
    ref_c = tilefish.run(c_lru, x_c, w_c, mode="replay", manifest=d_lib, pin=m_lib.digest)
    torch.cuda.synchronize()
    _reset_workspace_cache()
    gc.collect()
    torch.cuda.empty_cache()
    alloc_before = torch.cuda.memory_allocated()

    for s in streams:
        with torch.cuda.stream(s):
            out_g = tilefish.run(g_lru, a_g, b_g, mode="replay", manifest=d_lib, pin=m_lib.digest)
            out_c = tilefish.run(c_lru, x_c, w_c, mode="replay", manifest=d_lib, pin=m_lib.digest)
        s.synchronize()
        assert torch.equal(out_g, ref_g)
        assert torch.equal(out_c, ref_c)
        del out_g, out_c

    torch.cuda.synchronize()
    gemm_ws = [v for k, v in _native_runtime._workspaces.items() if k[:2] == (0, "gemm")]
    conv_ws = [v for k, v in _native_runtime._workspaces.items() if k[:2] == (0, "conv")]
    assert len(gemm_ws) == 8 and len(conv_ws) == 8
    ws_bytes_total = sum(int(t.numel()) for t in gemm_ws) + sum(int(t.numel()) for t in conv_ws)
    alloc_delta = torch.cuda.memory_allocated() - alloc_before
    # Without LRU, 16 streams * (16 + 16) MiB = 512 MiB; with 8-stream LRU it stays near 256 MiB.
    assert alloc_delta <= ws_bytes_total + (32 << 20), (
        f"workspace memory_allocated grew by {alloc_delta / 2**20:.1f} MiB (expected ~{ws_bytes_total / 2**20:.1f} MiB)"
    )

    # Re-running evicted stream 0 produces exact GEMM and Conv outputs while keeping the 8-entry cap.
    with torch.cuda.stream(streams[0]):
        out_g0 = tilefish.run(g_lru, a_g, b_g, mode="replay", manifest=d_lib, pin=m_lib.digest)
        out_c0 = tilefish.run(c_lru, x_c, w_c, mode="replay", manifest=d_lib, pin=m_lib.digest)
    streams[0].synchronize()
    assert torch.equal(out_g0, ref_g)
    assert torch.equal(out_c0, ref_c)
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "gemm")]) == 8
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "conv")]) == 8
    _native_runtime.clear_caches()


def test_workspace_lru_concurrent_streams_and_ptds_eviction_safety(tmp_path):
    """Concurrent normal-stream LRU evictions while kernels are in flight produce 0 errors, and per-thread default
    stream 0x2 entries are never evicted by concurrent streams or threads."""
    import threading

    from tilefish import _native_runtime

    m_dir = tmp_path / "manifest_ws_lru_conc"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    streams = _distinct_cuda_streams(16)
    rows = 64 * 256
    xs = [torch.randn((rows, 64), dtype=torch.float32, device="cuda") + float(i * 10) for i in range(16)]
    refs = [x * 2.0 for x in xs]
    torch.cuda.synchronize()

    # 1. In-flight eviction safety on normal streams: gate all 16 streams so streams[0..7] are evicted while
    #    their wave-1 kernels have not yet executed, then launch wave-2 on all 16 streams (evicting wave-1's
    #    streams[8..15] while still gated). Every wave must produce exact outputs.
    gate_stream = torch.cuda.Stream()
    while int(gate_stream.cuda_stream) in {int(s.cuda_stream) for s in streams}:
        gate_stream = torch.cuda.Stream()
    # Warm torch caching allocator on every stream so gated launches do not block on cudaMalloc.
    tmp_y = torch.empty_like(xs[0])
    for s in streams:
        runner(xs[0], outputs=tmp_y, stream=s)
    torch.cuda.synchronize()

    for attempt in range(3):
        _reset_workspace_cache()
        wave1 = [torch.full_like(xs[i], float("nan")) for i in range(16)]
        wave2 = [torch.full_like(xs[i], float("nan")) for i in range(16)]
        with torch.cuda.stream(gate_stream):
            torch.cuda._sleep(1_200_000_000 * (2**attempt))
            gate = torch.cuda.Event()
            gate.record(gate_stream)
        for s in streams:
            s.wait_event(gate)
        for i in range(16):
            runner(xs[i], outputs=wave1[i], stream=streams[i])
        for i in range(16):
            runner(xs[(i + 1) % 16], outputs=wave2[i], stream=streams[i])
        if not gate.query():
            break
        torch.cuda.synchronize()
    else:
        pytest.fail("gated launches drained before eviction churn completed across 3 attempts")
    torch.cuda.synchronize()
    assert sum(not bool(torch.equal(wave1[i], refs[i])) for i in range(16)) == 0
    assert sum(not bool(torch.equal(wave2[i], refs[(i + 1) % 16])) for i in range(16)) == 0
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8

    # 2. Multi-threaded multi-stream churn across 8 threads and 16 streams (OpRunner + tilefish.run).
    mt_errors: list[str] = []
    mt_lock = threading.Lock()
    start_bar = threading.Barrier(8)

    def _mt_worker(tid_idx: int):
        try:
            y_loc = torch.empty_like(xs[0])
            start_bar.wait(timeout=15.0)
            for it in range(30):
                s_idx = (tid_idx * 3 + it) % 16
                st = streams[s_idx]
                y_loc.fill_(float("nan"))
                if it % 5 == 0:
                    with torch.cuda.stream(st):
                        tilefish.run(lk.desc_scale, xs[s_idx], mode="replay", manifest=m_dir, pin=m.digest, outputs=y_loc)
                else:
                    runner(xs[s_idx], outputs=y_loc, stream=st)
                st.synchronize()
                if not torch.equal(y_loc, refs[s_idx]):
                    with mt_lock:
                        mt_errors.append(f"t={tid_idx} it={it} s={s_idx}: output mismatch")
        except Exception as exc:  # noqa: BLE001
            with mt_lock:
                mt_errors.append(f"t={tid_idx}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_mt_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert mt_errors == [], f"multi-stream LRU concurrency errors: {mt_errors[:5]}"
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8

    # 3. 0x2 safety: Thread A queues slow work on 0x2 while Thread B churns 16 normal streams and 10 other threads
    #    concurrently allocate and launch on 0x2. Thread A's 0x2 cache entry must never be evicted and outputs must be exact.
    _reset_workspace_cache()
    with torch.cuda.stream(torch.cuda.ExternalStream(2)):
        seed = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    del seed

    a_queued = threading.Event()
    churn_done = threading.Event()
    a_state: dict[str, object] = {}
    ya = [torch.full_like(xs[0], float("nan")) for _ in range(16)]
    ptds_other_errors: list[str] = []
    ptds_other_lock = threading.Lock()
    ptds_tids: list[int] = []

    def _thread_a():
        try:
            tid_a = threading.get_ident()
            with torch.cuda.stream(torch.cuda.ExternalStream(2)):
                runner(xs[0], outputs=ya[0], stream=2)
                torch.cuda.current_stream().synchronize()
                key_a = (0, "kernel_scratch", (2, tid_a))
                a_state["tid"] = tid_a
                a_state["ptr_before"] = _native_runtime._workspaces[key_a].data_ptr()
                a_state["nbytes"] = int(_native_runtime._workspaces[key_a].numel())
                torch.cuda._sleep(800_000_000)
                for out_t in ya:
                    runner(xs[0], outputs=out_t, stream=2)
            a_queued.set()
            churn_done.wait(timeout=30.0)
            key_a = (0, "kernel_scratch", (2, tid_a))
            entry_after = _native_runtime._workspaces.get(key_a)
            a_state["still_cached"] = entry_after is not None and entry_after.data_ptr() == a_state["ptr_before"]
            with torch.cuda.stream(torch.cuda.ExternalStream(2)):
                torch.cuda.current_stream().synchronize()
        except Exception as exc:  # noqa: BLE001
            a_state["exc"] = f"{type(exc).__name__}: {exc}"
            a_queued.set()

    t_a = threading.Thread(target=_thread_a)
    t_a.start()
    assert a_queued.wait(timeout=30.0)
    assert "exc" not in a_state, f"Thread A setup failed: {a_state}"

    # Concurrently churn 16 normal streams and 10 live 0x2 threads (exceeding the 8-stream normal cap).
    n_other_ptds = 10
    ptds_bar = threading.Barrier(n_other_ptds)

    def _other_ptds(idx: int):
        try:
            tid = threading.get_ident()
            with ptds_other_lock:
                ptds_tids.append(tid)
            y_o = torch.full_like(xs[(idx % 15) + 1], float("nan"))
            with torch.cuda.stream(torch.cuda.ExternalStream(2)):
                # Also allocate a scratch-sized tensor on 0x2 that would steal Thread A's block if evicted.
                probe = torch.full((int(a_state["nbytes"]),), 0x3C, dtype=torch.uint8, device="cuda")
                runner(xs[(idx % 15) + 1], outputs=y_o, stream=2)
                torch.cuda.current_stream().synchronize()
                del probe
            if not torch.equal(y_o, refs[(idx % 15) + 1]):
                with ptds_other_lock:
                    ptds_other_errors.append(f"other_ptds[{idx}] mismatch")
            ptds_bar.wait(timeout=20.0)
        except Exception as exc:  # noqa: BLE001
            ptds_bar.abort()
            with ptds_other_lock:
                ptds_other_errors.append(f"other_ptds[{idx}]: {type(exc).__name__}: {exc}")

    other_threads = [threading.Thread(target=_other_ptds, args=(i,)) for i in range(n_other_ptds)]
    for t in other_threads:
        t.start()

    y_b = torch.empty_like(xs[1])
    for s in streams:
        runner(xs[1], outputs=y_b, stream=s)
    for s in streams:
        s.synchronize()
    for t in other_threads:
        t.join()

    normal_count = len(
        [k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch") and not isinstance(k[2], tuple)]
    )
    ptds_count = len(
        [k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch") and isinstance(k[2], tuple)]
    )
    churn_done.set()
    t_a.join()
    torch.cuda.synchronize()

    assert "exc" not in a_state, f"Thread A failed: {a_state}"
    assert a_state.get("still_cached") is True, "Thread A's 0x2 workspace entry was evicted during concurrent activity"
    assert normal_count == 8
    assert ptds_count >= len(set(ptds_tids) | {int(a_state["tid"])})
    assert ptds_other_errors == [], f"other 0x2 threads failed: {ptds_other_errors}"
    assert sum(not bool(torch.equal(t, refs[0])) for t in ya) == 0
    _native_runtime.clear_caches()


def test_workspace_lru_legacy_stream_zero_eviction_safety(tmp_path):
    """Legacy default stream 0 participates in the 8-stream LRU cap, stays exact when evicted while work is queued,
    and produces exact outputs when re-used after eviction."""
    from tilefish import _native_runtime

    m_dir = tmp_path / "manifest_ws_lru_legacy0"
    m = runtime.export(lk.desc_scale, m_dir)
    _native_runtime.clear_caches()
    runner = runtime.prepare_op(lk.desc_scale, manifest=m_dir, pin=m.digest)

    streams = _distinct_cuda_streams(8)
    rows = 64 * 256
    x0 = torch.randn((rows, 64), dtype=torch.float32, device="cuda") + 1.0
    x1 = torch.randn((rows, 64), dtype=torch.float32, device="cuda") + 2.0
    ref0, ref1 = x0 * 2.0, x1 * 2.0

    # Warm allocator on stream 0 and the 8 non-blocking streams so gated launches do not block on cudaMalloc.
    tmp_y = torch.empty_like(x0)
    runner(x0, outputs=tmp_y, stream=0)
    for s in streams:
        runner(x1, outputs=tmp_y, stream=s)
    torch.cuda.synchronize()

    legacy_key = (0, "kernel_scratch", 0)
    for attempt in range(3):
        _reset_workspace_cache()
        y0 = torch.full_like(x0, float("nan"))
        ys = [torch.full_like(x1, float("nan")) for _ in range(8)]
        done0 = torch.cuda.Event()
        with torch.cuda.stream(torch.cuda.default_stream()):
            torch.cuda._sleep(800_000_000 * (2**attempt))
            runner(x0, outputs=y0, stream=0)
            done0.record(torch.cuda.default_stream())
        assert legacy_key in _native_runtime._workspaces
        for i, s in enumerate(streams):
            runner(x1, outputs=ys[i], stream=s)
        if not done0.query():
            break
        torch.cuda.synchronize()
    else:
        pytest.fail("legacy stream 0 finished before 8 non-blocking streams evicted its workspace")

    assert legacy_key not in _native_runtime._workspaces
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8
    torch.cuda.synchronize()
    assert torch.equal(y0, ref0)
    assert all(torch.equal(t, ref1) for t in ys)

    # Re-running on legacy stream 0 after eviction produces exact output and keeps the 8-stream cap.
    y0_again = torch.full_like(x0, float("nan"))
    runner(x0, outputs=y0_again, stream=0)
    torch.cuda.synchronize()
    assert torch.equal(y0_again, ref0)
    assert legacy_key in _native_runtime._workspaces
    assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8
    _native_runtime.clear_caches()


def test_op_runner_ext_stream_lru_gpu(tmp_path, monkeypatch):
    """OpRunner's 64-entry raw-stream ExternalStream cache uses LRU eviction on real CUDA stream handles."""
    from cuda.bindings import driver as drv
    from tilefish import _cuda

    m_dir = tmp_path / "manifest_ext_lru"
    m = runtime.export(k_add_scale, m_dir)
    runner = runtime.prepare_op(k_add_scale, manifest=m_dir, pin=m.digest)

    x = torch.randn((256,), dtype=torch.float32, device="cuda")
    y = torch.randn((256,), dtype=torch.float32, device="cuda")
    ref = (x + y) * 2.0

    orig_ext = torch.cuda.ExternalStream
    ext_calls: list[int] = []

    def _counting_ext(ptr, *a, **kw):
        ext_calls.append(int(ptr))
        return orig_ext(ptr, *a, **kw)

    monkeypatch.setattr(torch.cuda, "ExternalStream", _counting_ext)

    cap = runtime._MAX_EXT_STREAM_CACHE
    raw_handles = []
    try:
        for _ in range(cap + 1):
            err_s, raw_h = drv.cuStreamCreate(int(drv.CUstream_flags.CU_STREAM_NON_BLOCKING))
            assert err_s == drv.CUresult.CUDA_SUCCESS
            raw_handles.append(raw_h)
        ptrs = [int(h) for h in raw_handles]

        for i in range(cap):
            out = runner(x, y, stream=ptrs[i])
            _cuda._check(drv.cuStreamSynchronize(raw_handles[i]), "cuStreamSynchronize")
            assert torch.equal(out, ref)
        assert len(runner._ext_streams) == cap
        assert len(ext_calls) == cap

        # Touch ptrs[0] to promote it to MRU so ptrs[1] is the LRU entry.
        out0 = runner(x, y, stream=ptrs[0])
        _cuda._check(drv.cuStreamSynchronize(raw_handles[0]), "cuStreamSynchronize")
        assert torch.equal(out0, ref)
        assert len(ext_calls) == cap

        # Adding the 65th handle evicts ptrs[1], preserving ptrs[0].
        out_last = runner(x, y, stream=ptrs[cap])
        _cuda._check(drv.cuStreamSynchronize(raw_handles[cap]), "cuStreamSynchronize")
        assert torch.equal(out_last, ref)
        assert len(runner._ext_streams) == cap
        assert ptrs[0] in runner._ext_streams
        assert ptrs[1] not in runner._ext_streams
        assert ptrs[cap] in runner._ext_streams

        # Re-calling ptrs[0] stays a cache hit without recreating ExternalStream.
        calls_before = len(ext_calls)
        out0_again = runner(x, y, stream=ptrs[0])
        _cuda._check(drv.cuStreamSynchronize(raw_handles[0]), "cuStreamSynchronize")
        assert torch.equal(out0_again, ref)
        assert len(ext_calls) == calls_before
    finally:
        for raw_h in raw_handles:
            _cuda._check(drv.cuStreamDestroy(raw_h), "cuStreamDestroy")
