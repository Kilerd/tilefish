"""A memset step in a launch plan: ``tilefish.zeros_like(x)`` in a graph body.

A memset step is ``{"kind": "memset", "args": [{"name": "dst", ...}]}``: no entry, no workspace, the dense bytes of ``dst`` (a whole buffer or a
dense view) set to zero. Both readers hold it to that (``validate_doc`` here, ``launch_plan.rs`` in Rust, the same documents through
``python_plans.json``); a host launches it as ``cuMemsetD8Async`` on the plan's stream, which a CUDA graph captures as a memset node. A plan without a
memset step is what it was (the step is additive: no schema change). Nothing here needs a GPU (``test_gpu_plan_memset.py``).
"""

import json

import gpu_kernels_plans as k
import plan_fakes
import pytest
from conftest import REPO_ROOT
from fake_torch import FakeTensor
from test_planrun import ARENA, FakeBackend, FakeProvider

import tilefish
from tilefish import Dim, InOut, Tensor, TilefishManifestError, TilefishTypeError, _native, _plan, _zero, bf16, f32, i32
from tilefish._planrun import PlanRunner

Rb = Dim("Rb", buckets=[8, 24])


class Backend(FakeBackend):
    def memset(self, dst, nbytes, stream):
        self.log.append(("memset", dst, nbytes, stream))

    def current_device(self):
        return 0

    def launches(self):
        return [e for e in self.log if e[0] in ("launch", "gemm", "copy", "memset")]


@tilefish.kernel
def scale(x: Tensor[Rb, 64, f32]) -> Tensor[Rb, 64, f32]:
    return x * 2.0


@tilefish.kernel
def add_to(acc: InOut[Tensor[Rb, 64, f32]], x: Tensor[Rb, 64, f32]):
    acc[...] = acc + x


@tilefish.graph
def zeroed_scratch(x: Tensor[Rb, 64, f32]):
    acc = tilefish.zeros_like(x)  # an intermediate of the arena
    add_to(acc, x)
    return scale(acc.live)


def test_zeros_like_is_a_memset_step_into_a_buffer_of_its_own():
    p = tilefish.plan(zeroed_scratch)
    ss = p.steps(Rb=8)
    assert [s["kind"] for s in ss] == ["memset", "kernel", "kernel"]
    assert ss[0] == {"kind": "memset", "args": [{"name": "dst", "binding": "t0"}]}
    assert {b["name"]: b["role"] for b in p.buffers}["t0"] == "intermediate"
    assert "#0 memset (memset): t0" in p.describe()


def test_the_memsets_of_zero_and_add_write_the_callers_output_and_inout_tensor_directly():
    p = tilefish.plan(k.zero_and_add)
    ss = p.steps(Rs=24)
    assert [(s["kind"], s["args"][0]["binding"]) for s in ss] == [
        ("memset", "acc"),  # the returned accumulator: the caller's output buffer itself
        ("kernel", "acc"),
        ("kernel", "acc"),
        ("memset", "state"),  # state[...] = zeros_like(state): one memset of the caller's tensor, no intermediate and no copy
        ("kernel", "state"),
        ("memset", "zeros"),  # an i32 tensor of zeros returned
    ]
    assert not [b for b in p.buffers if b["role"] == "intermediate"] and p.arena_bytes == 0
    assert {b["name"]: b["dtype"] for b in p.buffers}["zeros"] == "i32"


def test_a_zeros_like_stored_into_a_parameter_and_read_again_stays_an_intermediate_and_a_copy():
    @tilefish.graph
    def reread(x: Tensor[Rb, 64, f32], state: InOut[Tensor[Rb, 64, f32]]):
        z = tilefish.zeros_like(x)
        state[...] = z
        return scale(z)  # z is read after the store: the memset cannot write the caller's tensor instead

    ss = tilefish.plan(reread).steps(Rb=8)
    assert [s["kind"] for s in ss] == ["memset", "copy", "kernel"]
    assert ss[0]["args"][0]["binding"] == "t0" and ss[1]["args"] == [{"name": "src", "binding": "t0"}, {"name": "dst", "binding": "state"}]


def test_zeros_like_is_an_op_of_a_graph_body_and_takes_a_dtype_with_a_storage_type():
    with pytest.raises(TilefishTypeError, match="zeros_like is an op of a graph body"):

        @tilefish.kernel
        def k_(x: Tensor[Rb, 64, f32]) -> Tensor[Rb, 64, f32]:
            return tilefish.zeros_like(x)

    @tilefish.graph
    def typed(x: Tensor[Rb, 64, f32]):
        return tilefish.zeros_like(x, dtype=bf16), tilefish.zeros_like(x, dtype=i32)

    assert [b["dtype"] for b in tilefish.plan(typed).buffers if b["role"] == "output"] == ["bf16", "i32"]
    with pytest.raises(TilefishTypeError, match="zeros_like: the dtype"):

        @tilefish.graph
        def untyped(x: Tensor[Rb, 64, f32]):
            return tilefish.zeros_like(x, dtype="f32")

    with pytest.raises(TilefishTypeError, match="zeros_like: the dtype"):

        @tilefish.graph
        def mask(x: Tensor[Rb, 64, f32]):
            return tilefish.zeros_like(x, dtype=tilefish.bool_)


def test_the_reference_mode_gives_zeros():
    torch = pytest.importorskip("torch")
    x = torch.randn(8, 64)
    state = torch.full((8, 64), 7.0)
    acc, zeros = tilefish.run(k.zero_and_add, x, state, mode="reference")
    assert torch.equal(acc, x + x) and torch.equal(state, x) and torch.equal(zeros, torch.zeros(8, 64, dtype=torch.int32))


def test_the_runner_launches_a_memset_with_the_address_and_the_bytes_of_its_buffer(tmp_path):
    p = tilefish.plan(zeroed_scratch)
    exported = plan_fakes.export(p, tmp_path / "zeroed")
    assert exported.digest == p.with_manifest("sm_103", exported.manifest_digest).digest
    be = Backend()
    x = FakeTensor((24, 64), "f32", 1 << 36)
    PlanRunner(p, FakeProvider(), be).run((x,), {})
    log = be.launches()
    assert [e[0] for e in log] == ["memset", "launch", "launch"]
    off = {b["name"]: b["offset"] for b in p.buffers}
    assert log[0][1:] == (ARENA + off["t0"], 24 * 64 * 4, 7)  # dst, bytes, stream


def test_the_runner_zeroes_the_callers_tensors():
    p = tilefish.plan(k.zero_and_add)
    be = Backend()
    x, state = FakeTensor((8, 64), "f32", 1 << 36), FakeTensor((8, 64), "f32", 2 << 36)
    acc, zeros = PlanRunner(p, FakeProvider(), be).run((x, state), {})
    memsets = [e for e in be.launches() if e[0] == "memset"]
    assert [m[1:3] for m in memsets] == [(acc._ptr, 8 * 64 * 4), (state._ptr, 8 * 64 * 4), (zeros._ptr, 8 * 64 * 4)]


def test_a_tap_after_a_memset_and_a_step_alone_of_one():
    p = tilefish.plan(zeroed_scratch)
    be = Backend()
    x = FakeTensor((8, 64), "f32", 1 << 36)
    tap = FakeTensor((8, 64), "f32", 3 << 36)
    PlanRunner(p, FakeProvider(), be).run((x,), {}, taps={("t0", 0): tap})
    log = be.launches()
    assert log[0][0] == "memset" and log[1][0] == "copy" and log[1][1] == tap._ptr  # the tap copies the zeroed buffer right after the memset
    be2 = Backend()
    t0 = FakeTensor((8, 64), "f32", 4 << 36)
    PlanRunner(p, FakeProvider(), be2).run_step(0, {"t0": t0})
    assert [e for e in be2.launches()] == [("memset", t0._ptr, 8 * 64 * 4, 7)]


# -- the rules of a memset step in a document (validate_doc; the same documents go to the Rust reader through python_plans.json) ------------


def doc_of(p):
    return json.loads(json.dumps(p._doc))


def every_bucket(doc, step, change):
    for b in doc["buckets"]:
        change(b["steps"][step])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda st: st.__setitem__("entry", "memset"), "must have exactly the fields"),
        (lambda st: st.__setitem__("workspace", "workspace"), "must have exactly the fields"),
        (lambda st: st["args"][0].__setitem__("name", "src"), r"has the one argument \['dst'\]"),
        (lambda st: st["args"].append({"name": "src", "binding": "x"}), r"has the one argument \['dst'\]"),
        (lambda st: st["args"][0].__setitem__("view", {"shape": [4, 128], "strides": [1, 4], "offset": 0}), "which is not dense"),
        (lambda st: st["args"][0].__setitem__("binding", "x"), "a memset step writes 'x', whose role is input"),
    ],
)
def test_a_malformed_memset_step_is_refused(change, message):
    doc = doc_of(tilefish.plan(zeroed_scratch))
    every_bucket(doc, 0, change)
    with pytest.raises(TilefishManifestError, match=message):
        _plan.validate_doc(doc, made=True)


def test_a_memset_of_a_dense_view_is_accepted_and_makes_its_buffer_written(tmp_path):
    p = tilefish.plan(zeroed_scratch)
    doc = doc_of(p)
    for b in doc["buckets"]:
        rows = b["values"]["Rb"]
        b["steps"][0]["args"][0]["view"] = {"shape": [rows // 2, 64], "strides": [64, 1], "offset": 64}
    _plan.validate_doc(doc, made=True)
    exported = plan_fakes.export(p, tmp_path / "zeroed")
    doc = exported.doc
    for b in doc["buckets"]:
        b["steps"][0]["args"][0]["binding"] = "out0"  # the memset now writes the result first: t0 is read before it is written
    with pytest.raises(TilefishManifestError, match="reads 't0' before any step has written it"):
        _plan.check_against_manifest(doc, exported.manifest)


def test_a_memset_in_one_bucket_only_is_refused():
    doc = doc_of(tilefish.plan(zeroed_scratch))
    doc["buckets"][1]["steps"].insert(1, {"kind": "memset", "args": [{"name": "dst", "binding": "t0"}]})
    with pytest.raises(TilefishManifestError, match="every bucket must have the same number of steps"):
        _plan.validate_doc(doc, made=True)


# -- embedded zeroing kernel parity between Python and Rust hosts (no GPU needed) ----------------------------------------------------------


def test_zero_ptx_matches_rust_crate():
    """The embedded zeroing PTX is identical character for character in Python and Rust."""
    rust_ptx = (REPO_ROOT / "crates" / "tilefish" / "src" / "zero.ptx").read_text()
    assert _zero.ZERO_PTX == rust_ptx
    assert ".version 7.0" in _zero.ZERO_PTX
    assert ".target sm_70" in _zero.ZERO_PTX
    assert ".visible .entry tilefish_zero_v4(" in _zero.ZERO_PTX
    assert ".visible .entry tilefish_zero_bytes(" in _zero.ZERO_PTX


def test_zero_threshold_and_launch_geometry_match_rust():
    """Threshold constant and (mode, grid_x, block_x, count) launch geometry match Rust exactly."""
    assert _zero.ZERO_KERNEL_MAX_BYTES == _native.ZERO_KERNEL_MAX_BYTES == (1 << 20)
    limit = _zero.ZERO_KERNEL_MAX_BYTES
    addrs = [0, 0x1000, 0x1001, 0x1002, 0x1004, 0x1007, 0x1008, 0x100F, (1 << 40) + 0x100, (1 << 40) + 0x103]
    sizes = [
        0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 64, 512, 528, 4096, 4097, 4112,
        65536, limit - 16, limit - 1, limit, limit + 1, limit + 16, 4 * limit,
    ]
    for dst in addrs:
        for nbytes in sizes:
            py_plan = _zero.plan_zero(dst, nbytes)
            rs_plan = _native.plan_zero(dst, nbytes)
            assert py_plan == rs_plan, f"mismatch at dst={dst:#x}, nbytes={nbytes}: py={py_plan} rs={rs_plan}"
            mode, grid_x, block_x, count = py_plan
            if nbytes == 0:
                assert mode == "noop"
            elif nbytes > limit:
                assert mode == "memset" and count == nbytes
            else:
                expected_mode = "v4" if ((dst | nbytes) & 15) == 0 else "bytes"
                assert mode == expected_mode
                assert 1 <= grid_x <= _zero.ZERO_MAX_BLOCKS
                assert 32 <= block_x <= _zero.ZERO_MAX_THREADS and block_x % 32 == 0


def test_plan_runner_warms_memset_only_for_small_buffers():
    """PlanRunner._build calls Backend.warm_memset iff a memset step is <= ZERO_KERNEL_MAX_BYTES."""

    class CountingBackend(Backend):
        def __init__(self):
            super().__init__()
            self.warm_memset_calls = []

        def warm_memset(self, index):
            self.warm_memset_calls.append(index)

    small_plan = tilefish.plan(zeroed_scratch)
    be_small = CountingBackend()
    PlanRunner(small_plan, FakeProvider(), be_small).prepare(0)
    assert len(be_small.warm_memset_calls) == len(small_plan.buckets())

    @tilefish.graph
    def large_zero(x: Tensor[512, 1024, f32]):
        return tilefish.zeros_like(x)  # 512 * 1024 * 4 = 2 MiB > 1 MiB threshold

    large_plan = tilefish.plan(large_zero)
    be_large = CountingBackend()
    PlanRunner(large_plan, FakeProvider(), be_large).prepare(0)
    assert be_large.warm_memset_calls == []


def test_ptx_jit_fallback_codes_match_rust_crate():
    """Python and Rust agree on the exact set of CUDA driver status codes that trigger PTX JIT fallback."""
    expected = {209, 218, 221, 222, 223}
    for code in range(1000):
        py_ok = _zero.is_ptx_jit_fallback_code(code)
        rs_ok = _native.is_ptx_jit_fallback_code(code)
        assert py_ok == rs_ok, f"fallback code mismatch for {code}: py={py_ok} rs={rs_ok}"
        assert py_ok == (code in expected), f"unexpected fallback classification for code={code}"


def test_zero_ptx_jit_fallback_caches_per_context_and_propagates_non_jit_errors(monkeypatch):
    """When PTX JIT fails with a JIT error code, Python falls back to cuMemsetD8Async, unloads any partial
    library/module, emits a one-time RuntimeWarning per context without retrying, skips loading/unloading
    when called on an unwarmed capturing stream, and still raises on non-JIT errors."""
    import enum
    import warnings
    from tilefish import TilefishRuntimeError, _cuda

    class FakeCUresult(enum.IntEnum):
        CUDA_SUCCESS = 0
        CUDA_ERROR_OUT_OF_MEMORY = 2
        CUDA_ERROR_INVALID_CONTEXT = 201
        CUDA_ERROR_NO_BINARY_FOR_GPU = 209
        CUDA_ERROR_INVALID_PTX = 218
        CUDA_ERROR_JIT_COMPILER_NOT_FOUND = 221
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222
        CUDA_ERROR_JIT_COMPILATION_DISABLED = 223
        CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = 900

    class FakeCaptureStatus(enum.IntEnum):
        CU_STREAM_CAPTURE_STATUS_NONE = 0
        CU_STREAM_CAPTURE_STATUS_ACTIVE = 1

    class FakeDriver:
        CUresult = FakeCUresult
        CUstreamCaptureStatus = FakeCaptureStatus
        CUcontext = int
        CUdeviceptr = int
        CUstream = int

        def __init__(self, *, fail_at: str, fail_code: FakeCUresult, use_library: bool = True, capturing: bool = False):
            self.fail_at = fail_at
            self.fail_code = fail_code
            self.capturing = capturing
            self.sync_err = FakeCUresult.CUDA_SUCCESS
            self.sync_calls = 0
            self.cur_ctx = 0x100
            self.cur_ctx_id = 1001
            self.load_attempts = 0
            self.unloaded_libs = 0
            self.unloaded_mods = 0
            self.memset_calls: list[tuple[int, int, int]] = []
            self.launch_calls = 0
            if not use_library:
                self.cuLibraryLoadData = None  # triggers hasattr False via __getattribute__ below

        def __getattribute__(self, name):
            val = super().__getattribute__(name)
            if name in ("cuLibraryLoadData", "cuLibraryGetKernel", "cuKernelGetFunction") and val is None:
                raise AttributeError(name)
            return val

        def cuStreamIsCapturing(self, stream):
            status = (
                FakeCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
                if self.capturing
                else FakeCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
            )
            return (FakeCUresult.CUDA_SUCCESS, status)

        def cuCtxGetCurrent(self):
            return (FakeCUresult.CUDA_SUCCESS, self.cur_ctx)

        def cuCtxGetDevice(self):
            return (FakeCUresult.CUDA_SUCCESS, 0)

        def cuCtxGetId(self, ctx):
            return (FakeCUresult.CUDA_SUCCESS, self.cur_ctx_id)

        def cuCtxSynchronize(self):
            self.sync_calls += 1
            return (self.sync_err,)

        def cuDeviceGet(self, ordinal):
            return (FakeCUresult.CUDA_SUCCESS, ordinal)

        def cuDevicePrimaryCtxRetain(self, dev):
            return (FakeCUresult.CUDA_SUCCESS, 0x100)

        def cuDevicePrimaryCtxRelease(self, dev):
            return (FakeCUresult.CUDA_SUCCESS,)

        def cuCtxPushCurrent(self, ctx):
            return (FakeCUresult.CUDA_SUCCESS,)

        def cuCtxPopCurrent(self):
            return (FakeCUresult.CUDA_SUCCESS, self.cur_ctx)

        def cuLibraryLoadData(self, *args):
            self.load_attempts += 1
            if self.fail_at == "load_lib":
                return (self.fail_code, 0)
            return (FakeCUresult.CUDA_SUCCESS, 0xAAA)

        def cuLibraryGetKernel(self, lib, name):
            if self.fail_at == "get_kernel":
                return (self.fail_code, 0)
            return (FakeCUresult.CUDA_SUCCESS, 0xBBB if b"v4" in name else 0xBBC)

        def cuKernelGetFunction(self, k):
            if self.fail_at == "get_func":
                return (self.fail_code, 0)
            return (FakeCUresult.CUDA_SUCCESS, k + 0x100)

        def cuLibraryUnload(self, lib):
            self.unloaded_libs += 1
            return (FakeCUresult.CUDA_SUCCESS,)

        def cuModuleLoadData(self, *args):
            self.load_attempts += 1
            if self.fail_at == "load_mod":
                return (self.fail_code, 0)
            return (FakeCUresult.CUDA_SUCCESS, 0xDDD)

        def cuModuleGetFunction(self, mod, name):
            if self.fail_at == "mod_get_func":
                return (self.fail_code, 0)
            return (FakeCUresult.CUDA_SUCCESS, 0xE01 if b"v4" in name else 0xE02)

        def cuModuleUnload(self, mod):
            self.unloaded_mods += 1
            return (FakeCUresult.CUDA_SUCCESS,)

        def cuFuncLoad(self, fn):
            if self.fail_at == "func_load":
                return (self.fail_code, )
            return (FakeCUresult.CUDA_SUCCESS,)

        def cuLaunchKernel(self, *args):
            self.launch_calls += 1
            return (FakeCUresult.CUDA_SUCCESS,)

        def cuMemsetD8Async(self, dst, val, nbytes, stream):
            assert val == 0
            self.memset_calls.append((int(dst), int(nbytes), int(stream)))
            return (FakeCUresult.CUDA_SUCCESS,)

    def reset_zero_state():
        with _zero._lock:
            _zero._libraries.clear()
            _zero._ctx_funcs.clear()
            _zero._fallback_ctxs.clear()
            _zero._deferred_unload_libs.clear()
            _zero._deferred_unload_mods.clear()
            _zero._ctx_fast.clear()
        _zero._cached_drv = None

    try:
        # 1. JIT disabled at cuLibraryGetKernel -> defers unloading partial CUlibrary until unload_all(),
        #    emits 1 RuntimeWarning, caches fallback per ctx, no retries and no repeat warnings.
        reset_zero_state()
        fake = FakeDriver(fail_at="get_kernel", fail_code=FakeCUresult.CUDA_ERROR_JIT_COMPILATION_DISABLED)
        monkeypatch.setattr(_cuda, "_driver", lambda: fake)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _cuda.warm_zero()
            assert len(caught) == 1
            assert issubclass(caught[0].category, RuntimeWarning)
            assert "CUDA_ERROR_JIT_COMPILATION_DISABLED" in str(caught[0].message)
            assert "223" in str(caught[0].message)
            assert fake.load_attempts == 1
            assert fake.unloaded_libs == 0, "must defer cuLibraryUnload so concurrent thread captures stay valid"
            assert len(_zero._deferred_unload_libs) == 1
            assert not _zero._libraries
            assert 1001 in _zero._fallback_ctxs

            _cuda.memset_async(0x4000, 512, 7)
            _cuda.memset_async(0x4000, 4096, 7)
            _cuda.warm_zero()
            assert len(caught) == 1, "must warn only once per context"
            assert fake.load_attempts == 1, "must not retry PTX JIT in the same context"
            assert fake.unloaded_libs == 0
            assert fake.launch_calls == 0
            assert fake.memset_calls == [(0x4000, 512, 7), (0x4000, 4096, 7)]

            # Distinct context attempts its own load and emits its own one-time warning.
            fake.cur_ctx = 0x200
            fake.cur_ctx_id = 2002
            _cuda.memset_async(0x5000, 256, 8)
            assert len(caught) == 2
            assert fake.load_attempts == 2
            assert fake.unloaded_libs == 0
            assert len(_zero._deferred_unload_libs) == 2
            assert 2002 in _zero._fallback_ctxs

        # unload_all drains deferred handles and clears negative cache cleanly.
        _zero.unload_all()
        assert fake.unloaded_libs == 2
        assert not _zero._deferred_unload_libs
        assert not _zero._fallback_ctxs and not _zero._ctx_fast

        # Under -W error, fallback still succeeds (logs instead of breaking execution).
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _cuda.memset_async(0x5500, 128, 8)
        assert 2002 in _zero._fallback_ctxs
        assert fake.memset_calls[-1] == (0x5500, 128, 8)
        assert len(_zero._deferred_unload_libs) == 1

        # unload_all clears deferred handles and negative cache cleanly.
        _zero.unload_all()
        assert fake.unloaded_libs == 3
        assert not _zero._deferred_unload_libs
        assert not _zero._fallback_ctxs and not _zero._ctx_fast

        # 2. Unwarmed capturing stream -> skips load/unload completely and emits cuMemsetD8Async directly
        #    so outer capture is never invalidated and the context cache is untouched.
        reset_zero_state()
        fake_cap = FakeDriver(
            fail_at="get_kernel", fail_code=FakeCUresult.CUDA_ERROR_JIT_COMPILATION_DISABLED, capturing=True
        )
        monkeypatch.setattr(_cuda, "_driver", lambda: fake_cap)
        with warnings.catch_warnings(record=True) as cap_warns:
            warnings.simplefilter("always")
            _cuda.memset_async(0x5800, 1000, 12)
        assert cap_warns == []
        assert fake_cap.load_attempts == 0 and fake_cap.unloaded_libs == 0
        assert fake_cap.memset_calls == [(0x5800, 1000, 12)]
        assert not _zero._fallback_ctxs and not _zero._ctx_fast and not _zero._deferred_unload_libs

        # 3. Eager fallback on a non-capturing stream B while stream A is capturing on this thread:
        #    cuLibraryUnload must NOT be called synchronously (which would invalidate stream A's capture),
        #    and is only unloaded later on unload_all().
        reset_zero_state()
        fake_cross = FakeDriver(
            fail_at="get_kernel", fail_code=FakeCUresult.CUDA_ERROR_JIT_COMPILATION_DISABLED, capturing=False
        )
        monkeypatch.setattr(_cuda, "_driver", lambda: fake_cross)
        with pytest.warns(RuntimeWarning, match="223"):
            _cuda.memset_async(0x5900, 256, 13)
        assert fake_cross.load_attempts == 1
        assert fake_cross.unloaded_libs == 0
        assert len(_zero._deferred_unload_libs) == 1
        assert fake_cross.memset_calls == [(0x5900, 256, 13)]
        _zero.unload_all()
        assert fake_cross.unloaded_libs == 1
        assert not _zero._deferred_unload_libs

        # 4. JIT disabled at cuFuncLoad (CUlibrary path) -> defers partial CUlibrary unload, falls back cleanly.
        reset_zero_state()
        fake_fl = FakeDriver(fail_at="func_load", fail_code=FakeCUresult.CUDA_ERROR_UNSUPPORTED_PTX_VERSION)
        monkeypatch.setattr(_cuda, "_driver", lambda: fake_fl)
        with pytest.warns(RuntimeWarning, match="222"):
            _cuda.memset_async(0x6000, 128, 9)
        assert fake_fl.load_attempts == 1 and fake_fl.unloaded_libs == 0
        assert len(_zero._deferred_unload_libs) == 1
        assert fake_fl.memset_calls == [(0x6000, 128, 9)]
        _zero.unload_all()
        assert fake_fl.unloaded_libs == 1

        # 5. JIT disabled on legacy CUmodule path -> defers partial CUmodule unload, falls back cleanly.
        reset_zero_state()
        fake_mod = FakeDriver(
            fail_at="func_load", fail_code=FakeCUresult.CUDA_ERROR_JIT_COMPILATION_DISABLED, use_library=False
        )
        monkeypatch.setattr(_cuda, "_driver", lambda: fake_mod)
        with pytest.warns(RuntimeWarning, match="223"):
            _cuda.memset_async(0x7000, 64, 10)
        assert fake_mod.load_attempts == 1 and fake_mod.unloaded_mods == 0
        assert len(_zero._deferred_unload_mods) == 1
        assert fake_mod.memset_calls == [(0x7000, 64, 10)]
        _zero.unload_all()
        assert fake_mod.unloaded_mods == 1
        assert not _zero._deferred_unload_mods

        # 6. Non-JIT error (OOM / INVALID_CONTEXT) MUST propagate, defer partial unload, and NOT cache fallback.
        for fatal in (FakeCUresult.CUDA_ERROR_OUT_OF_MEMORY, FakeCUresult.CUDA_ERROR_INVALID_CONTEXT):
            reset_zero_state()
            fake_err = FakeDriver(fail_at="get_kernel", fail_code=fatal)
            monkeypatch.setattr(_cuda, "_driver", lambda: fake_err)
            with pytest.raises(TilefishRuntimeError):
                _cuda.warm_zero()
            assert fake_err.unloaded_libs == 0
            assert len(_zero._deferred_unload_libs) == 1
            assert not _zero._fallback_ctxs and not _zero._ctx_fast
            with pytest.raises(TilefishRuntimeError):
                _cuda.memset_async(0x8000, 512, 11)
            assert fake_err.load_attempts == 2, "fatal non-JIT error must not be cached as fallback"
            assert fake_err.unloaded_libs == 0
            assert len(_zero._deferred_unload_libs) == 2
            assert fake_err.memset_calls == []
            _zero.unload_all()
            assert fake_err.unloaded_libs == 2
            assert not _zero._deferred_unload_libs

        # 7. Rust-only deferred handles (Python caches empty): unload_all must still synchronize the
        #    current context before calling _unload_rust_deferred(), so calling unload_all during a
        #    CUDA graph capture raises TilefishRuntimeError without silently dropping/leaking Rust handles.
        reset_zero_state()
        fake_rs = FakeDriver(fail_at="none", fail_code=FakeCUresult.CUDA_SUCCESS)
        fake_rs.sync_err = FakeCUresult.CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
        rust_pending = [1]
        rust_unload_calls = [0]
        monkeypatch.setattr(_cuda, "_driver", lambda: fake_rs)
        monkeypatch.setattr(_zero, "_rust_deferred_count", lambda: rust_pending[0])

        def fake_unload_rust():
            rust_unload_calls[0] += 1
            rust_pending[0] = 0

        monkeypatch.setattr(_zero, "_unload_rust_deferred", fake_unload_rust)
        with pytest.raises(TilefishRuntimeError, match="cuCtxSynchronize"):
            _zero.unload_all()
        assert fake_rs.sync_calls == 1
        assert rust_unload_calls[0] == 0, "must not unload Rust deferred handles when cuCtxSynchronize fails"
        assert rust_pending[0] == 1

        # Once capture ends (sync succeeds), unload_all drains the Rust deferred handles cleanly.
        fake_rs.sync_err = FakeCUresult.CUDA_SUCCESS
        _zero.unload_all()
        assert fake_rs.sync_calls == 2
        assert rust_unload_calls[0] == 1
        assert rust_pending[0] == 0
    finally:
        reset_zero_state()


def test_native_runtime_load_zero_kernels_retains_and_clear_caches_synchronizes_before_drop(monkeypatch):
    """_native_runtime.load_zero_kernels caches per device (skipping None fallback), and clear_caches()
    synchronizes cached devices before dropping zeroing kernel handles (leaving them intact if sync raises)."""
    import sys

    from tilefish import _native_runtime

    events: list[str] = []

    class FakeZeroHandle:
        def __del__(self) -> None:
            events.append("drop_zero")

    class FakeCtx:
        def __init__(self) -> None:
            self.load_calls = 0
            self.return_none = False
            self.fail_sync = False

        def try_load_zero_kernels(self):
            self.load_calls += 1
            if self.return_none:
                return None
            return FakeZeroHandle()

        def synchronize(self) -> None:
            events.append("sync_ctx")
            if self.fail_sync:
                raise RuntimeError("capture active")

        def __del__(self) -> None:
            events.append("drop_ctx")

    ctx_box: list[FakeCtx] = [FakeCtx()]

    def fake_context_for(dev: int):
        ctx = ctx_box[0]
        _native_runtime._contexts[dev] = ctx
        return ctx

    # Ensure torch CUDA sync branch is not taken so we deterministically exercise ctx.synchronize().
    class FakeTorchCuda:
        @staticmethod
        def is_initialized() -> bool:
            return False

    class FakeTorchMod:
        cuda = FakeTorchCuda

    _native_runtime.clear_caches()
    monkeypatch.setattr(_native_runtime, "context_for", fake_context_for)
    monkeypatch.setitem(sys.modules, "torch", FakeTorchMod)

    try:
        # 1. None (PTX JIT fallback) is not stored in _zero_kernels.
        ctx_box[0].return_none = True
        assert _native_runtime.load_zero_kernels(0) is None
        assert not _native_runtime._zero_kernels
        assert ctx_box[0].load_calls == 1

        # 2. Loaded handle is cached per device and reused without reloading.
        ctx_box[0].return_none = False
        h1 = _native_runtime.load_zero_kernels(0)
        assert isinstance(h1, FakeZeroHandle)
        assert _native_runtime._zero_kernels[0] is h1
        assert _native_runtime.load_zero_kernels(0) is h1
        assert ctx_box[0].load_calls == 2

        # 3. If synchronize fails (e.g., active capture), clear_caches must not clear or drop the handle.
        del h1
        ctx_box[0].fail_sync = True
        with pytest.raises(RuntimeError, match="capture active"):
            _native_runtime.clear_caches()
        assert 0 in _native_runtime._zero_kernels
        assert events == ["sync_ctx"]

        # 4. Once synchronize succeeds, device is synchronized before handles drop, and handles drop before contexts.
        events.clear()
        ctx_box[0].fail_sync = False
        ctx_box.clear()
        _native_runtime.clear_caches()
        assert not _native_runtime._zero_kernels
        assert not _native_runtime._contexts
        assert events == ["sync_ctx", "drop_zero", "drop_ctx"]
    finally:
        if ctx_box:
            ctx_box[0].fail_sync = False
        _native_runtime.clear_caches()
