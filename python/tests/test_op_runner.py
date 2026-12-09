"""CPU unit tests for `OwnedTensor::from_py` fast/slow paths, `_load_manifest` stat dedup,
`Manifest._verified_digest`, and `tilefish.runtime.prepare_op` validation.
"""

import os
from types import SimpleNamespace

import pytest
from built_fakes import fake_build, rowop, scale

import tilefish
from tilefish import (
    Dim,
    Manifest,
    Tensor,
    TilefishManifestError,
    TilefishRuntimeError,
    TilefishTypeError,
    _native,
    bf16,
    runtime,
)
from tilefish.aot import compile_specs, write_manifest


class _FakeStorage:
    def __init__(self, ptr: int, nbytes: int, counter: dict) -> None:
        self._ptr = ptr
        self._nbytes = nbytes
        self._counter = counter

    def data_ptr(self) -> int:
        self._counter["storage_data_ptr"] += 1
        return self._ptr

    def nbytes(self) -> int:
        self._counter["storage_nbytes"] += 1
        return self._nbytes


class _FakeCudaTensor:
    """Minimal duck-typed CUDA tensor to exercise every branch of `OwnedTensor::from_py` on CPU."""

    def __init__(
        self,
        shape,
        *,
        dtype: str = "torch.float32",
        ptr: int = 0x10000,
        device_index: int = 0,
        is_cuda: bool = True,
        device_type: str = "cuda",
        contiguous: bool = True,
        offset: int = 0,
        strides=None,
        storage_ptr: int | None = None,
        storage_nbytes: int = 4096,
        neg: bool = False,
        conj: bool = False,
        has_neg_conj: bool = True,
        has_is_cuda: bool = True,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self._ptr = ptr
        self._device_index = device_index
        self._is_cuda = is_cuda
        self._device_type = device_type
        self._contiguous = contiguous
        self._offset = offset
        self._strides = tuple(strides) if strides is not None else (1,) * len(self.shape)
        self._storage_ptr = ptr if storage_ptr is None else storage_ptr
        self._storage_nbytes = storage_nbytes
        self._neg = neg
        self._conj = conj
        self.calls = {
            "stride": 0,
            "untyped_storage": 0,
            "storage_data_ptr": 0,
            "storage_nbytes": 0,
            "data_ptr": 0,
            "is_neg": 0,
            "is_conj": 0,
        }
        if has_is_cuda:
            self.is_cuda = is_cuda
        if has_neg_conj:
            self.is_neg = self._is_neg_impl
            self.is_conj = self._is_conj_impl

    def get_device(self) -> int:
        return self._device_index

    def element_size(self) -> int:
        return {"torch.bfloat16": 2, "torch.float16": 2, "torch.float32": 4, "torch.int32": 4, "torch.int64": 8}.get(str(self.dtype), 1)

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def device(self):
        return SimpleNamespace(type=self._device_type, index=self._device_index)

    def _is_neg_impl(self) -> bool:
        self.calls["is_neg"] += 1
        return self._neg

    def _is_conj_impl(self) -> bool:
        self.calls["is_conj"] += 1
        return self._conj

    def storage_offset(self) -> int:
        return self._offset

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        self.calls["data_ptr"] += 1
        return self._ptr

    def stride(self):
        self.calls["stride"] += 1
        return self._strides

    def untyped_storage(self):
        self.calls["untyped_storage"] += 1
        return _FakeStorage(self._storage_ptr, self._storage_nbytes, self.calls)


# -- OwnedTensor::from_py fast and slow paths ----------------------------------------------------------------


def test_owned_tensor_fast_path_skips_stride_and_storage_ptr_but_checks_nbytes():
    t = _FakeCudaTensor((4, 8), dtype="torch.bfloat16", ptr=0x20000, device_index=0, storage_nbytes=64)
    addr, len_bytes, dev, dt, shape, strides, offset = _native._tensor_meta(t)
    assert (addr, len_bytes, dev, dt, shape, strides, offset) == (0x20000, 64, 0, "bf16", [4, 8], None, 0)
    assert t.calls["stride"] == 0
    assert t.calls["storage_data_ptr"] == 0
    assert t.calls["untyped_storage"] == 1
    assert t.calls["storage_nbytes"] == 1
    assert t.calls["is_neg"] == 1
    assert t.calls["is_conj"] == 1

    # Contiguous offset-0 sub-view of a larger storage preserves storage_nbytes as len_bytes.
    sub = _FakeCudaTensor((4,), dtype="torch.float32", ptr=0x30000, device_index=0, storage_nbytes=128)
    assert _native._tensor_meta(sub) == (0x30000, 128, 0, "f32", [4], None, 0)


@pytest.mark.parametrize(
    "torch_dtype, canonical, itemsize",
    [
        ("torch.bfloat16", "bf16", 2),
        ("torch.float16", "f16", 2),
        ("torch.float32", "f32", 4),
        ("torch.int32", "i32", 4),
        ("torch.int64", "i64", 8),
        ("torch.uint8", "u8", 1),
        ("torch.float8_e4m3fn", "e4m3", 1),
        ("torch.float8_e5m2", "e5m2", 1),
    ],
)
def test_owned_tensor_all_supported_dtypes(torch_dtype, canonical, itemsize):
    t = _FakeCudaTensor((3, 5), dtype=torch_dtype, ptr=0x40000, storage_nbytes=15 * itemsize)
    addr, len_bytes, dev, dt, shape, strides, offset = _native._tensor_meta(t)
    assert (addr, len_bytes, dev, dt, shape, strides, offset) == (0x40000, 15 * itemsize, 0, canonical, [3, 5], None, 0)


def test_owned_tensor_0d_0elem_inline_and_heap_shapes():
    # 0D DevScalar tensor: 1 element
    t0 = _FakeCudaTensor((), dtype="torch.int32", ptr=0x1000, storage_nbytes=4)
    assert _native._tensor_meta(t0) == (0x1000, 4, 0, "i32", [], None, 0)
    assert t0.calls["stride"] == 0
    assert t0.calls["storage_data_ptr"] == 0

    # 0-element tensor: ptr=0 allowed, len_bytes=storage_nbytes
    te = _FakeCudaTensor((0, 4), dtype="torch.float32", ptr=0, storage_nbytes=0)
    assert _native._tensor_meta(te) == (0, 0, 0, "f32", [0, 4], None, 0)

    # 8D inline shape
    t8 = _FakeCudaTensor((1, 2, 1, 2, 1, 2, 1, 2), dtype="torch.uint8", ptr=0x5000, storage_nbytes=16)
    assert _native._tensor_meta(t8) == (0x5000, 16, 0, "u8", [1, 2, 1, 2, 1, 2, 1, 2], None, 0)

    # 9D heap shape fallback
    t9 = _FakeCudaTensor((1, 1, 1, 1, 1, 1, 1, 2, 3), dtype="torch.uint8", ptr=0x6000, storage_nbytes=6)
    assert _native._tensor_meta(t9) == (0x6000, 6, 0, "u8", [1, 1, 1, 1, 1, 1, 1, 2, 3], None, 0)


def test_owned_tensor_rejects_shrunk_storage():
    # Fast path: contiguous offset-0 tensor whose storage was shrunk to a smaller non-zero size
    shrunk = _FakeCudaTensor((1024,), dtype="torch.float32", ptr=0x10000, storage_nbytes=16)
    with pytest.raises(TilefishTypeError, match=r"reaches 4096 bytes into its storage.*holds 16 bytes"):
        _native._tensor_meta(shrunk)

    # Fast path: storage shrunk to 0 while data_ptr is still non-zero
    shrunk_zero = _FakeCudaTensor((4,), dtype="torch.float32", ptr=0x10000, storage_nbytes=0)
    with pytest.raises(TilefishTypeError, match=r"reaches 16 bytes into its storage.*holds 0 bytes"):
        _native._tensor_meta(shrunk_zero)

    # Slow path: non-zero storage_offset reaching past resized storage
    shrunk_off = _FakeCudaTensor((4,), dtype="torch.float32", ptr=0x10010, offset=4, strides=(1,), storage_ptr=0x10000, storage_nbytes=16)
    with pytest.raises(TilefishTypeError, match=r"reaches 32 bytes into its storage.*holds 16 bytes"):
        _native._tensor_meta(shrunk_off)

    # Slow path: non-contiguous strided view reaching past resized storage
    shrunk_strided = _FakeCudaTensor(
        (4, 2), dtype="torch.float32", ptr=0x20000, contiguous=False, strides=(4, 1), storage_ptr=0x20000, storage_nbytes=32
    )
    with pytest.raises(TilefishTypeError, match=r"reaches 56 bytes into its storage.*holds 32 bytes"):
        _native._tensor_meta(shrunk_strided)


def test_owned_tensor_slow_path_offset_and_non_contiguous():
    # Non-zero storage_offset -> slow path
    t_off = _FakeCudaTensor(
        (4,), dtype="torch.float32", ptr=0x10010, offset=4, strides=(1,), storage_ptr=0x10000, storage_nbytes=64
    )
    assert _native._tensor_meta(t_off) == (0x10000, 64, 0, "f32", [4], [1], 4)
    assert t_off.calls["stride"] == 1
    assert t_off.calls["untyped_storage"] == 1

    # Non-contiguous view -> slow path
    t_nc = _FakeCudaTensor(
        (4, 2), dtype="torch.float32", ptr=0x20000, contiguous=False, strides=(1, 4), storage_ptr=0x20000, storage_nbytes=32
    )
    assert _native._tensor_meta(t_nc) == (0x20000, 32, 0, "f32", [4, 2], [1, 4], 0)
    assert t_nc.calls["stride"] == 1
    assert t_nc.calls["untyped_storage"] == 1


def test_owned_tensor_rejects_neg_conj_null_ptr_bad_strides_and_cpu():
    with pytest.raises(TilefishTypeError, match="negated view"):
        _native._tensor_meta(_FakeCudaTensor((4,), neg=True))
    with pytest.raises(TilefishTypeError, match="conjugated view"):
        _native._tensor_meta(_FakeCudaTensor((4,), conj=True))
    with pytest.raises(TilefishTypeError, match="data pointer is 0"):
        _native._tensor_meta(_FakeCudaTensor((4,), ptr=0))
    with pytest.raises(TilefishTypeError, match="storage data pointer is 0"):
        _native._tensor_meta(_FakeCudaTensor((4,), contiguous=False, ptr=0, storage_ptr=0))
    with pytest.raises(TilefishRuntimeError, match="negative tensor strides"):
        _native._tensor_meta(_FakeCudaTensor((4,), contiguous=False, strides=(-1,)))
    with pytest.raises(TilefishRuntimeError, match="negative storage_offset"):
        _native._tensor_meta(_FakeCudaTensor((4,), offset=-1))
    with pytest.raises(TilefishRuntimeError, match="expected a CUDA tensor"):
        _native._tensor_meta(_FakeCudaTensor((4,), is_cuda=False, device_type="cpu"))
    with pytest.raises(TilefishRuntimeError, match="expected a CUDA tensor"):
        _native._tensor_meta(_FakeCudaTensor((4,), has_is_cuda=False, device_type="cpu"))
    with pytest.raises(TilefishTypeError, match="tensor-like object"):
        _native._tensor_meta(42)

    # Stand-in without is_neg/is_conj and without is_cuda still works via `.device`.
    minimal = _FakeCudaTensor((2, 2), has_neg_conj=False, has_is_cuda=False, ptr=0x8000, storage_nbytes=16)
    assert _native._tensor_meta(minimal) == (0x8000, 16, 0, "f32", [2, 2], None, 0)


def test_owned_tensor_dict_path():
    d = {
        "addr": 0x9000,
        "len_bytes": 128,
        "device": 1,
        "dtype": "bf16",
        "shape": [8, 8],
        "offset": 0,
        "access": "in",
    }
    assert _native._tensor_meta(d) == (0x9000, 128, 1, "bf16", [8, 8], None, 0)


# -- _load_manifest single stat and Manifest._verified_digest ------------------------------------------------


def _write_fake_manifest(tmp_path):
    built = [fake_build(s) for s in compile_specs(scale)] + [fake_build(s) for s in compile_specs(rowop)]
    write_manifest(built, tmp_path / "manifest.json", cubins=True)
    return tmp_path


def test_load_manifest_calls_stat_once_per_file(tmp_path, monkeypatch):
    d = _write_fake_manifest(tmp_path)
    runtime.clear_caches()
    real_scandir = os.scandir
    stat_counts: list[int] = []

    class _CountingEntry:
        def __init__(self, inner):
            self._inner = inner
            self.name = inner.name

        def is_file(self):
            return self._inner.is_file()

        def stat(self):
            stat_counts.append(1)
            return self._inner.stat()

    class _CountingScan:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __iter__(self):
            for e in self._inner:
                yield _CountingEntry(e)

    monkeypatch.setattr(os, "scandir", lambda p: _CountingScan(real_scandir(p)))
    n_files = sum(1 for p in d.iterdir() if p.is_file())
    m = runtime._load_manifest(d)
    assert len(stat_counts) == n_files
    assert m._verified_digest == m.digest
    # Mutating `m.doc` in memory is still caught by `m.digest` (preserves test_manifest.py contract).
    m_copy = Manifest.load(d)
    assert m_copy._verified_digest == m_copy.digest
    m_copy.doc["kernels"][0]["shared"] = float("nan")
    with pytest.raises(TilefishManifestError, match="cannot be digested"):
        _ = m_copy.digest


# -- prepare_op validation (CPU, no GPU needed) --------------------------------------------------------------


def test_prepare_op_validates_op_and_trust_anchor(tmp_path):
    d = _write_fake_manifest(tmp_path)
    m = Manifest.load(d)

    n = Dim("n", buckets=[64], divisible_by=16)

    @tilefish.graph
    def g(x: Tensor[n, bf16]) -> Tensor[n, bf16]:
        return scale(x)

    with pytest.raises(TilefishRuntimeError, match="tilefish.runtime.prepare"):
        runtime.prepare_op(g, manifest=d, pin=m.digest)
    with pytest.raises(TilefishRuntimeError, match="takes a kernel or an extern"):
        runtime.prepare_op("not_an_op", manifest=d, pin=m.digest)
    with pytest.raises(TilefishRuntimeError, match="manifest="):
        runtime.prepare_op(scale, manifest=None, trust_directory=True)
    with pytest.raises(TilefishRuntimeError, match="trust anchor"):
        runtime.prepare_op(scale, manifest=d)
    with pytest.raises(TilefishRuntimeError, match="not both"):
        runtime.prepare_op(scale, manifest=d, pin=m.digest, trust_directory=True)
    with pytest.raises(TilefishRuntimeError, match="64 lowercase hex"):
        runtime.prepare_op(scale, manifest=d, pin="bad")
    with pytest.raises(TilefishRuntimeError, match="True or False"):
        runtime.prepare_op(scale, manifest=d, trust_directory="yes")  # type: ignore[arg-type]
    with pytest.raises(TilefishManifestError, match="not the manifest that was pinned"):
        runtime.prepare_op(scale, manifest=d, pin="0" * 64)

    # Tampered cubin on disk is rejected before touching CUDA.
    cubin = next(d.glob("*.cubin"))
    cubin.write_bytes(cubin.read_bytes() + b"\x00")
    runtime.clear_caches()
    with pytest.raises(TilefishManifestError):
        runtime.prepare_op(scale, manifest=d, trust_directory=True)


def test_prepare_op_and_run_accept_plan_set_pin_cpu(tmp_path, monkeypatch):
    """`pin=` accepts `PlanSet.digest` for a plan set directory after verifying `plans.json` and `manifest.json`."""
    import json

    import gpu_kernels_p6 as kp6
    import plan_fakes
    from tilefish import _native_runtime, _plan

    ps_dir = tmp_path / "set"
    plans = [tilefish.plan(g) for g in (kp6.TILES[1], kp6.TILES[2])]
    ps = plan_fakes.export_set(plans, ps_dir)
    inner_digest = ps.manifest_digest
    set_digest = ps.digest
    assert inner_digest != set_digest

    # Stub CUDA/native loading so prepare_op exercises its full pin-verification flow on CPU.
    class _StubCuda:
        @staticmethod
        def init():
            pass

        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def get_device_capability(idx):
            return (10, 3)

    class _StubTorch:
        float32 = "torch.float32"
        cuda = _StubCuda

        @staticmethod
        def device(kind, idx):
            return SimpleNamespace(type=kind, index=idx)

    class _StubNK:
        tensor_names = ["x", "y"]

    monkeypatch.setattr(runtime, "_torch", lambda: _StubTorch)
    monkeypatch.setattr(_native_runtime, "load_kernel", lambda *a, **kw: _StubNK())

    # 1. Both PlanSet.digest and inner Manifest.digest are accepted; runner.manifest_digest is the inner digest.
    r_set = runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=set_digest)
    assert r_set.manifest_digest == inner_digest
    r_inner = runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=inner_digest)
    assert r_inner.manifest_digest == inner_digest
    # Also when manifest= points directly to manifest.json inside the plan set directory.
    r_file = runtime.prepare_op(kp6.scale_add, manifest=ps_dir / "manifest.json", pin=set_digest)
    assert r_file.manifest_digest == inner_digest

    # 2. Unknown digest and individual plan digest are rejected with TilefishManifestError.
    with pytest.raises(TilefishManifestError, match="not the manifest that was pinned"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin="0" * 64)
    with pytest.raises(TilefishManifestError, match="not the manifest that was pinned"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=ps["tiles1"].digest)

    # 3. tilefish.run(..., mode="replay", manifest=ps_dir, pin=...) shares the same pin check.
    captured_pinned: list[bool] = []
    monkeypatch.setattr(runtime, "_prepare", lambda *a, **kw: SimpleNamespace(results=["ok"]))
    monkeypatch.setattr(runtime, "_run_replay", lambda prep, loaded, pinned, probes=None: captured_pinned.append(pinned))
    assert tilefish.run(kp6.scale_add, object(), mode="replay", manifest=ps_dir, pin=set_digest) == "ok"
    assert tilefish.run(kp6.scale_add, object(), mode="replay", manifest=ps_dir, pin=inner_digest) == "ok"
    assert captured_pinned == [True, True]
    with pytest.raises(TilefishManifestError, match="not the manifest that was pinned"):
        tilefish.run(kp6.scale_add, object(), mode="replay", manifest=ps_dir, pin="0" * 64)

    # 4. In-memory mutated Manifest is refused even when directory has valid plans.json.
    m_obj = Manifest.load(ps_dir)
    m_obj.doc["kernels"][0]["shared"] = int(m_obj.doc["kernels"][0].get("shared", 0)) + 16
    with pytest.raises(TilefishManifestError, match="pins manifest digest"):
        runtime.prepare_op(kp6.scale_add, manifest=m_obj, pin=set_digest)

    # 5. Swapping manifest.json + cubins with another valid export is refused under PlanSet.digest.
    other_dir = tmp_path / "other"
    other_built = [fake_build(s, arch="sm_103") for s in compile_specs(scale)]
    write_manifest(other_built, other_dir / "manifest.json", cubins=True)
    saved_manifest = (ps_dir / "manifest.json").read_bytes()
    saved_cubins = {p.name: p.read_bytes() for p in ps_dir.glob("*.cubin")}
    for p in other_dir.glob("*.cubin"):
        (ps_dir / p.name).write_bytes(p.read_bytes())
    (ps_dir / "manifest.json").write_bytes((other_dir / "manifest.json").read_bytes())
    runtime.clear_caches()
    with pytest.raises(TilefishManifestError, match="pins manifest digest"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=set_digest)
    with pytest.raises(TilefishManifestError, match="pins manifest digest"):
        tilefish.run(kp6.scale_add, object(), mode="replay", manifest=ps_dir, pin=set_digest)
    # Restore valid manifest.json and cubins (removing extra cubins copied from other_dir).
    for p in ps_dir.glob("*.cubin"):
        if p.name not in saved_cubins:
            p.unlink()
    (ps_dir / "manifest.json").write_bytes(saved_manifest)
    for name, raw in saved_cubins.items():
        (ps_dir / name).write_bytes(raw)
    runtime.clear_caches()

    # 6. Tampered plans.json (edited without re-digesting) is refused under PlanSet.digest,
    #    while pinning the inner manifest directly still works; a wrong pin with a corrupted plans.json
    #    reports both the manifest digest mismatch and the plans.json failure reason.
    saved_plans_json = (ps_dir / "plans.json").read_bytes()
    edited_index = json.loads(saved_plans_json)
    edited_index["arch"] = "sm_90"
    (ps_dir / "plans.json").write_text(json.dumps(edited_index))
    with pytest.raises(TilefishManifestError, match="was edited"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=set_digest)
    wrong_pin = "0" * 64
    with pytest.raises(TilefishManifestError) as exc_corrupt:
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=wrong_pin)
    msg_corrupt = str(exc_corrupt.value)
    assert inner_digest in msg_corrupt and wrong_pin in msg_corrupt and "was edited" in msg_corrupt
    assert runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=inner_digest).manifest_digest == inner_digest

    # 7. Tampered plans.json with a forged valid set_digest != pin is refused.
    forged_index = json.loads(saved_plans_json)
    forged_index["manifest_digest"] = "f" * 64
    forged_index["set_digest"] = _plan.set_digest(forged_index)
    (ps_dir / "plans.json").write_text(json.dumps(forged_index))
    with pytest.raises(TilefishManifestError, match="does not match the plan set digest"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=set_digest)

    # 8. Symlink plans.json is refused.
    alt_plans = tmp_path / "alt_plans.json"
    alt_plans.write_bytes(saved_plans_json)
    (ps_dir / "plans.json").unlink()
    (ps_dir / "plans.json").symlink_to(alt_plans)
    with pytest.raises(TilefishManifestError, match="symbolic link"):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=set_digest)
    (ps_dir / "plans.json").unlink()
    (ps_dir / "plans.json").write_bytes(saved_plans_json)

    # 9. Relative manifest path cached before chdir still resolves plans.json when later called by absolute path.
    orig_cwd = os.getcwd()
    try:
        runtime.clear_caches()
        os.chdir(tmp_path)
        r_rel = runtime.prepare_op(kp6.scale_add, manifest="set", pin=set_digest)
        assert r_rel.manifest_digest == inner_digest
        other_cwd = tmp_path / "other_cwd"
        other_cwd.mkdir(exist_ok=True)
        os.chdir(other_cwd)
        r_abs = runtime.prepare_op(kp6.scale_add, manifest=str(ps_dir), pin=set_digest)
        assert r_abs.manifest_digest == inner_digest
        assert tilefish.run(kp6.scale_add, object(), mode="replay", manifest=str(ps_dir), pin=set_digest) == "ok"
    finally:
        os.chdir(orig_cwd)

    # 10. Tampered cubin on disk is refused under PlanSet.digest (inner manifest verification intact).
    cubin = ps_dir / next(iter(saved_cubins))
    cubin.write_bytes(cubin.read_bytes() + b"\x00")
    runtime.clear_caches()
    with pytest.raises(TilefishManifestError):
        runtime.prepare_op(kp6.scale_add, manifest=ps_dir, pin=set_digest)


def test_op_runner_enforces_sm_partition_and_allocates_on_stream_cpu():
    import contextlib

    spec = compile_specs(scale)[0]
    built = fake_build(spec)
    target = runtime._target(scale)
    extern = target.launch_extern()

    launches: list[tuple[int, tuple]] = []

    class _FakeNK:
        tensor_names = ["x", "y"]

        def launch(self, stream_ptr, tensors, given_dict):
            launches.append((stream_ptr, tensors))

    active_streams: list[int] = [0]
    alloc_streams: list[int] = []

    class _FakeStream:
        def __init__(self, ptr: int, device_index: int = 0) -> None:
            self.cuda_stream = ptr
            self.device = SimpleNamespace(type="cuda", index=device_index)

    class _FakeExternalStream(_FakeStream):
        def __init__(self, ptr: int, device=None) -> None:
            super().__init__(ptr, device_index=getattr(device, "index", 0))

    class _FakeCudaMod:
        Stream = _FakeStream
        ExternalStream = _FakeExternalStream

        @staticmethod
        def current_stream(idx=0):
            return _FakeStream(active_streams[-1], idx)

        @staticmethod
        def default_stream(idx=0):
            return _FakeStream(0, idx)

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            active_streams.append(int(s.cuda_stream))
            try:
                yield
            finally:
                active_streams.pop()

    class _FakeTorch:
        bfloat16 = "torch.bfloat16"
        cuda = _FakeCudaMod

        @staticmethod
        def device(kind, idx):
            return SimpleNamespace(type=kind, index=idx)

        @staticmethod
        def empty(shape, *, dtype, device):
            alloc_streams.append(active_streams[-1])
            return _FakeCudaTensor(shape, dtype=dtype, device_index=device.index)

    runner = runtime.OpRunner(
        target=target,
        extern=extern,
        manifest_digest="a" * 64,
        arch="sm_120",
        device_index=0,
        torch_mod=_FakeTorch,
        entries=[(spec, built, _FakeNK())],
        sm_partition=None,
    )
    assert runner.sm_partition is None
    x = _FakeCudaTensor((64,), dtype="torch.bfloat16", storage_nbytes=128)

    # Switching sm_partition raises before launching or allocating.
    with runtime.sm_partition(8):
        with pytest.raises(TilefishRuntimeError, match="sm_partition=None.*current sm_partition is 8"):
            runner(x)
    assert launches == [] and alloc_streams == []

    # Explicit stream object and raw int handle both allocate outputs on the target stream.
    s_obj = _FakeStream(0xCAFE)
    runner(x, stream=s_obj)
    assert alloc_streams == [0xCAFE]
    assert launches[-1][0] == 0xCAFE

    runner(x, stream=0xBEEF)
    assert alloc_streams == [0xCAFE, 0xBEEF]
    assert launches[-1][0] == 0xBEEF

    # Stream on wrong CUDA device or invalid stream type/negative handle is refused before launch.
    n_before = len(launches)
    with pytest.raises(TilefishRuntimeError, match="belongs to CUDA device 1"):
        runner(x, stream=_FakeStream(0x1234, device_index=1))
    with pytest.raises(TilefishRuntimeError, match="non-negative"):
        runner(x, stream=-1)
    with pytest.raises(TilefishRuntimeError, match="CUDA stream or raw stream handle"):
        runner(x, stream="bad")
    with pytest.raises(TilefishRuntimeError, match="CUDA stream or raw stream handle"):
        runner(x, stream=True)
    assert len(launches) == n_before


def test_op_runner_raw_stream_lazy_and_cached_cpu(monkeypatch):
    """Raw int stream handles skip ExternalStream construction when outputs= is given (no scratch),
    skip stream switching when stream matches current_stream, cache non-owning wrappers (bounded),
    and preserve scratch capture behavior."""
    import contextlib

    from tilefish import _native_runtime

    spec = compile_specs(scale)[0]
    built = fake_build(spec)
    target = runtime._target(scale)
    extern = target.launch_extern()

    launches: list[int] = []
    alloc_streams: list[int] = []
    ext_created: list[int] = []
    default_created: list[int] = []
    active_streams: list[int] = [0]
    fast_switches: list[tuple[int, int, int]] = []
    cur_device = [0]

    class _FakeNK:
        tensor_names = ["x", "y"]

        def launch(self, stream_ptr, tensors, given_dict):
            launches.append(stream_ptr)

    class _FakeStream:
        def __init__(self, ptr: int, device_index: int = 0) -> None:
            self.cuda_stream = ptr
            self.stream_id = ptr
            self.device_index = device_index
            self.device_type = 1
            self.device = SimpleNamespace(type="cuda", index=device_index)

    class _FakeExternalStream(_FakeStream):
        def __init__(self, ptr: int, device=None) -> None:
            ext_created.append(ptr)
            super().__init__(ptr, device_index=getattr(device, "index", 0))

    class _FakeC:
        @staticmethod
        def _cuda_getCurrentRawStream(idx):
            return active_streams[-1]

        @staticmethod
        def _cuda_getCurrentStream(idx):
            return (active_streams[-1], idx, 1)

        @staticmethod
        def _cuda_setStream(stream_id, device_index, device_type):
            fast_switches.append((stream_id, device_index, device_type))
            active_streams[-1] = stream_id

        @staticmethod
        def _cuda_getDevice():
            return cur_device[0]

    class _FakeCudaMod:
        Stream = _FakeStream
        ExternalStream = _FakeExternalStream

        @staticmethod
        def current_stream(idx=0):
            return _FakeStream(active_streams[-1], idx)

        @staticmethod
        def default_stream(idx=0):
            default_created.append(idx)
            return _FakeStream(0, idx)

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            active_streams.append(int(s.cuda_stream))
            try:
                yield
            finally:
                active_streams.pop()

    class _FakeTorch:
        bfloat16 = "torch.bfloat16"
        uint8 = "torch.uint8"
        cuda = _FakeCudaMod
        _C = _FakeC

        @staticmethod
        def device(kind, idx):
            return SimpleNamespace(type=kind, index=idx)

        @staticmethod
        def empty(shape, *, dtype, device):
            alloc_streams.append(active_streams[-1])
            return _FakeCudaTensor(shape, dtype=dtype, device_index=device.index)

    runner = runtime.OpRunner(
        target=target,
        extern=extern,
        manifest_digest="a" * 64,
        arch="sm_120",
        device_index=0,
        torch_mod=_FakeTorch,
        entries=[(spec, built, _FakeNK())],
    )
    x = _FakeCudaTensor((64,), dtype="torch.bfloat16", storage_nbytes=128)
    y = _FakeCudaTensor((64,), dtype="torch.bfloat16", storage_nbytes=128)

    # 1. Pre-allocated outputs + raw int handle: 0 ExternalStream created, 0 stream switches.
    for _ in range(5):
        runner(x, outputs=y, stream=0xBEEF)
    assert ext_created == [] and default_created == [] and fast_switches == []
    assert launches == [0xBEEF] * 5

    # 2. Auto-allocated outputs when raw int handle equals current stream (0): 0 ExternalStream, 0 switches.
    runner(x, stream=0)
    assert ext_created == [] and default_created == [] and fast_switches == []
    assert alloc_streams == [0] and launches[-1] == 0

    # 3. Auto-allocated outputs on non-current raw int handle: ExternalStream constructed once, cached on repeats.
    for _ in range(4):
        runner(x, stream=0xCAFE)
    assert ext_created == [0xCAFE]
    assert alloc_streams[-4:] == [0xCAFE] * 4
    assert active_streams == [0]  # previous stream restored every time
    assert len(fast_switches) == 8  # enter + restore per call

    # 4. Stream is restored even if output allocation raises.
    with pytest.raises(TilefishTypeError):
        runner(42, stream=0xCAFE)
    assert active_streams == [0]

    # 5. Cross-device fallback uses torch.cuda.stream context manager without calling _cuda_setStream.
    sw_before = len(fast_switches)
    cur_device[0] = 1
    runner(x, stream=0xCAFE)
    assert len(fast_switches) == sw_before
    assert alloc_streams[-1] == 0xCAFE and active_streams == [0]
    cur_device[0] = 0

    # 6. Bounded cache evicts oldest entries past _MAX_EXT_STREAM_CACHE.
    for h in range(0x1000, 0x1000 + runtime._MAX_EXT_STREAM_CACHE + 20):
        runner(x, stream=h)
    assert len(runner._ext_streams) == runtime._MAX_EXT_STREAM_CACHE

    # 7. Kernel with scratch lazily resolves and caches ExternalStream for _workspace_tensor.
    scratch_seen: list[int] = []

    class _FakeScratchNK:
        tensor_names = ["x", "y", "global_scratch"]

        def launch(self, stream_ptr, tensors, given_dict):
            launches.append(stream_ptr)

    monkeypatch.setattr(_native_runtime, "_scratch_bytes_for_kernel", lambda *a, **kw: 256)

    def _fake_ws(torch_mod, dev_idx, kind, nbytes, *, launch_stream=None):
        scratch_seen.append(int(launch_stream.cuda_stream) if launch_stream is not None else -1)
        return _FakeCudaTensor((nbytes,), dtype="torch.uint8", device_index=dev_idx)

    monkeypatch.setattr(_native_runtime, "_workspace_tensor", _fake_ws)
    ext_created.clear()
    srunner = runtime.OpRunner(
        target=target,
        extern=extern,
        manifest_digest="a" * 64,
        arch="sm_120",
        device_index=0,
        torch_mod=_FakeTorch,
        entries=[(spec, built, _FakeScratchNK())],
    )
    for _ in range(3):
        srunner(x, outputs=y, stream=0xD00D)
    assert ext_created == [0xD00D]
    assert scratch_seen == [0xD00D, 0xD00D, 0xD00D]
    srunner(x, outputs=y)
    assert scratch_seen[-1] == -1  # stream=None still passes launch_stream=None


def test_workspace_tensor_caches_per_stream_and_per_thread_for_ptds():
    import contextlib
    import threading

    from tilefish import _native_runtime

    active_streams: list[int] = [0]
    alloc_records: list[tuple[int, int]] = []

    class _FakeStream:
        def __init__(self, ptr: int, device_index: int = 0) -> None:
            self.cuda_stream = ptr
            self.device = SimpleNamespace(type="cuda", index=device_index)

    class _FakeBuf:
        def __init__(self, nbytes: int, alloc_stream: int) -> None:
            self._nbytes = nbytes
            self.alloc_stream = alloc_stream
            self.recorded: list[int] = []

        def numel(self) -> int:
            return self._nbytes

        def record_stream(self, s) -> None:
            self.recorded.append(int(s.cuda_stream))

    class _FakeCudaMod:
        @staticmethod
        @contextlib.contextmanager
        def device(idx):
            yield

        @staticmethod
        def current_stream(idx=0):
            return _FakeStream(active_streams[-1], idx)

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            active_streams.append(int(s.cuda_stream))
            try:
                yield
            finally:
                active_streams.pop()

    class _FakeTorch:
        uint8 = "torch.uint8"
        cuda = _FakeCudaMod

        @staticmethod
        def empty(nbytes, *, dtype, device):
            alloc_records.append((int(nbytes), active_streams[-1]))
            return _FakeBuf(int(nbytes), active_streams[-1])

    _native_runtime.clear_caches()
    try:
        s1 = _FakeStream(0x1111)
        s2 = _FakeStream(0x2222)
        ptds = _FakeStream(2)

        # Default stream (0): same-stream reuse returns the exact buffer without record_stream.
        b0 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024)
        assert b0.alloc_stream == 0 and b0.recorded == []
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0)] is b0
        assert _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512) is b0

        # Different stream s1 gets its own workspace allocated on s1; default stream entry stays intact.
        b1 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=s1)
        assert b1 is not b0 and b1.alloc_stream == 0x1111 and b1.recorded == []
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0x1111)] is b1
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0)] is b0

        # Growing on s1 replaces only s1's buffer and never touches stream 0 or s2.
        b1_big = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 4096, launch_stream=s1)
        assert b1_big is not b1 and b1_big.alloc_stream == 0x1111 and b1_big.recorded == []
        assert _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024) is b0

        b2 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 2048, launch_stream=s2)
        assert b2 is not b0 and b2 is not b1_big and b2.alloc_stream == 0x2222 and b2.recorded == []

        # Per-thread default stream (0x2) isolates workspaces by thread identity.
        main_tid = threading.get_ident()
        b_ptds_main = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512, launch_stream=ptds)
        assert _native_runtime._workspaces[(0, "kernel_scratch", (2, main_tid))] is b_ptds_main
        other_res: dict[str, object] = {}

        def _worker():
            other_res["tid"] = threading.get_ident()
            other_res["buf"] = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512, launch_stream=ptds)

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        assert other_res["tid"] != main_tid
        assert other_res["buf"] is not b_ptds_main
        assert _native_runtime._workspaces[(0, "kernel_scratch", (2, other_res["tid"]))] is other_res["buf"]
        assert alloc_records == [(1024, 0), (1024, 0x1111), (4096, 0x1111), (2048, 0x2222), (512, 2), (512, 2)]
    finally:
        _native_runtime.clear_caches()
        assert _native_runtime._workspaces == {}


def test_workspace_tensor_skips_cache_while_stream_capturing(monkeypatch):
    import contextlib

    from tilefish import _native_runtime

    active_streams: list[int] = [0]
    capturing_streams: set[int] = set()
    alloc_records: list[tuple[int, int]] = []

    class _FakeStream:
        def __init__(self, ptr: int, device_index: int = 0) -> None:
            self.cuda_stream = ptr
            self.device = SimpleNamespace(type="cuda", index=device_index)

    class _FakeBuf:
        def __init__(self, nbytes: int, alloc_stream: int) -> None:
            self._nbytes = nbytes
            self.alloc_stream = alloc_stream

        def numel(self) -> int:
            return self._nbytes

    class _FakeCudaMod:
        @staticmethod
        @contextlib.contextmanager
        def device(idx):
            yield

        @staticmethod
        def current_stream(idx=0):
            return _FakeStream(active_streams[-1], idx)

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            active_streams.append(int(s.cuda_stream))
            try:
                yield
            finally:
                active_streams.pop()

        @staticmethod
        def is_current_stream_capturing() -> bool:
            return active_streams[-1] in capturing_streams

    class _FakeTorch:
        uint8 = "torch.uint8"
        cuda = _FakeCudaMod

        @staticmethod
        def empty(nbytes, *, dtype, device):
            alloc_records.append((int(nbytes), active_streams[-1]))
            return _FakeBuf(int(nbytes), active_streams[-1])

    def _forbid_driver(stream_ptr: int, *_args) -> bool:
        raise AssertionError(f"fake torch stream handle {stream_ptr:#x} must not invoke CUDA driver")

    monkeypatch.setattr(_native, "stream_is_capturing", _forbid_driver)

    _native_runtime.clear_caches()
    try:
        s1 = _FakeStream(0x1111)
        s2 = _FakeStream(0x2222)

        # Legacy default stream 0 uses cache without invoking the driver.
        b0 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512)
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0)] is b0
        assert _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 256) is b0

        # 1. Pre-warmed stream s1: while capturing, neither small nor large requests read or overwrite cache.
        cached_s1 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 4096, launch_stream=s1)
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0x1111)] is cached_s1

        capturing_streams.add(0x1111)
        with _FakeCudaMod.stream(s1):
            cap_small = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 256)
            cap_big = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 8192)
        assert cap_small is not cached_s1 and cap_small.alloc_stream == 0x1111
        assert cap_big is not cached_s1 and cap_big is not cap_small and cap_big.alloc_stream == 0x1111
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0x1111)] is cached_s1

        # 2 & 3. Cold stream s2 capturing while current_stream is 0 (launch_stream != current_stream):
        # allocates on s2 for all workspace kinds without populating _workspaces, and restores current_stream.
        capturing_streams.add(0x2222)
        assert active_streams == [0]
        cap_s2_scratch = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=s2)
        cap_s2_gemm = _native_runtime._workspace_tensor(_FakeTorch, 0, "gemm", 2048, launch_stream=s2)
        cap_s2_conv = _native_runtime._workspace_tensor(_FakeTorch, 0, "conv", 3072, launch_stream=s2)
        assert active_streams == [0]
        assert cap_s2_scratch.alloc_stream == 0x2222
        assert cap_s2_gemm.alloc_stream == 0x2222
        assert cap_s2_conv.alloc_stream == 0x2222
        assert (0, "kernel_scratch", 0x2222) not in _native_runtime._workspaces
        assert (0, "gemm", 0x2222) not in _native_runtime._workspaces
        assert (0, "conv", 0x2222) not in _native_runtime._workspaces

        # Also when s2 is the current stream (launch_stream=None).
        with _FakeCudaMod.stream(s2):
            cap_s2_cur = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512)
        assert cap_s2_cur.alloc_stream == 0x2222
        assert (0, "kernel_scratch", 0x2222) not in _native_runtime._workspaces

        # Once capture ends, eager caching resumes normally on s2.
        capturing_streams.remove(0x2222)
        eager_s2 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=s2)
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0x2222)] is eager_s2
        assert _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512, launch_stream=s2) is eager_s2

        assert alloc_records == [
            (512, 0),
            (4096, 0x1111),
            (256, 0x1111),
            (8192, 0x1111),
            (1024, 0x2222),
            (2048, 0x2222),
            (3072, 0x2222),
            (512, 0x2222),
            (1024, 0x2222),
        ]
    finally:
        _native_runtime.clear_caches()
        assert _native_runtime._workspaces == {}


def test_workspace_tensor_lru_eviction_and_ptds_exemption(monkeypatch):
    """Per-(device, kind) workspace cache enforces an 8-stream LRU cap while exempting 0x2 entries and capture."""
    import contextlib
    import threading

    from tilefish import _native_runtime

    active_streams: list[int] = [0]
    capturing_streams: set[int] = set()
    alloc_records: list[tuple[int, int]] = []

    class _FakeStream:
        def __init__(self, ptr: int, device_index: int = 0) -> None:
            self.cuda_stream = ptr
            self.device = SimpleNamespace(type="cuda", index=device_index)

    class _FakeBuf:
        def __init__(self, nbytes: int, alloc_stream: int) -> None:
            self._nbytes = nbytes
            self.alloc_stream = alloc_stream

        def numel(self) -> int:
            return self._nbytes

    class _FakeCudaMod:
        @staticmethod
        @contextlib.contextmanager
        def device(idx):
            yield

        @staticmethod
        def current_stream(idx=0):
            return _FakeStream(active_streams[-1], idx)

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            active_streams.append(int(s.cuda_stream))
            try:
                yield
            finally:
                active_streams.pop()

        @staticmethod
        def is_current_stream_capturing() -> bool:
            return active_streams[-1] in capturing_streams

    class _FakeTorch:
        uint8 = "torch.uint8"
        cuda = _FakeCudaMod

        @staticmethod
        def empty(nbytes, *, dtype, device):
            alloc_records.append((int(nbytes), active_streams[-1]))
            return _FakeBuf(int(nbytes), active_streams[-1])

    def _forbid_driver(stream_ptr: int, *_args) -> bool:
        raise AssertionError(f"fake torch stream handle {stream_ptr:#x} must not invoke CUDA driver")

    monkeypatch.setattr(_native, "stream_is_capturing", _forbid_driver)
    assert _native_runtime._MAX_WORKSPACES_PER_KIND == 8

    _native_runtime.clear_caches()
    try:
        streams = [_FakeStream(0x1000 + i) for i in range(16)]
        bufs = [
            _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=streams[i])
            for i in range(8)
        ]
        ks_keys = [k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]
        assert len(ks_keys) == 8

        # Touch s0 (hit) and grow s1 so s2 becomes the least-recently-used stream.
        assert _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512, launch_stream=streams[0]) is bufs[0]
        grown_s1 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 4096, launch_stream=streams[1])
        assert grown_s1 is not bufs[1]

        # 9th stream (s8) evicts s2 (the LRU entry), keeping s0 and s1 intact.
        b8 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=streams[8])
        assert (0, "kernel_scratch", 0x1002) not in _native_runtime._workspaces
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0x1000)] is bufs[0]
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0x1001)] is grown_s1
        assert _native_runtime._workspaces[(0, "kernel_scratch", 0x1008)] is b8
        assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8

        # Reusing evicted s2 allocates a fresh buffer and evicts s3.
        b2_new = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=streams[2])
        assert b2_new is not bufs[2]
        assert (0, "kernel_scratch", 0x1003) not in _native_runtime._workspaces
        assert len([k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch")]) == 8

        # Other (device, kind) buckets have independent 8-stream caps and do not evict (0, "kernel_scratch").
        ks_snap = {k: v for k, v in _native_runtime._workspaces.items() if k[:2] == (0, "kernel_scratch")}
        for kind in ("gemm", "conv"):
            for i in range(12):
                _native_runtime._workspace_tensor(_FakeTorch, 0, kind, 2048, launch_stream=streams[i])
            assert len([k for k in _native_runtime._workspaces if k[:2] == (0, kind)]) == 8
        for i in range(12):
            _native_runtime._workspace_tensor(_FakeTorch, 1, "kernel_scratch", 2048, launch_stream=streams[i])
        assert len([k for k in _native_runtime._workspaces if k[:2] == (1, "kernel_scratch")]) == 8
        assert {k: v for k, v in _native_runtime._workspaces.items() if k[:2] == (0, "kernel_scratch")} == ks_snap

        # Per-thread default stream 0x2 entries are exempt from LRU eviction across both 0x2 threads and normal streams.
        n_ptds = 10
        barrier = threading.Barrier(n_ptds)
        ptds_stream = _FakeStream(2)
        ptds_entries: list[tuple[int, object]] = []
        ptds_lock = threading.Lock()

        def _ptds_worker():
            tid = threading.get_ident()
            buf = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 512, launch_stream=ptds_stream)
            with ptds_lock:
                ptds_entries.append((tid, buf))
            barrier.wait(timeout=10.0)

        threads = [threading.Thread(target=_ptds_worker) for _ in range(n_ptds)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len({tid for tid, _ in ptds_entries}) == n_ptds
        for tid, buf in ptds_entries:
            assert _native_runtime._workspaces[(0, "kernel_scratch", (2, tid))] is buf

        # Churn 12 more normal streams on (0, "kernel_scratch"): normal entries stay at 8, all 10 0x2 entries survive.
        for ptr in range(0x2000, 0x200C):
            _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=_FakeStream(ptr))
        normal_ks = [
            k for k in _native_runtime._workspaces if k[:2] == (0, "kernel_scratch") and not isinstance(k[2], tuple)
        ]
        assert [k[2] for k in normal_ks] == list(range(0x2004, 0x200C))
        for tid, buf in ptds_entries:
            assert _native_runtime._workspaces[(0, "kernel_scratch", (2, tid))] is buf

        # Capture bypasses cache even when full: neither inserts nor evicts nor reorders normal entries.
        full_snap = list(_native_runtime._workspaces.items())
        cap_new = _FakeStream(0x9999)
        cap_existing = _FakeStream(0x2004)
        capturing_streams.update({0x9999, 0x2004})
        c1 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=cap_new)
        c2 = _native_runtime._workspace_tensor(_FakeTorch, 0, "kernel_scratch", 1024, launch_stream=cap_existing)
        assert c1.alloc_stream == 0x9999 and c2.alloc_stream == 0x2004
        assert list(_native_runtime._workspaces.items()) == full_snap
    finally:
        _native_runtime.clear_caches()
        assert _native_runtime._workspaces == {}


def test_workspace_stream_key_tells_a_stream_torch_did_not_make_apart_by_its_id(monkeypatch):
    """The stream part of a workspace key: the handle for the legacy default stream (``0``, ``CU_STREAM_LEGACY``) and torch's own streams (odd
    ``stream_id``), with no driver call; ``(2, thread id)`` for the per-thread default stream; ``-1 - cuStreamGetId`` for any other stream, so two
    streams the driver gave one handle in turn get different keys, neither equal to a handle; the handle for a torch stand-in without ``torch._C``."""
    import threading

    from tilefish import _native_runtime

    ids: dict[int, int] = {}
    asked: list[tuple[int, int]] = []

    def stream_id(handle, device=None):
        asked.append((handle, device))
        return ids[handle]

    monkeypatch.setattr(_native_runtime, "_native", SimpleNamespace(stream_id=stream_id))
    real_torch = SimpleNamespace(_C=object())
    key = _native_runtime._workspace_stream_key

    def stream(handle, stream_id=0):
        return SimpleNamespace(cuda_stream=handle, stream_id=stream_id)

    assert key(real_torch, stream(0), 0, 0) == 0
    assert key(real_torch, stream(1), 1, 0) == 1
    assert key(real_torch, stream(2), 2, 0) == (2, threading.get_ident())
    torch_own = 0x7F0000001000
    assert key(real_torch, stream(torch_own, stream_id=(5 << 5) | 3), torch_own, 0) == torch_own
    assert key(real_torch, stream(torch_own, stream_id=(5 << 5) | 1), torch_own, 0) == torch_own
    assert asked == []

    raw = 0x7F0000002000
    ids[raw] = 7
    first = key(real_torch, stream(raw), raw, 1)
    ids[raw] = 9  # (that stream destroyed, the driver gave its handle to a new one)
    second = key(real_torch, stream(raw, stream_id=raw), raw, 1)  # (torch gives an ExternalStream its handle as stream_id: even)
    assert (first, second) == (-8, -10)
    assert asked == [(raw, 1), (raw, 1)]
    assert key(SimpleNamespace(), stream(raw), raw, 0) == raw
    assert len(asked) == 2


def test_op_runner_ext_stream_cache_lru_and_threads_cpu():
    """OpRunner's 64-entry raw-stream ExternalStream cache uses LRU eviction (not FIFO) and is thread-safe."""
    import contextlib
    import threading

    spec = compile_specs(scale)[0]
    built = fake_build(spec)
    target = runtime._target(scale)
    extern = target.launch_extern()

    ext_created: list[int] = []
    ext_lock = threading.Lock()
    tls = threading.local()

    def _cur_stream_id() -> int:
        stack = getattr(tls, "streams", None)
        if stack is None:
            stack = [0]
            tls.streams = stack
        return stack[-1]

    class _FakeNK:
        tensor_names = ["x", "y"]

        def launch(self, stream_ptr, tensors, given_dict):
            pass

    class _FakeStream:
        def __init__(self, ptr: int, device_index: int = 0) -> None:
            self.cuda_stream = ptr
            self.stream_id = ptr
            self.device_index = device_index
            self.device_type = 1
            self.device = SimpleNamespace(type="cuda", index=device_index)

    class _FakeExternalStream(_FakeStream):
        def __init__(self, ptr: int, device=None) -> None:
            with ext_lock:
                ext_created.append(ptr)
            super().__init__(ptr, device_index=getattr(device, "index", 0))

    class _FakeC:
        @staticmethod
        def _cuda_getCurrentRawStream(idx):
            return _cur_stream_id()

        @staticmethod
        def _cuda_getCurrentStream(idx):
            return (_cur_stream_id(), idx, 1)

        @staticmethod
        def _cuda_setStream(stream_id, device_index, device_type):
            stack = getattr(tls, "streams", None)
            if stack is None:
                tls.streams = [stream_id]
            else:
                stack[-1] = stream_id

        @staticmethod
        def _cuda_getDevice():
            return 0

    class _FakeCudaMod:
        Stream = _FakeStream
        ExternalStream = _FakeExternalStream

        @staticmethod
        def current_stream(idx=0):
            return _FakeStream(_cur_stream_id(), idx)

        @staticmethod
        def default_stream(idx=0):
            return _FakeStream(0, idx)

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            stack = getattr(tls, "streams", None)
            if stack is None:
                stack = [0]
                tls.streams = stack
            stack.append(int(s.cuda_stream))
            try:
                yield
            finally:
                stack.pop()

    class _FakeTorch:
        bfloat16 = "torch.bfloat16"
        cuda = _FakeCudaMod
        _C = _FakeC

        @staticmethod
        def device(kind, idx):
            return SimpleNamespace(type=kind, index=idx)

        @staticmethod
        def empty(shape, *, dtype, device):
            return _FakeCudaTensor(shape, dtype=dtype, device_index=device.index)

    runner = runtime.OpRunner(
        target=target,
        extern=extern,
        manifest_digest="a" * 64,
        arch="sm_120",
        device_index=0,
        torch_mod=_FakeTorch,
        entries=[(spec, built, _FakeNK())],
    )
    x = _FakeCudaTensor((64,), dtype="torch.bfloat16", storage_nbytes=128)
    cap = runtime._MAX_EXT_STREAM_CACHE
    assert cap == 64

    # Fill to exact capacity with handles 0x1000 .. 0x1000 + 63.
    for h in range(0x1000, 0x1000 + cap):
        runner(x, stream=h)
    assert len(runner._ext_streams) == cap
    assert len(ext_created) == cap

    # Touch the oldest handle (0x1000) twice (promoting it to MRU and hitting the 1-slot MRU fast path).
    runner(x, stream=0x1000)
    runner(x, stream=0x1000)
    assert len(ext_created) == cap  # cache hit, no ExternalStream reconstructed

    # Insert one new handle: LRU eviction must drop 0x1001, NOT 0x1000.
    runner(x, stream=0x1000 + cap)
    assert len(runner._ext_streams) == cap
    assert 0x1000 in runner._ext_streams
    assert 0x1001 not in runner._ext_streams
    assert (0x1000 + cap) in runner._ext_streams

    # Repeating 0x1000 stays a hit; calling evicted 0x1001 reconstructs it and evicts 0x1002.
    before_reuse = len(ext_created)
    runner(x, stream=0x1000)
    assert len(ext_created) == before_reuse
    runner(x, stream=0x1001)
    assert len(ext_created) == before_reuse + 1
    assert 0x1001 in runner._ext_streams
    assert 0x1002 not in runner._ext_streams

    # Concurrent multi-threaded churn past capacity stays bounded and error-free.
    errors: list[Exception] = []

    def _churn(tid_idx: int):
        try:
            for j in range(120):
                h = 0x3000 + ((tid_idx * 17 + j) % (cap + 32))
                runner(x, stream=h)
                if j % 10 == 0:
                    runner(x, stream=0)
                    runner(x)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_churn, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(runner._ext_streams) <= cap
