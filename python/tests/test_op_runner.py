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


def test_owned_tensor_fast_path_skips_stride_and_untyped_storage():
    t = _FakeCudaTensor((4, 8), dtype="torch.bfloat16", ptr=0x20000, device_index=0)
    addr, len_bytes, dev, dt, shape, strides, offset = _native._tensor_meta(t)
    assert (addr, len_bytes, dev, dt, shape, strides, offset) == (0x20000, 64, 0, "bf16", [4, 8], None, 0)
    assert t.calls["stride"] == 0
    assert t.calls["untyped_storage"] == 0
    assert t.calls["is_neg"] == 1
    assert t.calls["is_conj"] == 1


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
    t = _FakeCudaTensor((3, 5), dtype=torch_dtype, ptr=0x40000)
    addr, len_bytes, dev, dt, shape, strides, offset = _native._tensor_meta(t)
    assert (addr, len_bytes, dev, dt, shape, strides, offset) == (0x40000, 15 * itemsize, 0, canonical, [3, 5], None, 0)


def test_owned_tensor_0d_0elem_inline_and_heap_shapes():
    # 0D DevScalar tensor: 1 element
    t0 = _FakeCudaTensor((), dtype="torch.int32", ptr=0x1000)
    assert _native._tensor_meta(t0) == (0x1000, 4, 0, "i32", [], None, 0)
    assert t0.calls["untyped_storage"] == 0

    # 0-element tensor: ptr=0 allowed, len_bytes=0
    te = _FakeCudaTensor((0, 4), dtype="torch.float32", ptr=0)
    assert _native._tensor_meta(te) == (0, 0, 0, "f32", [0, 4], None, 0)

    # 8D inline shape
    t8 = _FakeCudaTensor((1, 2, 1, 2, 1, 2, 1, 2), dtype="torch.uint8", ptr=0x5000)
    assert _native._tensor_meta(t8) == (0x5000, 16, 0, "u8", [1, 2, 1, 2, 1, 2, 1, 2], None, 0)

    # 9D heap shape fallback
    t9 = _FakeCudaTensor((1, 1, 1, 1, 1, 1, 1, 2, 3), dtype="torch.uint8", ptr=0x6000)
    assert _native._tensor_meta(t9) == (0x6000, 6, 0, "u8", [1, 1, 1, 1, 1, 1, 1, 2, 3], None, 0)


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
    minimal = _FakeCudaTensor((2, 2), has_neg_conj=False, has_is_cuda=False, ptr=0x8000)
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
