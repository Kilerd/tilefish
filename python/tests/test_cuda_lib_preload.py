"""Tests for CUDA 13 wheel discovery and single-library preloading of libcublasLt / libcudnn."""

from __future__ import annotations

import os
import sys
import types

import pytest

from tilefish import _cublaslt, _cudnn, _native, _native_runtime


def _fake_spec(directory: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(submodule_search_locations=[directory])


def test_cublaslt_wheel_path_finds_nvidia_cu13_lib(tmp_path, monkeypatch):
    cu13_dir = tmp_path / "nvidia" / "cu13" / "lib"
    cu13_dir.mkdir(parents=True)
    lib13 = cu13_dir / "libcublasLt.so.13"
    lib13.write_bytes(b"")

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: _fake_spec(str(cu13_dir)) if name == "nvidia.cu13.lib" else None,
    )
    assert _cublaslt._wheel_path() == os.path.realpath(lib13)


def test_find_cuda_lib_and_wheel_path_prefer_cu13_when_torch_is_cuda13(tmp_path, monkeypatch):
    cu12_dir = tmp_path / "nvidia" / "cublas" / "lib"
    cu13_dir = tmp_path / "nvidia" / "cu13" / "lib"
    cu12_dir.mkdir(parents=True)
    cu13_dir.mkdir(parents=True)
    lib12 = cu12_dir / "libcublasLt.so.12"
    lib13 = cu13_dir / "libcublasLt.so.13"
    lib12.write_bytes(b"")
    lib13.write_bytes(b"")

    specs = {
        "nvidia.cublas.lib": _fake_spec(str(cu12_dir)),
        "nvidia.cu13.lib": _fake_spec(str(cu13_dir)),
    }
    monkeypatch.setattr("importlib.util.find_spec", lambda name: specs.get(name))
    monkeypatch.setattr(_native_runtime, "_mapped_paths", lambda _pat: [])
    monkeypatch.setattr(_native_runtime, "_trigger_torch_cublaslt", lambda: None)

    fake_torch_13 = types.SimpleNamespace(version=types.SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch_13)
    assert _cublaslt._wheel_path() == os.path.realpath(lib13)
    assert _native_runtime._find_cuda_lib("cublaslt") == os.path.realpath(lib13)

    fake_torch_12 = types.SimpleNamespace(version=types.SimpleNamespace(cuda="12.8"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch_12)
    assert _cublaslt._wheel_path() == os.path.realpath(lib12)
    assert _native_runtime._find_cuda_lib("cublaslt") == os.path.realpath(lib12)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert _cublaslt._wheel_path() == os.path.realpath(lib12)
    assert _native_runtime._find_cuda_lib("cublaslt") == os.path.realpath(lib12)


def test_find_cuda_lib_cublaslt_falls_back_to_cu13_when_cu12_absent(tmp_path, monkeypatch):
    cu13_dir = tmp_path / "nvidia" / "cu13" / "lib"
    cu13_dir.mkdir(parents=True)
    lib13 = cu13_dir / "libcublasLt.so.13"
    lib13.write_bytes(b"")

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(_native_runtime, "_mapped_paths", lambda _pat: [])
    monkeypatch.setattr(_native_runtime, "_trigger_torch_cublaslt", lambda: None)
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: _fake_spec(str(cu13_dir)) if name == "nvidia.cu13.lib" else None,
    )
    assert _native_runtime._find_cuda_lib("cublaslt") == os.path.realpath(lib13)


def test_cudnn_wheel_path_and_find_cuda_lib_fall_back_to_cu13(tmp_path, monkeypatch):
    cu13_dir = tmp_path / "nvidia" / "cu13" / "lib"
    cu13_dir.mkdir(parents=True)
    cudnn9 = cu13_dir / "libcudnn.so.9"
    cudnn9.write_bytes(b"")

    monkeypatch.setattr(_native_runtime, "_mapped_paths", lambda _pat: [])
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: _fake_spec(str(cu13_dir)) if name == "nvidia.cu13.lib" else None,
    )
    assert _cudnn._wheel_path() == os.path.realpath(cudnn9)
    assert _native_runtime._find_cuda_lib("cudnn") == os.path.realpath(cudnn9)


@pytest.mark.gpu
def test_gpu_preload_maps_single_cublaslt_matching_python_version():
    _native_runtime.preload_torch_cuda_libs(cublaslt=True)
    native_ver = _native.cublaslt_version()
    py_ver = _cublaslt.version()
    assert native_ver is not None
    assert native_ver == py_ver
    if os.path.exists(_native_runtime._MAPS):
        mapped = _native_runtime._mapped_paths(_native_runtime._CUBLASLT_RE)
        assert len(mapped) == 1, f"expected 1 mapped libcublasLt, got {mapped}"
