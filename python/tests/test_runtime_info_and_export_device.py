"""Unit and GPU smoke tests for ``tilefish.runtime_info()``, ``export(..., device=...)``, and ``verify_fusion(..., device=...)``."""

import json
import subprocess
import sys
import types
from dataclasses import dataclass

import pytest
from built_fakes import fake_build

import tilefish
from tilefish import Dim, Out, Tensor, TilefishBuildError, TilefishRuntimeError, bf16, const, f32, runtime
from tilefish import _build, _conv, _cute, _fusion, _library, _lock, _native, _native_runtime, _plan, _planrun, _ptxas


@dataclass(frozen=True)
class _FakeDevice:
    type: str = "cuda"
    index: "int | None" = 0


class _FakeCuda:
    def __init__(self, current: int = 0, caps: "dict[int, tuple[int, int]] | None" = None, available: bool = True):
        self._current = current
        self._caps = caps if caps is not None else {0: (9, 0), 1: (10, 3)}
        self._available = available
        self.cap_queries: "list[int]" = []

    def is_available(self) -> bool:
        return self._available

    def current_device(self) -> int:
        return self._current

    def get_device_capability(self, index: int) -> "tuple[int, int]":
        self.cap_queries.append(index)
        return self._caps[index]


class _FakeTorch:
    def __init__(self, current: int = 0, caps: "dict[int, tuple[int, int]] | None" = None, available: bool = True):
        self.cuda = _FakeCuda(current=current, caps=caps, available=available)

    def device(self, kind: str, index: "int | None" = None) -> _FakeDevice:
        return _FakeDevice(kind, index)


# -- tilefish.runtime_info() ------------------------------------------------------------------------------------------------


def test_runtime_info_is_exported_and_import_stays_lazy():
    assert "runtime_info" in tilefish.__all__
    code = (
        "import sys, tilefish\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported'\n"
        "assert 'triton' not in sys.modules, 'triton eagerly imported'\n"
        "assert callable(tilefish.runtime_info)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_runtime_info_cpu_only_graceful_and_json_serializable(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(_native, "driver_available", lambda: False)
    monkeypatch.setattr(_native, "cublaslt_version", lambda: None)
    monkeypatch.setattr(_native, "cudnn_version", lambda: None)
    monkeypatch.setattr(_native_runtime, "preload_torch_cuda_libs", lambda **_kw: None)
    monkeypatch.setattr(_ptxas, "resolve_ptxas", lambda arch=None: None)

    info = tilefish.runtime_info()
    expected_keys = {
        "tilefish_version",
        "cuda_driver_available",
        "cublaslt_version",
        "cudnn_version",
        "ptxas_path",
        "ptxas_version",
        "device",
        "manifest_schema",
        "plan_schema",
        "plan_set_schema",
        "lock_schema",
        "compiler_recipe",
    }
    assert set(info) == expected_keys
    assert info["tilefish_version"] == tilefish.__version__
    assert info["cuda_driver_available"] is False
    assert info["cublaslt_version"] is None
    assert info["cudnn_version"] is None
    assert info["ptxas_path"] is None
    assert info["ptxas_version"] is None
    assert info["device"] is None
    assert info["manifest_schema"] == _build.MANIFEST_SCHEMA == 3
    assert info["plan_schema"] == _plan.PLAN_SCHEMA == "tilefish.plan.v1"
    assert info["plan_set_schema"] == _plan.PLAN_SET_SCHEMA == "tilefish.plan-set.v1"
    assert info["lock_schema"] == _lock.LOCK_SCHEMA == "tilefish.lock.v3"
    assert info["compiler_recipe"] == _lock.COMPILER_RECIPE
    # Must be plain JSON-serializable without custom encoders
    roundtrip = json.loads(json.dumps(info))
    assert roundtrip == info


def test_runtime_info_preloads_before_version_queries_and_passes_device_arch_to_ptxas(monkeypatch):
    order: "list[str]" = []
    seen_dev_idx: "list[int]" = []
    seen_ptxas_arch: "list[object]" = []

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(_native, "driver_available", lambda: True)

    def fake_device_info(idx: int):
        seen_dev_idx.append(idx)
        return ("sm_103", 148, "Fake GPU")

    def fake_preload(*, cublaslt: bool = False, cudnn: bool = False):
        assert cublaslt is True and cudnn is True
        order.append("preload")

    def fake_cublaslt_version():
        order.append("cublaslt")
        return 120804

    def fake_cudnn_version():
        order.append("cudnn")
        return 91002

    def fake_resolve_ptxas(arch=None):
        seen_ptxas_arch.append(arch)
        return "/opt/cuda/bin/ptxas"

    monkeypatch.setattr(_native, "device_info", fake_device_info)
    monkeypatch.setattr(_native_runtime, "preload_torch_cuda_libs", fake_preload)
    monkeypatch.setattr(_native, "cublaslt_version", fake_cublaslt_version)
    monkeypatch.setattr(_native, "cudnn_version", fake_cudnn_version)
    monkeypatch.setattr(_ptxas, "resolve_ptxas", fake_resolve_ptxas)
    monkeypatch.setattr(_build, "_ptxas_version", lambda path: f"Build fake ({path})")

    info = tilefish.runtime_info(device="cuda:1")
    assert seen_dev_idx == [1]
    assert order == ["preload", "cublaslt", "cudnn"]
    assert seen_ptxas_arch == ["sm_103"]
    assert info["cuda_driver_available"] is True
    assert info["cublaslt_version"] == 120804
    assert info["cudnn_version"] == 91002
    assert info["ptxas_path"] == "/opt/cuda/bin/ptxas"
    assert info["ptxas_version"] == "Build fake (/opt/cuda/bin/ptxas)"
    assert info["device"] == {"index": 1, "arch": "sm_103", "sm_count": 148, "name": "Fake GPU"}
    assert json.loads(json.dumps(info)) == info

    # Explicit arch= overrides the detected device arch for ptxas resolution
    seen_ptxas_arch.clear()
    tilefish.runtime_info(device=0, arch="sm_90")
    assert seen_ptxas_arch == ["sm_90"]


def test_runtime_info_handles_preload_and_ptxas_errors_cleanly(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(_native, "driver_available", lambda: True)
    monkeypatch.setattr(_native, "device_info", lambda _idx: None)

    def bad_preload(**_kw):
        raise TilefishRuntimeError("two libcublasLt files mapped")

    def bad_ptxas_version(_path):
        raise TilefishBuildError("ptxas failed")

    monkeypatch.setattr(_native_runtime, "preload_torch_cuda_libs", bad_preload)
    monkeypatch.setattr(_native, "cublaslt_version", lambda: None)
    monkeypatch.setattr(_native, "cudnn_version", lambda: None)
    monkeypatch.setattr(_ptxas, "resolve_ptxas", lambda _arch=None: "/bad/ptxas")
    monkeypatch.setattr(_build, "_ptxas_version", bad_ptxas_version)

    info = tilefish.runtime_info()
    assert info["device"] is None
    assert info["ptxas_path"] == "/bad/ptxas"
    assert info["ptxas_version"] is None


@pytest.mark.gpu
def test_gpu_runtime_info_smoke():
    import torch

    info = tilefish.runtime_info()
    assert info["cuda_driver_available"] is True
    assert info["device"] is not None
    idx = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(idx)
    assert info["device"]["index"] == idx
    assert info["device"]["arch"] == f"sm_{major * 10 + minor}"
    assert isinstance(info["device"]["sm_count"], int) and info["device"]["sm_count"] > 0
    assert isinstance(info["device"]["name"], str) and len(info["device"]["name"]) > 0
    assert json.loads(json.dumps(info)) == info


# -- _resolve_cuda_device_index ---------------------------------------------------------------------------------------------


def test_resolve_cuda_device_index_accepts_and_rejects():
    ft = _FakeTorch(current=2)
    assert runtime._resolve_cuda_device_index(None, ft) is None
    assert runtime._resolve_cuda_device_index(0, ft) == 0
    assert runtime._resolve_cuda_device_index(1, ft) == 1
    assert runtime._resolve_cuda_device_index("cuda", ft) == 2
    assert runtime._resolve_cuda_device_index("cuda", None) == 0
    assert runtime._resolve_cuda_device_index("cuda:1", ft) == 1
    assert runtime._resolve_cuda_device_index(" cuda:3 ", None) == 3
    assert runtime._resolve_cuda_device_index(_FakeDevice("cuda", None), ft) == 2
    assert runtime._resolve_cuda_device_index(_FakeDevice("cuda", None), None) == 0
    assert runtime._resolve_cuda_device_index(_FakeDevice("cuda", 1), ft) == 1

    for bad in (
        True,
        False,
        -1,
        "cpu",
        "mps",
        "cuda:-1",
        "cuda:abc",
        "cuda:",
        "cuda:²",
        _FakeDevice("cpu", None),
        _FakeDevice("mps", 0),
        _FakeDevice("cuda", -1),
        _FakeDevice("cuda", True),
        3.14,
    ):
        with pytest.raises(TilefishRuntimeError, match="device="):
            runtime._resolve_cuda_device_index(bad, ft)


# -- export(..., device=...) and verify_fusion(..., device=...) -------------------------------------------------------------


def test_export_rejects_device_with_lock_and_invalid_devices(tmp_path):
    n = Dim("n", divisible_by=16)

    @tilefish.extern(triton="fake_mod:id_k", num_warps=4, grid=lambda n: (tilefish.cdiv(n, 256),))
    def id_k(x: Tensor[n, bf16], y: Out[Tensor[n, bf16]], n_elem: n, *, BLOCK: const = 256): ...

    @tilefish.graph(inputs=("x",), outputs=("y",))
    def g1(x: Tensor[n, bf16]) -> Tensor[n, bf16]:
        return id_k(x)

    @tilefish.graph(inputs=("x",), outputs=("y",))
    def g2(x: Tensor[n, bf16]) -> Tensor[n, bf16]:
        return id_k(x)

    fake_lock = types.SimpleNamespace(doc={"tilefish": tilefish.__version__})
    for target in (id_k, g1, [g1, g2]):
        with pytest.raises(TilefishRuntimeError, match="cannot be combined with lock="):
            runtime._export(
                target,
                tmp_path / "out",
                arch="sm_90",
                overwrite=True,
                buckets=None,
                reuse=False,
                verify=None,
                trace=False,
                instrument=None,
                lock=fake_lock,
                device=1,
            )

    for bad in (True, -1, "cpu"):
        with pytest.raises(TilefishRuntimeError, match="device="):
            runtime.export(id_k, tmp_path / "bad", arch="sm_90", device=bad)


def test_export_forwards_device_index_to_library_conv_cute_and_verify(tmp_path, monkeypatch):
    import test_cute_externs as tc
    from test_library_ops import ALGO, SMS, VERSION
    from tilefish._conv import BuiltConv
    from tilefish._cudnn import EnginePin
    from tilefish._library import BuiltLibrary

    M = Dim("M", buckets=[32])

    @tilefish.library("dev_gemm", acc=f32, impl="cublaslt.gemm")
    def dev_gemm(a: Tensor[M, 64, bf16], b: Tensor[128, 64, bf16]) -> Tensor[M, 128, bf16]: ...

    @tilefish.library("dev_conv", acc=f32, impl="cudnn.conv_fwd", layout="NHWC", padding=1)
    def dev_conv(x: Tensor[1, 8, 8, 16, bf16], w: Tensor[16, 3, 3, 16, bf16]) -> Tensor[1, 8, 8, 16, bf16]: ...

    monkeypatch.setattr(_cute, "dsl_version", lambda: tc.DSL)
    dev_cute = tc.declare(name="dev_cute")

    ft = _FakeTorch(current=0, caps={0: (9, 0), 1: (10, 3)})
    monkeypatch.setattr(runtime, "_torch", lambda: ft)

    lib_calls: "list[tuple[int, int | None]]" = []
    conv_calls: "list[tuple[int, int | None]]" = []
    cute_calls: "list[tuple[int, int | None]]" = []

    def fake_build_library(spec, *, arch, device_index=None, canary=False):
        lib_calls.append((arch, device_index))
        return BuiltLibrary(spec, f"sm_{arch}", ALGO, VERSION, SMS)

    def fake_build_conv(spec, *, arch, device_index=None, canary=False):
        conv_calls.append((arch, device_index))
        return BuiltConv(spec, f"sm_{arch}", EnginePin(engine=0), 91002, SMS, None)

    def fake_build_cute(spec, target, *, arch, device_index=None):
        cute_calls.append((arch, device_index))
        return tc.fake_cute_build(spec, arch=f"sm_{arch}")

    monkeypatch.setattr(_library, "build_library", fake_build_library)
    monkeypatch.setattr(_conv, "build_conv", fake_build_conv)
    monkeypatch.setattr(_cute, "build_cute", fake_build_cute)

    # 1. Direct op export with device=1 and arch=None discovers sm_103 from device 1 (not current_device 0)
    runtime.export([dev_gemm, dev_conv, dev_cute], tmp_path / "ops_int", device=1)
    assert ft.cuda.cap_queries == [1]
    assert lib_calls == [(103, 1)]
    assert conv_calls == [(103, 1)]
    assert cute_calls == [(103, 1), (103, 1)]

    # 2. Direct op export with string "cuda:1" and torch.device-like object
    lib_calls.clear()
    runtime.export(dev_gemm, tmp_path / "ops_str", arch="sm_103", device="cuda:1")
    assert lib_calls == [(103, 1)]

    lib_calls.clear()
    runtime.export(dev_gemm, tmp_path / "ops_dev", arch="sm_103", device=_FakeDevice("cuda", 1))
    assert lib_calls == [(103, 1)]

    # 3. Graph & PlanSet export with fused arithmetic + library + cute forwards device=1 to verify_for_export & builders
    @tilefish.graph(inputs=("x", "w"), outputs=("y",))
    def fused_gemm_graph(x: Tensor[M, 64, bf16], w: Tensor[128, 64, bf16]) -> Tensor[M, 128, bf16]:
        z = (x.to(f32) * 2.0 + 1.0).to(bf16)
        return dev_gemm(z, w)

    @tilefish.graph(inputs=("x", "w"), outputs=("y",))
    def fused_gemm_graph2(x: Tensor[M, 64, bf16], w: Tensor[128, 64, bf16]) -> Tensor[M, 128, bf16]:
        z = (x.to(f32) * 3.0 + 1.0).to(bf16)
        return dev_gemm(z, w)

    verify_calls: "list[object]" = []

    def fake_verify(gop, combos, *, seeds=(0, 1), device=None, _verified=None):
        verify_calls.append(device)
        return {r.index: {"runs": 1, "buckets": len(combos), "seeds": len(seeds)} for r in _fusion.fused(gop).fused_regions}

    monkeypatch.setattr(_fusion, "verify", fake_verify)
    monkeypatch.setattr(runtime, "load_lowered", lambda _lowered: None)
    monkeypatch.setattr(_build, "build", lambda spec, *, arch, fn=None, stages=False, instrument=None, **_kw: fake_build(spec, arch=f"sm_{arch}"))

    ft.cuda.cap_queries.clear()
    lib_calls.clear()
    runtime.export(fused_gemm_graph, tmp_path / "graph_export", device="cuda:1")
    assert ft.cuda.cap_queries == [1, 1]  # export_graph arch discovery + verify_for_export capability check
    assert lib_calls == [(103, 1)]
    assert verify_calls == [_FakeDevice("cuda", 1)]

    # PlanSet export forwards device=1 too
    ft.cuda.cap_queries.clear()
    lib_calls.clear()
    verify_calls.clear()
    runtime.export([fused_gemm_graph, fused_gemm_graph2], tmp_path / "planset_export", device=1)
    assert ft.cuda.cap_queries == [1, 1, 1]
    assert lib_calls == [(103, 1)]
    assert verify_calls == [_FakeDevice("cuda", 1), _FakeDevice("cuda", 1)]

    # 4. tilefish.verify_fusion(graph, device=...) forwards device to _fusion.verify
    verify_calls.clear()
    tilefish.verify_fusion(fused_gemm_graph, device="cuda:1")
    assert verify_calls == ["cuda:1"]
