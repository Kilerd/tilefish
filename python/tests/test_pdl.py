"""CPU unit tests for programmatic dependent launch (``launch_pdl=True`` on ``sm_90+``).

Covers declarations (``triton=``, ``gluon=``, ``ptx=``, ``cubin=``, ``by_arch=``/``tilefish.impl``, ``cute=`` refusal), compile specs and
declaration digests (byte-identity when ``launch_pdl=False``), build & manifest validation (``sm_90+`` gate, metadata mismatch, binary/Triton
round-trips), and mocked CUDA driver launch/capture paths (``cuLaunchKernelEx`` PSS attribute and ``_cute.capture_launch`` sentinel edge check).

No ``from __future__ import annotations`` here: tilefish evaluates annotations at declaration.
"""

import ctypes
import dataclasses
import json
import types

import pytest

import binary_fakes as bf
import fake_compile
from elf_builder import arch_header, cubin_like

import tilefish
from tilefish import (
    Dim,
    Out,
    Tensor,
    TilefishBuildError,
    TilefishDeclarationError,
    TilefishManifestError,
    TilefishRuntimeError,
    TilefishSpecError,
    const,
    f32,
)
from tilefish import _binary, _cuda, _cute
from tilefish.aot import CompileSpec, LaunchAttributes, Manifest, build, compile_specs, declaration_digest, write_manifest

N = Dim("N", divisible_by=16)


# -- declarations, specs, and declaration digests ----------------------------------------------------------------------------------------


def test_triton_and_gluon_launch_pdl_specs_and_byte_identity():
    @tilefish.extern(triton="pdl_mod:scale", num_warps=4, grid=lambda N: (tilefish.cdiv(N, 256),))
    def scale_off(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    @tilefish.extern(triton="pdl_mod:scale", num_warps=4, launch_pdl=False, grid=lambda N: (tilefish.cdiv(N, 256),))
    def scale_explicit_off(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    @tilefish.extern(triton="pdl_mod:scale", num_warps=4, launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
    def scale_on(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    @tilefish.extern(gluon="pdl_mod:gscale", num_warps=4, launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
    def gluon_on(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (s_off,) = compile_specs(scale_off)
    (s_exp,) = compile_specs(scale_explicit_off)
    (s_on,) = compile_specs(scale_on)
    (s_gluon,) = compile_specs(gluon_on)

    # launch_pdl=False (default or explicit) produces schema 2 with no launch_pdl field and identical bytes
    assert s_off.launch_pdl is False
    assert s_off.schema == 2
    assert "launch_pdl" not in s_off.to_dict()
    assert s_off.to_json() == s_exp.to_json().replace("scale_explicit_off", "scale_off").replace(
        declaration_digest(scale_explicit_off), declaration_digest(scale_off)
    )
    assert "launch_pdl" not in s_off.ast_source_inputs().options

    # launch_pdl=True uses schema 3, records launch_pdl in spec/digest/options, and round-trips through JSON
    assert s_on.launch_pdl is True
    assert s_on.schema == 3
    assert s_on.to_dict()["launch_pdl"] is True
    assert s_on.ast_source_inputs().options["launch_pdl"] is True
    assert declaration_digest(scale_on) != declaration_digest(scale_off)

    roundtrip = CompileSpec.from_json(s_on.to_json())
    assert roundtrip.launch_pdl is True
    roundtrip.verify_against(scale_on)
    assert roundtrip.ast_source_inputs().options["launch_pdl"] is True

    # Gluon extern also sets launch_pdl=True in spec and compile options
    assert s_gluon.launch_pdl is True and s_gluon.language == "gluon" and s_gluon.schema == 3
    assert s_gluon.ast_source_inputs().options["launch_pdl"] is True


def test_prebuilt_ptx_and_cubin_launch_pdl_specs(tmp_path):
    ptx_path = bf.write_ptx(tmp_path)
    cubin_path = tmp_path / "k.sm_103.cubin"
    cubin_path.write_bytes(cubin_like(shared=None, symbol="tf_k", **arch_header("sm_103")))

    op_ptx_off = bf.make_ptx_op(ptx_path, name="axpy_off")
    op_ptx_on = bf.make_ptx_op(ptx_path, name="axpy_on", launch_pdl=True)

    @tilefish.extern(
        cubin={"sm_103": cubin_path},
        symbol="tf_k",
        block=(128,),
        grid=lambda n: (tilefish.cdiv(n, 128),),
        launch_pdl=True,
    )
    def axpy_cubin(x: Tensor[bf.n, f32], y: Out[Tensor[bf.n, f32]], n_elem: bf.n, alpha: const[f32] = 2.0, scratch: const[tilefish.i64] = 0): ...

    (s_off,) = compile_specs(op_ptx_off)
    (s_on,) = compile_specs(op_ptx_on)
    (s_cubin,) = compile_specs(axpy_cubin)

    assert "launch_pdl" not in s_off.to_dict()
    assert s_on.launch_pdl is True and s_on.to_dict()["launch_pdl"] is True
    assert s_cubin.launch_pdl is True and s_cubin.to_dict()["launch_pdl"] is True
    assert declaration_digest(op_ptx_on) != declaration_digest(op_ptx_off)

    rt = CompileSpec.from_json(s_on.to_json())
    assert rt.launch_pdl is True
    rt.verify_against(op_ptx_on)
    assert _binary._launch_of(s_on).launch_pdl is True
    assert _binary._launch_of(s_off).launch_pdl is False


def test_by_arch_impl_supports_mixed_launch_pdl(tmp_path):
    ptx_path = bf.write_ptx(tmp_path)

    @tilefish.extern(
        by_arch={
            "sm_103": tilefish.impl(triton="pdl_mod:scale_fast", num_warps=4, launch_pdl=True),
            "sm_90": tilefish.impl(triton="pdl_mod:scale_hopper", num_warps=4, launch_pdl=True),
        },
        fallback=tilefish.impl(triton="pdl_mod:scale_plain", num_warps=4, launch_pdl=False),
        grid=lambda N: (tilefish.cdiv(N, 256),),
    )
    def mixed_scale(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (s_103,) = compile_specs(mixed_scale, arch="sm_103")
    (s_80,) = compile_specs(mixed_scale, arch="sm_80")
    assert s_103.launch_pdl is True and s_103.ast_source_inputs().options["launch_pdl"] is True
    assert s_80.launch_pdl is False and "launch_pdl" not in s_80.ast_source_inputs().options

    # prebuilt PTX implementation inside by_arch with launch_pdl=True
    @tilefish.extern(
        by_arch={"sm_103": tilefish.impl(ptx=ptx_path, symbol="tf_k", block=(128,), launch_pdl=True)},
        fallback=tilefish.impl(ptx=ptx_path, symbol="tf_k", block=(128,)),
        grid=lambda n: (tilefish.cdiv(n, 128),),
    )
    def mixed_ptx(x: Tensor[bf.n, f32], y: Out[Tensor[bf.n, f32]], n_elem: bf.n, alpha: const[f32] = 2.0, scratch: const[tilefish.i64] = 0): ...

    (p_103,) = compile_specs(mixed_ptx, arch="sm_103")
    (p_80,) = compile_specs(mixed_ptx, arch="sm_80")
    assert p_103.launch_pdl is True and p_80.launch_pdl is False


def test_by_arch_mixed_launch_pdl_export_and_fallback_sm80_refusal(tmp_path, monkeypatch):
    compiler = fake_compile.install(monkeypatch)
    triton = fake_compile.fake_triton.triton

    @triton.jit
    def scale_pdl_k(x, y, n):
        pass

    @triton.jit
    def scale_plain_k(x, y, n):
        pass

    # fallback with launch_pdl=True targeting sm_80 is refused before invoking the compiler
    @tilefish.extern(
        by_arch={"sm_103": tilefish.impl(triton=scale_pdl_k, num_warps=4, launch_pdl=True)},
        fallback=tilefish.impl(triton=scale_pdl_k, num_warps=4, launch_pdl=True),
        grid=lambda N: (tilefish.cdiv(N, 256),),
    )
    def fallback_pdl(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (bad_spec_80,) = compile_specs(fallback_pdl, arch="sm_80")
    with pytest.raises(TilefishBuildError, match="sm_90"):
        build(bad_spec_80, arch="sm_80", fn=scale_pdl_k, cache=False)
    assert compiler.count == 0

    @tilefish.extern(
        by_arch={"sm_103": tilefish.impl(triton=scale_pdl_k, num_warps=4, launch_pdl=True)},
        fallback=tilefish.impl(triton=scale_plain_k, num_warps=4, launch_pdl=False),
        grid=lambda N: (tilefish.cdiv(N, 256),),
    )
    def mixed_export(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (spec_103,) = compile_specs(mixed_export, arch="sm_103")
    (spec_80,) = compile_specs(mixed_export, arch="sm_80")

    built_103 = build(spec_103, arch="sm_103", fn=scale_pdl_k, cache=False)
    built_80 = build(spec_80, arch="sm_80", fn=scale_plain_k, cache=False)
    assert compiler.count == 2
    assert built_103.launch.launch_pdl is True and built_103.options["launch_pdl"] is True
    assert built_80.launch.launch_pdl is False and "launch_pdl" not in built_80.options

    out_dir = tmp_path / "m_by_arch"
    out_dir.mkdir()
    write_manifest([built_103, built_80], out_dir / "manifest.json", cubins=True)
    doc = json.loads((out_dir / "manifest.json").read_text())
    entries_by_arch = {e["arch"]: e for e in doc["kernels"]}
    assert entries_by_arch["sm_103"]["launch"]["launch_pdl"] is True
    assert entries_by_arch["sm_103"]["options"]["launch_pdl"] is True
    assert entries_by_arch["sm_80"]["launch"]["launch_pdl"] is False
    assert "launch_pdl" not in entries_by_arch["sm_80"]["options"]

    loaded = Manifest.load(out_dir)
    bk_103 = loaded.built_kernel(spec_103, "sm_103", pinned=True)
    bk_80 = loaded.built_kernel(spec_80, "sm_80", pinned=True)
    assert bk_103.launch.launch_pdl is True and bk_103.options["launch_pdl"] is True
    assert bk_80.launch.launch_pdl is False and "launch_pdl" not in bk_80.options


def test_declaration_and_spec_refusals(monkeypatch):
    def fake_host(): ...

    monkeypatch.setattr(_cute, "dsl_version", lambda: "4.8.1")

    # cute= rejects launch_pdl=True on both @tilefish.extern and tilefish.impl
    with pytest.raises(TilefishDeclarationError, match="launch_pdl="):

        @tilefish.extern(cute=fake_host, launch_pdl=True)
        def bad_cute(x: Tensor[16, f32], y: Out[Tensor[16, f32]]): ...

    with pytest.raises(TilefishDeclarationError, match="launch_pdl="):
        tilefish.impl(cute=fake_host, launch_pdl=True)

    # by_arch= top-level rejects launch_pdl=True
    with pytest.raises(TilefishDeclarationError, match="launch_pdl="):

        @tilefish.extern(
            by_arch={"sm_103": tilefish.impl(triton="pdl_mod:scale", num_warps=4)},
            grid=lambda N: (tilefish.cdiv(N, 256),),
            launch_pdl=True,
        )
        def bad_by_arch(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    # non-bool values rejected on extern and impl
    for bad in (1, 0, "true", None):
        with pytest.raises(TilefishDeclarationError, match="launch_pdl"):

            @tilefish.extern(triton="pdl_mod:scale", grid=lambda N: (N,), launch_pdl=bad)  # type: ignore[arg-type]
            def bad_val(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

        with pytest.raises(TilefishDeclarationError, match="launch_pdl"):
            tilefish.impl(triton="pdl_mod:scale", launch_pdl=bad)  # type: ignore[arg-type]

    # CompileSpec.from_dict rejects "launch_pdl": False, non-bool, schema 2, and CuTe spec with launch_pdl
    @tilefish.extern(triton="pdl_mod:scale", num_warps=4, launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
    def op(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (spec,) = compile_specs(op)
    doc = spec.to_dict()
    for bad_value in (False, 1, "true"):
        broken = dict(doc, launch_pdl=bad_value)
        with pytest.raises(TilefishSpecError, match="launch_pdl"):
            CompileSpec.from_dict(broken)

    schema2 = dict(doc, schema=2)
    with pytest.raises(TilefishSpecError, match="unknown fields.*launch_pdl"):
        CompileSpec.from_dict(schema2)

    @tilefish.extern(cute=fake_host)
    def ok_cute(x: Tensor[16, f32], y: Out[Tensor[16, f32]]): ...

    (cute_spec,) = compile_specs(ok_cute)
    with pytest.raises(TilefishSpecError, match="unknown fields.*launch_pdl"):
        CompileSpec.from_dict(dict(cute_spec.to_dict(), launch_pdl=True))


# -- build and manifest checks (sm_90+ gate and round-trip) ------------------------------------------------------------------------------


def test_triton_build_pdl_enforces_sm90_and_manifest_roundtrip(tmp_path, monkeypatch):
    compiler = fake_compile.install(monkeypatch)
    triton = fake_compile.fake_triton.triton

    @triton.jit
    def scale_k(x, y, n):
        pass

    @tilefish.extern(triton=scale_k, num_warps=4, launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
    def pdl_scale(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (spec,) = compile_specs(pdl_scale)

    # sm_80 is refused before Triton is even invoked (Triton does not reject sm_80 + launch_pdl itself)
    with pytest.raises(TilefishBuildError, match="sm_90"):
        build(spec, arch="sm_80", fn=scale_k, cache=False)
    assert compiler.count == 0

    # sm_90 and sm_103 succeed and record launch.launch_pdl=True and options["launch_pdl"]=True
    built = build(spec, arch="sm_103", fn=scale_k, cache=False)
    assert built.launch.launch_pdl is True
    assert built.launch.replay_blockers() == []
    assert built.options["launch_pdl"] is True

    # manifest round-trip through Rust NativeManifest + Python Manifest.built_kernel
    out_dir = tmp_path / "m"
    out_dir.mkdir()
    write_manifest([built], out_dir / "manifest.json", cubins=True)
    doc = json.loads((out_dir / "manifest.json").read_text())
    assert doc["kernels"][0]["launch"]["launch_pdl"] is True
    assert doc["kernels"][0]["options"]["launch_pdl"] is True

    loaded = Manifest.load(out_dir)
    bk = loaded.built_kernel(spec, "sm_103", pinned=True)
    assert bk.launch.launch_pdl is True
    _cuda.refuse_unsupported(bk)

    # refusing sm_80 at _cuda.refuse_unsupported as well
    with pytest.raises(TilefishRuntimeError, match="sm_90"):
        _cuda.refuse_unsupported(dataclasses.replace(bk, arch="sm_80"))

    # mismatching metadata.launch_pdl during build is refused
    compiler.launch_pdl = False
    with pytest.raises(TilefishBuildError, match="launch_pdl"):
        build(spec, arch="sm_103", fn=scale_k, cache=False)
    compiler.launch_pdl = None

    # mismatching spec (launch_pdl=False op vs launch_pdl=True manifest) is refused
    @tilefish.extern(triton=scale_k, num_warps=4, launch_pdl=False, grid=lambda N: (tilefish.cdiv(N, 256),))
    def pdl_scale(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...  # noqa: F811

    (plain_same_name_spec,) = compile_specs(pdl_scale)
    with pytest.raises(TilefishManifestError):
        loaded.built_kernel(plain_same_name_spec, "sm_103", pinned=True)


def test_prebuilt_binary_pdl_enforces_sm90_and_manifest_roundtrip(tmp_path, monkeypatch):
    ptx_path = bf.write_ptx(tmp_path)
    op = bf.make_ptx_op(ptx_path, name="axpy_pdl", launch_pdl=True)
    (spec,) = compile_specs(op)

    with pytest.raises(TilefishBuildError, match="sm_90"):
        _binary.build_binary(spec, op.binary, arch="sm_80")

    built = bf.fake_binary_build(spec, op.binary, arch="sm_103")
    assert built.launch.launch_pdl is True
    assert built.launch.replay_blockers() == []

    out_dir = tmp_path / "m_bin"
    write_manifest([built], out_dir, cubins=True)
    loaded = Manifest.load(out_dir)
    bk = loaded.built_kernel(spec, "sm_103", pinned=True)
    assert bk.launch.launch_pdl is True


# -- mocked CUDA driver launch and CuTe sentinel capture tests ---------------------------------------------------------------------------


def _mock_driver():
    """Minimal fake cuda.bindings.driver recording cuLaunchKernel / cuLaunchKernelEx calls."""

    class CUresult:
        CUDA_SUCCESS = 0

    class CUlaunchAttributeID:
        CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
        CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 5
        CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6

    class CUclusterSchedulingPolicy:
        CU_CLUSTER_SCHEDULING_POLICY_SPREAD = 1

    class CUlaunchConfig:
        def __init__(self):
            self.gridDimX = self.gridDimY = self.gridDimZ = 0
            self.blockDimX = self.blockDimY = self.blockDimZ = 0
            self.sharedMemBytes = 0
            self.hStream = None
            self.attrs = []
            self.numAttrs = 0

    class _ClusterDim:
        x = y = z = 0

    class _AttrValue:
        def __init__(self):
            self.clusterDim = _ClusterDim()
            self.clusterSchedulingPolicyPreference = 0
            self.programmaticStreamSerializationAllowed = 0

    class CUlaunchAttribute:
        def __init__(self):
            self.id = 0
            self.value = _AttrValue()

    calls = []

    def cuLaunchKernel(*args):
        calls.append(("cuLaunchKernel", args))
        return (CUresult.CUDA_SUCCESS,)

    def cuLaunchKernelEx(config, func, params, extra):
        calls.append(("cuLaunchKernelEx", config, func, params, extra))
        return (CUresult.CUDA_SUCCESS,)

    drv = types.SimpleNamespace(
        CUresult=CUresult,
        CUlaunchAttributeID=CUlaunchAttributeID,
        CUclusterSchedulingPolicy=CUclusterSchedulingPolicy,
        CUlaunchConfig=CUlaunchConfig,
        CUlaunchAttribute=CUlaunchAttribute,
        CUstream=lambda s: s,
        cuLaunchKernel=cuLaunchKernel,
        cuLaunchKernelEx=cuLaunchKernelEx,
    )
    return drv, calls


def _mock_loaded_kernel(launch_attrs: LaunchAttributes, arch: str = "sm_103"):
    """Construct a LoadedKernel bypassing real GPU initialization for unit testing ``launch()``."""
    @tilefish.extern(triton="pdl_mod:scale", num_warps=4, launch_pdl=launch_attrs.launch_pdl, num_ctas=launch_attrs.num_ctas, grid=lambda N: (tilefish.cdiv(N, 256),))
    def op(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (spec,) = compile_specs(op)
    built = types.SimpleNamespace(
        spec=spec,
        stem=spec.stem,
        arch=arch,
        symbol="tf_k",
        shared=0,
        block=(128, 1, 1),
        launch=launch_attrs,
        instrument=None,
        abi=lambda: {"params": [
            {"slot": 0, "index": 0, "name": "x", "kind": "pointer", "type": "*fp32", "ptx_type": "u64", "size": 8},
            {"slot": 1, "index": 1, "name": "y", "kind": "pointer", "type": "*fp32", "ptx_type": "u64", "size": 8},
            {"slot": 2, "index": 2, "name": "n", "kind": "scalar", "type": "i32", "ptx_type": "u32", "size": 4},
        ], "scratch": [{"name": "global_scratch"}, {"name": "profile_scratch"}], "scratch_slots": 2},
    )
    lk = object.__new__(_cuda.LoadedKernel)
    lk.built = built
    lk.function = 0xCAFE
    lk.block = (128, 1, 1)
    lk._abi = built.abi()["params"]
    lk.grid_limits = (65535, 65535, 65535)
    lk.persistent = None
    lk.sms = None
    return lk


def test_cuda_launch_attributes_for_pdl_plain_and_cluster(monkeypatch):
    drv, calls = _mock_driver()
    monkeypatch.setattr(_cuda, "_driver", lambda: drv)
    args = [("pointer", 0x1000), ("pointer", 0x2000), ("scalar", 256)]

    # 1. launch_pdl=False, num_ctas=1 -> cuLaunchKernel
    lk_plain = _mock_loaded_kernel(LaunchAttributes(0, 0, False, (1, 1, 1), 1, False))
    lk_plain.launch((4,), args, stream=0x1234)
    assert len(calls) == 1 and calls[0][0] == "cuLaunchKernel"

    # 2. launch_pdl=True, num_ctas=1 -> cuLaunchKernelEx with 1 attr (PSS=1)
    calls.clear()
    lk_pdl = _mock_loaded_kernel(LaunchAttributes(0, 0, True, (1, 1, 1), 1, False))
    lk_pdl.launch((4,), args, stream=0x1234)
    assert len(calls) == 1 and calls[0][0] == "cuLaunchKernelEx"
    cfg = calls[0][1]
    assert cfg.numAttrs == 1 and len(cfg.attrs) == 1
    assert cfg.attrs[0].id == drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    assert cfg.attrs[0].value.programmaticStreamSerializationAllowed == 1
    assert (cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ) == (4, 1, 1)

    # 3. launch_pdl=True, num_ctas=2 -> cuLaunchKernelEx with 3 attrs (cluster dim + spread policy + PSS=1)
    calls.clear()
    lk_both = _mock_loaded_kernel(LaunchAttributes(0, 0, True, (2, 1, 1), 2, False))
    lk_both.launch((4,), args, stream=0x1234)
    assert len(calls) == 1 and calls[0][0] == "cuLaunchKernelEx"
    cfg = calls[0][1]
    assert cfg.numAttrs == 3 and len(cfg.attrs) == 3
    ids = [a.id for a in cfg.attrs]
    assert ids == [
        drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
        drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
        drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
    ]
    assert (cfg.attrs[0].value.clusterDim.x, cfg.attrs[0].value.clusterDim.y, cfg.attrs[0].value.clusterDim.z) == (2, 1, 1)
    assert cfg.attrs[1].value.clusterSchedulingPolicyPreference == drv.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_SPREAD
    assert cfg.attrs[2].value.programmaticStreamSerializationAllowed == 1
    assert (cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ) == (8, 1, 1)


@pytest.mark.parametrize("edge_fn_name", ["cuGraphGetEdges", "cuGraphGetEdges_v2"])
@pytest.mark.parametrize("edge_type, want_pdl", [(1, True), (0, False)])
def test_cute_capture_launch_detects_pdl_from_sentinel_graph_edge(monkeypatch, edge_fn_name, edge_type, want_pdl):
    """Mock cuGraphGetEdges / cuGraphGetEdges_v2 and verify ``_cute.capture_launch`` detects PDL via sentinel->user edge."""
    param0 = ctypes.c_uint64(0xDEAD_BEEF_0000_0000)
    slots = (ctypes.c_void_p * 1)(ctypes.addressof(param0))
    sentinel_func = 0x1111
    user_func = 0x2222
    sentinel_node = 0xA001
    user_node = 0xA002
    launched = []

    class CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1

    class CUstreamCaptureMode:
        CU_STREAM_CAPTURE_MODE_RELAXED = 2

    class CUgraphNodeType:
        CU_GRAPH_NODE_TYPE_KERNEL = 0

    class CUgraphDependencyType:
        CU_GRAPH_DEPENDENCY_TYPE_DEFAULT = 0
        CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC = 1

    class CUlaunchAttributeID:
        CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
        CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 5
        CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
        CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 7

    def cuGraphKernelNodeGetParams(node):
        if node == sentinel_node:
            return (0, types.SimpleNamespace(func=sentinel_func, gridDimX=1, gridDimY=1, gridDimZ=1, blockDimX=1, blockDimY=1, blockDimZ=1, sharedMemBytes=0, kernelParams=0))
        return (0, types.SimpleNamespace(func=user_func, gridDimX=4, gridDimY=1, gridDimZ=1, blockDimX=128, blockDimY=1, blockDimZ=1, sharedMemBytes=64, kernelParams=ctypes.addressof(slots)))

    def cuGraphGetEdges(graph, count):
        if count == 0:
            return (0, [], [], [], 1)
        return (0, [sentinel_node], [user_node], [types.SimpleNamespace(type=edge_type, from_port=edge_type, to_port=0)], 1)

    drv_attrs = dict(
        CUresult=CUresult,
        CUstreamCaptureMode=CUstreamCaptureMode,
        CUgraphNodeType=CUgraphNodeType,
        CUgraphDependencyType=CUgraphDependencyType,
        CUlaunchAttributeID=CUlaunchAttributeID,
        CUstream=lambda s: s,
        cuCtxGetCurrent=lambda: (0, 0xC001),
        cuModuleLoadData=lambda ptx: (0, 0x5001),
        cuModuleGetFunction=lambda mod, name: (0, sentinel_func),
        cuModuleUnload=lambda mod: (0,),
        cuStreamBeginCapture=lambda s, m: (0,),
        cuLaunchKernel=lambda func, *rest: (launched.append(func), (0,))[1],
        cuStreamEndCapture=lambda s: (0, 0x9001),
        cuGraphGetNodes=lambda g, c: (0, [user_node, sentinel_node], 2) if c else (0, [], 2),  # reversed order on purpose
        cuGraphNodeGetType=lambda n: (0, CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL),
        cuGraphKernelNodeGetParams=cuGraphKernelNodeGetParams,
        cuFuncGetName=lambda f: (0, b"cute_kern"),
        cuFuncGetParamInfo=lambda f, idx: (0, 0, 8) if idx == 0 else (1, 0, 0),
        # simulate driver returning CUDA_ERROR_INVALID_VALUE for PSS node attribute (the real CUDA behavior)
        cuGraphKernelNodeGetAttribute=lambda n, a: (CUresult.CUDA_ERROR_INVALID_VALUE, None),
        cuGraphDestroy=lambda g: (0,),
    )
    drv_attrs[edge_fn_name] = cuGraphGetEdges
    drv = types.SimpleNamespace(**drv_attrs)
    monkeypatch.setattr(_cute, "_driver", lambda: drv)
    monkeypatch.setattr(_cuda, "_driver", lambda: drv)
    monkeypatch.setattr(_cute, "_sentinels", {})

    cap = _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op")
    assert launched == [sentinel_func]
    assert cap.name == "cute_kern"
    assert cap.grid == (4, 1, 1) and cap.block == (128, 1, 1) and cap.shared == 64
    assert cap.pdl is want_pdl
    assert cap.cooperative is False


@pytest.mark.parametrize(
    "nodes, node_types, match",
    [
        # 0 user kernels (only the sentinel node)
        ([0xA001], {0xA001: 0}, r"enqueues 0 operations \(0 kernel launches\)"),
        # 2 user kernels (sentinel + 2 user kernel nodes)
        ([0xA001, 0xA002, 0xA003], {0xA001: 0, 0xA002: 0, 0xA003: 0}, r"enqueues 2 operations \(2 kernel launches\)"),
        # non-kernel node alone (sentinel + 1 memcpy node)
        ([0xA001, 0xA004], {0xA001: 0, 0xA004: 1}, r"enqueues 1 operations \(0 kernel launches\)"),
        # user kernel plus a non-kernel node (sentinel + 1 user kernel + 1 memcpy node)
        ([0xA001, 0xA002, 0xA004], {0xA001: 0, 0xA002: 0, 0xA004: 1}, r"enqueues 2 operations \(1 kernel launches\)"),
    ],
)
def test_cute_capture_launch_refuses_bad_node_counts_and_destroys_graph(monkeypatch, nodes, node_types, match):
    """Capture graphs with 0 kernels, 2 kernels, or non-kernel nodes raise ``TilefishBuildError`` and destroy the graph."""
    graph_handle = 0x9002
    destroyed = []

    class CUresult:
        CUDA_SUCCESS = 0

    class CUstreamCaptureMode:
        CU_STREAM_CAPTURE_MODE_RELAXED = 2

    class CUgraphNodeType:
        CU_GRAPH_NODE_TYPE_KERNEL = 0
        CU_GRAPH_NODE_TYPE_MEMCPY = 1

    drv = types.SimpleNamespace(
        CUresult=CUresult,
        CUstreamCaptureMode=CUstreamCaptureMode,
        CUgraphNodeType=CUgraphNodeType,
        CUstream=lambda s: s,
        cuCtxGetCurrent=lambda: (0, 0xC001),
        cuModuleLoadData=lambda ptx: (0, 0x5001),
        cuModuleGetFunction=lambda mod, name: (0, 0x1111),
        cuModuleUnload=lambda mod: (0,),
        cuStreamBeginCapture=lambda s, m: (0,),
        cuLaunchKernel=lambda func, *rest: (0,),
        cuStreamEndCapture=lambda s: (0, graph_handle),
        cuGraphGetNodes=lambda g, c: (0, list(nodes), len(nodes)) if c else (0, [], len(nodes)),
        cuGraphNodeGetType=lambda n: (0, node_types[n]),
        cuGraphDestroy=lambda g: (destroyed.append(g), (0,))[1],
    )
    monkeypatch.setattr(_cute, "_driver", lambda: drv)
    monkeypatch.setattr(_cuda, "_driver", lambda: drv)
    monkeypatch.setattr(_cute, "_sentinels", {})

    with pytest.raises(TilefishBuildError, match=match):
        _cute.capture_launch(lambda: None, stream=0x1234, stem="cute_op")
    assert destroyed == [graph_handle]


def test_launch_pdl_and_global_scratch_are_mutually_exclusive(tmp_path, monkeypatch):
    # 1. Declaration refusals (@tilefish.extern and tilefish.impl)
    with pytest.raises(TilefishDeclarationError, match="global_scratch=256"):

        @tilefish.extern(triton="pdl_mod:scale", num_warps=4, global_scratch=256, launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
        def bad_decl(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    with pytest.raises(TilefishDeclarationError, match="global_scratch=256"):
        tilefish.impl(triton="pdl_mod:scale", num_warps=4, global_scratch=256, launch_pdl=True)

    # 2. Spec validation refusal (hand-crafted JSON with both launch_pdl and global_scratch)
    @tilefish.extern(triton="pdl_mod:scale", num_warps=4, launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
    def pdl_op(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (pdl_spec,) = compile_specs(pdl_op)
    with pytest.raises(TilefishSpecError, match="launch_pdl cannot be combined with global_scratch"):
        CompileSpec.from_dict(dict(pdl_spec.to_dict(), global_scratch=256))

    # 3. Build refusals: pre-compile option override AND compiled metadata reporting global_scratch_size > 0
    compiler = fake_compile.install(monkeypatch)
    triton = fake_compile.fake_triton.triton

    @triton.jit
    def scratch_k(x, y, n):
        pass

    @tilefish.extern(triton=scratch_k, num_warps=4, global_scratch=256, grid=lambda N: (tilefish.cdiv(N, 256),))
    def scratch_only(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    @tilefish.extern(triton=scratch_k, num_warps=4, launch_pdl=True, grid=lambda N: (tilefish.cdiv(N, 256),))
    def pdl_only(x: Tensor[N, f32], y: Out[Tensor[N, f32]], n: N): ...

    (scratch_spec,) = compile_specs(scratch_only)
    with pytest.raises(TilefishBuildError, match="global_scratch=256"):
        build(scratch_spec, arch="sm_103", fn=scratch_k, options={"launch_pdl": True}, cache=False)
    assert compiler.count == 0

    (pdl_only_spec,) = compile_specs(pdl_only)
    compiler.global_scratch = 256
    compiler.global_scratch_align = 128
    with pytest.raises(TilefishBuildError, match="cannot be combined with launch_pdl=True") as err:
        build(pdl_only_spec, arch="sm_103", fn=scratch_k, cache=False)
    assert "declare global_scratch=" not in str(err.value)
    compiler.global_scratch = 0
    compiler.global_scratch_align = 1

    # 4. Manifest load, built_kernel, and _cuda.refuse_unsupported refusals
    built = build(pdl_only_spec, arch="sm_103", fn=scratch_k, cache=False)
    out_dir = tmp_path / "m_pdl_scratch"
    out_dir.mkdir()
    write_manifest([built], out_dir / "manifest.json", cubins=True)

    # Mutate the written manifest to combine launch_pdl=True with global_scratch_size=256
    mpath = out_dir / "manifest.json"
    doc = json.loads(mpath.read_text())
    doc["kernels"][0]["launch"]["global_scratch_size"] = 256
    doc["kernels"][0]["launch"]["global_scratch_align"] = 128
    mpath.write_text(json.dumps(doc))

    with pytest.raises(TilefishManifestError, match="global_scratch_size=256"):
        Manifest.load(out_dir)

    # Python Manifest.built_kernel also refuses it directly if bypassed
    clean_dir = tmp_path / "m_pdl_clean"
    clean_dir.mkdir()
    write_manifest([built], clean_dir / "manifest.json", cubins=True)
    loaded_clean = Manifest.load(clean_dir)
    loaded_clean._artifacts[("pdl_only", "sm_103")].entry["launch"]["global_scratch_size"] = 256
    loaded_clean._artifacts[("pdl_only", "sm_103")].entry["launch"]["global_scratch_align"] = 128
    with pytest.raises(TilefishManifestError, match="global_scratch_size=256"):
        loaded_clean.built_kernel(pdl_only_spec, "sm_103", pinned=True)

    # LaunchAttributes.replay_blockers and _cuda.refuse_unsupported also refuse it
    bad_launch = LaunchAttributes(256, 0, True, (1, 1, 1), 1, False, 128)
    assert bad_launch.replay_blockers() == ["launch_pdl=True with global_scratch_size=256"]
    with pytest.raises(TilefishRuntimeError, match="launch_pdl=True with global_scratch_size=256"):
        _cuda.refuse_unsupported(dataclasses.replace(built, launch=bad_launch))


def test_cute_edge_is_pdl_refuses_missing_or_legacy_edge_api(monkeypatch):
    class CUresult:
        CUDA_SUCCESS = 0

    drv_missing = types.SimpleNamespace(CUresult=CUresult)
    monkeypatch.setattr(_cuda, "_driver", lambda: drv_missing)
    with pytest.raises(TilefishBuildError, match="neither cuGraphGetEdges_v2 nor cuGraphGetEdges"):
        _cute._edge_is_pdl(drv_missing, 1, 2, 3, "cute_op")

    drv_legacy = types.SimpleNamespace(CUresult=CUresult, cuGraphGetEdges=lambda g, c: (0, [], [], 0))
    monkeypatch.setattr(_cuda, "_driver", lambda: drv_legacy)
    with pytest.raises(TilefishBuildError, match="did not return edge dependency data"):
        _cute._edge_is_pdl(drv_legacy, 1, 2, 3, "cute_op")
