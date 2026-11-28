"""CPU unit tests for the Rust PyO3 extension (`tilefish._native`) and `_native_runtime` bridge.

Verifies the Single Source of Truth bindings (strict JSON, canonical JSON, digests, ELF64,
`NativeManifest`, `NativeLaunchPlan`, `NativePlanSet`, error mapping, zero-copy tensor region
descriptors, and driver/library probes) without requiring a GPU.
"""

import json

import pytest
from built_fakes import fake_build, rowop, scale
from elf_builder import arch_header, cubin_like as any_cubin_like

import tilefish
from tilefish import Dim, Manifest, Tensor, TilefishManifestError, TilefishRuntimeError, _native, _native_runtime, bf16
from tilefish._plan import PLAN_NAME, PLAN_SET_NAME, load_plan, plan as make_plan, plan_digest, plan_file_name, set_digest
from tilefish.aot import compile_specs, write_manifest


def _cubin(arch: str = "sm_90", **kw) -> bytes:
    return any_cubin_like(**{**arch_header(arch), **kw})


def _make_manifest_dir(tmp_path):
    built = [fake_build(s) for s in compile_specs(scale)] + [fake_build(s) for s in compile_specs(rowop)]
    write_manifest(built, tmp_path / "manifest.json", cubins=True)
    return tmp_path


def _make_simple_graph():
    n = Dim("n", buckets=[64, 128], divisible_by=16)

    @tilefish.graph
    def double_scale(x: Tensor[n, bf16]) -> Tensor[n, bf16]:
        y = scale(x)
        return scale(y)

    return double_scale


def _write_exported_plan(tmp_path, g):
    p = make_plan(g)
    built = [fake_build(s) for s in compile_specs(scale)]
    write_manifest(built, tmp_path / "manifest.json", cubins=True)
    m = Manifest.load(tmp_path)
    p = p.with_manifest("sm_90", m.digest)
    (tmp_path / PLAN_NAME).write_text(p.to_json())
    return tmp_path, m, p


# -- strict JSON, canonical JSON, digests --------------------------------------------------------------------


def test_strict_json_and_canonical_json():
    doc = _native.parse_strict_json('{"b": 1, "a": [true, null, "ok"]}')
    assert doc == {"a": [True, None, "ok"], "b": 1}
    assert _native.canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    with pytest.raises(TilefishManifestError, match='key "a" twice'):
        _native.parse_strict_json('{"a": 1, "a": 2}')
    with pytest.raises(TilefishManifestError, match="constant NaN"):
        _native.parse_strict_json('{"a": NaN}')
    with pytest.raises(TilefishManifestError, match="does not fit a float"):
        _native.parse_strict_json('{"a": 1e999}')
    with pytest.raises(OverflowError):
        _native.canonical_json({"huge": 1 << 80})


def test_validate_library_entry_rejects_malformed():
    with pytest.raises(TilefishManifestError):
        _native.validate_library_entry("{}", 0)
    with pytest.raises(TilefishManifestError):
        _native.validate_library_entry('{"impl": "unknown.op"}', 3)
    with pytest.raises(TilefishManifestError):
        _native.validate_library_entry('{"impl": "cudnn.conv_fwd"}', 1)


def test_elf_bindings_roundtrip():
    blob = _cubin("sm_90", shared=128)
    ident, ty, machine, version, flags, shstrndx, sections = _native.elf_parse(blob)
    assert ident.startswith(b"\x7fELF")
    assert machine == 190
    assert any(s[1] == ".text.tf_k" for s in sections)
    assert _native.elf_sm(blob) == 90
    assert _native.elf_uses_shared(blob, "tf_k") is True
    assert _native.elf_shared_sizes(blob, "tf_k") == (128, 0)
    digest = _native.elf_code_digest(blob)
    assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")
    assert _native.elf_is_debug_section(".debug_line") is True
    assert _native.elf_is_debug_section(".text.tf_k") is False


# -- NativeManifest ------------------------------------------------------------------------------------------


def test_native_manifest_load_and_from_embedded(tmp_path):
    d = _make_manifest_dir(tmp_path)
    m = Manifest.load(d)
    nm = m.native_manifest()
    assert nm.digest == m.digest
    assert nm.is_instrumented is False
    assert sorted(nm.entry_keys) == [("rowop.S32", "sm_90"), ("rowop.S64", "sm_90"), ("scale", "sm_90")]
    assert nm.library_keys == []
    assert nm.conv_keys == []
    assert nm.cubin_bytes("scale", "sm_90") == _cubin("sm_90")
    assert nm.cubin_bytes("missing", "sm_90") is None
    nm.require_digest(m.digest)
    with pytest.raises(TilefishManifestError):
        nm.require_digest("0" * 64)

    # Embedded loading produces the exact same verified manifest and digest.
    manifest_bytes = (d / "manifest.json").read_bytes()
    cubins = [(p.name, p.read_bytes()) for p in sorted(d.glob("*.cubin"))]
    emb = _native.NativeManifest.from_embedded(manifest_bytes, cubins, pin=m.digest)
    assert emb.digest == m.digest
    assert emb.cubin_bytes("scale", "sm_90") == _cubin("sm_90")
    assert emb.with_sm_partition(30).digest == m.digest

    # Anchor validation
    with pytest.raises(TilefishManifestError, match="not both"):
        _native.NativeManifest.load(str(d), pin=m.digest, trust_directory=True)
    with pytest.raises(TilefishManifestError, match="pin="):
        _native.NativeManifest.load(str(d))


# -- NativeLaunchPlan & NativePlanSet ------------------------------------------------------------------------


def test_native_launch_plan_and_plan_set(tmp_path):
    g = _make_simple_graph()
    d, m, p = _write_exported_plan(tmp_path, g)

    loaded = load_plan(d, g, pin=p.digest)
    np = loaded.native_plan()
    assert np is not None
    assert np.digest == p.digest == plan_digest(p.doc)
    assert np.manifest_digest == m.digest
    assert np.graph == g.name
    assert np.arch == "sm_90"
    assert np.arena_bytes == p.arena_bytes
    assert np.outputs == p.outputs
    assert np.manifest.digest == m.digest

    # Standalone NativeLaunchPlan.load and from_embedded agree.
    direct = _native.NativeLaunchPlan.load(str(d), pin=p.digest)
    assert direct.digest == p.digest
    emb = _native.NativeLaunchPlan.from_embedded((d / PLAN_NAME).read_bytes(), m.native_manifest(), pin=p.digest)
    assert emb.digest == p.digest

    # Build a PlanSet directory (`plans.json` + `<graph>.plan.json`) and load via NativePlanSet.
    (d / plan_file_name(g.name)).write_text(p.to_json())
    set_doc = {
        "schema": "tilefish.plan-set.v1",
        "tilefish": tilefish.__version__,
        "arch": "sm_90",
        "manifest_digest": m.digest,
        "plans": {g.name: p.digest},
    }
    set_doc["set_digest"] = set_digest(set_doc)
    (d / PLAN_SET_NAME).write_text(json.dumps(set_doc, indent=2) + "\n")

    ns = _native.NativePlanSet.load(str(d), pin=set_doc["set_digest"])
    assert ns.digest == set_doc["set_digest"]
    assert ns.manifest_digest == m.digest
    assert ns.arch == "sm_90"
    assert ns.plan_names == [g.name]
    assert ns.plan(g.name).digest == p.digest
    assert ns.sm_partition is None
    ns_part = ns.with_sm_partition(32)
    assert ns_part.sm_partition == 32
    assert ns_part.plan(g.name).sm_partition == 32
    assert direct.sm_partition is None
    assert direct.with_sm_partition(16).sm_partition == 16


# -- driver probe, preload_cuda_lib, and _native_runtime helpers ---------------------------------------------


def test_driver_probe_and_preload_error():
    assert isinstance(_native.driver_available(), bool)
    with pytest.raises(TilefishRuntimeError, match="min_sm_count"):
        _native.NativeGreenContext.split(0, 0)
    with pytest.raises(TilefishRuntimeError, match="count"):
        _native.NativeGreenContext.split_disjoint(0, 0, 8)
    with pytest.raises(TilefishRuntimeError, match="min_sm_count"):
        _native.NativeGreenContext.split_with_remainder(0, 0)
    if not _native.driver_available():
        with pytest.raises(TilefishRuntimeError, match="CUDA driver"):
            _native.NativeContext.primary(0)
        with pytest.raises(TilefishRuntimeError, match="CUDA driver"):
            _native.NativeGreenContext.split(0, 8)
        with pytest.raises(TilefishRuntimeError, match="CUDA driver"):
            _native.NativeGreenContext.split_disjoint(0, 2, 8)
        with pytest.raises(TilefishRuntimeError, match="CUDA driver"):
            _native.NativeGreenContext.split_with_remainder(0, 8)
    assert _native.preload_cuda_lib("/nonexistent/tilefish/libcublasLt.so") is False


def test_native_runtime_tensor_region_and_clear_caches():
    c = _native_runtime.tensor_region(0x1000, 0, "bf16", [4, 8])
    assert c == {
        "addr": 0x1000,
        "len_bytes": 64,
        "device": 0,
        "dtype": "bf16",
        "shape": [4, 8],
        "offset": 0,
        "access": "inout",
    }
    s = _native_runtime.tensor_region(0x2000, 0, "torch.float32", [3, 4], strides=[8, 1], offset=2, access="in")
    # span = 1 + (3 - 1) * 8 + (4 - 1) * 1 = 20 elements; (offset 2 + 20) * 4 = 88 bytes
    assert s["len_bytes"] == 88
    assert s["strides"] == [8, 1]
    assert s["access"] == "in"
    z = _native_runtime.tensor_region(0x3000, 0, "u8", [0])
    assert z["len_bytes"] == 0
    with pytest.raises(TilefishRuntimeError, match="unsupported tensor dtype"):
        _native_runtime.tensor_region(0x1000, 0, "complex128", [4])
    _native_runtime.clear_caches()
