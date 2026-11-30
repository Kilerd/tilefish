"""Tests for default line-info stripping (``line_info=False``), opt-in line tables, and lock/schema compatibility."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import types

import fake_compile
import pytest

import tilefish
from tilefish import (
    Dim,
    Manifest,
    Tensor,
    TilefishBuildError,
    TilefishLockError,
    _build,
    _cache,
    _lock,
    _manifest,
    _sass,
    _source,
    aot,
    explain,
    f32,
    runtime,
)


M = Dim("M", divisible_by=16)


@tilefish.kernel(name="li_scale")
def li_scale(x: Tensor[M, f32]) -> Tensor[M, f32]:
    return x * 2.0


# -- resolve_line_info ----------------------------------------------------------------------------------------------------------------


def test_resolve_line_info_defaults_and_env(monkeypatch):
    monkeypatch.delenv(_source.LINE_INFO_ENV, raising=False)
    monkeypatch.delenv(_source.DEBUG_PATHS_ENV, raising=False)
    assert _source.resolve_line_info() is False
    assert _source.resolve_line_info(None) is False
    assert _source.resolve_line_info(True) is True
    assert _source.resolve_line_info(False) is False

    for bad in (1, 0, "1", "true", []):
        with pytest.raises(TilefishBuildError, match=r"line_info must be True, False, or None"):
            _source.resolve_line_info(bad)  # type: ignore[arg-type]

    for val in ("", "0", "false", "FALSE", " 0 "):
        monkeypatch.setenv(_source.LINE_INFO_ENV, val)
        assert _source.resolve_line_info() is False

    for val in ("1", "true", "TRUE", " true "):
        monkeypatch.setenv(_source.LINE_INFO_ENV, val)
        assert _source.resolve_line_info() is True
        assert _source.resolve_line_info(False) is False  # explicit False overrides env

    monkeypatch.setenv(_source.LINE_INFO_ENV, "yes")
    with pytest.raises(TilefishBuildError, match=r"TILEFISH_LINE_INFO='yes'"):
        _source.resolve_line_info()
    # explicit bool bypasses invalid env var
    assert _source.resolve_line_info(True) is True
    assert _source.resolve_line_info(False) is False


def test_resolve_line_info_with_absolute_debug_paths(monkeypatch):
    monkeypatch.delenv(_source.LINE_INFO_ENV, raising=False)
    monkeypatch.setenv(_source.DEBUG_PATHS_ENV, "absolute")
    assert _source.resolve_line_info() is True
    assert _source.resolve_line_info(False) is False
    monkeypatch.setenv(_source.LINE_INFO_ENV, "0")
    assert _source.resolve_line_info() is False
    monkeypatch.setenv(_source.LINE_INFO_ENV, "false")
    assert _source.resolve_line_info() is False


# -- _with_line_info & build() --------------------------------------------------------------------------------------------------------


def test_with_line_info_toggles_knob_and_env_and_restores_on_exception(monkeypatch):
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)
    compilation = types.SimpleNamespace(disable_line_info=False)
    triton = types.SimpleNamespace(knobs=types.SimpleNamespace(compilation=compilation))

    with _build._with_line_info(triton, False):
        assert compilation.disable_line_info is True
        assert os.environ["TRITON_DISABLE_LINE_INFO"] == "1"
    assert compilation.disable_line_info is False
    assert "TRITON_DISABLE_LINE_INFO" not in os.environ

    monkeypatch.setenv("TRITON_DISABLE_LINE_INFO", "1")
    compilation.disable_line_info = True
    with _build._with_line_info(triton, True):
        assert compilation.disable_line_info is False
        assert os.environ["TRITON_DISABLE_LINE_INFO"] == "0"
    assert compilation.disable_line_info is True
    assert os.environ["TRITON_DISABLE_LINE_INFO"] == "1"

    with pytest.raises(RuntimeError, match="boom"):
        with _build._with_line_info(triton, True):
            assert compilation.disable_line_info is False
            raise RuntimeError("boom")
    assert compilation.disable_line_info is True
    assert os.environ["TRITON_DISABLE_LINE_INFO"] == "1"


def test_with_line_info_supports_scoped_triton_knobs(monkeypatch):
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)

    class ScopedCompilation:
        def __init__(self) -> None:
            self.disable_line_info = False
            self.entered = 0
            self.exited = 0

        @contextlib.contextmanager
        def scope(self):
            self.entered += 1
            prev = self.disable_line_info
            try:
                yield
            finally:
                self.disable_line_info = prev
                self.exited += 1

    comp = ScopedCompilation()
    triton = types.SimpleNamespace(knobs=types.SimpleNamespace(compilation=comp))
    with _build._with_line_info(triton, False):
        assert comp.disable_line_info is True
        assert os.environ["TRITON_DISABLE_LINE_INFO"] == "1"
    assert comp.disable_line_info is False
    assert comp.entered == 1 and comp.exited == 1
    assert "TRITON_DISABLE_LINE_INFO" not in os.environ


def test_build_passes_disable_line_info_knob_and_caches_separately(monkeypatch, tmp_path):
    compiler = fake_compile.install(monkeypatch)
    monkeypatch.setattr(runtime, "_modules", {})
    monkeypatch.setattr(runtime, "_gen_root", [])
    monkeypatch.setattr(runtime, "_warned_gen_roots", set())
    monkeypatch.setenv("TILEFISH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv(_source.LINE_INFO_ENV, raising=False)
    monkeypatch.delenv(_source.DEBUG_PATHS_ENV, raising=False)

    triton = sys.modules["triton"]
    observed: list[tuple[bool, str | None]] = []
    compiler.during = lambda: observed.append(
        (triton.knobs.compilation.disable_line_info, os.environ.get("TRITON_DISABLE_LINE_INFO"))
    )

    low = li_scale.lower()
    (spec,) = low.specs()
    fn = runtime.load_lowered(low)

    # Default build: disable_line_info=True
    aot.build(spec, arch=90, fn=fn)
    assert observed == [(True, "1")]
    assert triton.knobs.compilation.disable_line_info is False
    assert compiler.count == 1

    # Repeating default build hits cache (no recompile)
    aot.build(spec, arch=90, fn=fn)
    assert compiler.count == 1

    # line_info=True misses default cache entry and compiles with disable_line_info=False
    aot.build(spec, arch=90, fn=fn, line_info=True)
    assert observed == [(True, "1"), (False, "0")]
    assert compiler.count == 2

    # TILEFISH_LINE_INFO=1 hits the line_info=True cache entry
    monkeypatch.setenv(_source.LINE_INFO_ENV, "1")
    aot.build(spec, arch=90, fn=fn)
    assert compiler.count == 2

    # Explicit line_info=False hits the default cache entry even when env=1
    aot.build(spec, arch=90, fn=fn, line_info=False)
    assert compiler.count == 2


# -- _cache.codegen_environment & CACHE_RECIPE ----------------------------------------------------------------------------------------


def test_codegen_environment_distinguishes_line_info(monkeypatch):
    monkeypatch.delenv(_source.LINE_INFO_ENV, raising=False)
    monkeypatch.delenv(_source.DEBUG_PATHS_ENV, raising=False)
    assert _cache.CACHE_RECIPE >= 6

    env_off = _cache.codegen_environment(line_info=False)
    env_on = _cache.codegen_environment(line_info=True)
    assert env_off["env"]["TILEFISH_LINE_INFO"] == "0"
    assert env_on["env"]["TILEFISH_LINE_INFO"] == "1"
    assert env_off != env_on

    key_off = _cache.cache_key(
        arch=90, ir_digest="a" * 64, triton_version="3.5.1", ptxas_version="12.9", options={}, environment=env_off, files={}
    )
    key_on = _cache.cache_key(
        arch=90, ir_digest="a" * 64, triton_version="3.5.1", ptxas_version="12.9", options={}, environment=env_on, files={}
    )
    assert key_off != key_on


# -- _sass.triton_ptxas_flags ---------------------------------------------------------------------------------------------------------


def test_triton_ptxas_flags_reflects_line_info(monkeypatch):
    monkeypatch.delenv(_source.LINE_INFO_ENV, raising=False)
    monkeypatch.delenv(_source.DEBUG_PATHS_ENV, raising=False)
    monkeypatch.delenv("TRITON_DISABLE_LINE_INFO", raising=False)

    assert _sass.triton_ptxas_flags({}) == ["-lineinfo", "-suppress-debug-info", "-v"]
    assert _sass.triton_ptxas_flags({}, line_info=True) == ["-lineinfo", "-v"]
    assert _sass.triton_ptxas_flags({}, line_info=False) == ["-lineinfo", "-suppress-debug-info", "-v"]

    monkeypatch.setenv(_source.LINE_INFO_ENV, "1")
    assert _sass.triton_ptxas_flags({}) == ["-lineinfo", "-v"]
    monkeypatch.delenv(_source.LINE_INFO_ENV)

    monkeypatch.setenv("TRITON_DISABLE_LINE_INFO", "0")
    assert _sass.triton_ptxas_flags({}) == ["-lineinfo", "-v"]

    monkeypatch.setenv(_source.LINE_INFO_ENV, "0")
    assert _sass.triton_ptxas_flags({}) == ["-lineinfo", "-suppress-debug-info", "-v"]


# -- explain hint when line info is absent --------------------------------------------------------------------------------------------


def test_explain_prints_line_info_hint_when_line_tables_absent():
    listing = _sass.parse_listing(
        '\t.target\tsm_103a\n'
        '\t.section\t.text.tf_k,"ax",@progbits\n'
        '        /*0000*/                   FMUL R5, R2, 2 ;\n'
        '        /*0010*/                   EXIT ;\n'
    )
    e = explain.Explained(
        stem="li_scale",
        arch="sm_103",
        symbol="tf_k",
        listing=listing,
        sass_label="its SASS, read by nvdisasm 13.5.37",
        attributes={},
        launch={"block": [128, 1, 1], "shared": 0},
        origin="kernel",
        traced=True,
    )
    assert e.has_line_info is False
    for text in (e.annotate(), e.lines_text(), e.summary_text()):
        assert "line_info=True" in text and "TILEFISH_LINE_INFO=1" in text
    assert "(no line information)" in e.annotate()
    assert "(no line information)" in e.lines_text()

    diff_text = explain.diff(e, e)
    assert "line_info=True" in diff_text and "TILEFISH_LINE_INFO=1" in diff_text


# -- lock & schema-3 cross-version compatibility --------------------------------------------------------------------------------------


def test_lock_and_schema3_cross_version_compatibility(monkeypatch, tmp_path):
    fake_compile.install(monkeypatch)
    monkeypatch.setattr(runtime, "_modules", {})
    monkeypatch.setattr(runtime, "_gen_root", [])
    monkeypatch.setattr(runtime, "_warned_gen_roots", set())
    monkeypatch.setenv("TILEFISH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv(_source.LINE_INFO_ENV, raising=False)
    monkeypatch.delenv(_source.DEBUG_PATHS_ENV, raising=False)

    assert _lock.COMPILER_RECIPE == 2

    # 1. Export & write lock stamped with an older tilefish version string at the same COMPILER_RECIPE.
    gpu_dir = tmp_path / "gpu_out"
    lock_path = tmp_path / "sm90.lock.json"
    with monkeypatch.context() as m:
        m.setattr(tilefish, "__version__", "0.0.17")
        exported = runtime.export([li_scale], gpu_dir, arch=90)
        doc = runtime.write_lock(gpu_dir, lock_path)

    assert doc["tilefish"] == "0.0.17"
    assert doc["compiler_recipe"] == _lock.COMPILER_RECIPE

    # 2. Newer tilefish.__version__ with the same COMPILER_RECIPE rebuilds & verifies cleanly.
    cpu_dir = tmp_path / "cpu_out"
    with monkeypatch.context() as m:
        m.setattr(tilefish, "__version__", "0.0.99")
        rebuilt = runtime.export([li_scale], cpu_dir, lock=lock_path)
    assert rebuilt.digest == exported.digest
    assert (cpu_dir / "manifest.json").read_bytes() == (gpu_dir / "manifest.json").read_bytes()

    # 3. Mismatched COMPILER_RECIPE fails with a clear message.
    bad_doc = json.loads(lock_path.read_text())
    bad_doc["compiler_recipe"] = _lock.COMPILER_RECIPE - 1
    bad_lock = tmp_path / "bad_recipe.lock.json"
    bad_lock.write_bytes(_lock.canonical(bad_doc))
    with pytest.raises(TilefishLockError, match=rf"compiler recipe {_lock.COMPILER_RECIPE - 1}.*compiler recipe {_lock.COMPILER_RECIPE}.*re-lock"):
        runtime.export([li_scale], tmp_path / "cpu_bad", lock=bad_lock)

    # 4. Schema-3 manifest stamped with an older "tilefish" version produces the exact same digest and loads cleanly.
    manifest_path = gpu_dir / "manifest.json"
    m_v17 = json.loads(manifest_path.read_text())
    m_v20 = dict(m_v17, tilefish="0.0.20")
    d_v17 = _manifest.manifest_digest(m_v17)
    d_v20 = _manifest.manifest_digest(m_v20)
    assert d_v17 == d_v20 == exported.digest

    loaded = Manifest.load(gpu_dir, pin=d_v20)
    assert loaded.digest == d_v17


# -- GPU end-to-end test: formatting resilience ---------------------------------------------------------------------------------------


def _load_temp_module(path: pathlib.Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.gpu
def test_gpu_default_strips_line_info_for_formatting_resilient_cubins(tmp_path, monkeypatch):
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    major, minor = torch.cuda.get_device_capability()
    arch = major * 10 + minor
    monkeypatch.delenv(_source.LINE_INFO_ENV, raising=False)
    monkeypatch.delenv(_source.DEBUG_PATHS_ENV, raising=False)

    body = (
        "import triton\n"
        "import triton.language as tl\n"
        "import tilefish\n"
        "from tilefish import Dim, Out, Tensor, const, f32\n"
        "from tilefish.dims import cdiv\n"
        "N = Dim('N', divisible_by=16)\n"
        "@triton.jit\n"
        "def fmt_add_jit(x_ptr, y_ptr, n_elem, BLOCK: tl.constexpr):\n"
        "    pid = tl.program_id(0)\n"
        "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
        "    mask = offs < n_elem\n"
        "    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1.0, mask=mask)\n"
        "@tilefish.extern(triton=fmt_add_jit, num_warps=4, grid=lambda N: (cdiv(N, 256),))\n"
        "def fmt_add_ext(x_ptr: Tensor[N, f32], y_ptr: Out[Tensor[N, f32]], n_elem: N, *, BLOCK: const = 256): ...\n"
        "@tilefish.kernel(name='fmt_add')\n"
        "def fmt_add(x: Tensor[N, f32]) -> Tensor[N, f32]:\n"
        "    return x + 1.0\n"
    )
    shifted = "\n" * 12 + "# Reformatting comments and blank lines before the kernels\n" * 5 + body

    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a, file_b = dir_a / "fmt_mod.py", dir_b / "fmt_mod.py"
    file_a.write_text(body, encoding="utf-8")
    file_b.write_text(shifted, encoding="utf-8")

    try:
        mod_a = _load_temp_module(file_a, "_tf_fmt_mod_a")
        mod_b = _load_temp_module(file_b, "_tf_fmt_mod_b")

        # 1. @tilefish.extern (direct @triton.jit with shifted Python line numbers)
        (ext_spec_a,), (ext_spec_b,) = aot.compile_specs(mod_a.fmt_add_ext), aot.compile_specs(mod_b.fmt_add_ext)
        ext_a = aot.build(ext_spec_a, arch=arch, fn=mod_a.fmt_add_jit, cache=False)
        ext_b = aot.build(ext_spec_b, arch=arch, fn=mod_b.fmt_add_jit, cache=False)
        assert ext_a.ptx == ext_b.ptx
        assert ext_a.cubin == ext_b.cubin
        assert ext_a.sha256 == ext_b.sha256 == hashlib.sha256(ext_a.cubin).hexdigest()
        assert re.search(r"\.loc\s+", ext_a.ptx) is None

        # With line_info=True, source line info is emitted and shifted lines differ in PTX/cubin while machine code matches.
        ext_a_li = aot.build(ext_spec_a, arch=arch, fn=mod_a.fmt_add_jit, cache=False, line_info=True)
        ext_b_li = aot.build(ext_spec_b, arch=arch, fn=mod_b.fmt_add_jit, cache=False, line_info=True)
        assert re.search(r"\.loc\s+", ext_a_li.ptx) is not None and re.search(r"\.loc\s+", ext_b_li.ptx) is not None
        assert ext_a_li.sha256 != ext_b_li.sha256
        assert ext_a_li.sha256_code == ext_b_li.sha256_code == ext_a.sha256_code

        # 2. @tilefish.kernel (lowered kernel): default strips line info, opt-in emits it.
        low_a, low_b = mod_a.fmt_add.lower(), mod_b.fmt_add.lower()
        (spec_a,), (spec_b,) = low_a.specs(), low_b.specs()
        fn_a, fn_b = runtime.load_lowered(low_a), runtime.load_lowered(low_b)
        built_a = aot.build(spec_a, arch=arch, fn=fn_a, cache=False)
        built_b = aot.build(spec_b, arch=arch, fn=fn_b, cache=False)
        assert built_a.ptx == built_b.ptx
        assert built_a.cubin == built_b.cubin
        assert built_a.sha256 == built_b.sha256
        assert re.search(r"\.loc\s+", built_a.ptx) is None
        built_li = aot.build(spec_a, arch=arch, fn=fn_a, cache=False, line_info=True)
        assert re.search(r"\.loc\s+", built_li.ptx) is not None
        assert built_li.sha256_code == built_a.sha256_code
    finally:
        sys.modules.pop("_tf_fmt_mod_a", None)
        sys.modules.pop("_tf_fmt_mod_b", None)
