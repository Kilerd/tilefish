"""Tests for architecture-aware ``ptxas`` auto-detection and Triton knob override (``tilefish._ptxas``)."""

import contextlib
import os
import pathlib
import stat
import sys
import types

import pytest

import conftest
from test_ptxas_targets import HELP_12_8, HELP_12_9
from tilefish import _binary, _build, _cache, _fpcontract, _ptxas


VERSION_12_8 = "Cuda compilation tools, release 12.8, V12.8.93\n"
VERSION_12_9 = "Cuda compilation tools, release 12.9, V12.9.86\n"
VERSION_13_0 = "Cuda compilation tools, release 13.0, V13.0.88\n"
VERSION_USER = "Cuda compilation tools, release 13.1, V13.1.0\n"


def _make_fake_ptxas(path: pathlib.Path, *, version: str, help_text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"if sys.argv[1:] == ['--version']:\n"
        f"    sys.stdout.write({version!r})\n"
        "else:\n"
        f"    sys.stdout.write({help_text!r})\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class _EnvToolDescriptor:
    """Mimics Triton's ``env_nvidia_tool`` descriptor on ``triton.knobs.nvidia``."""

    def __init__(self, env_key: str, default_path: str) -> None:
        self.key = env_key
        self.default_path = default_path
        self.name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, obj: object, objtype: type | None = None) -> object:
        if obj is None:
            return self
        if self.name in obj.__dict__:
            return types.SimpleNamespace(path=obj.__dict__[self.name])
        val = os.environ.get(self.key) or self.default_path
        return types.SimpleNamespace(path=val)

    def __set__(self, obj: object, value: str) -> None:
        obj.__dict__[self.name] = value
        os.environ[self.key] = value


def _install_fake_triton_pkg(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_ptxas: bool = True,
    with_blackwell: bool = True,
    blackwell_help: str = HELP_12_9,
    with_scope: bool = True,
) -> dict[str, pathlib.Path]:
    """Install a realistic fake ``triton`` module with bundled ``ptxas`` (12.8) and optional ``ptxas-blackwell``."""
    root = tmp_path / "site_triton" / "triton"
    bin_dir = root / "backends" / "nvidia" / "bin"
    paths: dict[str, pathlib.Path] = {"root": root}
    default_ptxas = bin_dir / "ptxas"
    default_bw = bin_dir / "ptxas-blackwell"
    if with_ptxas:
        _make_fake_ptxas(default_ptxas, version=VERSION_12_8, help_text=HELP_12_8)
        paths["ptxas"] = default_ptxas
    if with_blackwell:
        _make_fake_ptxas(default_bw, version=VERSION_12_9, help_text=blackwell_help)
        paths["ptxas_blackwell"] = default_bw

    class FakeNvidiaKnobs:
        ptxas = _EnvToolDescriptor("TRITON_PTXAS_PATH", str(default_ptxas))
        ptxas_blackwell = _EnvToolDescriptor("TRITON_PTXAS_BLACKWELL_PATH", str(default_bw))

        if with_scope:
            @contextlib.contextmanager
            def scope(self):
                saved = dict(self.__dict__)
                saved_env = {
                    k: os.environ.get(k)
                    for k in ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH")
                }
                try:
                    yield
                finally:
                    self.__dict__.clear()
                    self.__dict__.update(saved)
                    for k, v in saved_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v

    mod = types.ModuleType("triton")
    mod.__version__ = "3.6.0"
    mod.__file__ = str(root / "__init__.py")
    mod.__path__ = [str(root)]
    mod.knobs = types.SimpleNamespace(nvidia=FakeNvidiaKnobs())
    monkeypatch.setitem(sys.modules, "triton", mod)
    return paths


def _install_fake_torch_tree(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, help_text: str = HELP_12_9) -> pathlib.Path:
    """Put a fake ``torch`` package (with ``torch/bin/ptxas``) on ``sys.path`` WITHOUT importing it."""
    site = tmp_path / "site_torch"
    torch_root = site / "torch"
    torch_root.mkdir(parents=True)
    # Fail loudly if anything actually imports this fake torch!
    (torch_root / "__init__.py").write_text("raise AssertionError('torch must not be eagerly imported by _ptxas')\n")
    ptxas = _make_fake_ptxas(torch_root / "bin" / "ptxas", version=VERSION_13_0, help_text=help_text)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.syspath_prepend(str(site))
    return ptxas


@pytest.fixture(autouse=True)
def _clean_ptxas_env(monkeypatch):
    for var in ("TILEFISH_PTXAS_PATH", "TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH"):
        monkeypatch.delenv(var, raising=False)
    if hasattr(_build._ptxas_version, "cache_clear"):
        _build._ptxas_version.cache_clear()
    _ptxas._supported_targets_cached.cache_clear()
    yield
    if hasattr(_build._ptxas_version, "cache_clear"):
        _build._ptxas_version.cache_clear()
    _ptxas._supported_targets_cached.cache_clear()


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_explicit_triton_ptxas_path_beats_blackwell_and_torch_and_blackwell_env(tmp_path, monkeypatch):
    _install_fake_triton_pkg(tmp_path, monkeypatch, with_ptxas=True, with_blackwell=True)
    _install_fake_torch_tree(tmp_path, monkeypatch)
    user_ptxas = _make_fake_ptxas(tmp_path / "user" / "ptxas", version=VERSION_USER, help_text=HELP_12_9)
    bw_env_ptxas = _make_fake_ptxas(tmp_path / "bw_env" / "ptxas", version=VERSION_12_9, help_text=HELP_12_9)

    monkeypatch.setenv("TRITON_PTXAS_PATH", str(user_ptxas))
    monkeypatch.setenv("TRITON_PTXAS_BLACKWELL_PATH", str(bw_env_ptxas))

    for arch in (103, "sm_103", "sm_103a", 90, None):
        assert _ptxas.resolve_ptxas(arch) == str(user_ptxas)
        assert _binary.find_ptxas(arch) == str(user_ptxas)
        assert _fpcontract.ptxas_path(arch) == str(user_ptxas)
        assert _build.ptxas_version(arch) == "Cuda compilation tools, release 13.1, V13.1.0"

    assert "torch" not in sys.modules


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_tilefish_ptxas_path_beats_triton_ptxas_path_only_in_binary(tmp_path, monkeypatch):
    _install_fake_triton_pkg(tmp_path, monkeypatch, with_ptxas=True, with_blackwell=True)
    user_triton = _make_fake_ptxas(tmp_path / "user_triton" / "ptxas", version=VERSION_USER, help_text=HELP_12_9)
    user_tilefish = _make_fake_ptxas(tmp_path / "user_tilefish" / "ptxas", version=VERSION_13_0, help_text=HELP_12_9)

    monkeypatch.setenv("TRITON_PTXAS_PATH", str(user_triton))
    monkeypatch.setenv("TILEFISH_PTXAS_PATH", str(user_tilefish))

    assert _binary.find_ptxas("sm_103") == str(user_tilefish)
    assert _ptxas.resolve_ptxas("sm_103", include_tilefish_env=True) == str(user_tilefish)
    assert _ptxas.resolve_ptxas("sm_103") == str(user_triton)
    assert _fpcontract.ptxas_path("sm_103") == str(user_triton)
    assert _build.ptxas_version("sm_103") == "Cuda compilation tools, release 13.1, V13.1.0"


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_blackwell_prefers_ptxas_blackwell_over_triton_12_8(tmp_path, monkeypatch):
    paths = _install_fake_triton_pkg(tmp_path, monkeypatch, with_ptxas=True, with_blackwell=True)
    _install_fake_torch_tree(tmp_path, monkeypatch)

    for arch in (103, "sm_103", "sm_103a", 100):
        assert _ptxas.resolve_ptxas(arch) == str(paths["ptxas_blackwell"])
        assert _binary.find_ptxas(arch) == str(paths["ptxas_blackwell"])
        assert _fpcontract.ptxas_path(arch) == str(paths["ptxas_blackwell"])
        assert _build.ptxas_version(arch) == "Cuda compilation tools, release 12.9, V12.9.86"

    # conftest.ptxas_problem checks per-arch resolved ptxas, so sm_80 (12.8) + sm_103 (12.9) both pass!
    assert conftest.ptxas_problem(80, 90, 103) is None
    assert "torch" not in sys.modules


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_blackwell_falls_back_to_torch_ptxas_without_importing_torch(tmp_path, monkeypatch):
    # Case 1: ptxas-blackwell absent
    _install_fake_triton_pkg(tmp_path / "case1", monkeypatch, with_ptxas=True, with_blackwell=False)
    torch_ptxas = _install_fake_torch_tree(tmp_path, monkeypatch, help_text=HELP_12_9)

    assert "torch" not in sys.modules
    assert _ptxas.resolve_ptxas("sm_103") == str(torch_ptxas)
    assert _binary.find_ptxas("sm_103") == str(torch_ptxas)
    assert _fpcontract.ptxas_path("sm_103") == str(torch_ptxas)
    assert _build.ptxas_version("sm_103") == "Cuda compilation tools, release 13.0, V13.0.88"
    assert "torch" not in sys.modules

    # Case 2: ptxas-blackwell exists, but does NOT support sm_103a (only 12.8 targets)
    _install_fake_triton_pkg(tmp_path / "case2", monkeypatch, with_ptxas=True, with_blackwell=True, blackwell_help=HELP_12_8)
    assert _ptxas.resolve_ptxas("sm_103a") == str(torch_ptxas)
    assert "torch" not in sys.modules


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_non_blackwell_prefers_triton_default_ptxas(tmp_path, monkeypatch):
    paths = _install_fake_triton_pkg(tmp_path, monkeypatch, with_ptxas=True, with_blackwell=True)
    _install_fake_torch_tree(tmp_path, monkeypatch, help_text=HELP_12_9)

    for arch in (80, "sm_80", 90, "sm_90", "sm_90a", None):
        assert _ptxas.resolve_ptxas(arch) == str(paths["ptxas"])
        assert _binary.find_ptxas(arch) == str(paths["ptxas"])
        assert _fpcontract.ptxas_path(arch) == str(paths["ptxas"])
        assert _build.ptxas_version(arch) == "Cuda compilation tools, release 12.8, V12.8.93"

    assert "torch" not in sys.modules


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_triton_ptxas_blackwell_env_applies_only_to_blackwell(tmp_path, monkeypatch):
    paths = _install_fake_triton_pkg(tmp_path, monkeypatch, with_ptxas=True, with_blackwell=True)
    bw_custom = _make_fake_ptxas(tmp_path / "custom_bw" / "ptxas", version=VERSION_13_0, help_text=HELP_12_9)
    monkeypatch.setenv("TRITON_PTXAS_BLACKWELL_PATH", str(bw_custom))

    assert _ptxas.resolve_ptxas("sm_103") == str(bw_custom)
    assert _ptxas.resolve_ptxas("sm_90") == str(paths["ptxas"])


@pytest.mark.parametrize("with_scope", [True, False])
@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_triton_ptxas_override_sets_and_restores_descriptor_knobs_even_on_exception(tmp_path, monkeypatch, with_scope):
    paths = _install_fake_triton_pkg(tmp_path, monkeypatch, with_ptxas=True, with_blackwell=True, with_scope=with_scope)
    triton = sys.modules["triton"]
    override_path = str(tmp_path / "override" / "ptxas")

    assert triton.knobs.nvidia.ptxas.path == str(paths["ptxas"])
    assert triton.knobs.nvidia.ptxas_blackwell.path == str(paths["ptxas_blackwell"])
    assert "TRITON_PTXAS_PATH" not in os.environ
    assert "TRITON_PTXAS_BLACKWELL_PATH" not in os.environ

    with _ptxas.triton_ptxas_override(triton, override_path):
        assert triton.knobs.nvidia.ptxas.path == override_path
        assert triton.knobs.nvidia.ptxas_blackwell.path == override_path
        assert os.environ["TRITON_PTXAS_PATH"] == override_path
        assert os.environ["TRITON_PTXAS_BLACKWELL_PATH"] == override_path

    assert triton.knobs.nvidia.ptxas.path == str(paths["ptxas"])
    assert triton.knobs.nvidia.ptxas_blackwell.path == str(paths["ptxas_blackwell"])
    assert "TRITON_PTXAS_PATH" not in os.environ
    assert "TRITON_PTXAS_BLACKWELL_PATH" not in os.environ

    # Also restores cleanly when the block raises an exception, preserving pre-existing env
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/prev/ptxas")
    with pytest.raises(RuntimeError, match="boom"):
        with _ptxas.triton_ptxas_override(triton, override_path):
            assert triton.knobs.nvidia.ptxas.path == override_path
            assert triton.knobs.nvidia.ptxas_blackwell.path == override_path
            raise RuntimeError("boom")

    assert os.environ.get("TRITON_PTXAS_PATH") == "/prev/ptxas"
    assert "TRITON_PTXAS_BLACKWELL_PATH" not in os.environ
    assert triton.knobs.nvidia.ptxas.path == "/prev/ptxas"
    assert triton.knobs.nvidia.ptxas_blackwell.path == str(paths["ptxas_blackwell"])


def test_triton_ptxas_override_sets_and_restores_simple_namespace_knobs():
    triton = types.SimpleNamespace(
        knobs=types.SimpleNamespace(
            nvidia=types.SimpleNamespace(
                ptxas=types.SimpleNamespace(path="/orig/ptxas"),
                ptxas_blackwell=types.SimpleNamespace(path="/orig/ptxas-blackwell"),
            )
        )
    )
    with pytest.raises(ValueError, match="fail"):
        with _ptxas.triton_ptxas_override(triton, "/override/ptxas"):
            assert triton.knobs.nvidia.ptxas.path == "/override/ptxas"
            assert triton.knobs.nvidia.ptxas_blackwell.path == "/override/ptxas"
            raise ValueError("fail")

    assert triton.knobs.nvidia.ptxas.path == "/orig/ptxas"
    assert triton.knobs.nvidia.ptxas_blackwell.path == "/orig/ptxas-blackwell"
    assert "TRITON_PTXAS_PATH" not in os.environ
    assert "TRITON_PTXAS_BLACKWELL_PATH" not in os.environ


def test_triton_ptxas_blackwell_path_excluded_from_codegen_environment(monkeypatch):
    assert "TRITON_PTXAS_BLACKWELL_PATH" in _cache.NOT_CODEGEN
    monkeypatch.setenv("TRITON_PTXAS_BLACKWELL_PATH", "/some/ptxas-blackwell")
    env = _cache.codegen_environment()["env"]
    assert "TRITON_PTXAS_BLACKWELL_PATH" not in env


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_programmatic_triton_knob_override_respected_and_triton_ptxas_env_still_wins(tmp_path, monkeypatch):
    _install_fake_triton_pkg(tmp_path, monkeypatch, with_ptxas=True, with_blackwell=True)
    _install_fake_torch_tree(tmp_path, monkeypatch, help_text=HELP_12_9)
    triton = sys.modules["triton"]
    # Simulate programmatic assignment directly on nvidia.__dict__ without env var
    triton.knobs.nvidia.__dict__["ptxas"] = "/programmatic/ptxas"
    assert _ptxas.resolve_ptxas("sm_103") == "/programmatic/ptxas"
    # Explicit TRITON_PTXAS_PATH still takes highest priority
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/env/explicit/ptxas")
    assert _ptxas.resolve_ptxas("sm_103") == "/env/explicit/ptxas"


@pytest.mark.skipif(os.name == "nt", reason="fake ptxas scripts use POSIX shebangs")
def test_build_overrides_triton_knobs_with_resolved_ptxas_during_compile(tmp_path, monkeypatch):
    import fake_compile
    import tilefish
    from tilefish import Dim, Out, Tensor, f32
    from tilefish.aot import build, compile_specs

    root = tmp_path / "site_triton" / "triton"
    bin_dir = root / "backends" / "nvidia" / "bin"
    old_ptxas = _make_fake_ptxas(bin_dir / "ptxas", version=VERSION_12_8, help_text=HELP_12_8)
    bw_ptxas = _make_fake_ptxas(bin_dir / "ptxas-blackwell", version=VERSION_12_9, help_text=HELP_12_9)

    class NvidiaKnobs:
        ptxas = _EnvToolDescriptor("TRITON_PTXAS_PATH", str(old_ptxas))
        ptxas_blackwell = _EnvToolDescriptor("TRITON_PTXAS_BLACKWELL_PATH", str(bw_ptxas))
        disable_ptxas_opt = False
        mock_ptx_version = None
        libdevice_path = None

    compiler = fake_compile.install(monkeypatch)
    triton = sys.modules["triton"]
    monkeypatch.setattr(triton.knobs, "nvidia", NvidiaKnobs())
    monkeypatch.setattr(triton, "__path__", [str(root)], raising=False)
    monkeypatch.setattr(_build, "_ptxas_version", lambda p: "12.9-bw" if p == str(bw_ptxas) else "12.8-old")

    seen_during_compile: list[tuple[str, str, str | None, str | None]] = []

    def record():
        seen_during_compile.append(
            (
                triton.knobs.nvidia.ptxas.path,
                triton.knobs.nvidia.ptxas_blackwell.path,
                os.environ.get("TRITON_PTXAS_PATH"),
                os.environ.get("TRITON_PTXAS_BLACKWELL_PATH"),
            )
        )

    compiler.during = record

    mod = types.ModuleType("ptxas_override_mod")
    monkeypatch.setitem(sys.modules, "ptxas_override_mod", mod)

    @triton.jit
    def k(x, y):
        return x + y

    k.__module__ = "ptxas_override_mod"
    mod.k = k

    @tilefish.extern(triton="ptxas_override_mod:k", num_warps=4, grid=(1,))
    def op(x: Tensor[Dim("n"), f32], y: Out[Tensor[Dim("n"), f32]]): ...

    (spec,) = compile_specs(op)
    built = build(spec, arch="sm_103", fn=k, cache=False)

    assert built.ptxas_version == "12.9-bw"
    assert seen_during_compile == [(str(bw_ptxas), str(bw_ptxas), str(bw_ptxas), str(bw_ptxas))]
    # Restored cleanly after build() returns
    assert triton.knobs.nvidia.ptxas.path == str(old_ptxas)
    assert triton.knobs.nvidia.ptxas_blackwell.path == str(bw_ptxas)
    assert "TRITON_PTXAS_PATH" not in os.environ
    assert "TRITON_PTXAS_BLACKWELL_PATH" not in os.environ


def test_explicit_suffixed_target_does_not_accept_base_sm(tmp_path, monkeypatch):
    """Explicit suffixed targets like ``sm_100f`` require exact support and must not match CUDA 12.8's ``sm_100``."""
    _install_fake_triton_pkg(tmp_path, monkeypatch, with_blackwell=True, blackwell_help=HELP_12_8)
    torch_ptxas = _install_fake_torch_tree(tmp_path, monkeypatch, help_text=HELP_12_9)

    assert _ptxas.resolve_ptxas("sm_100f") == str(torch_ptxas)
    assert _ptxas.resolve_ptxas("sm_120f") == str(torch_ptxas)
    assert _ptxas.resolve_ptxas("sm_103a") == str(torch_ptxas)


@pytest.mark.gpu
def test_blackwell_autodetect_compiles_without_triton_ptxas_path(monkeypatch):
    import torch

    import tilefish
    from tilefish import runtime
    from tilefish.aot import build

    major, minor = torch.cuda.get_device_capability()
    cap = major * 10 + minor
    if cap < 100:
        pytest.skip(f"Blackwell (sm_100+) smoke test; device is sm_{cap}")

    for var in ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH", "TILEFISH_PTXAS_PATH"):
        monkeypatch.delenv(var, raising=False)

    path = _ptxas.resolve_ptxas(cap)
    assert path is not None
    targets = _ptxas._supported_targets(path)
    assert targets is not None and _ptxas._supports_arch(targets, cap)

    @tilefish.kernel
    def scale2(x: tilefish.Tensor[tilefish.Dim("N"), tilefish.f32]) -> tilefish.Tensor[tilefish.Dim("N"), tilefish.f32]:
        return x * 2.0

    low = scale2.lower()
    fn = runtime.load_lowered(low)
    (spec,) = low.specs()
    built = build(spec, arch=cap, fn=fn, cache=False)
    assert built.arch == f"sm_{cap}" and len(built.cubin) > 0
