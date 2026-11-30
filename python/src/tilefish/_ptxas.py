"""Architecture-aware ``ptxas`` resolution and Triton knob scoping.

Resolves the ``ptxas`` executable for a target SM architecture without eagerly importing ``torch``:

1. ``TILEFISH_PTXAS_PATH`` (when ``include_tilefish_env=True``, for prebuilt PTX assembly).
2. ``TRITON_PTXAS_PATH`` (always highest priority over auto-detection and over ``ptxas-blackwell``).
3. ``TRITON_PTXAS_BLACKWELL_PATH`` (on Blackwell ``sm_100+``).
4. Explicit programmatic overrides on ``triton.knobs.nvidia.ptxas`` (or ``ptxas_blackwell`` on ``sm_100+``).
5. Auto-detected candidates in architecture priority order, picking the first executable whose ``ptxas --help``
   confirms support for the requested SM target (falling back to the highest-priority candidate if none can be
   confirmed):
   - Blackwell (``sm_100+``): ``triton/.../ptxas-blackwell``, ``torch/bin/ptxas``, ``triton/.../ptxas``, ``PATH``.
   - Older or unspecified: ``triton/.../ptxas``, ``torch/bin/ptxas``, ``PATH``.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import inspect
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import types
from typing import Any, Callable, Iterator, TypeVar

T = TypeVar("T")

_ARCH_RE = re.compile(r"^(?:sm_)?(\d+)([a-z]?)$")
_GPU_NAME_SECTION_RE = re.compile(
    r"^--gpu-name\b.*?Allowed values for this option:(.*?)(?:Default value|^--)",
    re.S | re.M,
)
_QUOTED_TOKEN_RE = re.compile(r"'([A-Za-z0-9_]+)'")
_SM_TOKEN_RE = re.compile(r"\bsm_\d+[a-z]?\b")


def _parse_arch(arch: "int | str | None") -> "tuple[int | None, str | None]":
    """Parse ``arch`` (e.g. ``103``, ``"sm_103"``, ``"sm_103a"``) into ``(cap, explicit_target)``."""
    if arch is None or isinstance(arch, bool):
        return None, None
    if isinstance(arch, int):
        return arch, None
    if isinstance(arch, str):
        m = _ARCH_RE.fullmatch(arch.strip().lower())
        if m is None:
            return None, None
        cap = int(m.group(1))
        suffix = m.group(2)
        return cap, (f"sm_{cap}{suffix}" if suffix else None)
    return None, None


def _exe_names(stem: str) -> "tuple[str, ...]":
    if os.name == "nt":
        return (f"{stem}.exe", stem)
    return (stem,)


def _is_executable_file(path: str) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def _dedupe_paths(paths: "list[str]") -> "list[str]":
    seen: "set[str]" = set()
    out: "list[str]" = []
    for p in paths:
        if not p:
            continue
        key = os.path.normpath(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _package_roots(name: str) -> "list[pathlib.Path]":
    """Filesystem root directories of top-level package ``name`` without importing it."""
    if name in sys.modules:
        mod = sys.modules[name]
        if mod is None:
            return []
        roots: "list[pathlib.Path]" = []
        mod_path = getattr(mod, "__path__", None)
        if mod_path:
            roots.extend(pathlib.Path(p) for p in mod_path if p)
        elif getattr(mod, "__file__", None):
            roots.append(pathlib.Path(mod.__file__).parent)
        if roots:
            return roots
        spec = getattr(mod, "__spec__", None)
        if spec is None:
            return []
    else:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            return []
        if spec is None:
            return []

    roots = []
    locs = getattr(spec, "submodule_search_locations", None)
    if locs:
        roots.extend(pathlib.Path(p) for p in locs if p)
    elif spec.origin and spec.origin not in ("built-in", "frozen"):
        roots.append(pathlib.Path(spec.origin).parent)
    return roots


def _triton_module() -> Any:
    if "triton" in sys.modules:
        return sys.modules["triton"]
    try:
        import triton
    except ImportError:
        return None
    return triton


def _knob_descriptor(nvidia: Any, name: str) -> Any:
    for cls in type(nvidia).__mro__:
        if name in cls.__dict__:
            return cls.__dict__[name]
    return None


def _read_knob_path(nvidia: Any, name: str) -> "str | None":
    if nvidia is None:
        return None
    inst_dict = getattr(nvidia, "__dict__", {})
    if name not in inst_dict and _knob_descriptor(nvidia, name) is None:
        return None
    try:
        val = getattr(nvidia, name)
    except Exception:  # noqa: BLE001 - Triton raises when a bundled tool is missing
        return None
    if val is None:
        return None
    if isinstance(val, (str, os.PathLike)):
        s = str(os.fspath(val))
        return s or None
    if hasattr(val, "path"):
        try:
            p = val.path
        except Exception:  # noqa: BLE001
            return None
        return str(p) if p else None
    return None


def _is_bundled_triton_path(path: str, tool_stem: str, triton: Any = None) -> bool:
    parts = pathlib.Path(path).parts
    if len(parts) >= 4:
        tail = tuple(p.lower() for p in parts[-4:])
        if tail[:3] == ("backends", "nvidia", "bin") and tail[3] in (tool_stem, f"{tool_stem}.exe"):
            return True
    nvidia = getattr(getattr(triton, "knobs", None), "nvidia", None)
    if nvidia is not None:
        attr = "ptxas_blackwell" if tool_stem == "ptxas-blackwell" else "ptxas"
        desc = _knob_descriptor(nvidia, attr)
        default_path = getattr(desc, "default_path", None)
        if default_path and os.path.normpath(path) == os.path.normpath(str(default_path)):
            return True
    return False


def _programmatic_triton_override(triton: Any, cap: "int | None") -> "str | None":
    """Return an explicit programmatic override set on ``triton.knobs.nvidia`` (or ``None`` if default)."""
    nvidia = getattr(getattr(triton, "knobs", None), "nvidia", None)
    if nvidia is None:
        return None
    inst_dict = getattr(nvidia, "__dict__", {})

    desc = _knob_descriptor(nvidia, "ptxas")
    if desc is not None:
        if "ptxas" in inst_dict:
            p = _read_knob_path(nvidia, "ptxas")
            if p:
                return p
    elif "ptxas" in inst_dict:
        p = _read_knob_path(nvidia, "ptxas")
        if p and not _is_bundled_triton_path(p, "ptxas", triton):
            return p

    if cap is not None and cap >= 100:
        desc_bw = _knob_descriptor(nvidia, "ptxas_blackwell")
        if desc_bw is not None:
            if "ptxas_blackwell" in inst_dict:
                p_bw = _read_knob_path(nvidia, "ptxas_blackwell")
                if p_bw:
                    return p_bw
        elif "ptxas_blackwell" in inst_dict:
            p_bw = _read_knob_path(nvidia, "ptxas_blackwell")
            if p_bw and not _is_bundled_triton_path(p_bw, "ptxas-blackwell", triton):
                return p_bw

    return None


def _triton_ptxas_blackwell(triton: Any = None) -> "list[str]":
    out: "list[str]" = []
    if triton is not None:
        nvidia = getattr(getattr(triton, "knobs", None), "nvidia", None)
        p = _read_knob_path(nvidia, "ptxas_blackwell")
        if p:
            out.append(p)
    for root in _package_roots("triton"):
        for exe in _exe_names("ptxas-blackwell"):
            out.append(str(root / "backends" / "nvidia" / "bin" / exe))
    return _dedupe_paths(out)


def _torch_ptxas() -> "list[str]":
    """Locate ``torch/bin/ptxas`` via ``importlib.util.find_spec`` without importing ``torch``."""
    out: "list[str]" = []
    for root in _package_roots("torch"):
        for exe in _exe_names("ptxas"):
            out.append(str(root / "bin" / exe))
    return _dedupe_paths(out)


def _triton_ptxas(triton: Any = None) -> "list[str]":
    out: "list[str]" = []
    if triton is not None:
        nvidia = getattr(getattr(triton, "knobs", None), "nvidia", None)
        p = _read_knob_path(nvidia, "ptxas")
        if p:
            out.append(p)
    for root in _package_roots("triton"):
        for exe in _exe_names("ptxas"):
            out.append(str(root / "backends" / "nvidia" / "bin" / exe))
    return _dedupe_paths(out)


def _path_ptxas() -> "list[str]":
    found = shutil.which("ptxas")
    return [found] if found else []


@functools.lru_cache(maxsize=64)
def _supported_targets_cached(path: str, mtime_ns: int, size: int) -> "frozenset[str] | None":
    try:
        r = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    text = r.stdout or r.stderr
    if not text:
        return None
    m = _GPU_NAME_SECTION_RE.search(text)
    if m is not None:
        tokens = frozenset(_QUOTED_TOKEN_RE.findall(m.group(1)))
        if tokens:
            return tokens
    tokens = frozenset(_SM_TOKEN_RE.findall(text))
    return tokens if tokens else None


def _supported_targets(path: str) -> "frozenset[str] | None":
    """Return the set of ``--gpu-name`` targets advertised by ``path --help``, or ``None`` if unavailable."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or not os.access(path, os.X_OK):
        return None
    return _supported_targets_cached(path, st.st_mtime_ns, st.st_size)


def _supports_arch(targets: "frozenset[str]", cap: int, explicit_target: "str | None" = None) -> bool:
    if explicit_target is not None:
        return explicit_target in targets
    if cap >= 90:
        return f"sm_{cap}a" in targets
    return f"sm_{cap}" in targets or f"sm_{cap}a" in targets


def resolve_ptxas(arch: "int | str | None" = None, *, include_tilefish_env: bool = False) -> "str | None":
    """Resolve the ``ptxas`` executable to use for ``arch``."""
    if include_tilefish_env:
        env = os.environ.get("TILEFISH_PTXAS_PATH")
        if env:
            return env

    env = os.environ.get("TRITON_PTXAS_PATH")
    if env:
        return env

    cap, explicit_target = _parse_arch(arch)
    if cap is not None and cap >= 100:
        env_bw = os.environ.get("TRITON_PTXAS_BLACKWELL_PATH")
        if env_bw:
            return env_bw

    triton = _triton_module()
    override = _programmatic_triton_override(triton, cap)
    if override:
        return override

    if cap is not None and cap >= 100:
        raw = [*_triton_ptxas_blackwell(triton), *_torch_ptxas(), *_triton_ptxas(triton), *_path_ptxas()]
    else:
        raw = [*_triton_ptxas(triton), *_torch_ptxas(), *_path_ptxas()]
    candidates = _dedupe_paths(raw)
    existing = [c for c in candidates if _is_executable_file(c)]

    if cap is not None:
        for candidate in existing:
            targets = _supported_targets(candidate)
            if targets is not None and _supports_arch(targets, cap, explicit_target):
                return candidate

    if existing:
        return existing[0]
    if candidates:
        return candidates[0]
    return None


@contextlib.contextmanager
def triton_ptxas_override(triton: Any, path: "str | None") -> "Iterator[None]":
    """Temporarily direct Triton's ``ptxas`` and ``ptxas_blackwell`` knobs and env vars to ``path``."""
    if not path:
        yield
        return

    nvidia = getattr(getattr(triton, "knobs", None), "nvidia", None)
    env_keys = ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    saved_dict: "dict[str, tuple[bool, Any]]" = {}
    saved_paths: "list[tuple[Any, Any]]" = []

    with contextlib.ExitStack() as stack:
        def _restore_env() -> None:
            for k, old in saved_env.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

        stack.callback(_restore_env)

        has_scope = nvidia is not None and callable(getattr(nvidia, "scope", None))
        if has_scope:
            stack.enter_context(nvidia.scope())

        def _restore_knobs() -> None:
            if nvidia is None:
                return
            inst_dict = getattr(nvidia, "__dict__", None)
            if isinstance(inst_dict, dict):
                for attr, (existed, old_val) in saved_dict.items():
                    if existed:
                        inst_dict[attr] = old_val
                    else:
                        inst_dict.pop(attr, None)
            for obj, old_path in saved_paths:
                obj.path = old_path

        if not has_scope:
            stack.callback(_restore_knobs)

        if nvidia is not None:
            inst_dict = getattr(nvidia, "__dict__", None)
            for attr in ("ptxas", "ptxas_blackwell"):
                desc = _knob_descriptor(nvidia, attr)
                if desc is not None and hasattr(desc, "__set__"):
                    if not has_scope and isinstance(inst_dict, dict):
                        saved_dict[attr] = (attr in inst_dict, inst_dict.get(attr))
                    setattr(nvidia, attr, path)
                elif isinstance(inst_dict, dict) and attr in inst_dict:
                    cur = inst_dict[attr]
                    if cur is None or isinstance(cur, (str, os.PathLike)):
                        if not has_scope:
                            saved_dict[attr] = (True, cur)
                        setattr(nvidia, attr, path)
                    elif hasattr(cur, "path"):
                        try:
                            old_p = cur.path
                            cur.path = path
                        except (AttributeError, TypeError):
                            if not has_scope:
                                saved_dict[attr] = (True, cur)
                            setattr(nvidia, attr, types.SimpleNamespace(path=path))
                        else:
                            if not has_scope:
                                saved_paths.append((cur, old_p))
                            else:
                                stack.callback(setattr, cur, "path", old_p)

        os.environ["TRITON_PTXAS_PATH"] = path
        os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = path
        yield


def call_with_arch(fn: "Callable[..., T]", arch: "int | str | None") -> T:
    """Call ``fn(arch)`` when ``fn`` accepts a positional argument, else ``fn()`` (for 0-arg test doubles)."""
    if arch is not None:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(arch)
        if any(
            p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
            for p in sig.parameters.values()
        ):
            return fn(arch)
    return fn()
