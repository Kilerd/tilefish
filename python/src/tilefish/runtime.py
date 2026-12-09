"""Running kernels from Python in three modes: ``jit``, ``replay`` and ``reference``.

``tilefish.run(op, *args, mode="jit", **kwargs)`` (also ``op.run(...)``) runs a ``@tilefish.kernel`` (lowered
to Triton, see :mod:`tilefish.lower`), an ``@tilefish.extern`` whose Triton function is importable or which declares a prebuilt PTX or
cubin (:mod:`tilefish._binary`), or a ``@tilefish.library`` op with an ``impl`` (a pinned cuBLASLt GEMM, :mod:`tilefish._library`: ``jit`` pins
the algorithm in memory, ``replay`` runs the one a manifest recorded, ``reference`` is torch). A tensor argument of a ``Strided[...]``
parameter may be a view (its strides and its pointer go to the kernel), and one of a ``DevScalar`` parameter is a tensor of one element. The
arguments are torch tensors and scalars matched to the signature the way a call is matched in a trace:
inputs and ``InOut`` tensors are passed (an ``InOut`` tensor is updated in place), ``Out`` tensors are
allocated, ``const`` parameters are compiled in (a call may restate their value, not change it), and the
result is what the call returns when traced: a kernel's returned values, then its ``Out`` tensors; an
extern's ``Out`` tensors; ``None``, one tensor or a tuple.

=============  ============================================================================================
mode           what runs
=============  ============================================================================================
``jit``        the current kernel, built through its compile spec (``spec.ast_source_inputs()``, the path
               of :func:`tilefish.aot.build`) in memory, cached by the digest of its Triton IR (in memory,
               and on disk by tilefish's own build cache), and launched through the CUDA driver
``replay``     the prebuilt cubins of a manifest directory (``manifest=``, written by
               :func:`export` or ``write_manifest(..., cubins=True)``), loaded with ``cuModuleLoadData``
               and launched through the same driver path: exactly what a C++ or Rust host does
``reference``  the traced IR interpreted with torch (:mod:`tilefish._reference`); a kernel only, an
               extern has no IR to interpret
=============  ============================================================================================

``jit`` and ``replay`` launch the same way, so they run the same machine code whenever the cubin was built from
the same source with the same toolchain: a cubin that ``jit`` builds has the ``sha256_code`` of the one in the
manifest, and the outputs are byte-identical (both are checked on a GPU by the tests). Triton's own JIT launcher is
not a mode: it applies value specializations (an ``i32`` equal to 1 becomes a constant, divisibility by 16 is
assumed wherever it happens to hold) that make its machine code differ from the spec's binary. Neither mode needs a
C compiler (Triton's JIT launcher does, to build a stub). ``replay`` of a generated kernel needs neither Triton nor
``ptxas``, only a manifest directory and the CUDA driver.

A ``@tilefish.graph`` runs through its launch plan (:mod:`tilefish._plan`, :mod:`tilefish._planrun`, ``docs/en/plan-schema-1.md``): ``jit`` builds the plan's binaries in memory, ``replay`` runs the
plan of a directory that :func:`export` wrote (``plan=``, with ``pin=`` the plan's digest, which pins the manifest and so every binary), ``reference`` composes the references of its
ops in torch. Every step's preconditions are checked before the first launch, a run allocates and waits for nothing, and a replay can be captured in a CUDA graph.

What ``replay`` checks. It loads the manifest when it is first used (and again when a file in the directory changes)
and refuses

* a cubin whose ``sha256`` or ``sha256_code`` is not the manifest's, a file name that leaves the directory, a kernel
  that uses shared memory with ``shared = 0``, and a launch that does not fit the device (shared memory, grid);
* a manifest entry that is not what the compile spec of the operator asks for (ABI, grid, block, constants,
  preconditions, options, declaration digest): a binary never runs under assumptions it was not compiled for;
* a stale binary. **The identity of a binary is the Triton IR its kernel compiles to** (:mod:`tilefish._ir`): Triton's
  frontend is run on the spec's source in this process (a few milliseconds, no compile) and the TTIR it builds, without locations
  or names, is hashed (Gluon's frontend and its TTGIR for a Gluon kernel). Every manifest entry records that digest (``source_digest``,
  kind ``"tilefish.triton-ir.v1"``, or ``"tilefish.gluon-ir.v1"`` for a Gluon kernel), and when Triton
  is importable ``replay`` recomputes it from the kernel *as this process holds it* and refuses a mismatch ("stale"), pinned or not.
  Whatever the frontend reads is in the IR, so no route a kernel reads a constant by escapes it: a module attribute, ``getattr``
  (with a literal or a computed name), a class attribute, a closure variable, a ``triton.constexpr_function`` that reads the
  environment, a ``tl.constexpr`` of an object with hidden state, a helper two modules away, a user module that is named like a
  standard library one. Comments, blank lines, the path of the file and local variable names are not in it. A generated kernel's
  spec also carries ``source_sha256``, the sha256 of the generated Triton source, so a kernel redeclared with another body but the
  same name and signature does not match its old manifest, and that needs no Triton. Where the IR of a hand-written ``extern`` cannot
  be recomputed (the module does not import without Triton, or the Triton is not the version that built the entry) ``replay``
  refuses, unless ``pin=`` is given. (Triton's ``cache_key`` is not used: it misses most of those routes. For the same reason a build
  never reads Triton's disk cache. It compiles from scratch unless tilefish's own cache has the binary, keyed by the IR digest, the
  architecture, the toolchain, the Triton knobs that change code generation and the options, and verified on every read:
  :mod:`tilefish._cache`.)

Trust. A replay needs a trust anchor and refuses to run without one: ``run(..., mode="replay", manifest=directory)`` raises
unless it is given ``pin=`` or ``trust_directory=True``. (This is a deliberate break from 0.0.1 and 0.0.2, where the
directory was trusted by default.) The digests in a manifest are written next to the files they describe, so whoever can
write the directory can rewrite both and make ``replay`` run any binary. ``pin=`` is the digest of the whole manifest
(``Manifest.digest``, returned by :func:`export`): hold it somewhere you trust (a build log, a lock file) and a changed
directory is refused. ``trust_directory=True`` is the explicit statement that whatever the directory holds is fine, for a
directory you wrote yourself a moment ago; it does not combine with ``pin=``. A pin vouches for the manifest, not for the
machine code being correct, and not for an IR digest that is known to differ. The digest covers the files byte for byte, and an
export is reproducible: a cubin names its sources by module path (:func:`tilefish._ir.host_independent_paths`) and a generated
source has a content-addressed file (:func:`load_lowered`), so the same operators exported with the same toolchain for the same
device, from another directory, process or machine, have the same digest, and a pin recorded for one export checks another.

What a process holds is what is compiled. ``export`` in a process whose module was edited and not reloaded compiles, and stamps,
what the process holds; a fresh process that has the edited file computes another IR digest and refuses that manifest, with no
check of files, imports or values. What is not in the IR is not part of a binary's identity: the options, the architecture and the
toolchain (they are in the manifest entry and in the cache key), and the knobs of Triton that change code generation (the cache key;
``TRITON_KERNEL_OVERRIDE`` is refused by a build). The checks of earlier versions that tried to *find* what Triton reads (a digest of
the files a kernel reaches, the import watch with ``TILEFISH_IMPORT_WATCH``, the snapshot of module attributes, the walk over
closures) are gone.

Before ``jit`` and ``replay`` launch, every precondition of the binary is checked (dtypes, static sizes,
``divisible_by``, 16-byte aligned pointers, contiguity, aliasing, ``max_elements`` of a generated kernel); a
bucketed dimension must equal one bucket value exactly, there is no padding. ``reference`` checks the types, not
the alignment or the buckets. Everything here imports torch, Triton and cuda-python only when it runs.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import linecache
import math
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

from . import _cache, _cuda, _cudamath, _ir, _probe, _source
from ._build import BuiltKernel, build, check_launch_config, export_session, is_cute, resolve_triton, write_file, write_manifest_doc
from ._cuda import sm_partition as sm_partition  # tilefish.runtime.sm_partition(sms): the partition (a green context) a persistent grid is resolved for
from ._launch import (
    TORCH_DTYPE_NAMES,
    TensorInfo,
    bind_call,
    bind_infos,
    bind_outputs,
    canonical_strides,
    check_tensor,
    check_consts,
    check_dim_constraints,
    check_no_alias,
    check_scalar_ranges,
    check_spec_preconditions,
    eval_dim,
    eval_grid,
    given_values,
    select_spec,
    solve_dims,
    tensor_info,
    tf_dtype_name,
)
from ._specvalid import ALIGNMENT
from .aot import CompileSpec, compile_specs
from .decorators import ExternOp, GraphOp, KernelOp, LibraryOp, Op
from .dtypes import BlockScaled
from .dims import Dim, DimExpr, as_dim
from ._manifest import MANIFEST_NAME, Manifest, manifest_digest
from .errors import (
    TilefishBuildError,
    TilefishManifestError,
    TilefishPreconditionError,
    TilefishRuntimeError,
    TilefishTypeError,
)
from .lower import LoweredKernel, lower
from .signature import MISSING, Param, Signature

MODES = ("jit", "replay", "reference")

_lock = threading.Lock()
_builds: "dict[tuple, BuiltKernel]" = {}
_specs: "weakref.WeakKeyDictionary[ExternOp, list[CompileSpec]]" = weakref.WeakKeyDictionary()  # an op is immutable
_manifests: "dict[tuple, Manifest]" = {}  # a loaded manifest directory, until a file in it changes
_modules: "dict[str, Any]" = {}  # sha256 of a lowered source -> the imported JITFunction
_gen_root: "list[pathlib.Path]" = []  # this process's private scratch directory for generated sources, once it was needed
_warned_gen_roots: "set[str]" = set()


def _torch() -> Any:
    try:
        import torch
    except ImportError as e:
        raise TilefishRuntimeError("running a kernel needs torch: pip install 'tilefish[gpu]'") from e
    return torch


def clear_caches() -> None:
    """Forget every built kernel and unload every loaded module (for tests and for rebuilding after a toolchain change).

    Nothing is freed under work that may still run: no run, capture or replay of a launch plan is in progress on any thread while this frees and unloads (it
    waits for the ones in progress, and the ones that start meanwhile wait for it, then build and load again), the arenas of launch plans are freed after the
    last run on each is done (its order event; for an ``ordering="stream"`` arena the stream it is bound to when torch made that stream, else all the work
    queued on the device), a cached workspace goes back to torch's pool of the stream it is used on (as when the LRU evicts one; those of the per-thread
    default stream after the work of every thread's), and a module's unload does not return before the work already queued in its context has run (on every
    stream, measured), so this blocks until the work queued on the device when it is called has run.

    It never calls ``cuCtxSynchronize`` / ``torch.cuda.synchronize`` (which fail while any stream of the context is being captured into a CUDA graph, on any
    thread and in any capture mode, and invalidate that capture), and it runs with the calling thread's capture mode ``THREAD_LOCAL``, so a capture in
    progress on another thread stays valid. Every wait comes before the first release: when something cannot be waited for during a capture (the stream an
    ``ordering="stream"`` arena is bound to is capturing; a per-thread default stream while a blocking stream of its device is capturing), or a CUDA graph
    capture in progress ran a plan or launched a module loaded by Python (``mode="jit"``, and a replay that falls back to it), it raises
    :class:`~tilefish.errors.TilefishRuntimeError` having released nothing; call it again after that capture ends. Such a capture on a stream torch did not
    make (an ``ExternalStream``) is not asked by its stream's handle, which may have been destroyed: it counts as in progress until its graph is deleted. A
    stream is asked whether it captures, then waited for: a capture that begins on it in between is broken by the wait (a window of microseconds). Call it
    outside a CUDA graph capture on this thread (on a thread capturing in the ``global`` or ``thread_local`` mode it raises, and the driver ends that
    capture as invalidated), and only when no graph that captured a launch of tilefish will be replayed again (a graph captured from a plan with
    ``torch.cuda.graph`` holds the address of the arena, and any captured launch the module it runs from); a :class:`~tilefish._planrun.CapturedPlan`
    refuses to replay after it."""
    from . import _native_runtime, _planrun

    with _planrun.exclusive(), _native_runtime.thread_local_capture_mode():
        arenas = _planrun.wait_for_arenas()
        workspaces = _native_runtime.wait_for_workspaces()
        # the modules Python loaded, taken last before the first release: a capture noted since the first check (wait_for_arenas) refuses here
        modules = _cuda.take_modules()
        # Nothing was released above: a wait that cannot be made, or a capture in progress, raised with every cache as it was.
        try:
            with _lock:
                _builds.clear()
                _manifests.clear()
                _pins.clear()
                _cute_digests.clear()
            _planrun.release_caches(arenas)  # the runners of launch plans, and the arenas they hold
            _native_runtime.release_caches(workspaces)  # cached Rust NativeContext / NativeKernel / NativeGemm / NativeConv handles
            del arenas, workspaces
        finally:
            _cuda.unload_modules(modules)  # (no driver imported when no module was loaded)


# -- what is being run ----------------------------------------------------------------------------------------------------


@dataclass
class _Target:
    name: str
    public: Signature  # the signature a caller sees
    kernel: "KernelOp | None"  # the traced kernel, for reference mode and for the order of the results
    extern: "ExternOp | None"  # what gets launched (the lowered stub of a kernel), resolved lazily
    lowered: "LoweredKernel | None"
    specs: "list[CompileSpec] | None" = None

    def launch_extern(self) -> ExternOp:
        if self.extern is None:
            assert self.kernel is not None
            self.lowered = _lower_cached(self.kernel)
            self.extern = self.lowered.extern
        return self.extern

    def at(self, cap: "int | str") -> "_Target":
        """This target on architecture ``cap``: for an extern declared with ``by_arch=``, the implementation it runs there (refused when it has none for
        ``cap``); itself for any other op."""
        extern = self.launch_extern()
        if extern.implementations is None:
            return self
        return _Target(self.name, self.public, self.kernel, extern.for_arch(cap), self.lowered)

    def compile_specs(self) -> "list[CompileSpec]":
        if self.specs is None:
            extern = self.launch_extern()
            with _lock:
                specs = _specs.get(extern)
            if specs is None:
                specs = compile_specs(extern)
                with _lock:
                    _specs[extern] = specs
            self.specs = specs
        return self.specs

    def jit_function(self, spec: CompileSpec) -> Any:
        extern = self.launch_extern()
        if extern.binary is not None:  # a prebuilt binary has no Python function: its bytes are in the declaration
            return None
        if self.lowered is not None:
            return load_lowered(self.lowered)
        try:
            return resolve_triton(spec.triton)
        except TilefishBuildError as e:
            raise TilefishRuntimeError(str(e)) from e


def _lower_cached(kernel: KernelOp) -> LoweredKernel:
    """The lowering of a kernel, made once and kept on the kernel (a table keyed weakly by the kernel would never let it go: the lowering points back at it)."""
    low = kernel.__dict__.get("_tf_lowered")
    if low is None:
        low = lower(kernel)
        with _lock:
            low = kernel.__dict__.setdefault("_tf_lowered", low)
    return low


def _target(op: Any) -> _Target:
    if isinstance(op, LoweredKernel):
        if op.kernel is None:
            raise TilefishRuntimeError(f"the lowered kernel '{op.name}' does not know the kernel it came from")
        return _Target(op.name, op.kernel.signature, op.kernel, op.extern, op)
    if isinstance(op, KernelOp):
        return _Target(op.name, op.signature, op, None, None)
    if isinstance(op, ExternOp):  # a generated op (tilefish.contiguous, im2col, im2col1d, col2im1d) carries the Triton source tilefish wrote for it
        return _Target(op.name, op.signature, None, op, op.__dict__.get("_tf_generated"))
    if isinstance(op, Op):
        raise TilefishRuntimeError(
            f"cannot run the {op.kind} op '{op.name}': @tilefish.kernel, @tilefish.extern, a @tilefish.library with an impl and a @tilefish.graph run "
            "(a library operator that is only a signature has no runtime)"
        )
    raise TilefishRuntimeError(f"tilefish.run takes a kernel or an extern op (or a library op with an impl, or a graph), got {op!r}")


def _private_gen_root() -> pathlib.Path:
    """This process's own scratch directory for generated sources (made once, private to the user, removed at exit): where a source goes when
    the cache directory cannot hold it (:func:`_generated_file`)."""
    if not _gen_root:
        root = pathlib.Path(tempfile.mkdtemp(prefix="tilefish-gen-"))
        atexit.register(shutil.rmtree, root, True)
        _gen_root.append(root)
    return _gen_root[0]


def _holds(path: pathlib.Path, data: bytes) -> bool:
    """Whether ``path`` is a regular file (not a symbolic link) whose bytes are exactly ``data``."""
    try:
        return not path.is_symlink() and path.is_file() and path.read_bytes() == data
    except OSError:
        return False


def _generated_file(lowered: LoweredKernel, key: str, data: bytes) -> pathlib.Path:
    """The file that holds the generated source ``data`` (sha256 ``key``) of ``lowered``: ``<root>/<key>/tilefish_generated/<name>.py``.

    The path is addressed by the content, so every process (and every user who shares the directory) that generates the same source uses the same
    file, and a file that is there is used only when it holds exactly ``data``. The root is ``generated/`` in tilefish's cache directory
    (``$TILEFISH_CACHE_DIR``, else ``~/.cache/tilefish``); a file is written through a temporary file and an atomic rename, so processes that write
    it at the same time do not tear it, and it is read back before it is used. When that directory is switched off (an empty
    ``$TILEFISH_CACHE_DIR``), cannot be written, or does not hold the source after the write, the source goes to this process's private scratch
    directory (one :class:`~tilefish.errors.TilefishCacheWarning` per directory says why). Where the file is does not reach a binary: its debug
    information names it ``tilefish_generated/<name>.py`` (:func:`tilefish._source.source_name`).
    """
    shared = _cache.cache_directory()
    problems = []
    for root in ([shared / "generated"] if shared is not None else []) + [None]:
        path = (root if root is not None else _private_gen_root()) / key / lowered.filename
        if _holds(path, data):
            return path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_file(path, data)
        except (OSError, TilefishBuildError) as e:  # a directory that cannot be written; a symbolic link where the file goes
            problems.append(f"cannot write {str(path)!r} ({type(e).__name__}: {e})")
            continue
        if _holds(path, data):
            return path
        problems.append(f"{str(path)!r} does not hold the generated source after it was written")
    raise TilefishRuntimeError(f"cannot write the generated source of '{lowered.name}' anywhere: {'; '.join(problems)}")


def _fell_back(lowered: LoweredKernel, path: pathlib.Path) -> None:
    """One warning per shared directory that could not take a generated source (the source went to the private scratch directory instead)."""
    shared = _cache.cache_directory()
    if shared is None or not _gen_root or not path.is_relative_to(_gen_root[0]):
        return
    where = str(shared / "generated")
    if where in _warned_gen_roots:
        return
    _warned_gen_roots.add(where)
    _cache._warn(
        f"cannot keep the generated source of '{lowered.name}' in {where!r}; generated sources go to {str(_gen_root[0])!r} for this process "
        f"instead (set {_cache.ENV_DIR} to a writable directory, or to an empty value to switch the cache off). Binaries do not depend on it"
    )


def load_lowered(lowered: LoweredKernel) -> Any:
    """Write the generated source of a lowered kernel (or of a generated op) to its content-addressed file, import it, and return its ``JITFunction``.

    The file is ``<tilefish cache directory>/generated/<sha256 of the source>/tilefish_generated/<name>.py`` (:func:`_generated_file`, with a
    fallback to a private scratch directory), so its path is the same in every process that generates the source, and nothing is left in a
    temporary directory. A file is there because Triton reads the source of a JIT function from a file, and because a build checks that the
    function's file is the source its spec claims. The module is executed from the source in memory (the bytes the file was checked to hold, never
    a byte code cache), and Python's line cache is given the same text, which is what Triton reads. The binaries do not depend on where the file is:
    the frontend of a build names it ``tilefish_generated/<name>.py`` (:func:`tilefish._ir.host_independent_paths`), as it names the module of a
    :meth:`~tilefish.lower.LoweredKernel.write` that was imported from a directory on ``sys.path``. The result is cached by the sha256 of the source;
    a cached function whose file has gone is given its file back.
    """
    data = lowered.source.encode("utf-8")
    key = hashlib.sha256(data).hexdigest()
    with _lock:
        fn = _modules.get(key)
        if fn is not None:
            path = pathlib.Path(fn.__globals__["__file__"])
            if not _holds(path, data):  # removed (a cache directory deleted under a running process): put it back where the function says it is
                with contextlib.suppress(OSError, TilefishBuildError):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_file(path, data)
            return fn
        path = _generated_file(lowered, key, data)
        _fell_back(lowered, path)
        _source.register_source_name(str(path), lowered.filename)
        name = f"{lowered.module.replace('.', '_')}__{key[:12]}"
        lines = lowered.source.splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        linecache.cache[str(path)] = (len(lowered.source), None, lines, str(path))  # what Triton reads (inspect.getsource): the checked text
        spec = importlib.machinery.ModuleSpec(name, None, origin=str(path))
        module = importlib.util.module_from_spec(spec)
        module.__file__ = str(path)
        sys.modules[name] = module
        exec(compile(lowered.source, str(path), "exec"), module.__dict__)  # noqa: S102 - the source tilefish generated, as checked on disk
        fn = getattr(module, lowered.fn_name)
        _modules[key] = fn
        return fn


# -- one call, prepared ---------------------------------------------------------------------------------------------------


@dataclass
class _Prepared:
    target: _Target
    spec: CompileSpec
    device: str
    tensors: "dict[str, Any]"  # every pointer parameter of the launched kernel
    scalars: "dict[str, int]"
    grid: "tuple[int, ...]"
    results: "list[Any]"


def _alloc(torch: Any, p: Param, dims: Any, device: Any, where: str) -> Any:
    assert p.type is not None
    shape = []
    for d in p.type.shape:
        v = eval_dim(d, dims)
        if v is None:
            raise TilefishRuntimeError(
                f"cannot allocate {where}: dimension {d} is not determined by the arguments (a dimension that only an Out parameter mentions "
                "is bound from the Out tensor: give it with outputs=)"
            )
        shape.append(v)
    dtype = getattr(torch, TORCH_DTYPE_NAMES[tf_dtype_name(p.type.dtype, where)].split(".")[1])
    return torch.empty(shape, dtype=dtype, device=device)


def _device_of(infos: "dict[str, TensorInfo]", tensors: "dict[str, Any]") -> Any:
    devices = {i.device for i in infos.values()}
    if len(devices) > 1:
        raise TilefishPreconditionError(
            f"the tensors are on different devices ({', '.join(sorted(devices))}); every tensor of a call must be on one device",
            kind="device",
        )
    if not tensors:
        raise TilefishRuntimeError("a call needs at least one input tensor")
    return next(iter(tensors.values())).device


def _declared_consts(sig: Signature, explicit: "dict[str, Any]") -> None:
    for p in sig.consts:
        if p.name in explicit and p.default is not MISSING and not isinstance(p.default, DimExpr):
            v = explicit[p.name]
            if not (v == p.default and isinstance(v, bool) == isinstance(p.default, bool)):
                raise TilefishTypeError(
                    f"constexpr '{p.name}' is compiled in as {p.default!r}; it cannot be changed to {v!r} at a call "
                    "(change the default in the declaration)"
                )


def _extern_names(target: _Target, extern: ExternOp) -> "dict[str, str]":
    """Public parameter name -> its name in the launched kernel.

    A lowered kernel's stub lists the kernel's own parameters first, in order, but renames those that
    collide with names the generated module uses (``tl``, ``grid``, ...).
    """
    if target.kernel is None:
        return {p.name: p.name for p in extern.signature.params}
    return {p.name: q.name for p, q in zip(target.kernel.signature.params, extern.signature.params)}


def _result_names(target: _Target, extern: ExternOp) -> "list[str]":
    """The launched kernel's parameters that hold the results of a call, in the order ``run`` returns them: a kernel's returned values (the stub
    lists the kernel's own parameters, then one output per returned value), then its ``Out`` tensors; an extern's ``Out`` tensors."""
    out_params = [p.name for p in extern.signature.params if p.kind == "tensor" and p.access == "out"]
    if target.kernel is None:
        return out_params
    names = _extern_names(target, extern)
    user = len(target.kernel.signature.params)
    returned = [p.name for p in extern.signature.params[user:] if p.kind == "tensor" and p.access == "out"]
    return returned + [names[p.name] for p in target.kernel.signature.tensor_outputs]


def _given_outputs(target: _Target, outputs: Any, result_names: "list[str]") -> "dict[str, Any]":
    """``outputs=`` of a call: the tensors to write the results into, by the launched kernel's parameter name (none given: ``{}``)."""
    if outputs is None:
        return {}
    given = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
    if len(given) != len(result_names):
        raise TilefishRuntimeError(
            f"outputs= gives {len(given)} tensor(s), but '{target.name}' has {len(result_names)} result(s) ({', '.join(result_names) or 'none'}): give "
            "one tensor per result, in the order the call returns them"
        )
    return dict(zip(result_names, given))


def _prepare(target: _Target, args: "tuple[Any, ...]", kwargs: "dict[str, Any]", outputs: Any = None, specialise: bool = True) -> _Prepared:
    """Check a call and decide its binary, scalars and grid. ``outputs`` are the tensors the results are written into (a tensor, or one per result in
    the order the call returns them) instead of allocated ones: their shapes bind the dimensions only the ``Out`` parameters mention, and each is held to
    the dtype, the rank, the contiguity and the shape its parameter has. A ``@tilefish.kernel`` given a read-only tensor that is not 16-byte aligned runs
    its specialisation for it (:func:`_specialised`), unless ``specialise=False``."""
    torch = _torch()
    call = bind_call(target.name, target.public, args, kwargs)
    if specialise:
        target = _specialised(target, call.infos)
    extern = target.launch_extern()
    names = _extern_names(target, extern)
    result_names = _result_names(target, extern)
    given = _given_outputs(target, outputs, result_names)
    given_infos = {name: tensor_info(name, t) for name, t in given.items()}
    public_of = {v: k for k, v in names.items()}
    # the dimensions the inputs leave unbound, from the Out tensors given (a kernel's returned values are not parameters of its signature)
    dims = bind_outputs(target.name, target.public, {public_of[n]: i for n, i in given_infos.items() if n in public_of}, call.dims)
    check_dim_constraints(dims)
    if extern.implementations is not None:  # an implementation per architecture: the one of the device's
        _declared_consts(target.public, call.consts)  # a const of the op's stub restated: its value there (and the implementation's, below, if it has one)
        device = _device_of({**call.infos, **given_infos}, {**call.tensors, **given})
        if getattr(device, "type", None) != "cuda":
            raise TilefishRuntimeError(f"jit and replay run on a CUDA device; the tensors are on {device}")
        target = target.at(_capability(torch, _device_index(torch, str(device))))
        extern = target.launch_extern()
        # its own ABI: the op's tensors (the same names, in the same order: the declaration checks it), and its own scalars, constexprs or fixed
        # arguments, and the dimensions its stub names (the stride dimensions of a view passed as a TMA descriptor are its own)
        names = _extern_names(target, extern)
        result_names = _result_names(target, extern)
        own = extern.signature
        dims = bind_infos(target.name, own, {p.name: call.infos[p.name] for p in own.params if p.kind == "tensor" and p.access != "out"})
        dims = bind_outputs(target.name, own, {n: i for n, i in given_infos.items() if n in names}, dims)
        check_dim_constraints(dims)
    specs = target.compile_specs()
    spec = select_spec(target.name, specs, dims)
    check_consts(spec, {names.get(k, k): v for k, v in call.consts.items()})  # (a const of the op's stub that the implementation does not have: not its)
    device = _device_of({**call.infos, **given_infos}, {**call.tensors, **given})
    if getattr(device, "type", None) != "cuda":
        raise TilefishRuntimeError(f"jit and replay run on a CUDA device; the tensors are on {device}")

    # the tensors of the launched kernel, by its parameter names: the supplied ones, and every Out (given, or allocated here)
    tensors = {names[k]: v for k, v in call.tensors.items()}
    for p in extern.signature.params:
        if p.kind != "tensor" or p.access != "out":
            continue
        if p.name in given:
            _check_given(target.name, p, given_infos[p.name], dims)
            tensors[p.name] = given[p.name]
        else:
            tensors[p.name] = _alloc(torch, p, dims, device, f"Out parameter '{p.name}'")
    results = [tensors[n] for n in result_names]

    infos = {name: tensor_info(name, t) for name, t in tensors.items()}
    scalars, grid = _finish_launch(extern, spec, dims, infos, {names.get(k, k): v for k, v in call.consts.items()})
    return _Prepared(target, spec, str(device), tensors, scalars, grid, results)


def _specialised(target: _Target, infos: "dict[str, TensorInfo]") -> _Target:
    """The target that runs a call of a ``@tilefish.kernel`` whose read-only tensors include a dense one at an address that is not a multiple of 16
    bytes (and is one of its element size): the kernel's specialisation for those parameters (:meth:`tilefish.decorators.KernelOp.unaligned`), whose
    pointers are compiled aligned to their element only, as Triton's own launcher would specialise on the address. Any other call, and a kernel lowered
    by the caller with options of its own (a :class:`~tilefish.lower.LoweredKernel`), runs as it is (an address that is not 16-byte aligned is then
    refused by the binary's precondition)."""
    kernel = target.kernel
    if kernel is None or target.lowered is not None or target.extern is not None:
        return target
    names = []
    for p in kernel.signature.tensor_inputs:
        info = infos.get(p.name)
        if p.access != "in" or p.is_devscalar or isinstance(p.type.dtype, BlockScaled) or info is None or not info.contiguous:  # type: ignore[union-attr]
            continue
        if info.ptr % ALIGNMENT and not info.ptr % max(1, info.itemsize):
            names.append(p.name)
    if not names:
        return target
    return _target(kernel.unaligned(*names))


def _grid_of(extern: ExternOp, spec: CompileSpec) -> "tuple[DimExpr, ...]":
    """The grid expressions of the binary ``spec`` of ``extern``: its declared grid, or the one ``by_bucket=`` gives that bucket. A CuTe DSL kernel's
    grid is its build's (:attr:`~tilefish._build.BuiltKernel.grid`): one program here, which its launch replaces."""
    if is_cute(spec):
        return (as_dim(1),)
    grid = extern.grid_for(spec.buckets)
    assert grid is not None
    return grid


def _check_given(op_name: str, p: Param, info: TensorInfo, dims: "dict[Dim, int]") -> None:
    """An ``Out`` tensor a call is given: its dtype, rank and contiguity, and the shape its parameter has under the bound dimensions (what a launch
    would allocate)."""
    check_tensor(p, info)
    assert p.type is not None
    solve_dims(op_name, [(p.name, axis, pattern, actual, p.type, "dimension") for axis, (pattern, actual) in enumerate(zip(p.type.shape, info.shape))], dims)


def _finish_launch(
    extern: ExternOp, spec: CompileSpec, dims: "dict[Dim, int]", infos: "dict[str, TensorInfo]", given: "dict[str, Any] | None" = None
) -> "tuple[dict[str, int], tuple[int, ...]]":
    """The runtime scalars and the grid of one launch of ``spec``, after every check a launch makes (``dims`` are the bound dimensions,
    ``infos`` the facts about every pointer argument of the launched kernel by its parameter name). ``given`` are the values of the fixed
    arguments per call (a prebuilt binary's ``given`` arguments, by name), which join the scalars once checked.

    This is the half of :func:`_prepare` that does not depend on where the facts come from: a call on torch tensors has them from the
    tensors, a plan from the views it launches with (:mod:`tilefish._plan`).
    """
    by_name = {p.name: p for p in extern.signature.params}
    scalars: "dict[str, int]" = {}
    for a in spec.args:
        if a.kind != "scalar":
            continue
        p = by_name[a.name]
        assert p.dim is not None
        v = eval_dim(p.dim, dims)
        if a.count_of is not None:  # a generated kernel's n: the element count of that tensor argument
            count = math.prod(infos[a.count_of].shape)
            if v is not None and v != count:
                raise TilefishPreconditionError(
                    f"runtime argument '{a.name}' is {p.dim} = {v}, but the tensor '{a.count_of}' has {count} elements",
                    kind="shape",
                    arg=a.name,
                )
            if v is None and isinstance(p.dim, Dim):
                dims[p.dim] = count  # the grid may be written over it
            v = count
        elif v is None:
            raise TilefishRuntimeError(f"cannot determine the runtime argument '{a.name}' ({p.dim}) from the tensor shapes")
        scalars[a.name] = v
    check_dim_constraints(dims)
    check_scalar_ranges(spec, scalars)
    scalars.update(given_values(spec, given or {}))  # a fixed argument per call: an int of its type, any sign
    written = {a.name for a in spec.args if a.kind in ("pointer", "tensordesc") and a.access != "in"}
    check_no_alias(infos, written, {p.name: p.alias for p in extern.signature.params if p.alias is not None})
    check_spec_preconditions(spec, infos, scalars, dims)
    check_tensor_maps(spec, infos)
    return scalars, eval_grid(spec, _grid_of(extern, spec), dims)


def check_tensor_maps(spec: CompileSpec, infos: "dict[str, TensorInfo]") -> None:
    """For each TMA descriptor of ``spec`` (a ``tensordesc`` argument), in the order of its arguments, what ``cuTensorMapEncodeTiled`` requires of
    its tensor besides the 16-byte address of its ``pointer_alignment`` precondition: strides that are multiples of 16 bytes (the innermost 1),
    dimensions that fit the ``i32`` the kernel gets them as (:func:`tilefish._tensormap.check_tensor_map`, a refusal of kind ``tensor_map``)."""
    from ._tensormap import check_tensor_map

    for a in spec.args:
        if a.kind == "tensordesc":
            info = infos[a.name]
            check_tensor_map(spec.stem, a.name, a.dtype or "", info.shape, canonical_strides(info.shape, info.strides))


def tensor_map_arg(spec: CompileSpec, name: str, info: TensorInfo, encode: Any) -> Any:
    """The launch argument of the descriptor ``name`` of ``spec`` for the tensor ``info`` (its real address, shape and strides): the
    ``CUtensorMap`` encoded by ``encode`` (a function of :class:`~tilefish._tensormap.EncodeArguments`: the driver's ``cuTensorMapEncodeTiled``),
    the shape and the canonical element strides (:class:`~tilefish._tensormap.TensorMapArg`). Encoded for every launch from what the launch has, so
    a descriptor is always of the tensor it is launched with (a CUDA graph holds the bytes of the launch it captured, of the addresses it holds)."""
    from . import _tensormap

    a = next(x for x in spec.args if x.name == name)
    assert a.kind == "tensordesc" and a.tensor_map is not None and a.dtype is not None
    strides = canonical_strides(info.shape, info.strides)
    arguments = _tensormap.encode_arguments(a.dtype, _tensormap.spec_of_json(a.tensor_map), info.ptr, info.shape, strides)
    return _tensormap.TensorMapArg(encode(arguments), tuple(info.shape), tuple(strides))


def _launch_values(prep: _Prepared) -> "list[tuple[str, str, Any]]":
    """The kernel's arguments in declaration order: ``(kind, name, value)`` with a tensor, an int or a constexpr value."""
    out = []
    for a in prep.spec.args:
        if a.kind in ("pointer", "tensordesc"):  # a tensor: its pointer, or the descriptor the launch encodes of it
            out.append((a.kind, a.name, prep.tensors[a.name]))
        elif a.kind in ("scalar", "given"):  # a runtime scalar, or a fixed argument per call (the value the call gave)
            out.append((a.kind, a.name, prep.scalars[a.name]))
        elif a.kind in ("fixed", "null"):
            continue  # a prebuilt binary's constant argument, or a null pointer: the value is the ABI's, and the launch writes it
        else:
            out.append(("constexpr", a.name, a.value))
    return out


# -- the modes ------------------------------------------------------------------------------------------------------------


def _result(results: "list[Any]") -> Any:
    if not results:
        return None
    return results[0] if len(results) == 1 else tuple(results)


def _device_index(torch: Any, device: str) -> int:
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


_options = threading.local()


@contextlib.contextmanager
def build_options(**options: Any) -> "Iterator[None]":
    """Extra Triton compile options for the ``jit`` builds made inside the block (on this thread).

    An experiment, not a mode: ``with build_options(enable_fp_fusion=False): run(op, ..., mode="jit")`` runs a
    binary compiled without FMA contraction. (A lowered kernel asks for that itself with
    ``@tilefish.kernel(fp_fusion=False)``, and an ``extern`` with ``@tilefish.extern(enable_fp_fusion=False)``, which puts it in
    its specs, its manifest entries and its declaration digest; this is for an experiment on an ``extern`` whose spec says
    nothing about it.) The options
    are part of the cache key and are recorded in the :class:`~tilefish.aot.BuiltKernel`, and they make the build
    differ from the compile spec, so a manifest written from it is refused by ``replay``. An option that names a file is
    keyed by the content of the file (``extern_libs``: a rewritten library is another binary), and ``ir_override``, a file
    that replaces the IR of a stage, is refused (a ``TilefishBuildError``).
    """
    previous = getattr(_options, "value", {})
    _options.value = {**previous, **options}
    try:
        yield
    finally:
        _options.value = previous


def _capability(torch: Any, device_index: int) -> int:
    major, minor = torch.cuda.get_device_capability(device_index)
    return major * 10 + minor


def _resolve_cuda_device_index(device: Any, torch: Any | None = None) -> "int | None":
    """Resolve a CUDA device selector (``None``, ``int``, ``"cuda"``, ``"cuda:<n>"``, or ``torch.device``) to a non-negative CUDA ordinal."""
    if device is None:
        return None
    if isinstance(device, bool):
        raise TilefishRuntimeError(f"device= must be a CUDA device (int, 'cuda', 'cuda:<n>', or torch.device('cuda:...')), got {device!r}")
    if isinstance(device, int):
        if device < 0:
            raise TilefishRuntimeError(f"device= CUDA device index must be non-negative, got {device!r}")
        return int(device)
    if isinstance(device, str):
        s = device.strip()
        if s == "cuda":
            return int(torch.cuda.current_device()) if torch is not None else 0
        if s.startswith("cuda:"):
            rest = s[len("cuda:") :]
            if rest.isascii() and rest.isdigit():
                return int(rest)
        raise TilefishRuntimeError(f"device= must be a CUDA device ('cuda' or 'cuda:<n>'), got {device!r}")
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str) and hasattr(device, "index"):
        if dev_type != "cuda":
            raise TilefishRuntimeError(f"device= must be a CUDA device, got {device!r}")
        idx = device.index
        if idx is None:
            return int(torch.cuda.current_device()) if torch is not None else 0
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise TilefishRuntimeError(f"device= CUDA device index must be non-negative, got {device!r}")
        return int(idx)
    raise TilefishRuntimeError(f"device= must be a CUDA device (int, 'cuda', 'cuda:<n>', or torch.device('cuda:...')), got {device!r}")


def _resolve_export_device(device: Any, torch: Any | None = None) -> "int | None":
    """Resolve ``device`` for export paths, consulting ``_torch()`` only when an unqualified ``"cuda"`` selector needs the current ordinal."""
    if device is None:
        return None
    if torch is None and (
        (isinstance(device, str) and device.strip() == "cuda")
        or (getattr(device, "type", None) == "cuda" and getattr(device, "index", None) is None)
    ):
        try:
            cand = _torch()
            if getattr(cand, "cuda", None) is not None and cand.cuda.is_available():
                torch = cand
        except TilefishRuntimeError:
            torch = None
    return _resolve_cuda_device_index(device, torch)


def _ir_digest_of(spec: CompileSpec, fn: Any, cap: int, extra: "dict[str, Any]") -> str:
    """The IR digest of the kernel ``fn`` as this process holds it, for ``spec`` on architecture ``cap`` (see :mod:`tilefish._ir`)."""
    inputs = spec.ast_source_inputs()
    options = {**inputs.options, **extra}
    return _ir.frontend(fn, inputs, arch=cap, options=options, what=f"'{spec.stem}' ({spec.triton})").digest


def build_for_device(spec: CompileSpec, fn: Any, device_index: int, instrument: "_probe.Instrument | None" = None) -> BuiltKernel:
    """The (cached, in memory) build of ``spec`` for the architecture of device ``device_index``.

    The cache is keyed by the digest of the IR Triton's frontend builds for ``fn`` now (a few milliseconds per call), so a kernel
    whose process state changed is not served the binary of the old one, and the same Triton knobs that key the disk cache.
    ``instrument`` builds the instrumented variant (``docs/en/instrument.md``) when it covers the spec's operator.
    """
    torch = _torch()
    cap = _capability(torch, device_index)
    cfg = instrument if instrument is not None and instrument.covers(spec.op) else None
    extra = dict(getattr(_options, "value", {}))
    files = _cache.compile_files({**spec.ast_source_inputs().options, **extra})  # refuses ir_override; the content of extern_libs
    with _probe.instrumenting(cfg):
        digest = _ir_digest_of(spec, fn, cap, extra)
    environment = repr(sorted(_cache.codegen_environment().items()))
    ptxas_env = (os.environ.get("TRITON_PTXAS_PATH", ""), os.environ.get("TRITON_PTXAS_BLACKWELL_PATH", ""))
    key = (spec.stem, cap, spec._fingerprint(), digest, repr(sorted(extra.items())), tuple(sorted(files.items())), environment, ptxas_env)
    if cfg is not None:
        key += (repr(sorted(cfg.key().items())),)
    with _lock:
        built = _builds.get(key)
    if built is None:
        built = build(spec, arch=cap, fn=fn, options=extra, ir_digest=digest, instrument=cfg)
        with _lock:
            _builds[key] = built
    _cudamath.check(f"'{spec.stem}' (sm_{cap})", built.cuda_math)  # torch's CUDA release against the one its math was measured on
    return built


def cute_launch_args(built: BuiltKernel, tensors: "Mapping[str, Any]") -> "list[tuple[str, int]]":
    """The arguments of a launch of a CuTe DSL kernel, in the order of its ABI: ``("pointer", address)`` and ``("tensormap", address)`` of each tensor
    (``tensors`` by name: anything with ``data_ptr()``, or an int address); its constant ``bytes`` are the launch's to write."""
    out = []
    for p in built.abi()["params"]:
        if p["kind"] in ("pointer", "tensormap"):
            t = tensors[p["name"]]
            out.append((p["kind"], int(t) if isinstance(t, int) else int(t.data_ptr())))
    return out


def _launch_stream(torch: Any, index: int) -> int:
    """Torch's current stream of device ``index`` (current), for a launch of a module loaded here. When a CUDA graph capture takes the launch, the
    capture is remembered first (``_cuda.note_capture``), before the module is loaded: ``clear_caches`` and ``_cuda.unload_all`` refuse until it has
    ended (its graph holds the module), and one that runs meanwhile on another thread either sees it or unloads before this load, which loads again.
    A stream torch did not make may be destroyed, and is not asked by its handle again: the capture's graph is watched instead."""
    current = torch.cuda.current_stream(index)
    stream = int(current.cuda_stream)
    if stream == 1 or not _stream_is_capturing(stream, index):  # (the legacy stream does not capture)
        return stream
    ident = _cuda.capture_id(stream)
    if ident is None:
        return stream
    if stream == 2:
        from . import _native_runtime

        def ask() -> None:
            # only the capturing thread can ask its per-thread default stream; that stream is a blocking one, which refuses the wait while it captures
            _native_runtime.synchronize_streams(index, [stream])

        _cuda.note_capture(ident, stream, index, ask)
    elif current.stream_id & 1:  # one of torch's own streams (its pools'), which torch never destroys; an ExternalStream's id is its (even) handle

        def ask() -> "int | None":
            with torch.cuda.device(index):
                return _cuda.capture_id(stream)

        _cuda.note_capture(ident, stream, index, ask)
    else:
        _cuda.note_capture(ident, stream, index, None, lambda: _cuda.watch_capture(stream))
    return stream


def _stream_is_capturing(stream: int, index: int) -> bool:
    from . import _native

    return bool(_native.stream_is_capturing(stream, index))


def _launch_built(prep: _Prepared, built: BuiltKernel, index: int, probes: Any = None, manifest_digest: "str | None" = None) -> None:
    """Launch a binary through the CUDA driver on torch's current stream, with the ABI of the manifest. ``probes`` (a :class:`tilefish.Probes`)
    collects the records of an instrumented binary: its probe buffer is given in the profile scratch slot, and read back after the launch."""
    torch = _torch()
    check_launch_config(built, prep.spec)  # its warps are the declared ones (a warp-specialised kernel: those of its default partition, and more)
    if built.cute is not None:  # a CuTe DSL kernel: the parameters and the grid of the compiled kernel (its build's)
        with torch.cuda.device(index):
            stream = _launch_stream(torch, index)
            loaded = _cuda.load(built, index)
            loaded.launch(built.grid, cute_launch_args(built, prep.tensors), stream)
        return
    with torch.cuda.device(index):
        args: "list[tuple[str, Any]]" = []
        for kind, name, v in _launch_values(prep):
            if kind == "pointer":
                args.append(("pointer", int(v.data_ptr())))
            elif kind == "tensordesc":  # encoded for this launch, from the tensor it is given
                args.append(("tensordesc", tensor_map_arg(prep.spec, name, tensor_info(name, v), _cuda.encode_tensor_map)))
            elif kind in ("scalar", "given"):
                args.append((kind, int(v)))
        stream = _launch_stream(torch, index)
        loaded = _cuda.load(built, index)
        region = None
        if probes is not None and built.instrument is not None:  # the records of the launch: every warp of every CTA its slot
            cuda_grid = loaded.launch_grid(prep.grid)
            nbytes = _probe.buffer_bytes(int(built.instrument["capacity"]), -(-built.block[0] // 32), math.prod(cuda_grid))
            region = probes.region(nbytes, index)
        extra = {"probes": region[1]} if region is not None else {}  # (the profile scratch of an instrumented binary: its probe buffer)
        if not built.launch.global_scratch_size:
            loaded.launch(prep.grid, args, stream, **extra)
        else:
            # the global scratch of this launch: allocated on its stream (torch's blocks start on 512 bytes), freed after it (the caching allocator
            # reuses it on this stream only after the launch, which is ordered before any later work of the stream)
            scratch = torch.empty(max(loaded.scratch_bytes(prep.grid), 1), dtype=torch.uint8, device=f"cuda:{index}")
            loaded.launch(prep.grid, args, stream, scratch=int(scratch.data_ptr()), **extra)
        if region is not None:
            probes.collect(
                region[0], region[1], built=built, grid=cuda_grid, block=built.block, stem=built.stem, arch=built.arch, op=prep.spec.op,
                manifest_digest=manifest_digest,
            )


def build_binary_for_device(spec: CompileSpec, target: Any, device_index: int) -> BuiltKernel:
    """The (cached, in memory) build of a prebuilt binary for the architecture of device ``device_index``: PTX assembled, or the cubin declared for it."""
    from ._binary import build_binary

    torch = _torch()
    cap = _capability(torch, device_index)
    key = (
        spec.stem,
        cap,
        spec._fingerprint(),
        tuple(sorted(target.digests.items())),
        os.environ.get("TILEFISH_PTXAS_PATH", ""),
        os.environ.get("TRITON_PTXAS_PATH", ""),
        os.environ.get("TRITON_PTXAS_BLACKWELL_PATH", ""),
    )
    with _lock:
        built = _builds.get(key)
    if built is None:
        built = build_binary(spec, target, arch=cap)
        with _lock:
            _builds[key] = built
    return built


def build_cute_for_device(spec: CompileSpec, target: Any, device_index: int) -> BuiltKernel:
    """The (cached, in memory) build of a CuTe DSL kernel on device ``device_index`` (:func:`tilefish._cute.build_cute`): compiled by the DSL, its
    launch captured there. Cached by the spec and the device's architecture (the declaration digest has the DSL's version and the host's file)."""
    from ._cute import build_cute

    torch = _torch()
    cap = _capability(torch, device_index)
    key = ("cute", spec.stem, cap, spec._fingerprint())
    with _lock:
        built = _builds.get(key)
    if built is None:
        built = build_cute(spec, target, arch=cap, device_index=device_index)
        with _lock:
            _builds[key] = built
    return built


def jit_built(target: _Target, spec: CompileSpec, index: int, instrument: "_probe.Instrument | None" = None) -> BuiltKernel:
    """The binary of ``spec`` as ``jit`` builds it (in memory, for the architecture of device ``index``): the current source through the compile
    spec (its instrumented variant with ``instrument``), or a prebuilt PTX assembled / a cubin taken for the device (never instrumented), or a CuTe
    DSL kernel compiled and its launch captured on the device (never instrumented)."""
    extern = target.launch_extern()
    if extern.binary is not None and extern.binary.kind == "cute":
        return build_cute_for_device(spec, extern.binary, index)
    if extern.binary is not None:
        return build_binary_for_device(spec, extern.binary, index)
    fn = target.jit_function(spec)
    return build_for_device(spec, fn, index) if instrument is None else build_for_device(spec, fn, index, instrument)


def _run_jit(prep: _Prepared, probes: Any = None) -> None:
    """Build the current source through the compile spec, in memory, and launch that binary (its instrumented variant, recorded into ``probes``)."""
    torch = _torch()
    index = _device_index(torch, prep.device)
    _launch_built(prep, jit_built(prep.target, prep.spec, index, probes.instrument if probes is not None else None), index, probes)


def _load_manifest(manifest: Any, instrumented: bool = False) -> Manifest:
    """A :class:`Manifest` from a directory, a manifest file or a loaded manifest (a directory is cached until a file in it changes). An
    instrumented export is refused unless ``instrumented`` (a run with ``probes=``)."""
    if isinstance(manifest, Manifest):
        if manifest.instrumented and not instrumented:
            raise TilefishManifestError(
                f"the manifest in {str(manifest.directory)!r} is an instrumented export (docs/en/instrument.md): replay it with probes=tilefish.Probes() "
                "to collect its records; run the production export everywhere else"
            )
        return manifest
    try:
        path = pathlib.Path(manifest)
    except TypeError:
        raise TilefishRuntimeError(f"manifest= takes a directory or a Manifest, got {manifest!r}") from None
    directory = path if path.is_dir() else path.parent
    try:
        entries = []
        for e in os.scandir(directory):
            if e.is_file():
                st = e.stat()
                entries.append((e.name, st.st_mtime_ns, st.st_size))
        stamp = tuple(sorted(entries))
    except OSError as e:
        raise TilefishManifestError(f"cannot read the manifest directory {str(directory)!r}: {e}") from e
    key = (str(path.resolve()), stamp, instrumented)
    with _lock:
        loaded = _manifests.get(key)
    if loaded is None:
        # Normalize relative paths to absolute without dereferencing leaf symlinks, so a later chdir
        # never makes cached `loaded.directory` / `loaded.path` point to the wrong working directory.
        load_path = pathlib.Path(os.path.abspath(path))
        loaded = Manifest.load(load_path, instrumented=instrumented)
        with _lock:
            _manifests[key] = loaded
    return loaded


def _verify_manifest_pin(loaded: Manifest, manifest: Any, pin: "str | None") -> str:
    """Return the verified manifest digest of ``loaded``, checking ``pin`` when given.

    ``loaded`` (``manifest.json`` and all its cubins) is already fully verified before this check. ``pin``
    may be the manifest's own digest (``Manifest.digest``) or, when ``loaded`` is ``manifest.json`` in an
    exported plan set directory containing ``plans.json``, the plan set's digest (``PlanSet.digest``):
    when ``pin`` does not match ``loaded``'s verified digest directly, ``plans.json`` in that directory
    must pass full validation (strict JSON, schema, symlink refusal, and ``set_digest == pin``) and its
    recorded ``manifest_digest`` must equal ``loaded``'s verified digest.
    """
    actual_digest = (
        loaded._verified_digest
        if (not isinstance(manifest, Manifest) and loaded._verified_digest is not None)
        else loaded.digest
    )
    if pin is None or actual_digest == pin:
        return actual_digest
    from . import _plan

    if isinstance(manifest, Manifest):
        directory = pathlib.Path(loaded.directory)
    else:
        mpath = pathlib.Path(os.path.abspath(manifest))
        directory = mpath if mpath.is_dir() else mpath.parent
    plan_set_file = directory / _plan.PLAN_SET_NAME
    if loaded.path.name == MANIFEST_NAME and (plan_set_file.is_symlink() or plan_set_file.is_file()):
        try:
            index = _plan.read_plan_set(directory)
        except TilefishManifestError as exc:
            raise TilefishManifestError(
                f"the manifest in {str(directory)!r} has digest {actual_digest}, but pin= says {pin}: "
                f"it is not the manifest that was pinned, and reading its plan set index failed ({exc})"
            ) from exc
        if index["set_digest"] == pin:
            if actual_digest != index["manifest_digest"]:
                raise TilefishManifestError(
                    f"the plan set in {str(directory)!r} pins manifest digest {index['manifest_digest']}, "
                    f"but the manifest in {str(directory)!r} has digest {actual_digest}: "
                    "it is not the manifest that was pinned (it was changed, or it is another export)"
                )
            return actual_digest
        raise TilefishManifestError(
            f"the manifest in {str(directory)!r} has digest {actual_digest} "
            f"(and its plan set has digest {index['set_digest']}), but pin= says {pin}: "
            "it is not the manifest that was pinned and does not match the plan set digest "
            "(it was changed, or it is another export)"
        )
    raise TilefishManifestError(
        f"the manifest in {str(directory)!r} has digest {actual_digest}, but pin= says {pin}: "
        "it is not the manifest that was pinned (it was changed, or it is another export)"
    )


def _current_ir(prep: "_Prepared", cap: int, built_with: "str | None") -> "tuple[str | None, str | None]":
    """``(IR digest, Triton version)`` of the kernel this process holds for the spec, or no digest where it cannot be made or compared.

    ``built_with`` is the Triton version the manifest entry was built with. The versions are compared *before* the frontend runs: a
    Triton that is not that version prints the IR differently, so its digest could not be compared, and its frontend may not even
    have the entry points tilefish calls (a ``TilefishBuildError`` instead of the pin-only fallback). The result is then ``(None,
    version)`` and nothing of Triton's is run. ``(None, None)`` is when Triton cannot be imported (a module that imports it does
    not import either), or the module that defines a hand-written kernel cannot be imported. A frontend of the right version that
    cannot build the kernel is an error, not a missing digest.
    """
    if not _ir.triton_importable():
        return None, None
    version = _ir.triton_version()
    if version != built_with:
        return None, version
    try:
        fn = prep.target.jit_function(prep.spec)
    except TilefishRuntimeError:
        return None, None
    return _ir_digest_of(prep.spec, fn, cap, {}), version


def replay_built(target: _Target, spec: CompileSpec, manifest: Manifest, pinned: bool, index: int) -> BuiltKernel:
    """The binary of ``spec`` in a manifest for the architecture of device ``index``, after every check a replay makes: the entry is what the
    spec asks for, and the IR digest of the kernel this process holds is the entry's when it can be recomputed (``pinned`` says the caller
    vouches for the manifest)."""
    torch = _torch()
    cap = _capability(torch, index)
    arch = f"sm_{cap}"
    if is_cute(spec):  # a CuTe DSL kernel is identified by the PTX the DSL makes of it, made again here (as a Triton kernel's IR)
        return manifest.built_kernel(spec, arch, pinned=pinned, **_cute_digest(target, spec, index))
    if spec.binary is not None:  # a prebuilt binary is identified by the sha256 of its PTX or cubin, compared without Triton
        return manifest.built_kernel(spec, arch, pinned=pinned)
    artifact = manifest.get(spec.stem, arch)
    digest = version = None
    # an entry with no IR digest has nothing to compare, and one of the other frontend's IR is refused by the manifest without a frontend run
    if artifact is not None and artifact.entry.get("source_digest_kind") == _ir.digest_kind(spec.language):
        toolchain = artifact.entry.get("toolchain")
        field = artifact.entry.get("instrument")
        # (an instrumented entry is of the IR with its probes: the frontend runs as an instrumented build's, whose IR does not depend on the capacity)
        with _probe.instrumenting(_probe.Instrument(int(field["capacity"])) if field is not None else None):
            digest, version = _current_ir(SimpleNamespace(target=target, spec=spec), cap, toolchain.get("triton") if isinstance(toolchain, dict) else None)  # type: ignore[arg-type]
    built = manifest.built_kernel(spec, arch, ir_digest=digest, ir_triton=version, pinned=pinned)
    if built.cuda_math:  # torch's CUDA release, and the libdevice a build here would link, against the entry's (tilefish._cudamath)
        _cudamath.check(f"'{spec.stem}' ({arch})", built.cuda_math, libdevice_here=_cudamath.libdevice_sha256(built.options))
    return built


_cute_digests: "dict[tuple, str]" = {}  # (stem, spec fingerprint, architecture) -> the sha256 of the PTX the DSL made of it in this process


def _cute_digest(target: _Target, spec: CompileSpec, index: int) -> "dict[str, Any]":
    """``{cute_digest, cute_why}`` for :meth:`~tilefish._manifest.Manifest.built_kernel`: the sha256 of the PTX the CuTe DSL makes of the declaration
    on device ``index`` now (once per process), or ``None`` and why it could not be made (the DSL is not importable, or is another version)."""
    from . import _cute

    extern = target.launch_extern()
    torch = _torch()
    key = (spec.stem, spec._fingerprint(), _capability(torch, index))
    with _lock:
        known = _cute_digests.get(key)
    if known is not None:
        return {"cute_digest": known, "cute_why": None}
    here = _cute.dsl_version()
    if here is None:
        return {"cute_digest": None, "cute_why": f"the CuTe DSL ({_cute.DISTRIBUTION}) is not installed here"}
    if here != extern.binary.dsl:  # type: ignore[union-attr]
        return {"cute_digest": None, "cute_why": f"this process has {_cute.DISTRIBUTION} {here}, the declaration {extern.binary.dsl}"}  # type: ignore[union-attr]
    digest = _cute.ptx_digest(spec, extern.binary, index)  # type: ignore[arg-type]
    with _lock:
        _cute_digests[key] = digest
    return {"cute_digest": digest, "cute_why": None}


def _run_replay(prep: _Prepared, manifest: Manifest, pinned: bool, probes: Any = None) -> None:
    """Launch the prebuilt cubin of the manifest for this spec and this device's architecture."""
    torch = _torch()
    index = _device_index(torch, prep.device)
    kernel = prep.target.kernel
    if kernel is not None and kernel.base is not None and manifest.get(prep.spec.stem, f"sm_{_capability(torch, index)}") is None:
        names = ", ".join(repr(n) for n in sorted(kernel.unaligned_params))
        raise TilefishManifestError(
            f"the call gives {names} of kernel '{kernel.base.name}' a tensor that is not 16-byte aligned, which runs the kernel's specialisation for "
            f"pointers aligned to their element only, '{kernel.name}' (its binaries do not assume 16 bytes), and the manifest in {str(manifest.directory)!r} "
            f"has no binary of it: export kernel.unaligned({names}) too (the export of a graph has the specialisations its calls use), or pass a "
            "16-byte aligned tensor"
        )
    built = replay_built(prep.target, prep.spec, manifest, pinned, index)
    check_launch_config(built, prep.spec)
    from . import _native_runtime

    if not _native_runtime.replay_kernel(manifest, prep, built, index, probes=probes):
        _launch_built(prep, built, index, probes, manifest.digest)


_library_specs: "weakref.WeakKeyDictionary[LibraryOp, list[Any]]" = weakref.WeakKeyDictionary()  # an op is immutable
_pins: "dict[tuple, Any]" = {}  # (stem, arch, device, its SM count, workspace, cuBLASLt version, declaration) -> the BuiltLibrary that jit pinned in memory


def library_specs_of(op: LibraryOp) -> "list[Any]":
    """The specs of a library op with an implementation, one per bucket combination (cached): ``LibrarySpec`` of a cuBLASLt GEMM, ``ConvSpec`` of a
    cuDNN convolution."""
    from . import _conv, _library

    with _lock:
        specs = _library_specs.get(op)
    if specs is None:
        specs = _conv.conv_specs(op) if _conv.is_conv(op) else _library.library_specs(op)
        with _lock:
            _library_specs[op] = specs
    return specs


def _run_library(op: LibraryOp, args: "tuple[Any, ...]", kwargs: "dict[str, Any]", mode: str, manifest: "Manifest | None") -> Any:
    """Run a pinned library operation (a cuBLASLt GEMM, a cuDNN convolution). ``jit`` pins it in memory exactly as ``export`` does and runs it;
    ``replay`` runs the pin a manifest recorded, after checking that its entry is what the declaration asks for and that the library is the version
    that chose it; ``reference`` is torch: a GEMM is an f32 matmul of the operands with the bias added in f32, rounded once to the result's type, a
    convolution is computed in f64 and rounded once."""
    from . import _conv, _library
    from ._launch import TORCH_DTYPE_NAMES

    torch = _torch()
    call = bind_call(op.name, op.signature, args, kwargs)
    check_dim_constraints(call.dims, buckets=mode != "reference")
    conv = _conv.is_conv(op)
    if mode == "reference":
        device = _device_of(call.infos, call.tensors)
        return (_conv.reference_conv(op, call.tensors) if conv else _library.reference_of(op, call.tensors)).to(device)
    specs = library_specs_of(op)
    spec = select_spec(op.name, specs, call.dims)
    device = _device_of(call.infos, call.tensors)
    if getattr(device, "type", None) != "cuda":
        raise TilefishRuntimeError(f"jit and replay run on a CUDA device; the tensors are on {device}")
    shape = [eval_dim(d, call.dims) for d in op.signature.returns[0].shape]
    out_dtype = getattr(torch, TORCH_DTYPE_NAMES[op.signature.returns[0].dtype.name].removeprefix("torch."))
    out = torch.empty(shape, dtype=out_dtype, device=device)
    check_spec_preconditions(spec, {**call.infos, "out": tensor_info("out", out)}, {}, call.dims)
    index = _device_index(torch, str(device))
    if mode == "jit":
        built = jit_pin(spec, index)
        with torch.cuda.device(index):
            stream = torch.cuda.current_stream(index).cuda_stream
            if conv:
                _conv.run_conv(built, call.tensors, out, stream, index)
            else:
                _library.run_gemm(spec, built.algo, call.tensors, out, stream, index)
    else:
        assert manifest is not None
        replay_pin(spec, manifest, index)
        from . import _native_runtime

        if conv:
            _native_runtime.replay_conv(manifest, spec, call.tensors, out, index)
        else:
            _native_runtime.replay_gemm(manifest, spec, call.tensors, out, index)
    return out


def jit_pin(spec: Any, index: int) -> Any:
    """The pin ``jit`` makes in memory for a library spec on device ``index`` (what ``export`` writes), cached for the process."""
    from . import _conv, _library

    cap = _capability(_torch(), index)
    # a pin is for one device: its index (two devices of one architecture may have other SM counts, a MIG slice fewer than the whole GPU) and its SM count
    if isinstance(spec, _conv.ConvSpec):
        from . import _cudnn

        key: "tuple[Any, ...]" = (spec.stem, f"sm_{cap}", index, _library.sm_count(index), spec.workspace_bytes, "cudnn", _cudnn.version(), spec.declaration_digest)
    else:
        from . import _cublaslt

        key = (spec.stem, f"sm_{cap}", index, _library.sm_count(index), spec.workspace_bytes, _cublaslt.version(), spec.declaration_digest)
    with _lock:
        built = _pins.get(key)
    if built is None:
        built = _conv.build_conv(spec, arch=cap, device_index=index) if isinstance(spec, _conv.ConvSpec) else _library.build_library(spec, arch=cap, device_index=index)
        with _lock:
            _pins[key] = built
    return built


def replay_pin(spec: Any, manifest: Manifest, index: int, *, canary: bool = True) -> Any:
    """The pin a manifest recorded for a library spec on device ``index``, after checking that it was pinned on a device of this one's SM count,
    that its entry is what the declaration asks for and that the library is the version that chose it."""
    from . import _conv, _library

    arch, sms = f"sm_{_capability(_torch(), index)}", _library.sm_count(index)
    if isinstance(spec, _conv.ConvSpec):
        return _conv.built_from_manifest(manifest, spec, arch, sms, index, canary=canary)
    return _library.built_from_manifest(manifest, spec, arch, sms, index, canary=canary)


def _run_extern_reference(op: ExternOp, args: "tuple[Any, ...]", kwargs: "dict[str, Any]") -> Any:
    """``reference`` mode of an extern that has a ``reference=`` (a generated op has one): the torch function of its inputs, which returns
    its ``Out`` tensors. An ``InOut`` tensor is not supported here (the reference returns, it does not update)."""
    sig = op.signature
    if any(p.access == "inout" for p in sig.tensor_inputs):
        raise TilefishRuntimeError(f"reference mode of the extern op '{op.name}' does not run an op with InOut parameters on its own")
    call = bind_call(op.name, sig, args, kwargs)
    check_dim_constraints(call.dims, buckets=False)
    assert op.reference is not None
    given = {p.name: call.consts[p.name] for p in sig.consts if p.default is MISSING and p.name in call.consts}  # fixed arguments per call
    res = op.reference(**{p.name: call.tensors[p.name] for p in sig.tensor_inputs}, **given)
    produced = [] if res is None else (list(res) if isinstance(res, (tuple, list)) else [res])
    if len(produced) != len(sig.tensor_outputs):
        raise TilefishRuntimeError(
            f"the reference of the extern op '{op.name}' returned {len(produced)} tensor(s), but the op has {len(sig.tensor_outputs)} Out parameter(s)"
        )
    return _result(produced)


def _run_reference(target: _Target, args: "tuple[Any, ...]", kwargs: "dict[str, Any]") -> Any:
    from ._reference import interpret

    if target.kernel is None and target.extern is not None and target.extern.reference is not None:
        return _run_extern_reference(target.extern, args, kwargs)
    if target.kernel is None:
        raise TilefishRuntimeError(
            f"reference mode interprets the IR of a @tilefish.kernel; the extern op '{target.name}' wraps a hand-written "
            "Triton kernel and has no IR (use mode='jit' or 'replay')"
        )
    torch = _torch()
    kernel = target.kernel
    call = bind_call(target.name, kernel.signature, args, kwargs)
    check_dim_constraints(call.dims, buckets=False)  # the IR has no binaries, so no bucket to be exact about
    _declared_consts(kernel.signature, call.consts)
    device = _device_of(call.infos, call.tensors)
    tensors = dict(call.tensors)
    outs = []
    for p in kernel.signature.tensor_outputs:
        t = _alloc(torch, p, call.dims, device, f"Out parameter '{p.name}'")
        tensors[p.name] = t
        outs.append(t)
    written = {p.name for p in kernel.signature.params if p.kind == "tensor" and p.access != "in"}
    check_no_alias({n: tensor_info(n, t) for n, t in tensors.items()}, written)
    _cudamath.check_graph(f"kernel '{kernel.name}'", kernel.graph, getattr(kernel, "math", "fast"))  # torch's ops are the reference's
    returned = interpret(kernel, tensors, call.dims)
    return _result(returned + outs)


def export(
    ops: Any,
    directory: "str | os.PathLike[str]",
    *,
    arch: "int | str | None" = None,
    device: Any = None,
    overwrite: bool = False,
    buckets: Any = None,
    reuse: bool = False,
    verify: "bool | None" = None,
    trace: "bool | None" = None,
    instrument: Any = None,
    lock: Any = None,
    line_info: "bool | None" = None,
) -> Any:
    """Build every binary of one or several kernels and externs and write them as a manifest directory.

    For each compile spec of each operator (one per bucket) the cubin is built for ``arch`` (default: the
    architecture of ``device``, or the current CUDA device when ``device`` is ``None``) and written to ``directory``
    together with ``manifest.json``, which is what ``tilefish.run(..., mode="replay", manifest=directory)`` loads,
    and what a C++ or Rust host reads. ``device`` accepts a CUDA ordinal (``int``), ``"cuda"``, ``"cuda:<n>"``, or
    a CUDA ``torch.device``, and is used for architecture discovery, library/CuTe pinning, and fusion verification
    (refused together with ``lock=``, since a locked export uses no GPU).

    An existing manifest in ``directory`` is merged, not replaced: its entries for other architectures and other
    kernels stay, and a new binary replaces the entry of the same stem and architecture. An existing entry that is a
    different binary (other machine code, declaration, source or options) is replaced only with ``overwrite=True``.

    No build reads Triton's disk cache; a binary comes from tilefish's own build cache when it has one for exactly this
    source, architecture, toolchain and options (verified on every read), and is compiled otherwise. The files of a
    hand-written kernel must be the ones the process imported (see :func:`tilefish.aot.build`). Files are written
    through temporary files and renamed, and a symbolic link where a file goes is refused.

    A graph exports its launch plan (``plan.json`` next to the manifest; returns the :class:`~tilefish._plan.Plan`); **several graphs** (or
    ``(graph, buckets)`` pairs) export a *plan set*: one manifest for all of them, each binary built once whichever plans launch it,
    ``<graph>.plan.json`` per graph and ``plans.json``, the index whose digest pins every plan (returns the :class:`~tilefish._plan.PlanSet`; a replay
    takes ``plan=directory`` and ``pin=`` the plan's digest or the set's). A graph whose body has arithmetic (fused regions, :mod:`tilefish._fusion`)
    has every region of more than one op run against its ops one by one on this device, at every bucket, before anything is written, and a
    difference refuses the export; ``verify=False`` skips that (``None``: the graph's ``tilefish.fusion(verify=...)``, ``True`` by default). Such a
    graph also gets ``<graph>.fusion.json``, its fusion report.

    A library op with an ``impl`` (a cuBLASLt GEMM) is pinned for the device (``arch`` must be its architecture) and gets an entry in the manifest's
    ``library`` section; a prebuilt PTX is assembled by ``ptxas`` and a cubin is taken as it is (:mod:`tilefish._binary`).

    ``trace=True`` (or ``TILEFISH_TRACE=1`` in the environment, when ``trace`` is ``None``) also writes ``trace/`` next to the manifest: every
    level of every binary it builds (the sources, the frontend's IR, TTIR, TTGIR, LLVM IR, PTX, SASS with its line table, and for a lowered kernel
    or a fused region what each line of its generated source was written for), with an index of its own (:mod:`tilefish._trace`), which
    ``tilefish-explain`` reads. It is outside the pinned artefact: the manifest, the plans and every digest are the same with or without it (a
    traced export compiles every Triton kernel instead of reading the build cache, which holds no IR).

    **Memory.** The export is one session of builds (:func:`tilefish._build.export_session`): Triton's frontend runs once per distinct kernel input, not
    once per bucket (the buckets of one ``by_bucket=`` configuration have one IR and one binary), the entries that have the same cubin share one copy of it
    until it is written, and a traced export keeps the stages of its builds in a temporary directory until it writes the trace. None of it changes a
    byte of what is written.

    ``instrument=True`` (or ``tilefish.instrument(capacity=..., ops=...)``) exports the **instrumented variant** (``docs/en/instrument.md``): every
    Triton, Gluon and ``@tilefish.kernel`` binary (of the operators ``ops`` names) records its ``tilefish.probe`` calls, ``@begin``, ``@calib`` and ``@end``
    into the probe buffer a host gives it, and its entry has ``instrument``. It has binaries, a manifest digest and plan digests of its own; a host
    refuses it unless asked to load it (``probes=``, ``instrumented=True``), and it is never merged into a directory of the production export.

    ``lock=`` (the path of a lock file, :func:`write_lock`) is a **locked export** (``docs/en/guide/locked-export.md``): it needs no GPU and runs nothing
    on one, with or without one. Every binary is built for the lock's architecture (Triton compiles ahead of time, ptxas assembles), every fact an
    export learns from a device (each library entry's pin, its verification and its canary, the cuBLASLt and cuDNN versions, the SM count, the
    verification of the fused regions) is taken from the lock, no heuristic is asked, and the files are what an export on that device with those pins
    writes, byte for byte: each binary is held to the lock's sha256 before anything is written, and every file of ``directory`` (but ``trace/``) to it
    afterwards. Whatever differs (another compiler recipe, Triton or ptxas, an ``arch=`` that is not the lock's, a library operation or a fused region the lock
    has no record of, a file of other bytes) raises :class:`~tilefish.errors.TilefishLockError` naming the first difference and what to do: most often,
    re-lock on a GPU. A CuTe DSL kernel is compiled on a GPU, and a locked export refuses it.

    Returns the loaded and verified :class:`~tilefish.aot.Manifest` (``.pinned``: it is what ``hosts.rust.emit`` takes): ``.directory``, ``.path`` and ``.digest``, the
    digest of the whole manifest, which is what to record (in a build log, a lock file) and pass back as
    ``run(..., mode="replay", manifest=directory, pin=digest)`` to refuse a directory that was changed after the export.
    The digest is the one of the manifest that was written from the builds in memory; the directory is read back and
    must have the same digest, or this raises :class:`~tilefish.errors.TilefishManifestError`.
    """
    from . import _lock

    locked = None if lock is None else _lock.lock_arg(lock)
    with export_session():
        return _export(
            ops,
            directory,
            arch=arch,
            device=device,
            overwrite=overwrite,
            buckets=buckets,
            reuse=reuse,
            verify=verify,
            trace=trace,
            instrument=instrument,
            lock=locked,
            line_info=line_info,
        )


def write_lock(directory: "str | os.PathLike[str]", path: "str | os.PathLike[str]") -> "dict[str, Any]":
    """Write the **lock** of an export directory to ``path`` (``docs/en/guide/locked-export.md``): every fact the export learnt from its device (each
    library entry's pin, with its verification and its canary, the cuBLASLt and cuDNN versions, the architecture and the SM count, the verification
    of each graph's fused regions), the Triton and ptxas versions of its binaries, the digests to pin (the manifest's, each plan's, the set's), and the
    sha256 of every file. Run it on the directory an export on a GPU of the target device wrote (into an empty directory), once per device, whenever an
    implementation changes; commit the lock, and export with ``export(..., lock=path)`` on a machine without a GPU. The file is canonical JSON (a
    re-lock that changes nothing changes no byte). It reads files only. Returns the lock document. Raises :class:`~tilefish.errors.TilefishLockError`
    for a directory that is not one export of one architecture (a CuTe DSL kernel, files an export does not write, fused regions it did not verify)."""
    from . import _lock

    return _lock.write_lock(directory, path)


def _export(
    ops: Any,
    directory: "str | os.PathLike[str]",
    *,
    arch: "int | str | None",
    overwrite: bool,
    buckets: Any,
    reuse: bool,
    verify: "bool | None",
    trace: "bool | None",
    instrument: Any,
    lock: Any = None,
    device: Any = None,
    line_info: "bool | None" = None,
) -> Any:
    """:func:`export`, inside its session (``lock``: a :class:`tilefish._lock.Lock`, a locked export)."""
    from . import _lock, _source

    if lock is not None and device is not None:
        raise TilefishRuntimeError("device= cannot be combined with lock=: a locked export uses no GPU")
    _source.resolve_line_info(line_info)
    items = list(ops) if isinstance(ops, (list, tuple)) else [ops]
    is_graph = [
        (isinstance(o, GraphOp) and not isinstance(o, KernelOp))
        or (isinstance(o, tuple) and len(o) == 2 and isinstance(o[0], GraphOp) and not isinstance(o[0], KernelOp))
        for o in items
    ]
    from . import _trace

    traced = _trace.wanted(trace)
    cfg = _probe.config(instrument)
    if any(is_graph):
        if not all(is_graph):
            raise TilefishRuntimeError("export takes graphs, or kernels and externs, not both (a manifest of a plan holds the binaries of its plans); export them separately")
        if len(items) > 1:  # a plan set: one manifest for every plan (docs/en/plan-schema-1.md, section 15)
            from ._planrun import export_graphs

            return export_graphs(
                items,
                directory,
                arch=arch,
                device=device,
                overwrite=overwrite,
                buckets=buckets,
                reuse=reuse,
                verify=verify,
                trace=traced,
                instrument=cfg,
                lock=lock,
                line_info=line_info,
            )
        from ._planrun import export_graph

        graph, own = items[0] if isinstance(items[0], tuple) else (items[0], buckets)
        return export_graph(
            graph,
            directory,
            arch=arch,
            device=device,
            overwrite=overwrite,
            buckets=own,
            reuse=reuse,
            verify=verify,
            trace=traced,
            instrument=cfg,
            lock=lock,
            line_info=line_info,
        )
    if verify is not None:
        raise TilefishRuntimeError("verify= is for exporting a graph (it checks the graph's fused regions); kernels and externs have none")
    if buckets is not None or reuse:
        raise TilefishRuntimeError("buckets= and reuse= are for exporting a graph (they shape its launch plan); kernels and externs are built for the buckets of their own dimensions")
    if lock is not None:  # a locked export: the lock's architecture, and no device
        cap = _lock.target(lock, arch)
        dev_index = None
    elif arch is None:
        torch = _torch()
        dev_index = _resolve_cuda_device_index(device, torch)
        cap = _capability(torch, torch.cuda.current_device() if dev_index is None else dev_index)
    else:
        from ._build import parse_arch

        dev_index = _resolve_export_device(device)
        cap = parse_arch(arch)
    built: "list[BuiltKernel]" = []
    pinned_library: "list[Any]" = []
    traces: "list[Any]" = []
    chosen: "list[Any]" = []  # (the operator as declared, its lowering, a spec, its pin): what selection.json says of every entry
    for op in items:
        if isinstance(op, LibraryOp) and op.impl is not None:  # a pinned library operation (a cuBLASLt GEMM, a cuDNN convolution): an entry, no file
            from ._conv import build_conv, is_conv
            from ._library import build_library

            for lspec in library_specs_of(op):
                if lock is not None:  # what the export on the lock's device pinned, from the lock: no heuristic, no library
                    pinned_library.append(_lock.locked_library(lspec, lock, cap))
                else:
                    pinned_library.append(
                        build_conv(lspec, arch=cap, device_index=dev_index, canary=True)
                        if is_conv(op)
                        else build_library(lspec, arch=cap, device_index=dev_index, canary=True)
                    )
                chosen.append((op, None, lspec, pinned_library[-1]))
            continue
        target = _target(op).at(cap)  # an extern declared with by_arch=: the implementation of the target architecture
        extern = target.launch_extern()
        public = op.kernel if isinstance(op, LoweredKernel) else op
        for spec in target.compile_specs():
            chosen.append((public, target.lowered, spec, None))
            jit = None
            if extern.binary is not None and extern.binary.kind == "cute":  # compiled by the DSL, its launch captured on the device (of arch)
                from ._cute import build_cute

                if lock is not None:
                    _lock.refuse_cute(spec.stem, lock)
                built.append(build_cute(spec, extern.binary, arch=cap, device_index=dev_index))
            elif extern.binary is not None:
                from ._binary import build_binary

                built.append(build_binary(spec, extern.binary, arch=cap))
            else:
                jit = target.jit_function(spec)
                built.append(
                    build(
                        spec,
                        arch=cap,
                        fn=jit,
                        stages=traced,
                        instrument=cfg if cfg is not None and cfg.covers(spec.op) else None,
                        line_info=line_info,
                    )
                )
            if lock is not None:  # the lock's binary, before anything is written
                _lock.check_built(built[-1], lock)
            if traced:
                traces.append(_trace.item_of(built[-1], target, jit))
    from . import _selection

    selections = _selection.records(chosen, cap, _selection.config_for(lock))
    tilefish_version = lock.doc["tilefish"] if lock is not None else None
    path, written = write_manifest_doc(
        built,
        pathlib.Path(directory) / MANIFEST_NAME,
        cubins=True,
        merge=True,
        overwrite=overwrite,
        library=pinned_library,
        tilefish_version=tilefish_version,
    )
    loaded = Manifest.load(path, instrumented=True)  # (what this export wrote: the instrumented variant with instrument=, never merged with the other)
    expected = manifest_digest(written)
    if loaded.digest != expected:
        raise TilefishManifestError(
            f"the manifest in {str(path.parent)!r} has digest {loaded.digest} when it is read back, but the manifest that was "
            f"written has digest {expected}: the directory changed while it was being exported"
        )
    loaded.pinned = True  # its digest is the one of the manifest this process wrote from its own builds
    _selection.write(directory, cap, selections)
    if traced:
        _trace.write(directory, traces, loaded)
    if lock is not None:  # every file of the directory, the lock's
        _lock.verify_tree(directory, lock)
    return loaded


_HEX_DIGITS = frozenset("0123456789abcdef")


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and _HEX_DIGITS.issuperset(value)


def _run_graph(op: GraphOp, args: "tuple[Any, ...]", kwargs: "dict[str, Any]", mode: str, manifest: Any, pin: "str | None", trust_directory: bool) -> Any:
    """``run`` of a ``@tilefish.graph``: its launch plan (:mod:`tilefish._plan`), run by :mod:`tilefish._planrun`. ``plan=``, ``outputs=`` and ``taps=`` are the
    three keywords that are not arguments of the graph (a graph with a parameter of those names takes it positionally)."""
    plan = kwargs.pop("plan", None)
    outputs = kwargs.pop("outputs", None)
    taps = kwargs.pop("taps", None)
    probes = _probes_of(kwargs.pop("probes", None))
    if manifest is not None:
        raise TilefishRuntimeError("manifest= is for a kernel or an extern; a graph replays plan=<directory> (written by tilefish.runtime.export(graph, directory))")
    if mode != "replay" and (pin is not None or trust_directory):
        raise TilefishRuntimeError(f"pin= and trust_directory= are for mode='replay' (they vouch for a plan directory); mode {mode!r} runs no plan directory")
    if trust_directory is not True and trust_directory is not False:
        raise TilefishRuntimeError(f"trust_directory= is True or False, got {trust_directory!r}")
    if pin is not None and not _is_hex64(pin):
        raise TilefishRuntimeError(f"pin= is the 64 lowercase hex digits of a plan digest, got {pin!r}")
    from ._planrun import run_graph

    return run_graph(op, args, kwargs, mode=mode, plan=plan, pin=pin, trust_directory=trust_directory, outputs=outputs, taps=taps, probes=probes)


def _probes_of(value: Any) -> Any:
    """``probes=`` of a run: ``None`` or a :class:`tilefish.Probes`."""
    if value is None:
        return None
    from ._probes import Probes

    if not isinstance(value, Probes):
        raise TilefishRuntimeError(f"probes= takes a tilefish.Probes() that collects the records of the instrumented binaries the run launches, got {value!r}")
    return value


def capture(
    op: GraphOp,
    /,
    *externals: Any,
    mode: str = "jit",
    plan: Any = None,
    pin: "str | None" = None,
    trust_directory: bool = False,
    devscalars: Any = None,
    outputs: Any = None,
    stream: Any = None,
    taps: Any = None,
    probes: Any = None,
    lazy: bool = False,
) -> Any:
    """Capture the launch plan of a ``@tilefish.graph`` in a CUDA graph of its own: a :class:`~tilefish._planrun.CapturedPlan`, whose ``replay(stream=None)``
    is ordered with every other run and replay of the plan, from any thread and on any stream (it takes the arena's lock and waits for and records the arena's
    order event around the launch of the graph), and whose ``set_devscalar(name, value)`` changes a device scalar for the next replays.

    ``externals`` are the graph's arguments in the order of its signature without its ``DevScalar`` parameters, whose values ``devscalars={name: value}``
    gives; ``outputs=`` the tensors the returned values are written into (allocated before the capture by default: ``CapturedPlan.outputs``). ``mode``,
    ``plan``, ``pin`` and ``trust_directory`` choose the plan as for :func:`run`. The ``CapturedPlan`` keeps the externals and the arena alive. See
    :func:`tilefish._planrun.capture` and ``docs/en/plan-schema-1.md``, section 10. ``probes=`` (a :class:`tilefish.Probes`) captures the instrumented
    variant, whose steps record into a probe region the graph holds the address of: ``CapturedPlan.collect()`` reads a replay's records
    (``docs/en/instrument.md``). ``lazy=True`` validates inputs and allocates outputs upfront while deferring CUDA graph capture until the first
    :meth:`~tilefish._planrun.CapturedPlan.replay`."""
    if not isinstance(op, GraphOp) or isinstance(op, KernelOp):
        raise TilefishRuntimeError(f"tilefish.capture takes a @tilefish.graph, got {op!r}")
    probes = _probes_of(probes)
    if pin is not None and not (isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin)):
        raise TilefishRuntimeError(f"pin= is the 64 lowercase hex digits of a plan digest, got {pin!r}")
    from ._planrun import capture as _capture

    return _capture(
        op, externals, mode=mode, plan=plan, pin=pin, trust_directory=trust_directory, devscalars=devscalars, outputs=outputs, stream=stream, taps=taps,
        probes=probes, lazy=lazy,
    )


def bind_weights(op: GraphOp, weights: Any, **options: Any) -> Any:
    """Bind the weights of a graph whose plan declares its roles (``@tilefish.graph(inputs=..., weights=...)``) once:
    ``w = bind_weights(graph, {"w1": t1, ...}, mode="replay", plan="build/", pin=p.digest)``, then ``w.run(x, n)`` and ``w.capture(x, devscalars=...)``
    take only the other arguments. See :func:`tilefish._planrun.bind_weights`."""
    from ._planrun import bind_weights as _bind_weights

    return _bind_weights(op, weights, **options)


_MAX_EXT_STREAM_CACHE = 64


def _stream_triple(stream_obj: Any) -> "tuple[int, int, int] | None":
    sid = getattr(stream_obj, "stream_id", None)
    didx = getattr(stream_obj, "device_index", None)
    dtype = getattr(stream_obj, "device_type", None)
    if type(sid) is int and type(didx) is int and type(dtype) is int:
        return (sid, didx, dtype)
    return None


class OpRunner:
    """Prepared, reusable single-operator replay handle returned by :func:`prepare_op`.

    Verification (manifest pin, cubin hashes, source/IR digest, launch config, and module loading)
    happens once in :func:`prepare_op`. Each call dispatches directly to the verified Rust
    ``NativeKernel`` on the target CUDA device while still enforcing every runtime precondition
    (dtypes, shapes, buckets, alignment, contiguity, storage bounds, aliasing, device, and grid
    limits) before launch.

    A runner freezes the verified manifest/cubins, target device, selected buckets, and active
    :func:`sm_partition` observed at :func:`prepare_op` time (no hot-reload; re-call
    :func:`prepare_op` after re-exporting or inside another :func:`sm_partition` scope).
    """

    def __init__(
        self,
        *,
        target: _Target,
        extern: ExternOp,
        manifest_digest: str,
        arch: str,
        device_index: int,
        torch_mod: Any,
        entries: "list[tuple[CompileSpec, BuiltKernel, Any]]",
        sm_partition: "int | None" = None,
        cuda_mod: Any = None,
    ) -> None:
        self._target = target
        self._extern = extern
        self._name = target.name
        self._manifest_digest = manifest_digest
        self._arch = arch
        self._device_index = device_index
        self._sm_partition = sm_partition
        if cuda_mod is None:
            from . import _cuda as cuda_mod
        self._cuda_mod = cuda_mod
        self._torch = torch_mod
        self._torch_device = torch_mod.device("cuda", device_index)
        torch_c = getattr(torch_mod, "_C", None)
        self._get_raw_stream = getattr(torch_c, "_cuda_getCurrentRawStream", None)
        self._get_cur_stream = getattr(torch_c, "_cuda_getCurrentStream", None)
        self._set_stream = getattr(torch_c, "_cuda_setStream", None)
        self._get_cur_device = getattr(torch_c, "_cuda_getDevice", None)
        self._can_fast_switch = (
            self._get_cur_stream is not None and self._set_stream is not None and self._get_cur_device is not None
        )
        dev_count_fn = getattr(getattr(torch_mod, "cuda", None), "device_count", None)
        self._single_device = bool(dev_count_fn is not None and int(dev_count_fn()) == 1 and device_index == 0)
        self._stream_cls = getattr(getattr(torch_mod, "cuda", None), "Stream", None)
        self._default_stream_entry: "tuple[int, Any, tuple[int, int, int] | None] | None" = None
        self._ext_streams: "dict[int, tuple[int, Any, tuple[int, int, int] | None]]" = {}
        self._ext_stream_stamp: "dict[int, int]" = {}
        self._ext_stream_seq = 0
        self._ext_stream_mru: "tuple[int, Any, tuple[int, int, int] | None] | None" = None
        self._ext_stream_lock = threading.Lock()
        self._entries = tuple(entries)
        self._specs = tuple(spec for spec, _, _ in entries)
        self._buckets = tuple(dict(spec.buckets) for spec, _, _ in entries)

        names = _extern_names(target, extern)
        self._names = names
        self._public_of = {v: k for k, v in names.items()}
        self._call_signature = target.public.call_signature
        self._public_sig = target.public
        self._extern_sig = extern.signature
        self._has_by_arch = extern is not target.launch_extern() or target.public is not extern.signature

        self._input_tensor_params = tuple(p for p in target.public.params if p.kind == "tensor" and p.access != "out")
        self._n_in = len(self._input_tensor_params)
        self._input_extern_names = tuple(names[p.name] for p in self._input_tensor_params)
        input_idx_by_extern = {ext_name: i for i, ext_name in enumerate(self._input_extern_names)}

        self._result_names = tuple(_result_names(target, extern))
        self._n_out = len(self._result_names)
        result_idx_by_extern = {rname: i for i, rname in enumerate(self._result_names)}

        first_spec, _, first_nk = entries[0]
        given_extern_names = tuple(a.name for a in first_spec.args if a.kind == "given")
        self._given_params = tuple((self._public_of.get(ext, ext), ext) for ext in given_extern_names)
        given_pub_set = {pub for pub, _ in self._given_params}

        callable_params = tuple(p for p in target.public.params if p.is_callable_arg)
        self._fast_pos_inputs = (
            not self._given_params
            and all(not p.keyword_only for p in self._input_tensor_params)
            and [p.name for p in callable_params[: self._n_in]] == [p.name for p in self._input_tensor_params]
        )

        # Output allocation metadata for `outputs=None`.
        ext_param_by_name = {p.name: p for p in extern.signature.params}
        self._out_params = tuple(ext_param_by_name[rname] for rname in self._result_names)
        out_dtypes: list[Any] = []
        for p in self._out_params:
            assert p.type is not None
            if not isinstance(p.type.dtype, BlockScaled) and p.type.dtype.name in TORCH_DTYPE_NAMES:
                out_dtypes.append(getattr(torch_mod, TORCH_DTYPE_NAMES[p.type.dtype.name].split(".")[1]))
            else:
                out_dtypes.append(None)
        self._out_dtypes = tuple(out_dtypes)
        self._alloc_cache: "dict[tuple[tuple[int, ...], ...], tuple[tuple[tuple[int, ...], Any], ...]]" = {}

        # Map each kernel's expected `tensor_names` slots onto `(source, idx)` where source: 0=in, 1=out, 2=scratch.
        slot_plans: list[tuple[tuple[int, int], ...]] = []
        has_scratch = False
        for _, _, nk in entries:
            plan: list[tuple[int, int]] = []
            for sname in nk.tensor_names:
                if sname == "global_scratch":
                    has_scratch = True
                    plan.append((2, -1))
                elif sname in input_idx_by_extern:
                    plan.append((0, input_idx_by_extern[sname]))
                elif sname in result_idx_by_extern:
                    plan.append((1, result_idx_by_extern[sname]))
                else:
                    raise TilefishRuntimeError(f"prepare_op: unexpected kernel tensor parameter {sname!r} in '{target.name}'")
            slot_plans.append(tuple(plan))
        self._has_scratch = has_scratch
        uniform_slots = len(set(slot_plans)) == 1
        self._uniform_slot_plan: "tuple[tuple[int, int], ...] | None" = slot_plans[0] if uniform_slots else None
        self._slot_plan_by_nk: "dict[int, tuple[tuple[int, int], ...]]" = {id(nk): sp for (_, _, nk), sp in zip(entries, slot_plans)}
        self._entry_by_nk: "dict[int, tuple[CompileSpec, BuiltKernel, Any]]" = {id(nk): ent for ent in entries for nk in (ent[2],)}
        expected_concat = tuple((0, i) for i in range(self._n_in)) + tuple((1, j) for j in range(self._n_out))
        self._direct_concat = uniform_slots and not has_scratch and slot_plans[0] == expected_concat

        # O(1) bucket dispatch table.
        self._single_nk: Any = first_nk if len(entries) == 1 else None
        self._single_entry: "tuple[CompileSpec, BuiltKernel, Any] | None" = entries[0] if len(entries) == 1 else None
        self._single_bucket_extractor: "tuple[int, int, int, int] | None" = None
        self._bucket_extractors: "tuple[tuple[int, int, int, int], ...] | None" = None
        self._bucket_nk_map: "dict[Any, Any]" = {}
        self._bucket_entry_map: "dict[Any, tuple[CompileSpec, BuiltKernel, Any]]" = {}
        if len(entries) > 1:
            dim_names = tuple(sorted(first_spec.buckets.keys()))
            extractors: list[tuple[int, int, int, int]] = []
            all_direct = True
            for dname in dim_names:
                found = self._find_dim_extractor(dname)
                if found is None:
                    all_direct = False
                    break
                extractors.append(found)
            if all_direct and extractors:
                if len(extractors) == 1:
                    self._single_bucket_extractor = extractors[0]
                    dname = dim_names[0]
                    for ent in entries:
                        k = int(ent[0].buckets[dname])
                        self._bucket_nk_map[k] = ent[2]
                        self._bucket_entry_map[k] = ent
                else:
                    self._bucket_extractors = tuple(extractors)
                    for ent in entries:
                        k = tuple(int(ent[0].buckets[d]) for d in dim_names)
                        self._bucket_nk_map[k] = ent[2]
                        self._bucket_entry_map[k] = ent

        # Keep non-given compiled-in const names for slow-path validation.
        self._non_given_const_names = frozenset(p.name for p in target.public.params if p.kind == "const" and p.name not in given_pub_set)

    def _find_dim_extractor(self, dim_name: str) -> "tuple[int, int, int, int] | None":
        """Locate ``(source, idx, axis, scale)`` for a bucketed dimension directly on an input or output tensor."""
        ext_by_name = {p.name: p for p in self._extern_sig.params}
        for src, names_seq in ((0, self._input_extern_names), (1, self._result_names)):
            for idx, ext_name in enumerate(names_seq):
                p = ext_by_name.get(ext_name)
                if p is None or p.type is None:
                    continue
                for axis, expr in enumerate(p.type.shape):
                    if isinstance(expr, Dim) and expr.name == dim_name:
                        scale = 1
                        if isinstance(p.type.dtype, BlockScaled) and p.type.dtype.elem.elems_per_byte > 1:
                            if p.type.dtype.normalized_axis(len(p.type.shape)) == axis:
                                scale = int(p.type.dtype.elem.elems_per_byte)
                        return (src, idx, axis, scale)
        return None

    @property
    def op(self) -> str:
        """The name of the prepared operator."""
        return self._name

    @property
    def manifest_digest(self) -> str:
        """The verified digest of the manifest this runner loaded from."""
        return self._manifest_digest

    @property
    def arch(self) -> str:
        """The target CUDA architecture (for example ``'sm_120'``)."""
        return self._arch

    @property
    def device(self) -> int:
        """The CUDA device ordinal this runner is bound to."""
        return self._device_index

    @property
    def buckets(self) -> "tuple[dict[str, int], ...]":
        """The bucket combinations loaded into this runner."""
        return tuple(dict(b) for b in self._buckets)

    @property
    def sm_partition(self) -> "int | None":
        """The :func:`sm_partition` active when this runner was prepared (``None`` for the whole device)."""
        return self._sm_partition

    def __repr__(self) -> str:
        part = "" if self._sm_partition is None else f" sm_partition={self._sm_partition}"
        return f"<OpRunner {self._name!r} arch={self._arch} device={self._device_index} buckets={len(self._entries)}{part}>"

    def _get_stream_entry(self, stream_ptr: int) -> "tuple[int, Any, tuple[int, int, int] | None]":
        if stream_ptr == 0:
            entry = self._default_stream_entry
            if entry is None:
                obj = self._torch.cuda.default_stream(self._device_index)
                entry = (0, obj, _stream_triple(obj))
                self._default_stream_entry = entry
            return entry
        mru = self._ext_stream_mru
        if mru is not None and mru[0] == stream_ptr:
            return mru
        existing = self._ext_streams.get(stream_ptr)
        if existing is not None:
            seq = self._ext_stream_seq + 1
            self._ext_stream_seq = seq
            self._ext_stream_stamp[stream_ptr] = seq
            self._ext_stream_mru = existing
            return existing
        # Non-owning ExternalStream wraps only (device, handle) with no mutable state or stream lifetime ownership.
        obj = self._torch.cuda.ExternalStream(stream_ptr, device=self._torch_device)
        entry = (stream_ptr, obj, _stream_triple(obj))
        with self._ext_stream_lock:
            existing = self._ext_streams.get(stream_ptr)
            if existing is not None:
                seq = self._ext_stream_seq + 1
                self._ext_stream_seq = seq
                self._ext_stream_stamp[stream_ptr] = seq
                self._ext_stream_mru = existing
                return existing
            while len(self._ext_streams) >= _MAX_EXT_STREAM_CACHE:
                victim = min(self._ext_streams, key=lambda k: self._ext_stream_stamp.get(k, 0))
                self._ext_streams.pop(victim, None)
                self._ext_stream_stamp.pop(victim, None)
            if len(self._ext_stream_stamp) > _MAX_EXT_STREAM_CACHE:
                for ghost in list(self._ext_stream_stamp):
                    if ghost not in self._ext_streams:
                        self._ext_stream_stamp.pop(ghost, None)
            self._ext_streams[stream_ptr] = entry
            seq = self._ext_stream_seq + 1
            self._ext_stream_seq = seq
            self._ext_stream_stamp[stream_ptr] = seq
            self._ext_stream_mru = entry
        return entry

    def _resolve_stream(self, stream: Any) -> "tuple[int, Any]":
        if isinstance(stream, int) and not isinstance(stream, bool):
            if stream < 0:
                raise TilefishRuntimeError(f"stream= raw stream handle must be non-negative, got {stream!r}")
            return stream, None
        if hasattr(stream, "cuda_stream"):
            sdev = getattr(stream, "device", None)
            if sdev is not None:
                sidx = getattr(sdev, "index", None)
                if sidx is not None and int(sidx) != self._device_index:
                    raise TilefishRuntimeError(
                        f"stream= belongs to CUDA device {sidx}, but this OpRunner is bound to device {self._device_index}"
                    )
            stream_ptr = int(stream.cuda_stream)
            if stream_ptr < 0:
                raise TilefishRuntimeError(f"stream= raw stream handle must be non-negative, got {stream!r}")
            stream_obj = stream if (self._stream_cls is not None and isinstance(stream, self._stream_cls)) else None
            return stream_ptr, stream_obj
        raise TilefishRuntimeError(f"stream= must be a CUDA stream or raw stream handle, got {stream!r}")

    def _alloc_outputs_on_stream(
        self,
        in_tensors: "tuple[Any, ...]",
        stream_ptr: int,
        target_stream: Any,
    ) -> "tuple[Any, ...]":
        if self._get_raw_stream is None and stream_ptr == int(self._torch.cuda.current_stream(self._device_index).cuda_stream):
            return self._alloc_outputs(in_tensors)
        if target_stream is not None:
            stream_obj = target_stream
            triple = _stream_triple(target_stream) if self._can_fast_switch else None
        else:
            if stream_ptr == 0:
                entry = self._default_stream_entry
                if entry is None:
                    entry = self._get_stream_entry(0)
            else:
                mru = self._ext_stream_mru
                if mru is not None and mru[0] == stream_ptr:
                    entry = mru
                else:
                    entry = self._ext_streams.get(stream_ptr)
                    if entry is not None:
                        seq = self._ext_stream_seq + 1
                        self._ext_stream_seq = seq
                        self._ext_stream_stamp[stream_ptr] = seq
                        self._ext_stream_mru = entry
                    else:
                        entry = self._get_stream_entry(stream_ptr)
            _, stream_obj, triple = entry
        if triple is not None and self._can_fast_switch and (self._single_device or self._get_cur_device() == self._device_index):
            set_stream = self._set_stream
            prev = self._get_cur_stream(self._device_index)
            set_stream(triple[0], triple[1], triple[2])
            try:
                return self._alloc_outputs(in_tensors)
            finally:
                set_stream(prev[0], prev[1], prev[2])
        with self._torch.cuda.stream(stream_obj):
            return self._alloc_outputs(in_tensors)

    def _bind_args(self, args: "tuple[Any, ...]", kwargs: "dict[str, Any]") -> "tuple[tuple[Any, ...], dict[str, int] | None, dict[str, Any]]":
        try:
            bound = self._call_signature.bind(*args, **kwargs)
        except TypeError as e:
            raise TilefishTypeError(f"{self._name}: {e}; signature {self._public_sig}") from None
        explicit = set(bound.arguments)
        bound.apply_defaults()
        in_tensors = tuple(bound.arguments[p.name] for p in self._input_tensor_params)
        explicit_consts = {name: bound.arguments[name] for name in explicit if name in self._non_given_const_names}
        if not self._given_params:
            return in_tensors, None, explicit_consts
        raw_given = {ext_name: bound.arguments[pub_name] for pub_name, ext_name in self._given_params}
        given_dict = given_values(self._entries[0][0], raw_given)
        return in_tensors, given_dict, explicit_consts

    def _alloc_outputs(self, in_tensors: "tuple[Any, ...]") -> "tuple[Any, ...]":
        try:
            shape_key = tuple(tuple(t.shape) for t in in_tensors)
        except AttributeError:
            for p, t in zip(self._input_tensor_params, in_tensors):
                if not hasattr(t, "shape"):
                    raise TilefishTypeError(f"argument '{p.name}' must be a torch tensor, got {type(t).__name__} ({t!r})") from None
            raise
        cached = self._alloc_cache.get(shape_key)
        if cached is not None:
            torch = self._torch
            dev = self._torch_device
            return tuple(torch.empty(shape, dtype=dtype, device=dev) for shape, dtype in cached)
        infos = {ext_name: tensor_info(p.name, t) for p, ext_name, t in zip(self._input_tensor_params, self._input_extern_names, in_tensors)}
        dims = bind_infos(self._name, self._extern_sig, infos)
        check_dim_constraints(dims, buckets=False)
        specs: list[tuple[tuple[int, ...], Any]] = []
        outs: list[Any] = []
        torch = self._torch
        dev = self._torch_device
        for p, cached_dtype in zip(self._out_params, self._out_dtypes):
            assert p.type is not None
            shape: list[int] = []
            for d in p.type.shape:
                v = eval_dim(d, dims)
                if v is None:
                    raise TilefishRuntimeError(
                        f"cannot allocate Out parameter '{p.name}': dimension {d} is not determined by the arguments "
                        "(a dimension that only an Out parameter mentions is bound from the Out tensor: give it with outputs=)"
                    )
                shape.append(v)
            dtype = cached_dtype if cached_dtype is not None else getattr(torch, TORCH_DTYPE_NAMES[tf_dtype_name(p.type.dtype, f"Out parameter '{p.name}'")].split(".")[1])
            shape_tup = tuple(shape)
            specs.append((shape_tup, dtype))
            outs.append(torch.empty(shape_tup, dtype=dtype, device=dev))
        if len(self._alloc_cache) < 1024:
            self._alloc_cache[shape_key] = tuple(specs)
        return tuple(outs)

    def _assemble_tensors(
        self,
        in_tensors: "tuple[Any, ...]",
        out_tensors: "tuple[Any, ...]",
        nk: Any,
        target_stream: Any = None,
        stream_ptr: "int | None" = None,
    ) -> "tuple[Any, ...]":
        if self._direct_concat:
            return (*in_tensors, *out_tensors)
        slot_plan = self._uniform_slot_plan if self._uniform_slot_plan is not None else self._slot_plan_by_nk[id(nk)]
        if not self._has_scratch:
            return tuple(in_tensors[idx] if src == 0 else out_tensors[idx] for src, idx in slot_plan)
        from . import _native_runtime

        spec, built, _ = self._entry_by_nk[id(nk)]
        by_name = {**dict(zip(self._input_extern_names, in_tensors)), **dict(zip(self._result_names, out_tensors))}
        infos = {k: tensor_info(k, v) for k, v in by_name.items()}
        dims = bind_infos(self._name, self._extern_sig, {k: infos[k] for k in self._input_extern_names})
        dims = bind_outputs(self._name, self._extern_sig, {k: infos[k] for k in self._result_names}, dims)
        grid = eval_grid(spec, _grid_of(self._extern, spec), dims)
        need = _native_runtime._scratch_bytes_for_kernel(self._torch, built, grid, self._device_index)
        launch_stream = target_stream
        if launch_stream is None and stream_ptr is not None:
            if stream_ptr == 0:
                entry = self._default_stream_entry
                if entry is None:
                    entry = self._get_stream_entry(0)
            else:
                mru = self._ext_stream_mru
                if mru is not None and mru[0] == stream_ptr:
                    entry = mru
                else:
                    entry = self._ext_streams.get(stream_ptr)
                    if entry is not None:
                        seq = self._ext_stream_seq + 1
                        self._ext_stream_seq = seq
                        self._ext_stream_stamp[stream_ptr] = seq
                        self._ext_stream_mru = entry
                    else:
                        entry = self._get_stream_entry(stream_ptr)
            launch_stream = entry[1]
        scratch = _native_runtime._workspace_tensor(
            self._torch, self._device_index, "kernel_scratch", need, launch_stream=launch_stream
        )
        return tuple(
            in_tensors[idx] if src == 0 else (out_tensors[idx] if src == 1 else scratch)
            for src, idx in slot_plan
        )

    def _select_entry_slow(self, in_tensors: "tuple[Any, ...]", out_tensors: "tuple[Any, ...]") -> "tuple[CompileSpec, BuiltKernel, Any]":
        in_infos = {ext_name: tensor_info(p.name, t) for p, ext_name, t in zip(self._input_tensor_params, self._input_extern_names, in_tensors)}
        out_infos = {rname: tensor_info(rname, t) for rname, t in zip(self._result_names, out_tensors)}
        dims = bind_infos(self._name, self._extern_sig, in_infos)
        dims = bind_outputs(self._name, self._extern_sig, out_infos, dims)
        check_dim_constraints(dims)
        spec = select_spec(self._name, self._specs, dims)
        for ent in self._entries:
            if ent[0] is spec:
                return ent
        raise TilefishPreconditionError(
            f"'{self._name}': bucket {spec.buckets} was not loaded into this OpRunner (loaded: {list(self._buckets)})",
            kind="bucket",
        )

    def _raise_bucket_miss(self, in_tensors: "tuple[Any, ...]", out_tensors: "tuple[Any, ...]", given_dict: "dict[str, int] | None") -> None:
        # Let the first bucket's native checker report non-bucket errors (wrong rank, dtype, device, non-tensor) first.
        first_nk = self._entries[0][2]
        tensors = self._assemble_tensors(in_tensors, out_tensors, first_nk)
        try:
            first_nk.check(tensors, given_dict)
        except TilefishPreconditionError as e:
            if e.kind != "bucket":
                raise
        # Raise the canonical bucket mismatch error.
        self._select_entry_slow(in_tensors, out_tensors)
        raise TilefishPreconditionError(
            f"'{self._name}': no prepared bucket matches the given tensor shapes (loaded: {list(self._buckets)})",
            kind="bucket",
        )

    def __call__(self, *args: Any, outputs: Any = None, stream: Any = None, **kwargs: Any) -> Any:
        """Launch the prepared kernel on ``stream`` (default: the current CUDA stream of the bound device).

        ``stream`` accepts ``None`` (current stream), a ``torch.cuda.Stream`` / ``ExternalStream``, any object
        with a ``.cuda_stream`` attribute, or a non-negative raw CUDA stream handle ``int``. Raw handles avoid
        constructing a stream wrapper when no output or scratch allocation needs one, and otherwise reuse a
        bounded per-runner LRU cache of non-owning ``ExternalStream`` handles keyed by stream handle on the bound
        device (a non-owning wrapper of a handle is the same for whichever stream the handle names). When
        ``outputs=None``, output tensors are allocated on ``stream`` so PyTorch's caching allocator tracks their lifetime
        on the launching stream. Shared workspace buffers are cached per device, per kind, and per stream; a stream torch
        did not make (a raw handle, an ``ExternalStream``) is told apart by its id (``cuStreamGetId``), not its handle,
        which the driver hands to a new stream as soon as the stream it named is destroyed, even with launches still
        queued on it (each ``(device, kind)`` keeps at most the 8 most recently used non-``0x2`` streams by LRU,
        bounding *allocated* workspace memory; evicted buffers return to PyTorch's caching allocator in
        ``memory_reserved()``, reclaimed under in-process memory pressure or via ``torch.cuda.empty_cache()`` —
        when multiple processes share a GPU, call ``empty_cache()`` or bound stream count; per-thread default
        stream ``0x2`` entries are tracked outside the 8-stream cap, not evicted by LRU, and only replaced on
        growth or released by ``clear_caches()``);
        concurrent multi-threaded use of the per-thread default stream ``0x2`` is unsafe (PyTorch's caching
        allocator treats every thread's ``0x2`` as one stream — use an explicit ``torch.cuda.Stream()`` per
        thread). While the launching stream is capturing a CUDA graph (``torch.cuda.graph`` /
        ``torch.cuda.CUDAGraph``), scratch bypasses the cache and is allocated directly from the graph's private
        pool, where it stays reserved for the graph while the graph lives. Graphs explicitly sharing one
        ``graph_pool_handle()`` must not be replayed concurrently; bypassing ``torch.cuda.CUDAGraph`` with raw
        ``cuStreamBeginCapture`` is not supported (scratch returns to the allocator right after launch enqueue,
        so replay writes into freed memory and silently produces wrong results). Cross-stream synchronization
        for caller-supplied inputs and ``outputs=`` (waiting for producers, keeping buffers alive or calling
        ``record_stream``, and waiting before consuming results on another stream) is the caller's responsibility.
        """
        cur_partition = self._cuda_mod.current_partition()
        if cur_partition != self._sm_partition:
            raise TilefishRuntimeError(
                f"OpRunner for '{self._name}' was prepared with sm_partition={self._sm_partition!r}, "
                f"but the current sm_partition is {cur_partition!r}: prepare a separate runner inside the target "
                "tilefish.runtime.sm_partition(...) scope"
            )

        if stream is None:
            if self._get_raw_stream is not None:
                stream_ptr = self._get_raw_stream(self._device_index)
            else:
                stream_ptr = int(self._torch.cuda.current_stream(self._device_index).cuda_stream)
            target_stream = None
            explicit_stream = False
        elif type(stream) is int:
            if stream < 0:
                raise TilefishRuntimeError(f"stream= raw stream handle must be non-negative, got {stream!r}")
            stream_ptr = stream
            target_stream = None
            explicit_stream = True
        else:
            stream_ptr, target_stream = self._resolve_stream(stream)
            explicit_stream = True

        explicit_consts: "dict[str, Any] | None" = None
        if self._fast_pos_inputs and not kwargs and len(args) == self._n_in:
            in_tensors = args
            given_dict = None
        else:
            in_tensors, given_dict, explicit_consts = self._bind_args(args, kwargs)

        if outputs is not None:
            n_out = self._n_out
            if n_out == 1:
                if isinstance(outputs, (tuple, list)):
                    if len(outputs) != 1:
                        raise TilefishRuntimeError(
                            f"outputs= gives {len(outputs)} tensor(s), but '{self._name}' has 1 result ({self._result_names[0]}): "
                            "give one tensor per result, in the order the call returns them"
                        )
                    out_tensors: "tuple[Any, ...]" = (outputs[0],)
                else:
                    out_tensors = (outputs,)
            elif n_out == 0:
                if isinstance(outputs, (tuple, list)) and len(outputs) == 0:
                    out_tensors = ()
                else:
                    n_given = len(outputs) if isinstance(outputs, (tuple, list)) else 1
                    raise TilefishRuntimeError(
                        f"outputs= gives {n_given} tensor(s), but '{self._name}' has 0 result(s) (none): "
                        "give one tensor per result, in the order the call returns them"
                    )
            else:
                if not isinstance(outputs, (tuple, list)) or len(outputs) != n_out:
                    n_given = len(outputs) if isinstance(outputs, (tuple, list)) else 1
                    raise TilefishRuntimeError(
                        f"outputs= gives {n_given} tensor(s), but '{self._name}' has {n_out} result(s) ({', '.join(self._result_names)}): "
                        "give one tensor per result, in the order the call returns them"
                    )
                out_tensors = tuple(outputs)
        elif self._n_out == 0:
            out_tensors = ()
        elif not explicit_stream:
            out_tensors = self._alloc_outputs(in_tensors)
        elif self._get_raw_stream is not None and stream_ptr == self._get_raw_stream(self._device_index):
            out_tensors = self._alloc_outputs(in_tensors)
        else:
            out_tensors = self._alloc_outputs_on_stream(in_tensors, stream_ptr, target_stream)

        # Select bucket NativeKernel.
        if self._single_nk is not None:
            nk = self._single_nk
        elif self._single_bucket_extractor is not None:
            src, idx, axis, scale = self._single_bucket_extractor
            t = in_tensors[idx] if src == 0 else out_tensors[idx]
            try:
                nk = self._bucket_nk_map.get(t.shape[axis] * scale)
            except (AttributeError, IndexError, TypeError):
                nk = None
            if nk is None:
                self._raise_bucket_miss(in_tensors, out_tensors, given_dict)
        elif self._bucket_extractors is not None:
            try:
                bkey = tuple(
                    (in_tensors[idx] if src == 0 else out_tensors[idx]).shape[axis] * scale
                    for src, idx, axis, scale in self._bucket_extractors
                )
                nk = self._bucket_nk_map.get(bkey)
            except (AttributeError, IndexError, TypeError):
                nk = None
            if nk is None:
                self._raise_bucket_miss(in_tensors, out_tensors, given_dict)
        else:
            nk = self._select_entry_slow(in_tensors, out_tensors)[2]

        if explicit_consts:
            if self._has_by_arch:
                _declared_consts(self._public_sig, explicit_consts)
            spec = self._entry_by_nk[id(nk)][0]
            check_consts(spec, {self._names.get(k, k): v for k, v in explicit_consts.items()})

        if self._direct_concat:
            tensors: "tuple[Any, ...]" = (*in_tensors, *out_tensors)
        else:
            tensors = self._assemble_tensors(
                in_tensors,
                out_tensors,
                nk,
                target_stream=target_stream,
                stream_ptr=stream_ptr if explicit_stream else None,
            )

        nk.launch(stream_ptr, tensors, given_dict)

        if self._n_out == 0:
            return None
        if self._n_out == 1:
            return out_tensors[0]
        return out_tensors


def prepare_op(
    op: Any,
    *,
    manifest: Any,
    pin: "str | None" = None,
    trust_directory: bool = False,
    device: Any = None,
    buckets: "Sequence[Mapping[str, int]] | None" = None,
) -> OpRunner:
    """Verify and load a single operator (``@tilefish.extern``, ``@tilefish.kernel``, or :class:`~tilefish.lower.LoweredKernel`)
    from a manifest once, returning a reusable callable :class:`OpRunner` for low-overhead eager and CUDA graph replay.

    All one-time checks happen here: trust anchor validation (``pin=`` — either ``Manifest.digest`` or, for an exported
    plan set directory containing ``plans.json``, ``PlanSet.digest``; ``manifest.json`` and all its cubins are fully
    verified first, and when ``pin=`` does not equal ``Manifest.digest`` directly, ``plans.json`` in the same directory
    must pass full validation with ``set_digest == pin`` and its recorded ``manifest_digest`` matching the verified
    manifest digest — or ``trust_directory=True``), manifest and cubin digest
    verification, Triton/Gluon/CuTe IR staleness checks (under :func:`tilefish._ir.frontend_scope` so the frontend runs once per
    distinct kernel configuration), launch config validation, and CUDA module loading. The returned runner freezes the verified
    manifest/cubins (no hot-reload; call ``prepare_op`` again after re-exporting), the target CUDA ``device``, the selected
    ``buckets``, and the active :func:`sm_partition` (calling the runner under a different ``sm_partition`` raises
    :class:`~tilefish.errors.TilefishRuntimeError`). Each call still enforces every runtime precondition (dtypes, shapes, buckets,
    alignment, contiguity, storage bounds, aliasing, device, and grid limits) in the Rust runtime before launching.
    """
    if isinstance(op, GraphOp) and not isinstance(op, KernelOp):
        raise TilefishRuntimeError("prepare_op takes a single @tilefish.extern or @tilefish.kernel; use tilefish.runtime.prepare for a @tilefish.graph")
    if isinstance(op, LibraryOp):
        raise TilefishRuntimeError("prepare_op takes a @tilefish.extern or @tilefish.kernel; library operators are prepared through a @tilefish.graph plan")
    target = _target(op)

    if manifest is None:
        raise TilefishRuntimeError(
            "prepare_op runs prebuilt cubins from a manifest directory: pass manifest=<directory> (write one with "
            "tilefish.runtime.export(op, directory) or tilefish.aot.write_manifest(built, path, cubins=True))"
        )
    if trust_directory is not True and trust_directory is not False:
        raise TilefishRuntimeError(f"trust_directory= is True or False, got {trust_directory!r}")
    if pin is not None and not _is_hex64(pin):
        raise TilefishRuntimeError(f"pin= is the 64 lowercase hex digits of a manifest or plan set digest, got {pin!r}")
    if pin is not None and trust_directory:
        raise TilefishRuntimeError(
            "pass either pin= (a manifest with another digest is refused) or trust_directory=True (whatever the directory "
            "holds is accepted), not both: one of them says which manifest to trust and the other that any will do"
        )
    if pin is None and not trust_directory:
        raise TilefishRuntimeError(
            "prepare_op needs a trust anchor: pass pin=<the manifest's digest> (Manifest.digest or PlanSet.digest, which export returns) "
            "or trust_directory=True to run whatever the directory holds"
        )

    loaded = _load_manifest(manifest, instrumented=False)
    actual_digest = _verify_manifest_pin(loaded, manifest, pin)

    torch = _torch()
    if hasattr(torch.cuda, "init"):
        torch.cuda.init()
    if device is None:
        device_index = int(torch.cuda.current_device())
    else:
        resolved = _resolve_cuda_device_index(device, torch)
        device_index = int(torch.cuda.current_device()) if resolved is None else resolved
    cap = _capability(torch, device_index)
    arch = f"sm_{cap}"
    target = target.at(cap)
    extern = target.launch_extern()
    all_specs = target.compile_specs()

    if buckets is None:
        selected_specs = list(all_specs)
    else:
        if isinstance(buckets, (str, bytes, Mapping)):
            raise TilefishRuntimeError(f"buckets= must be a sequence of bucket mappings (e.g. [{{'M': 8}}]), got {buckets!r}")
        requested = list(buckets)
        if not requested:
            raise TilefishRuntimeError("buckets= must not be empty")
        by_key = {tuple(sorted(s.buckets.items())): s for s in all_specs}
        selected_specs = []
        seen: set[tuple[tuple[str, int], ...]] = set()
        for b in requested:
            if not isinstance(b, Mapping):
                raise TilefishRuntimeError(f"each entry of buckets= must be a mapping, got {b!r}")
            bkey = tuple(sorted((str(k), int(v)) for k, v in b.items()))
            spec = by_key.get(bkey)
            if spec is None:
                raise TilefishRuntimeError(
                    f"prepare_op: unknown bucket {dict(b)!r} for '{target.name}' (declared: {[s.buckets for s in all_specs]})"
                )
            if bkey not in seen:
                seen.add(bkey)
                selected_specs.append(spec)

    from . import _cuda, _native_runtime

    sm_partition = _cuda.current_partition()
    entries: list[tuple[CompileSpec, BuiltKernel, Any]] = []
    pinned = pin is not None
    with _ir.frontend_scope():
        for spec in selected_specs:
            built = replay_built(target, spec, loaded, pinned, device_index)
            check_launch_config(built, spec)
            nk = _native_runtime.load_kernel(loaded, spec.op, spec.buckets, arch, device_index)
            entries.append((spec, built, nk))

    return OpRunner(
        target=target,
        extern=extern,
        manifest_digest=actual_digest,
        arch=arch,
        device_index=device_index,
        torch_mod=torch,
        entries=entries,
        sm_partition=sm_partition,
        cuda_mod=_cuda,
    )


def prepare(op: GraphOp, **options: Any) -> Any:
    """Do ahead of time what a run of a graph's plan does for itself the first time (allocate its arena, build or load every binary, create the cuBLASLt
    handle), none of which can happen while a CUDA graph is being captured, and return the reusable callable :class:`~tilefish._planrun.PlanRunner`.
    ``runner = prepare(graph, mode="jit" | "replay", plan=..., pin=..., device=..., buckets=..., ordering="event" | "stream", name=None)``, then call
    ``runner(*args, outputs=...)``. ``name=`` (optional non-empty string) gives the plan a separate named arena (same semantics as :func:`share_arena`,
    allowed for both ``ordering="event"`` and ``ordering="stream"``); see :func:`tilefish._planrun.prepare`."""
    from ._planrun import prepare as _prepare_plan

    return _prepare_plan(op, **options)


def warm_cudnn(device: Any = None) -> None:
    """Load cuDNN and create the cuDNN handle of ``device`` (default: the current device) now. ``cudnnCreate`` waits for **all** the work queued on the device,
    on every stream (measured with cuDNN 9.10.2 on a B300: one second of work queued on the NULL stream, on a blocking stream, on a non-blocking stream or on
    a torch stream each made it take one second), so the first pinned convolution prepared while other work runs stalls behind that work. Called at start-up,
    before any work is queued, it costs a few milliseconds; the handle is kept for the process, and every convolution (alone, in a plan, in any manifest)
    uses it, so none makes one again. A plan with convolutions creates it in :func:`prepare` too. (The first run of a cuDNN engine on the device, a replay's
    canary, may also wait for the device while CUDA loads its kernels lazily: prepare the convolutions at start-up too.)"""
    from . import _cudnn

    index = device if device is None or isinstance(device, int) else _device_index(_torch(), str(device))
    _cudnn.warm(index)


def run_step(op: GraphOp, step: int, buffers: Any, **options: Any) -> None:
    """Launch one step of a graph's plan, with the binary and the binding of its arguments the (verified) plan says, on the caller's tensors:
    ``run_step(graph, 3, {"t2": a, "w_o": w, "t3": o}, mode="replay", plan="build/", pin=p.digest, bucket=None)``. ``buffers`` gives a tensor for every
    buffer the step binds (by name; a returned value also as ``out<i>``; not the workspace, which is the plan's arena), each of the buffer's dtype and its
    shape at the bucket, contiguous; the step reads and writes them through the views the plan gives it. ``bucket`` is found from the shapes when one
    bucket fits them. A single-op replay under the plan's pin: see :func:`tilefish._planrun.run_step` and ``docs/en/plan-schema-1.md``, section 9."""
    from ._planrun import run_step as _run_step

    _run_step(op, step, buffers, **options)


def share_arena(graphs: Any, **options: Any) -> Any:
    """The plans of several graphs (the plans of a set) on **one arena** they share and run **one at a time**: a
    :class:`~tilefish._planrun.SharedArena`, ``s = share_arena([g1, g2, g3], mode="replay", plan="build/", pin=planset.digest, ordering="event")``,
    then ``s.run(g1, x)``, ``s.capture(g2, ...)``, ``s.bind_weights(g3, {...})``, ``s.run_step(...)``, ``s.prepare()``. The arena has the bytes of
    the largest arena of the plans, each plan's buffers at their own offsets in it, then the carried buffers the plans declare; with default
    ``ordering="event"`` every execution on it is ordered across streams and threads (one lock, one order event), while ``ordering="stream"`` opts
    into strict single-stream, single-thread FIFO ordering with zero external event nodes under ``torch.cuda.graph``. What a later plan reads is a
    returned value of an earlier one, or a carried buffer (``@tilefish.graph(carried=("h",))``), which the arena holds between executions.
    ``name=`` makes another arena of the same plans (one per stream: executions on two arenas run concurrently). See
    :func:`tilefish._planrun.share_arena` and ``docs/en/plan-schema-1.md``, sections 10, 15.1, and 15.2."""
    from ._planrun import share_arena as _share_arena

    return _share_arena(graphs, **options)


def replay_graph(graph: Any, stream: Any = None) -> None:
    """Replay a ``torch.cuda.CUDAGraph`` in which ``tilefish.run`` of plans was captured, ordered with every execution of those plans on any thread
    (under the lock of the arenas such graphs hold): ``replay_graph(g)`` instead of ``g.replay()`` where another thread may run the same plans. See
    :func:`tilefish._planrun.replay_graph` and ``docs/en/plan-schema-1.md``, section 10, item 7."""
    from ._planrun import replay_graph as _replay_graph

    _replay_graph(graph, stream)


def run(
    op: Any,
    /,
    *args: Any,
    mode: str = "jit",
    manifest: Any = None,
    pin: "str | None" = None,
    trust_directory: bool = False,
    **kwargs: Any,
) -> Any:
    """Run a kernel or an extern op on tensors, or a graph through its launch plan. See the module docstring for the three modes.

    ``op`` can be a ``@tilefish.graph``: ``jit`` runs its plan (``plan=tilefish.plan(graph, ...)`` or, by default, ``tilefish.plan(graph)``) with binaries built in
    memory, ``replay`` runs the plan of an exported directory (``plan=<directory>``, with ``pin=<the plan's digest>`` or ``trust_directory=True``: the plan
    pins its manifest, so it pins every binary), ``reference`` composes the references of its ops in torch. ``outputs=`` gives the tensors a plan writes its
    returned values into instead of allocating them (a list in order, or a mapping by name). ``taps={"t3": tensor, ("t5", 4): tensor}`` copies buffers of the
    plan into the caller's tensors right after a step (by default the last one that writes the buffer), to observe the intermediates of the very plan a
    product runs: the plan and its digest are unchanged (``Plan.shape_of`` gives a buffer's shape at a bucket). See :mod:`tilefish._plan` and
    ``docs/en/plan-schema-1.md``.

    ``op`` is a ``@tilefish.kernel`` (or its :class:`~tilefish.lower.LoweredKernel`) or an ``@tilefish.extern`` whose
    Triton function can be imported. ``mode`` is ``"jit"``, ``"replay"`` or ``"reference"``. ``manifest`` is the
    directory (or the :class:`~tilefish.aot.Manifest`) that ``"replay"`` loads its cubins from, and is required
    there and nowhere else.

    A replay needs a trust anchor, one of ``pin`` and ``trust_directory``, and refuses to run without. ``pin`` is the
    digest of the manifest (``Manifest.digest``, what ``export`` returns, kept somewhere you trust) or, for an exported
    plan set directory containing ``plans.json``, the plan set's digest (``PlanSet.digest``; ``manifest.json`` and all
    its cubins are fully verified first, and when ``pin`` does not match ``Manifest.digest`` directly, ``plans.json``
    in the same directory must pass full validation with ``set_digest == pin`` and its recorded ``manifest_digest``
    matching the verified manifest digest): a manifest with any
    other digest is refused, so the directory is trusted only as far as the digest you hold. ``trust_directory=True`` says
    that you trust whatever the directory holds, which is what whoever can write it makes it (the digests sit next to the
    files they describe); it is for a directory you wrote yourself a moment ago, and is not combined with ``pin``. For a
    hand-written kernel whose IR digest cannot be recomputed, only ``pin`` is the statement that you vouch for the
    manifest. ``outputs=`` gives the tensors the results are written into (one tensor, or one per result in the order the call
    returns them) instead of allocating them; each must have the dtype, the rank and the shape of its parameter and be contiguous,
    and it is what binds a dimension that only an ``Out`` parameter mentions (an extern that writes a ``[B]`` tensor and reads
    no tensor of ``B``), which a call cannot run without. ``mode``, ``manifest``, ``pin``, ``trust_directory`` and ``outputs`` are
    the only keywords that are not arguments of ``op`` (an operator with a parameter of one of those names takes it positionally), with
    ``probes=``: a :class:`tilefish.Probes` that collects the records of the instrumented binaries the run launches (``jit`` builds the
    instrumented variant; ``replay`` takes an instrumented export, which it refuses without it; ``docs/en/instrument.md``). Raises
    :class:`~tilefish.errors.TilefishPreconditionError` when an argument breaks a precondition of the binary,
    :class:`~tilefish.errors.TilefishManifestError` when the manifest is not what was built, not what the operator asks
    for, or not the pinned one, and :class:`~tilefish.errors.TilefishRuntimeError` when the call cannot run (a replay
    without a trust anchor, for one).
    """
    if mode not in MODES:
        raise TilefishRuntimeError(f"unknown mode {mode!r}: use one of {', '.join(MODES)}")
    if isinstance(op, GraphOp) and not isinstance(op, KernelOp):
        return _run_graph(op, args, kwargs, mode, manifest, pin, trust_directory)
    outputs = kwargs.pop("outputs", None)
    probes = _probes_of(kwargs.pop("probes", None))
    if mode == "replay" and manifest is None:
        raise TilefishRuntimeError(
            "replay runs prebuilt cubins from a manifest directory: pass manifest=<directory> (write one with "
            "tilefish.runtime.export(op, directory) or tilefish.aot.write_manifest(built, path, cubins=True))"
        )
    if mode != "replay" and manifest is not None:
        raise TilefishRuntimeError(f"manifest= is for mode='replay'; mode {mode!r} builds or interprets the kernel itself")
    if mode != "replay" and pin is not None:
        raise TilefishRuntimeError(f"pin= is for mode='replay' (it pins a manifest); mode {mode!r} has none")
    if trust_directory is not True and trust_directory is not False:
        raise TilefishRuntimeError(f"trust_directory= is True or False, got {trust_directory!r}")
    if mode != "replay" and trust_directory:
        raise TilefishRuntimeError(f"trust_directory= is for mode='replay'; mode {mode!r} runs no manifest to trust")
    if pin is not None and not _is_hex64(pin):
        raise TilefishRuntimeError(f"pin= is the 64 lowercase hex digits of a manifest or plan set digest, got {pin!r}")
    if mode == "replay":
        if pin is not None and trust_directory:
            raise TilefishRuntimeError(
                "pass either pin= (a manifest with another digest is refused) or trust_directory=True (whatever the directory "
                "holds is accepted), not both: one of them says which manifest to trust and the other that any will do"
            )
        if pin is None and not trust_directory:
            raise TilefishRuntimeError(
                "replay needs a trust anchor: the digests in a manifest directory sit next to the files they describe, so whoever "
                "can write the directory can make a replay run any binary. Pass pin=<the manifest's digest> (Manifest.digest, which "
                "export returns; keep it somewhere you trust), or trust_directory=True to run whatever the directory holds"
            )
    is_library = isinstance(op, LibraryOp) and op.impl is not None
    target = None if is_library else _target(op)
    if outputs is not None and (is_library or mode == "reference"):
        raise TilefishRuntimeError(
            "outputs= gives the tensors a kernel or an extern writes its results into, in jit and replay (and a graph's, in any mode); "
            + ("a library op allocates its result" if is_library else "reference mode allocates the results it computes")
        )
    if probes is not None and (is_library or mode == "reference"):
        raise TilefishRuntimeError("probes= records the probes of a kernel or an extern run in jit or replay (docs/en/instrument.md); " + ("a library op has none" if is_library else "reference mode runs no binary"))
    if mode == "reference" and not is_library:
        return _run_reference(target, args, kwargs)
    loaded = None
    if mode == "replay":
        loaded = _load_manifest(manifest) if probes is None else _load_manifest(manifest, instrumented=True)
        if probes is not None and not loaded.instrumented:
            raise TilefishManifestError(
                f"probes= replays an instrumented export (tilefish.runtime.export(..., instrument=True), docs/en/instrument.md), and the manifest in "
                f"{str(loaded.directory)!r} is a production one, whose binaries record nothing"
            )
        _verify_manifest_pin(loaded, manifest, pin)
    if is_library:
        return _run_library(op, args, kwargs, mode, loaded)
    assert target is not None
    prep = _prepare(target, args, kwargs, outputs)
    if mode == "jit":
        _run_jit(prep, probes)
    else:
        assert loaded is not None
        _run_replay(prep, loaded, pinned=pin is not None, probes=probes)
    return _result(prep.results)
