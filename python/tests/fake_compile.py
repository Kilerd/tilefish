"""A stand-in for Triton's frontend and compiler, enough for ``tilefish.aot.build`` to run without Triton (not collected).

``install(monkeypatch)`` puts a fake ``triton`` (and the submodules ``build`` and ``tilefish._ir`` import) in ``sys.modules`` and
returns the :class:`FakeCompiler` behind it. What it models is what the identity of a binary rests on:

* the **frontend** (``ASTSource.make_ir``) turns the kernel function *as the process holds it* into an IR text by running it on
  symbolic arguments, so every value the function reads, by any route (a module attribute, a closure, ``getattr``, a class
  attribute), is folded into the text, and comments, blank lines, the path of the file and the names of locals are not in it;
  ``str_nodebug()`` is that text. (A function that cannot run on symbols, a generated kernel that needs the real ``tl``, is
  represented by the dump of its syntax tree, which has the same two properties.)
* the **compiler** (``triton.compile``) calls the frontend, then makes a small ELF file whose code is a function of the IR text, the
  options and the architecture, and counts the calls. Its debug sections hold the name of the kernel's file as the frontend took it from
  ``triton.compiler.code_generator.get_jit_fn_file_line`` (what Triton's locations, and so a real cubin's ``.debug_line``, are made of).
* **Gluon's frontend** (``triton.experimental.gluon._runtime.GluonASTSource``): the IR of a Gluon kernel is its TTGIR, whose module carries
  ``ttg.num-warps`` and ``ttg.target`` (and the layouts, which here are whatever the function's body returns); Triton's own frontend cannot
  build a Gluon kernel (its layouts need ``ttg.num-warps``), and neither can it here. ``gluon.jit`` makes a ``FakeGluonJit``.

It is not Triton: it checks nothing a real compile checks. The real thing is checked on a GPU (``test_gpu_identity.py``).
"""

import ast
import hashlib
import sys
import textwrap
import threading
import time
import types
from collections import namedtuple

import fake_jit
import fake_triton
from elf_builder import arch_header, cubin_like

GPUTarget = namedtuple("GPUTarget", "backend arch warp_size")


class Sym:
    """A symbolic value: the operations on it build the expression that stands for the IR."""

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text

    def _bin(self, op, other, flip=False):
        a, b = (repr(other), self.text) if flip else (self.text, repr(other))
        return Sym(f"({a} {op} {b})")

    def __add__(self, o):
        return self._bin("+", o)

    def __radd__(self, o):
        return self._bin("+", o, True)

    def __sub__(self, o):
        return self._bin("-", o)

    def __rsub__(self, o):
        return self._bin("-", o, True)

    def __mul__(self, o):
        return self._bin("*", o)

    def __rmul__(self, o):
        return self._bin("*", o, True)

    def __truediv__(self, o):
        return self._bin("/", o)

    def __rtruediv__(self, o):
        return self._bin("/", o, True)


class FakeModule:
    def __init__(self, text, file_name="path/a.py"):
        self.text = text
        self.file_name = file_name  # the file the locations of the module name (not in str_nodebug(), as in Triton)

    def str_nodebug(self):
        return self.text

    def __str__(self):
        return "#loc = loc(fake)\n" + self.text


class ASTSource:
    language = "triton"

    def __init__(self, fn, signature, constexprs=None, attrs=None):
        self.fn, self.signature, self.attrs, self.constants = fn, signature, attrs, {}

    def parse_options(self):
        return {}

    def make_ir(self, target, options, codegen_fns, module_map, context):
        if self.fn.is_gluon() and self.language != "gluon":  # Triton's frontend on a Gluon kernel, as Triton 3.5.1 fails it
            raise RuntimeError("error encountered during parsing: Could not determine the number of warps per CTA (no ttg.num-warps)")
        names = list(self.fn.arg_names)
        constants = {index[0]: value for index, value in self.constants.items()}
        args = [constants[i] if i in constants else Sym(names[i]) for i in range(len(names))]
        try:
            body = repr(self.fn(*args))
        except Exception:  # noqa: BLE001 - a function that needs the real tl: its syntax tree is what is compiled
            body = ast.dump(ast.parse(textwrap.dedent("".join(self.fn.raw_src))))
        types_ = ",".join(f"{self.signature.get(n, '?')}" for n in names)
        file_name, _ = sys.modules["triton.compiler.code_generator"].get_jit_fn_file_line(self.fn)  # looked up at the call, as Triton's ast_to_ttir does
        return FakeModule(f"module {{ func @{self.fn.__name__}({types_}) attrs={sorted(map(str, (self.attrs or {}).items()))} {{ {body} }} }}", file_name)


class GluonSourceMixin:
    """Gluon's frontend: the module of a Gluon kernel is TTGIR, with ``ttg.num-warps`` and ``ttg.target`` set before the body is built."""

    language = "gluon"

    def make_ir(self, target, options, codegen_fns, module_map, context):
        module = super().make_ir(target, options, codegen_fns, module_map, context)
        return FakeModule(f'module attributes {{"ttg.num-warps" = {options.num_warps}, ttg.target = "cuda:{target.arch}"}} ttgir ' + module.text, module.file_name)


class FakeBackend:
    def __init__(self, target):
        self.target = target

    def parse_options(self, options):
        return types.SimpleNamespace(**options)

    def load_dialects(self, context):
        pass

    def get_codegen_implementation(self, options):
        return {}

    def get_module_map(self):
        return {}


class FakeContext:
    def disable_multithreading(self):
        pass


def get_jit_fn_file_line(fn):
    """Triton 3.5.1's ``triton.runtime.jit.get_jit_fn_file_line``: the file of the function behind ``fn`` (``co_filename``) and its first line."""
    base = fn
    while not hasattr(base, "raw_src"):
        base = base.fn
    return base.fn.__code__.co_filename, base.starting_line_number


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def ptx_of(signature, arch, reqntid=None):
    """The PTX of a kernel with this signature (name -> Triton type): the entry point ``tf_k`` with the parameters its ABI has, and the threads
    it requires (``.reqntid``, among the directives before its body, as Triton 3.5.1 writes them) when ``reqntid`` is given."""
    params = [".param .u64 p%d" % i if t.startswith("*") else ".param .u32 p%d" % i for i, t in enumerate(t for t in signature.values() if t != "constexpr")]
    params += [".param .u64 scratch0", ".param .u64 scratch1"]
    directives = "" if reqntid is None else f".reqntid {reqntid}\n.maxnreg 168\n"
    return f".version 8.8\n.target sm_{arch}a\n.visible .entry tf_k(\n\t" + ",\n\t".join(params) + "\n)\n" + directives + "{\n"


# the TTGIR of a warp-specialised region (Gluon's gl.warp_specialize: a default partition, and a worker partition of one warp), as Triton 3.5.1 prints it
WARP_SPECIALIZE_TTGIR = """    ttg.warp_specialize(%x_desc, %bufs) attributes {requestedRegisters = array<i32: 24>}
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !tt.tensordesc<tensor<64x64xf16, #shared>>, %arg1: !ttg.memdesc<3x64x64xf16, #shared, #smem, mutable>) num_warps(1) {
      ttg.warp_return
    } : (!tt.tensordesc<tensor<64x64xf16, #shared>>, !ttg.memdesc<3x64x64xf16, #shared, #smem, mutable>) -> ()
"""


class FakeCompiler:
    def __init__(self, version="3.5.1"):
        self.version = version
        self.calls = []  # (the function's name, the options)
        self.languages = []  # the frontend of each compile: "triton" (ASTSource) or "gluon" (GluonASTSource)
        self.frontends = 0  # how many times the frontend ran (a compile runs it once, a digest once)
        self.shared = 16
        self.fail = None  # an exception to raise from ``compile``
        self.during = None  # a function to call when ``compile`` starts: where Triton would read the files an option names
        self.second_ir = None  # a text for the frontend to give the second time it runs (a frontend that is not deterministic)
        self.fail_frontend = None  # an exception for the frontend to raise
        self.delay = 0.0  # seconds a frontend takes (so that two that overlap are seen to)
        self.active = 0  # frontends running now, and the most there ever were at once
        self.max_active = 0
        self.lock = threading.Lock()
        # warp specialisation: ``total_warps`` makes the compiled kernel warp-specialised (its TTGIR has a ``ttg.warp_specialize`` region) with that
        # many warps in all, which the metadata reports as ``num_warps``; ``metadata_warps`` makes the metadata report that many for a kernel that is
        # not (a silent change); ``reqntid`` is the ``.reqntid`` of its PTX (``"block"``: 32 times the warps the metadata reports; ``None``: none)
        self.total_warps = None
        self.metadata_warps = None
        self.reqntid = None
        # the TF32 guard: ``ptx_body`` goes into the body of the PTX (an instruction: ``tcgen05.mma.cta_group::1.kind::tf32 ...``), ``ttgir_body`` into
        # the function of the TTGIR (an op: ``ttng.tc_gen5_mma ...``), and ``ttir`` is the TTIR of the compile (``asm["ttir"]``, none by default)
        self.ptx_body = ""
        self.ttgir_body = ""
        self.ttir = None
        # launch shapes: the global scratch per CTA and its alignment the compiled kernel reports (Triton's metadata), and the cluster it reports
        # (``None``: ``(num_ctas, 1, 1)`` of the options, as Triton plans a cluster of num_ctas along x)
        self.global_scratch = 0
        self.global_scratch_align = 1
        self.cluster_dims = None
        self.launch_pdl = None

    @property
    def count(self):
        return len(self.calls)

    def compile(self, src, target=None, options=None):
        if self.during is not None:
            self.during()
        if self.fail is not None:
            raise self.fail
        options = dict(options or {})
        self.calls.append((src.fn.__name__, options))
        self.languages.append(src.language)
        module = src.make_ir(target, types.SimpleNamespace(**options), {}, {}, FakeContext())
        text = module.str_nodebug() + repr(sorted(options.items())) + repr(target.arch)
        from tilefish import _probe

        instrumented = _probe.active()  # an instrumented build: Triton's PTX stage is rewritten (tilefish._probe.install_stage_hook)
        if instrumented is not None:
            text += f"probes{instrumented.capacity}"
        ttgir = f"module {{\n  tt.func public @tf_k() {{\n{WARP_SPECIALIZE_TTGIR if self.total_warps else ''}{self.ttgir_body}    tt.return\n  }}\n}}\n"
        code = hashlib.sha256((text + (f"ws{self.total_warps}" if self.total_warps else "")).encode()).digest() * 2
        md = types.SimpleNamespace(
            name="tf_k",
            shared=self.shared,
            target=target,
            global_scratch_size=self.global_scratch,
            global_scratch_align=self.global_scratch_align,
            profile_scratch_size=0,
            cluster_dims=self.cluster_dims or (options.get("num_ctas", 1), 1, 1),
            launch_cooperative_grid=False,
            **{"num_ctas": 1, "launch_pdl": False, **options},
        )
        if self.launch_pdl is not None:
            md.launch_pdl = self.launch_pdl
        if self.total_warps is not None or self.metadata_warps is not None:  # Triton's metadata num_warps: the total of a warp-specialised kernel
            md.num_warps = self.total_warps if self.total_warps is not None else self.metadata_warps
        reqntid = 32 * md.num_warps if self.reqntid == "block" else self.reqntid
        ptx = ptx_of(src.signature, target.arch, reqntid) + self.ptx_body
        if instrumented is not None:
            ptx = _probe.rewrite_ptx_stage(ptx + "\tret;\n}\n")
        cubin = cubin_like(code=code, shared=1024, debug=module.file_name, **arch_header(target.arch))
        asm = {"cubin": cubin, "ptx": ptx, "ttgir": ttgir, **({"ttir": self.ttir} if self.ttir is not None else {})}
        return types.SimpleNamespace(metadata=md, asm=asm)


def install(monkeypatch, version="3.5.1"):
    """Fake ``triton`` for ``build``; ``@triton.jit`` makes the ``FakeJit`` of ``fake_jit``. Returns the :class:`FakeCompiler`."""
    compiler = FakeCompiler(version)
    fake_triton.install(monkeypatch)
    triton = fake_triton.triton

    class CountingSource(ASTSource):
        def make_ir(self, *a, **k):
            with compiler.lock:
                compiler.frontends += 1
                compiler.active += 1
                compiler.max_active = max(compiler.max_active, compiler.active)
            try:
                if compiler.delay:
                    time.sleep(compiler.delay)
                if compiler.fail_frontend is not None:
                    raise compiler.fail_frontend
                module = super().make_ir(*a, **k)
            finally:
                with compiler.lock:
                    compiler.active -= 1
            if compiler.second_ir is not None and compiler.frontends > 1:
                return FakeModule(compiler.second_ir)
            return module

    monkeypatch.setattr(triton, "jit", fake_jit.jit, raising=False)
    monkeypatch.setattr(triton, "__version__", version, raising=False)
    monkeypatch.setattr(triton, "compile", lambda *a, **k: compiler.compile(*a, **k), raising=False)
    knobs = types.SimpleNamespace(
        compilation=types.SimpleNamespace(
            always_compile=False,
            override=False,
            use_ir_loc=None,
            enable_asan=False,
            disable_line_info=False,
            front_end_debugging=False,
            allow_non_constexpr_globals=False,
            enable_experimental_consan=False,
        ),
        language=types.SimpleNamespace(fp32_default=None, default_fp_fusion=True),
        nvidia=types.SimpleNamespace(
            ptxas=types.SimpleNamespace(path="/fake/ptxas"), disable_ptxas_opt=False, mock_ptx_version=None, libdevice_path=None
        ),
        runtime=types.SimpleNamespace(override_arch=None),
    )
    monkeypatch.setattr(triton, "knobs", knobs, raising=False)
    monkeypatch.setitem(sys.modules, "triton.runtime", _module("triton.runtime"))
    monkeypatch.setitem(sys.modules, "triton.runtime.jit", _module("triton.runtime.jit", JITFunction=fake_jit.FakeJit))
    monkeypatch.setitem(sys.modules, "triton.backends", _module("triton.backends"))
    monkeypatch.setitem(sys.modules, "triton.backends.compiler", _module("triton.backends.compiler", GPUTarget=GPUTarget))
    code_generator = _module("triton.compiler.code_generator", get_jit_fn_file_line=get_jit_fn_file_line)
    monkeypatch.setitem(sys.modules, "triton.compiler", _module("triton.compiler", ASTSource=CountingSource, code_generator=code_generator))
    monkeypatch.setitem(sys.modules, "triton.compiler.code_generator", code_generator)

    class GluonASTSource(GluonSourceMixin, CountingSource):
        pass

    gluon_language = _module("triton.experimental.gluon.language", constexpr=fake_triton.constexpr)
    gluon = _module("triton.experimental.gluon", jit=fake_jit.gluon_jit, language=gluon_language)
    runtime = _module("triton.experimental.gluon._runtime", GluonASTSource=GluonASTSource, GluonJITFunction=fake_jit.FakeGluonJit)
    monkeypatch.setitem(sys.modules, "triton.experimental", _module("triton.experimental", gluon=gluon))
    monkeypatch.setitem(sys.modules, "triton.experimental.gluon", gluon)
    monkeypatch.setitem(sys.modules, "triton.experimental.gluon.language", gluon_language)
    monkeypatch.setitem(sys.modules, "triton.experimental.gluon._runtime", runtime)
    monkeypatch.setitem(sys.modules, "triton.compiler.compiler", _module("triton.compiler.compiler", make_backend=FakeBackend))
    ir = _module("triton._C.libtriton.ir", context=FakeContext, load_dialects=lambda context: None)
    monkeypatch.setitem(sys.modules, "triton._C", _module("triton._C"))
    monkeypatch.setitem(sys.modules, "triton._C.libtriton", _module("triton._C.libtriton", ir=ir))
    monkeypatch.setitem(sys.modules, "triton._C.libtriton.ir", ir)
    from tilefish import _build

    monkeypatch.setattr(_build, "_ptxas_version", lambda path: "Cuda compilation tools, release 12.9, V12.9.86")
    return compiler
