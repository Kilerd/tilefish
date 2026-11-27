# Glossary

**English** | [简体中文](../../zh-CN/guide/glossary.md)

The words of [`tutorial.md`](tutorial.md) and [`migrate.md`](migrate.md), each in a few lines, with where to read more. In alphabetical order.

## arena

One block of device memory that a [plan](#plan) allocates once and keeps: every intermediate of the graph lives at a fixed byte offset in it,
the same for every [bucket](#bucket), and so does the cuBLASLt [workspace](#workspace). Fixed offsets are what let a plan be captured in a CUDA
graph. It is not an allocator: nothing is allocated or freed during a run. With `reuse=True` (`tilefish.plan(..., reuse=True)`,
`tilefish.runtime.export(..., reuse=True)`) intermediates whose lifetimes do not overlap share bytes, so the arena is smaller; the values are the
same. [`plans.md`](plans.md).

## bucket

One allowed value of a runtime size: `Dim("T", buckets=[16, 64, 256])` says that `T` is 16, 64 or 256 at run time, and nothing else. A plan has
a list of launches for each bucket, and a library GEMM pins one algorithm per bucket. A run of another size is refused; there is no padding (pad the input
yourself where that is harmless: [`migrate.md`](migrate.md), the pitfalls).

## canary

A small fixed computation that an export runs with a pinned library call (a cuBLASLt epilogue, a cuDNN convolution) on inputs made from a seed,
recording the digest of the result. A host runs it again when it loads the call and refuses another result: two builds of one library version
can compute differently, and the version number would not tell. [`operators.md`](operators.md).

## carried buffer

A tensor parameter that the [arena](#arena) holds between runs instead of the caller: `@tilefish.graph(carried=("h",))`. One plan writes `h`, a
later plan on the same arena reads it, with no tensor of the caller's in between (one stage handing state to the next). [`plans.md`](plans.md).

## device scalar

`n: DevScalar[i32]`: one number in device memory rather than a kernel argument, so it can change between runs (and between replays of a CUDA
graph) without a new binary or a new capture: a position, a count of valid rows. A body reads it with `tilefish.load(n)`.
[`operators.md`](operators.md).

## digest

A sha256 that identifies an artefact: the manifest's covers every binary and pinned library call; the plan's covers the plan, its manifest and
so every binary and pin. `tilefish.plan(graph)` (no export) has a digest too, of the plan alone: it changes once the plan is exported, because
it then names its manifest and its architecture. [`build.md`](build.md).

## epilogue and hook

An epilogue is arithmetic done on the result of a GEMM before it is stored (a bias, an activation, a residual add), in the same kernel. A pinned
cuBLASLt GEMM can do a bias, a ReLU and a residual add (`tilefish.fusion(epilogues="library")`); an extern can offer a hook, a point where its kernel
calls the arithmetic of the graph (`tilefish.hook`). [`fusion.md`](fusion.md).

## external buffer

A buffer of a plan that the caller gives at every run: an input, a weight, a returned value. `describe()` prints `external` for them; everything
else is in the [arena](#arena).

## fused region

Graph-body arithmetic that tilefish turned into one generated kernel: a step named `fused_<hash>`, the hash of its content. Fusion never changes a
byte: a region writes exactly what its ops would write one by one, and an export checks it on the device. A region never crosses a call of an
operator and holds at most 64 ops. [`fusion.md`](fusion.md).

## fusion report

`<graph>.fusion.json`, written next to the plan by an export (and `tilefish.fusion_report(graph)` without a GPU): for every
[fused region](#fused-region), the ops it took, what it reads and writes, where it rounds, and the result of its check on the device. No host
reads it. [`fusion.md`](fusion.md).

## heuristic posture

How a library is asked for an algorithm. `heuristic="torch"` asks cuBLASLt exactly as torch's `addmm` does (one answer, torch's workspace limit),
so the pinned algorithm is torch's and so are the bytes; the default posture, `"tilefish"`, asks with stricter rules of its own.
[`operators.md`](operators.md).

## jit and replay

The ways `tilefish.run` executes. `jit` builds every binary in memory from the current source and runs it: for iterating. `replay` loads the files
of an export, checks them against a [pin](#pin) and runs them: the machine code every host runs. The two run the same machine code. A third mode,
`reference`, runs each op in torch, as an oracle. [`build.md`](build.md).

## lock

A file (`write_lock`) that records what an export learnt from its GPU (the pinned algorithms, the canaries, the checks of fused regions) and the
sha256 of every file it wrote. With it, `export(..., lock=...)` writes the same files on a machine without a GPU, and fails if a file differs.
[`locked-export.md`](locked-export.md).

## manifest

`manifest.json`: for every binary of an export, how to launch it (symbol, parameters in order, grid, block, shared memory) and what it requires
(dtypes, shapes, alignment), and every pinned library call. The cubins sit next to it. [`../manifest-schema-3.md`](../manifest-schema-3.md).

## MayAlias and Null

Two parameter annotations of an extern. `Out[..., MayAlias("r")]`: the kernel may write its output over input `r` (it reads each element before
writing it), so a plan can reuse that buffer. `Null[dtype]`: a pointer the kernel does not use in this declaration; hosts pass a null pointer.
[`plans.md`](plans.md), [`operators.md`](operators.md).

## opmath and contraction

Two settings of graph-body arithmetic (`tilefish.fusion(...)`). `intermediates="opmath"` applies a Python scalar to a bf16 or f16 tensor in f32,
as torch does (the default rounds the scalar to the tensor's type first). Contraction is computing `a * b + c` with one rounding (an FMA); a graph
body never contracts unless `fp_contract="mul-add"` or `tilefish.fma` says so. [`fusion.md`](fusion.md).

## operator

What a graph calls. Four kinds:

- `@tilefish.kernel`: a body of array code that tilefish lowers to a Triton kernel of its own (a call: fusion does not cross it);
- `@tilefish.extern`: a kernel you have (Triton, Gluon, CuTe DSL, PTX, cubin), declared by a typed [stub](#stub);
- `@tilefish.library`: a pinned cuBLASLt GEMM or cuDNN convolution;
- graph-body ops: arithmetic written directly in the `@tilefish.graph` body (`x + y`, `.to(f32)`, `tilefish.mean`), which fusion turns into
  generated kernels.

## ordered sum

A sum or mean with a fixed order of additions: `tilefish.mean(x, -1, order=tilefish.tree(256))` adds as 256 threads and a halving tree do. A fixed
order makes the bytes independent of how the kernel is split, which is what lets fusion put the reduction in a kernel with the ops around it; a
sum without `order=` is a kernel of its own. [`lowering.md`](lowering.md).

## Out and InOut

Parameter kinds. `Out[Tensor[...]]`: a tensor the kernel writes; a call returns it (in a graph it becomes a buffer). `InOut[Tensor[...]]`: a tensor
the caller passes and the kernel or graph updates in place (`x[...] = ...`), such as a KV cache. [`operators.md`](operators.md).

## pin

A digest you keep somewhere you trust and give to a host: `replay(..., pin=p.digest)`, `LaunchPlan::load(dir, Pin::Digest(...))`. The host
refuses a directory whose files are not the ones the digest covers. Pinning an algorithm (of cuBLASLt or cuDNN) is the same idea: the choice is
recorded once and replayed, never asked again. [`build.md`](build.md).

## plan

`plan.json`: everything one run of a graph does, decided ahead of time: for each [bucket](#bucket), the list of [steps](#step) in order, and the
buffers they use, with their offsets in the [arena](#arena). `tilefish.plan(graph)` makes it without a GPU; an export writes it.
[`plans.md`](plans.md).

## plan set and shared arena

A plan set is several graphs exported together (`export([g1, g2], dir)`): one manifest, a plan per graph, one digest for all. A shared arena
(`tilefish.runtime.share_arena`) is one arena used by plans that run one at a time, such as a prefill and a decode step. [`plans.md`](plans.md).

## precondition

A check a host makes before a launch, derived from the types: `static_size` (an axis has the declared size), `pointer_alignment` (an address is a
multiple of 16 bytes), `divisible` (a runtime size is a multiple of what the binary was compiled for), `max_elements` (a tensor indexed with
32-bit offsets has fewer than 2**31 elements), and others. A failed check launches nothing. [`../manifest-schema-3.md`](../manifest-schema-3.md).

## rounding point

Where a value is rounded to a narrower type, such as `.to(bf16)` of an f32 value. tilefish never adds or removes one: each op rounds to the type
the IR gives it, so the bytes depend on where you put the casts. [`rewrites.md`](rewrites.md).

## selections

What chose each operator's implementation: the declaration (`by_arch=`, `algos=`, ...), a rule of tilefish's (for example `rule:row.warps`, how many
warps a generated row kernel gets), or a library's heuristic under a [posture](#heuristic-posture). An export writes them to `selection.json` (no
host reads it) and a [lock](#lock) keeps them. [`locked-export.md`](locked-export.md).

## split-K

A way cuBLASLt computes a GEMM: the `K` dimension is cut into pieces computed in parallel, and the partial sums are added at the end. Adding
them in bf16 rounds more than once; torch allows that by default, and `allow_bf16_reduction=True` allows it too, which is needed for torch's
bytes. [`operators.md`](operators.md).

## step

One entry of a plan: a launch of a kernel or an extern, a pinned library call, a copy or a memset. `plan.steps(T=64)` lists them with the buffer
each argument is bound to.

## stub

The Python function under `@tilefish.extern` or `@tilefish.library`: its body is `...`, its signature is the operator's typed interface. For an
extern it lists the kernel's parameters in their order: tensors (pointers), sizes (`n: T`), strides (`StrideOf`) and compile-time constants
(`BLOCK: const = 1024`). [`operators.md`](operators.md).

## tap

A copy of a buffer of a plan into a tensor of yours, made during a run right after the step that writes it: `tilefish.run(graph, ...,
taps={"t1": tensor})`. The plan is unchanged, so you see the intermediates of the very plan you ship. Which buffer holds which value is read
off `plan.steps()` (tutorial step 13). [`plans.md`](plans.md).

## view

A tensor that is a window on another one's memory, made by `reshape`, `permute`, `select`, `split` or indexing: nothing is copied. Graph-body
code reads views where they are. An extern takes one only for a parameter declared `Strided[Tensor[...]]`, its strides passed as `StrideOf`
scalars; other operators need a contiguous tensor (`tilefish.contiguous(view)` makes one). [`operators.md`](operators.md).

## workspace

Scratch memory a cuBLASLt GEMM may use; a plan gives it a place in the [arena](#arena), so a run allocates nothing.
