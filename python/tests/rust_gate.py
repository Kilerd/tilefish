"""The byte-identity gate between ``tilefish.run(..., mode="replay")`` and the Rust host, on a GPU. Not collected: the name
has no ``test_`` prefix.

The claim is that the Rust host runs the exact machine code Python's ``replay`` runs, so the same inputs give the same
bytes. The gate has three steps, on a machine with a GPU, the ``gpu`` extra and a Rust toolchain::

    python rust_gate.py prepare WORK                  # 1. Python: export (or take --manifest DIR), emit, run replay
    TILEFISH_GATE_GENERATED=WORK/generated.rs TILEFISH_GATE_DIR=WORK \\
        cargo test -p tilefish --features gpu-gate --test gpu_gate -- --test-threads=1 --nocapture
    python rust_gate.py compare WORK                  # 3. Python: compare the bytes, tensor by tensor

The C++ host (``crates/tilefish-capi``: the C ABI over the crate and ``tilefish.hpp``) runs the same cases from the same directory: ``prepare`` also
writes ``WORK/generated.hpp`` and ``WORK/generated_embedded.cpp`` (``tilefish.hosts.cpp.emit``, the manifest and the cubins embedded) and
``WORK/block_runner.hpp`` (``tilefish.hosts.cpp.emit_plan`` of the plan ``block``) and ``WORK/fused_runners.hpp`` (a runner of every plan ``fused_*``,
:func:`write_fused_runners`), and::

    cmake -S crates/tilefish-capi -B BUILD -DTILEFISH_BUILD_GPU_GATE=ON -DTILEFISH_GATE_DIR=WORK && cmake --build BUILD
    BUILD/tilefish_cpp_gate WORK                      # crates/tilefish-capi/tests/gpu/cpp_gate.cpp
    python rust_gate.py compare WORK --host cpp       # its files (cpp/, cpp_embedded/, cpp_plans/, ...) against the same bytes

(With no GPU, ``cargo clippy -p tilefish --all-targets --features gpu-gate`` builds the Rust test against the committed launchers instead:
``TILEFISH_GATE_GENERATED=$PWD/crates/tilefish/tests/fixtures/generated.rs`` from the root of the repository, see the header of ``gpu_gate.rs``.)

``prepare`` exports every operator of ``host_ops.ops()``, ``host_ops.gpu_ops()`` and ``host_ops.library_ops()`` (or reads ``--manifest``, for example the
committed fixture, with ``--pin``: a case whose stem the manifest does not have is skipped), writes the generated launchers to ``WORK/generated.rs``
(with the manifest and the cubins embedded), and for each case generates inputs, writes them as raw bytes, runs ``replay`` *with a pin* and
writes what it left in every tensor, outputs and arguments, so that a tensor that is updated in place is compared too. ``compare`` then
requires the files the Rust test wrote to be equal, byte for byte, to those. The cases:

* the five goldens, a bucketed row kernel over each of its buckets, the hand-written rmsnorm and exact gelu, an in-place axpy and a ``tl.dot``
  matrix product with more than 48 KiB of dynamic shared memory, over several sizes and seeds;
* **strided views** (``gpu_kernels_p1.py``, as ``test_gpu_strided.py``): the q, k or v of a fused qkv, a flat view that starts at any element
  (aligned and not), a transposed view, an expanded one (stride 0), a contiguous tensor, a row softmax over a permuted view, 64-bit strides;
* **device scalars**: a mask whose row count is a tensor of shape ``()`` or ``(1,)``, a lowered kernel that reads one and one that reads two;
* **prebuilt binaries**: the PTX of a Triton build declared as a prebuilt extern (checked here to give the bytes of the Triton path), hand-written
  PTX with a float fixed argument and with a 64-bit stride, and a cubin;
* **an extern's contraction** (``gpu_kernels_p4.py``): ``y = a * b + c`` declared with ``enable_fp_fusion=False`` (checked here to be torch's two
  roundings) and ``True`` (one rounding);
* **strides that several views share** (``gpu_kernels_p4.py``): ``o = q + k + v`` over the q, k and v of one fused tensor, read with one stride pair
  (``StrideOf(("q", "k", "v"), axis)``), and over three tensors of their own with the same strides; the plan ``fused_qkv`` binds the three views in one
  step;
* **generated ops** (``host_ops.generated_ops``, exported only): ``tilefish.im2col1d`` in the tap order (a causal, dilated window over 256 static
  channels of a channel-last activation permuted to ``[N, C, L]``) and in the channel order (stride 2, padding ``(2, 5)``, a runtime channel count, over
  contiguous tensors and views with an offset), checked here against the patches computed on the bits; ``tilefish.col2im1d`` in the channel order
  (f32, a bias, a runtime channel count, to ``[N, C, Lo]``, over contiguous tensors, views with an offset and transposed views) and in the tap order
  (bf16, 64 static channels, to a channel-last ``[N, Lo, C]``, over transposed views and views with an offset), checked here against ``F.fold`` (ATen's
  CUDA ``col2im``, the order of the adds the op keeps) and against the op's torch reference;
* **64-bit dimension scalars and null pointers** (``types_kernels.py``): ``add_one_wide`` (an ``i64[n]`` count), ``scale_null`` / ``scale_bias`` (one Triton
  kernel declared with a null bias and with a tensor) and ``scale_null_ptx`` / ``scale_bias_ptx`` (a hand-written PTX that reads the bias only when it is not
  null, with a 64-bit count), checked here against torch; and ``add_rows_ua``, the specialisation of a lowered kernel for a first row that starts off 16
  bytes (``KernelOp.unaligned``), launched on rows of an int32 plane;
* **an Out that may be written over an input** (``gpu_kernels_p5.py``): ``add_into`` launched with its outputs apart; the plan ``residual_chain``
  (without and with reuse) writes both of its calls in place, over the residual it made in the arena; the plan ``copy_steps`` has two copy steps
  (``tilefish.copy`` of a dense view into the arena, a store into an ``InOut`` parameter), launched and captured; the plan ``view_returns`` returns a
  reshape of a result (the caller's output is its buffer), a dense view of a parameter and the result again (copy steps);
* **a dimension only an Out tensor determines** (``gpu_kernels_p4.py``): a ``[B]`` mask made from a device scalar, run with ``outputs=`` (which is what
  binds ``B``), bucketed and not; the plan ``mask_rows`` makes it in a step whose ``B`` is the graph's;
* **Gluon kernels** (``gluon_kernels.py``, exported only: the committed fixtures have none): ``row_dot`` and ``row_dot_fma``, a layout-pinned row
  reduction declared with ``@tilefish.extern(gluon=...)`` over two views read with one ``i32`` row stride, for each bucket of its columns, over the
  two halves of one tensor and over two tensors of their own; the plan ``halves_dot`` runs it in a step over two views of an intermediate;
* **an implementation per architecture** (``per_arch_kernels.py``, exported only): ``row_sum``, declared with ``by_arch=`` (one tiling of a row
  reduction on sm_103, another on sm_120 and as the fallback), whose entry is the implementation of the device's architecture; checked here to give
  the bytes of that tiling declared alone; the plan ``scaled_row_sum`` runs it in a step;
* **TMA descriptors** (``tma_kernels.py``, exported only, on sm_90 or newer): a tiled copy over edge tiles, a negative row coordinate (zeros), a block wider
  than its box, a ``tl.dot`` matmul of swizzled tiles, a descriptor of a column block of a wider tensor and a Gluon kernel, every map encoded by the host from
  the tensor of the launch; the plans ``tma_chain`` (with and without reuse: descriptors of arena buffers and of the caller's output) and ``tma_view`` (of a
  view of the caller's input);
* **warp-specialised kernels** (``ws_kernels.py``, exported only, on sm_90 or newer): a Gluon TMA producer partition feeding a compute partition
  (``ws_scale``, 4 + 1 warps: 8), Triton's own warp specialisation of a ``tl.dot`` loop (``tl_ws_matmul``, 8 warps from sm_100 on) and, on sm_100 and
  sm_103, a Gluon tcgen05 matmul of a TMA producer, an MMA issuer and an epilogue (``ws_matmul``, 4 + 1 + 1: 8; ``ws_matmul_wide``, 8 + 1 + 1: 12),
  each launched with the block of all its partitions (the entry's ``total_num_warps``); the plans ``ws_chain`` (a warp-specialised step and a plain one)
  and, on sm_100 and sm_103, ``ws_mm_chain`` (two warp-specialised steps);
* **pinned cuBLASLt GEMMs** (``gemm`` and ``gemm_bias``, ``M`` in 32, 64 and 320, five ``(N, K)`` shapes), run through ``tilefish.run`` of the library op;
  and (on a fresh export) how an algorithm is chosen (:func:`option_ops`): a ``gemm_bias`` under ``heuristic="torch"``, and one with ``algos=`` imported
  for this device, whose split-K adds its partial sums in bf16 at one bucket in the output and at another in a workspace (``allow_bf16_reduction=True``),
  and a ``gemm_bias`` whose ``K`` is 9 (rows that do not start on 16 bytes); and the other forms (:data:`F16_FORMS`): f16 operands in ``TN``, f16 in
  ``NN`` with an f16 bias under ``heuristic="torch"`` (with torch's workspace: checked here to be ``torch.addmm``'s bytes), f16 operands in ``TN`` with
  64 MiB of workspace, f16 operands with an f32 result and bias, bf16 operands in ``NN`` with an f32 result, f16 operands in ``TN`` pinned for
  a partition of 16 SMs (``sm_count_target=16``, which the Rust host sets on every launch too), and f32 operands with TF32 off: in ``TN``, in
  ``TN`` with a bias, in ``NN`` with a bias under ``heuristic="torch"`` with ``allow_f32_reduction`` (checked here to be ``torch.addmm``'s bytes in
  f32) and in ``TN`` under ``heuristic="torch"`` (checked to be ``torch.mm``'s); and ``a`` stored ``[K, M]``: bf16 in ``TT`` under
  ``heuristic="torch"`` (checked to be ``torch.mm(a.t(), b.t())``'s bytes), f16 in ``NT`` with a bias, f32 in ``TT`` with ``K = 8`` under
  ``heuristic="torch"`` (``torch.mm``'s bytes) and f32 in ``NT`` with a bias;
* **GEMMs with a cuBLASLt epilogue** (``cublaslt.matmul``, :data:`MATMUL_FORMS`, on a fresh export): every epilogue (``none``, ``bias``, ``relu``,
  ``relu_bias``) with ``beta`` 0 and 1 (``c`` before ``out``), bf16 and f16, the four layouts, the ``"torch"`` posture with the opt-in, an SM count target,
  each over the three buckets of ``M``, every pin verified at the export and with a canary, which each load in Rust and C++ runs (one without), checked here
  to leave no negative element after a ReLU; and the plan ``epilogue_chain`` (two of them in one graph, the second's ``c`` the graph's input);
* **launch plans** (:func:`prepare_plans`, ``WORK/plans.json``): the transformer block of ``plan_model`` (``M`` in 32, 64 and 128, two values of the device
  scalar each), without and with reuse, the four-layer unrolled forward (both), the graph of prebuilt binaries and the graph with an in-place tensor,
  exported and run through Python's plan replay; ``crates/tilefish/tests/gpu_plan_gate.rs`` launches and captures each case, and ``compare`` holds the
  Rust plan's launch and its CUDA graph replay to Python's bytes. The three stages of the block (``plan_model.STAGES``) are a plan set whose plans
  ``gpu_plan_gate.rs`` also runs one after the other on one shared arena (``SharedArena``), launched and replayed, each stage's outputs the next one's
  inputs on the device; ``compare`` holds those to Python's bytes too. The plans ``strided_store`` (views that are not dense stored into ``InOut``
  parameters) and ``memset_steps`` (memset steps of an output and of an ``InOut`` tensor) are cases like the others; the plans of
  ``gpu_kernels_plans.CARRIED_SET`` are a plan set whose plans hand **carried buffers** to each other on one shared arena (:func:`prepare_carried`),
  called in the order of :data:`CARRIED_CALLS` on one ``SharedArena`` by ``gpu_plan_gate.rs`` (launched, and captured and replayed). The plans
  ``fused_*`` are the graphs of ``fusion_graphs.CASES``, whose bodies compute: their arithmetic is fused regions (``docs/en/rfcs/0001-plan-fusion.md``),
  kernel steps of generated kernels that the Rust host launches like any other (each export verifies its regions against their ops one by one).

* **CuTe DSL kernels** (``cute_kernels.py``, exported only, with the CuTe DSL and ``TILEFISH_CUTLASS_EXAMPLES``: :func:`cute_ops`): the elementwise kernel of
  the CUTLASS examples as ``cute_add`` (checked here to be torch's ``a + b``), ``cute_leaky_relu`` and ``cute_add_mn`` (pointers and constant bytes), and on
  sm_100, sm_103 and sm_120 the persistent GEMM of the examples, ``cute_gemm`` (on sm_100 and sm_103 three TMA descriptors the DSL encoded, a cluster of
  2, the fast divisors of its tile scheduler), and on sm_100 and sm_103 the non-persistent ``cute_gemm_dense``, each over its buckets; the plan ``cute_chain`` (a CuTe GEMM step and a CuTe add step).

* **the locked set** (``locked_graphs.py``, on sm_90 or newer): a plan set with a step of every kind of callee an export builds or pins (a generated
  kernel, Triton, Gluon, a prebuilt PTX and cubin, a pinned cuBLASLt GEMM, a cuBLASLt matmul with an epilogue and a canary, a cuDNN convolution with a
  canary, fused regions, a global scratch in the workspace), its plans ``locked-lk_mlp`` and ``locked-lk_conv`` cases like the others. ``prepare
  --locked DIR --lock FILE`` takes the set from ``DIR``, the directory a **locked export** wrote on a machine without a GPU
  (``export(..., lock=FILE)``, ``docs/en/guide/locked-export.md``), held to the lock's sha256 and replayed under the set digest the lock records, instead
  of exporting it here: Python's replay, the Rust host and the C++ host then load and run those artefacts (and their canaries).

* **instrumented binaries** (:func:`prepare_instrumented`, ``WORK/instrumented.json``; on sm_90 or newer): the probed kernels of ``rust_gate_probed.py`` (a
  warp-specialised Gluon kernel with a probe around each wait of each partition, and a ``@tilefish.kernel`` with probes) exported as an instrumented
  variant (``export(..., instrument=True)``, ``docs/en/instrument.md``), and the graph ``probed_chain`` as an instrumented plan. Python replays each with
  ``probes=tilefish.Probes()`` (its outputs checked to be the production build's bytes) and saves its records; ``crates/tilefish/tests/gpu_instrument_gate.rs``
  launches the kernels with a probe buffer (``Kernel::launch_probed``), and without one (the same bytes, nothing recorded), and runs the plan with probes
  (``LaunchPlan::instantiate_probed``: launched, and captured and replayed), and ``compare`` holds its outputs to the production bytes and its records
  to Python's, warp by warp: the same CTAs, warps, roles and the same probes in the same order (``--host cpp`` has none: the C++ host refuses an
  instrumented export, as ``Manifest::load`` does).

``WORK/cases.json`` is what ``crates/tilefish/tests/gpu_gate.rs`` reads::

    {"arch": "sm_103", "digest": ..., "manifest": "manifest", "cublaslt_version": 120804 (when there are library entries),
     "cases": [{"id", "launcher": <the Rust struct>, "stem", "kind": "kernel" | "gemm", "tensors": [...]}]}

``tensors`` are the pointers of the ABI, in order (for a GEMM: ``a``, ``b``, ``bias`` when it has one, ``out``: the workspace is the Rust test's to allocate).
Each is ``{"name", "role": "in" | "out" | "inout", "dtype", "shape", "nbytes", "expect", "input"?}``: the files hold the contiguous bytes of the tensor. A
**view** (a strided pointer given a tensor that is a view, or not contiguous, or does not start at its storage) has also ``"strides"`` (the element strides
as torch reports them) and ``"offset"`` (``storage_offset()``, in elements), and its files, and ``nbytes``, are the bytes of the **whole storage** the view is
over (all of ``qkv``, the whole flat buffer, the small storage of an expanded one), so that the Rust test uploads the storage and builds the view over it. A
device scalar has the shape ``[]`` (or ``[1]``) and the size of its element. ``expect`` of an ``out`` tensor is what ``replay`` returned; of an ``in`` tensor, the
storage after the run (unchanged). An ``out`` tensor that is legitimately all zeros has ``"may_be_zero": true``.
"""

import argparse
import dataclasses
import json
import math
import pathlib
import shutil
import sys
from typing import Any, Callable

import torch
from gpu_util import randn, same_bytes
from host_ops import GEMM_SHAPES, abi_of, broadcast_ops, gemm_name, generated_ops, gluon_ops, gpu_ops, ieee_ops, library_ops, ops, per_arch_ops
from host_ops import primitive_ops, tanh_ops

import tilefish
from tilefish import runtime
from tilefish.aot import Manifest
from tilefish.hosts import cpp, rust

BF16, F16, F32, I32 = torch.bfloat16, torch.float16, torch.float32, torch.int32
SEEDS = (0, 1, 2)
ROW_SIZES = (1, 7, 64, 129)
FLAT_SIZES = (16, 1040, 65552, 1 << 20)
MM_SIZES = ((128, 128, 64), (256, 256, 256), (384, 128, 192), (128, 512, 128))  # (M, N, K): M and N multiples of 128, K of 64
PTX_SIZES = (1, 17, 1000, 4096, 100003)  # the hand-written axpy: any size
QKV_ROWS = (1, 7, 40)
FLAT_OFFSETS = (0, 1, 2, 3, 5, 8, 9)  # head_copy and head_copy64: starts at any element, 16-byte aligned or not
ALIGNED_OFFSETS = (0, 8, 16)  # head_copy16: a start on 16 bytes
SOFTMAX3D = ((5, 3), (16, 9), (2, 33))  # (a, b): a [b, a, 128] tensor permuted to [a, b, 128]
MASKED_N = (0, 1, 5, 17, 63, 64, 40)
SCALES = (0.5, -3.25, 1e-3)
GEMM_M = (32, 64, 320)

DTYPES = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32", torch.int32: "i32", torch.uint8: "u8", torch.float8_e4m3fn: "e4m3", torch.float8_e5m2: "e5m2"}
TORCH_OF = {v: k for k, v in DTYPES.items()}


# -- the inputs of the cases ----------------------------------------------------------------------------------------------------------------------


def args_softmax(rows, seed):
    return (randn((rows, 1000), F32, seed, scale=3.0),)


def args_layernorm(rows, seed):
    return (randn((rows, 768), BF16, seed), randn((768,), BF16, seed + 100), randn((768,), BF16, seed + 200, scale=0.1))


def args_residual_add_rmsnorm(rows, seed):
    return (randn((rows, 2560), BF16, seed), randn((rows, 2560), F32, seed + 50), randn((2560,), BF16, seed + 100))


def args_gelu(n, seed):
    return (randn((n,), BF16, seed, scale=3.0),)


def args_swiglu(rows, seed):
    return (randn((rows, 3072), BF16, seed, scale=2.0), randn((rows, 3072), BF16, seed + 100))


def args_bucketed(d):
    return lambda rows, seed: (randn((rows, d), BF16, seed), randn((d,), BF16, seed + 100))


def args_rmsnorm(rows, seed):
    return (randn((rows, 2048), BF16, seed), randn((2048,), BF16, seed + 100))


def args_axpy(n, seed):
    return (randn((n,), F32, seed), randn((n,), F32, seed + 100))


def args_mm(size, seed):
    m, n, k = size
    return (randn((m, k), F16, seed, scale=0.5), randn((k, n), F16, seed + 100, scale=0.5))


def args_qkv(spec, seed):
    """``qkv[:, which]``: a view of a fused qkv, with strides ``(1536, 64, 1)`` that starts ``which * 512`` elements in."""
    rows, which = spec
    return (randn((rows, 3, 8, 64), BF16, seed * 100 + rows * 10 + which)[:, which],)


def args_flat_view(offset, seed):
    """A view that starts ``offset`` elements into a flat buffer: 16-byte aligned only when ``offset`` is a multiple of 8."""
    flat = randn((40 * 8 * 64 + 32,), BF16, seed * 100 + offset)
    return (flat[offset : offset + 40 * 8 * 64].view(40, 8, 64),)


def args_layout(kind, seed):
    if kind == "transposed":  # strides (64, 2560, 1)
        return (randn((8, 40, 64), BF16, seed + 3).permute(1, 0, 2),)
    if kind == "expanded":  # stride 0 on the first axis, over a storage of 1024 bytes
        return (randn((1, 8, 64), BF16, seed + 4).expand(40, 8, 64),)
    return (randn((40, 8, 64), BF16, seed + 5),)  # a contiguous tensor given to a pointer that takes a view


def args_softmax3d(spec, seed):
    a, b = spec
    return (randn((b, a, 128), F32, seed + a * 100 + b, scale=3.0).permute(1, 0, 2),)


def n_tok(value, shape=()):
    return torch.full(shape, value, dtype=I32, device="cuda")


def args_masked(spec, seed):
    value, shape = spec
    return (randn((64, 128), F32, seed + value), n_tok(value, shape))


def args_scale_by(spec, seed):
    rows, scale = spec
    return (randn((rows, 256), F32, seed + rows), torch.full((), scale, dtype=F32, device="cuda"))


def args_scale_flat(n, seed):
    return (randn((n,), F32, seed + n), torch.full((), 1.5, dtype=F32, device="cuda"), torch.full((), -0.25, dtype=F32, device="cuda"))


def args_strided_copy(spec, seed):
    rows, first = spec
    return (randn((rows, 200), BF16, seed + rows)[:, first : first + 64],)  # [rows, 64], strides (200, 1), a start of `first` elements


def operands(spec, seed):
    m, n, k, bias = spec
    a = randn((m, k), BF16, seed + m)
    b = randn((n, k), BF16, seed + m + 1, scale=1 / k**0.5)
    return (a, b, randn((n,), BF16, seed + m + 2)) if bias else (a, b)


# -- the cases -------------------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Case:
    """One call: the operator (a key of ``host_ops``), the stem of its binary, how to make its arguments and what else to hold true of the result."""

    op: str
    stem: str
    label: str
    make: Callable[[], tuple]
    check: "Callable[[tuple, Any], None] | None" = None  # ``(args, result)``: something Python knows about the answer, beyond what Rust must reproduce
    may_be_zero: "tuple[str, ...]" = ()  # the ``out`` tensors that are legitimately all zeros
    kind: str = "kernel"
    same_as: "str | None" = None  # another operator (a key of ``host_ops``) whose replay on the same inputs gives these very bytes
    outputs: "Callable[[tuple], tuple] | None" = None  # the tensors the call writes its results into (``outputs=``), made from its arguments
    given: "dict[str, int] | None" = None  # the values of a prebuilt binary's fixed arguments per call (``k: const[i32]`` with no default)

    @property
    def id(self) -> str:
        return f"{self.stem}-{self.label}"


def sized(size):
    return "x".join(map(str, size)) if isinstance(size, tuple) else str(size)


def plain(key, stem, make, sizes, seeds=SEEDS, **kw):
    return [Case(key, stem, f"{sized(size)}-seed{seed}", lambda size=size, seed=seed: make(size, seed), **kw) for size in sizes for seed in seeds]


def must_be_the_copy(args, got):
    assert same_bytes(got, args[0].contiguous())


def must_be_a_softmax(args, got):
    assert (got - torch.softmax(args[0], dim=-1)).abs().max() < 1e-6


def must_be_masked(args, got):
    x, n = args
    want = x * 2.0
    want[int(n.reshape(())) :] = 0.0
    assert same_bytes(got, want)


def must_scale(args, got):
    x, s = args
    assert same_bytes(got, x * s)


def must_round_twice(args, got):
    a, b, c = args
    assert same_bytes(got, torch.mul(a, b).add(c))


def must_round_once(args, got):
    a, b, c = args
    assert same_bytes(got, (a.double() * b.double() + c.double()).to(F32))


def args_fma(n, seed):
    return (randn((n,), F32, seed), randn((n,), F32, seed + 100), randn((n,), F32, seed + 200))


def args_qkv_fused(rows, seed):
    """The q, k and v of one fused ``[rows, 3, 4, 64]`` tensor: offsets 0, 256 and 512 elements, strides ``(768, 64, 1)`` each."""
    fused = randn((rows, 3, 4, 64), BF16, seed * 100 + rows)
    return fused[:, 0], fused[:, 1], fused[:, 2]


def args_qkv_separate(rows, seed):
    """Three tensors of their own: the same strides ``(256, 64, 1)``, three buffers."""
    return tuple(randn((rows, 4, 64), BF16, seed * 100 + rows + i) for i in range(3))


def must_sum(args, got):
    q, k, v = args
    assert same_bytes(got, ((q.float() + k.float()) + v.float()).to(BF16))


def must_mask(args, got):
    (n,) = args
    keys = torch.arange(got.shape[0], device=got.device)
    assert same_bytes(got, torch.where(keys < n.reshape(()), 0.0, float("-inf")).to(BF16))


def args_halves(spec, seed):
    """``a`` and ``b``: the two halves of one ``[rows, 2, c]`` f32 tensor (row stride ``2 * c``, offsets 0 and ``c``), or two tensors of their own."""
    rows, c, fused = spec
    if fused:
        pair = randn((rows, 2, c), F32, seed)
        return pair[:, 0], pair[:, 1]
    return randn((rows, c), F32, seed), randn((rows, c), F32, seed + 1)


def must_be_a_row_dot(args, got):
    a, b = args
    assert torch.allclose(got, ((a.double() * b.double()).sum(-1) * 0.5).float(), rtol=1e-5, atol=1e-5)


def args_rows(rows, seed):
    return (randn((rows, 1024), F32, seed),)


def must_be_this_tiling(args, got):
    """``row_sum`` runs the implementation of the device's architecture: the bytes of that tiling declared as an op of its own (jit)."""
    import per_arch_kernels as pk

    major, minor = torch.cuda.get_device_capability()
    alone = {"sm_103": pk.tiled_only}.get(pk.row_sum.for_arch(major * 10 + minor).implementation, pk.whole_only)
    (x,) = args
    assert same_bytes(got, tilefish.run(alone, x)) and torch.allclose(got, x.double().sum(-1).float(), rtol=1e-5, atol=1e-3)


def mask_of(b):
    """The ``Out`` tensor of a mask of ``b`` keys: what binds ``B``."""
    return lambda args: (torch.zeros((b,), dtype=BF16, device="cuda"),)


def args_add_into(rows, seed):
    return randn((rows, 64), F32, seed), randn((rows, 64), F32, seed + 50)


def args_bytes(n, seed):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + n)
    return (torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda", generator=gen),)


def must_add_one(args, got):
    assert torch.equal(got, args[0] + 1)


def args_scale_null(n, seed):
    return (randn((n,), F32, seed + n),)


def args_scale_bias(n, seed):
    return (randn((n,), F32, seed + n), randn((n,), F32, seed + n + 1))


def must_double(args, got):
    assert same_bytes(got, args[0] * 2.0)


def must_double_and_add(args, got):
    assert same_bytes(got, args[0] * 2.0 + args[1])


def args_plane_rows(r, seed):
    """Rows 1 and 0 of a ``[3, r]`` int32 plane: the first starts ``4 * r`` bytes in (off 16 bytes for an odd ``r``)."""
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + r)
    plane = torch.randint(-(2**20), 2**20, (3, r), dtype=torch.int32, device="cuda", generator=gen)
    return (plane[1], plane[0])


def must_add_rows(args, got):
    assert torch.equal(got, args[0] + args[1])


def must_add_into(args, got):
    x, r = args
    y = got  # the first result (the check of a case sees that one): y = 0.5 * (r + x), which needs r_out = r + x
    assert same_bytes(y, (r + x) * 0.5)


def args_scale_add(n, seed):
    return (randn((n,), F32, seed),)


def must_scale_add(k, c):
    return lambda args, got: same_bytes(got, args[0] * float(k) + float(c))


def args_channel_last(spec, seed):
    """A channel-last ``[n, length, 256]`` activation read as ``[n, 256, length]`` (strides ``(256 * length, 1, 256)``)."""
    n, length = spec
    return (randn((n, length, 256), BF16, seed + n * 1000 + length).permute(0, 2, 1),)


def args_ncl(spec, seed):
    """``[n, c, length]``: a contiguous tensor, or (``sliced``) a view with an offset into a larger one."""
    n, c, length, sliced = spec
    if sliced:
        return (randn((n, c + 3, length + 4), BF16, seed + n * 1000 + c)[:, 1 : c + 1, 2 : length + 2],)
    return (randn((n, c, length), BF16, seed + n * 1000 + c),)


def must_be_patches(k, s, d, pad, order):
    """The patches of a 1-D convolution, computed on the bits: tap ``j`` of position ``t`` reads ``t * s - left + j * d``, ``+0.0`` outside."""

    def check(args, got):
        (x,) = args
        n, c, length = x.shape
        lo = (length + pad[0] + pad[1] - d * (k - 1) - 1) // s + 1
        pos = torch.arange(lo, device=x.device)[:, None] * s - pad[0] + torch.arange(k, device=x.device)[None, :] * d
        taken = x.view(torch.int16)[:, :, pos.clamp(0, length - 1)]  # [n, c, lo, k]
        bits = torch.where((pos >= 0) & (pos < length), taken, torch.zeros((), dtype=torch.int16, device=x.device))
        cols = bits.permute(0, 2, 1, 3) if order == "channel" else bits.permute(0, 2, 3, 1)
        assert torch.equal(got.view(torch.int16), cols.reshape(n, lo, c * k))

    return check


def args_cols(dtype, c, k, bias):
    """``(cols, bias)`` or ``(cols,)`` of a ``col2im1d`` case ``(n, li, view)``: ``cols: [n, li, c * k]`` contiguous, a view with an offset into a larger
    tensor, or a transposed view (a ``[n, c * k, li]`` product read as ``[n, li, c * k]``); ``bias: [c]``."""

    def make(spec, seed):
        n, li, view = spec
        at = seed + n * 1000 + li
        if view == "offset":
            cols = randn((n, li + 3, c * k + 5), dtype, at)[:, 2 : li + 2, 3 : c * k + 3]
        elif view == "transposed":
            cols = randn((n, c * k, li), dtype, at).transpose(1, 2)
        else:
            cols = randn((n, li, c * k), dtype, at)
        return (cols, randn((c,), dtype, at + 1)) if bias else (cols,)

    return make


def must_be_col2im(op, k, s, d, pad, extra, order, layout):
    """``F.fold`` on CUDA (ATen's ``col2im``: an f32 sum from +0.0 in ascending input position) of the widened ``cols``, untrimmed, then trimmed to
    ``pad`` and extended by ``output_padding``, ``+ bias`` in f32 and one rounding; and the op's torch reference, byte for byte."""

    def check(args, got):
        cols, bias = args[0], (args[1] if len(args) > 1 else None)
        n, li, ck = cols.shape
        c = ck // k
        channel = cols if order == "channel" else cols.reshape(n, li, k, c).transpose(2, 3).reshape(n, li, ck)
        full = (li - 1) * s + d * (k - 1) + 1
        lo = full - pad[0] - pad[1] + extra
        y = torch.nn.functional.fold(channel.float().transpose(1, 2), (1, full), (1, k), dilation=(1, d), stride=(1, s))[:, :, 0, :]
        if pad[0] + lo > full:
            y = torch.cat([y, y.new_zeros(n, c, pad[0] + lo - full)], dim=2)
        y = y[:, :, pad[0] : pad[0] + lo]
        if bias is not None:
            y = y + bias.float()[None, :, None]
        y = y.to(cols.dtype)
        assert same_bytes(got, y if layout == "ncl" else y.transpose(1, 2).contiguous())
        assert same_bytes(got, op.reference(*args))

    return check


def keep_mask(shape, seed):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    return torch.randint(0, 2, shape, generator=gen, device="cuda", dtype=torch.uint8)


def args_heads(length, seed):
    """Scores ``[4, length, length]`` (the stride ``length * length``) and a mask of the keys per head, ``[4, 1, length]``."""
    return randn((4, length, length), F32, seed + length), keep_mask((4, 1, length), seed + length)


def must_mask_keys(args, got):
    s, keep = args
    assert same_bytes(got, torch.where(keep != 0, s, float("-inf")))


def args_middle(spec, seed):
    k, t, d = spec
    return randn((k, t, d), BF16, seed + t), randn((k, 1, d), BF16, seed + t + 1)


def must_scale_the_middle(args, got):
    x, z = args
    assert same_bytes(got, (x.float() * z.float()).to(BF16))


def must_be_causal(args, got):
    (s,) = args
    i = torch.arange(s.shape[-1], device=s.device)
    assert same_bytes(got, torch.where(i[None, :] <= i[:, None], s, float("-inf")))


def f32_words(n, seed):
    """``n`` random f32 bit patterns (every exponent: NaNs, infinities, subnormals), the specials first."""
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    words = torch.randint(-(2**31), 2**31, (n,), generator=gen, device="cuda", dtype=torch.int64).to(torch.int32).view(F32)
    words[:6] = torch.tensor([0.0, -0.0, 1e-40, -1e-40, float("inf"), float("nan")], device="cuda")
    return words


def must_be_torchs_exp(args, got):
    """The first result of ``math_ieee`` is torch's ``exp`` (the others are held to torch by ``test_gpu_ieee.py``, and to Python by the gate)."""
    (x,) = args
    assert same_bytes(got, torch.exp(x))


def must_divide(args, got):
    x, y = args
    assert same_bytes(got, x / y)


def args_periodic(spec, seed):
    rows, cols = spec
    return randn((rows, cols), F32, seed + rows, scale=4.0), randn((cols,), F32, seed + cols).abs() + 0.05


def must_be_periodic(args, got):
    x, a = args
    assert same_bytes(got, x + (1.0 / (a + 1e-9)) * torch.sin(a * x) ** 2)


def must_be_torchs_tanh_but_on_a_subnormal(args, got):
    (x,) = args
    subnormal = (x != 0) & (x.abs() < 2.0**-126)
    assert same_bytes(got, torch.where(subnormal, x * 0.0, torch.tanh(x)))


def args_tanh_rows(rows, seed):
    return randn((rows, 64), BF16, seed + rows, scale=3.0), randn((64,), BF16, seed + rows + 1)


def must_be_a_tanh_of_rows(args, got):
    x, b = args
    assert same_bytes(got, torch.tanh(x.float() + b.float()).to(BF16))


def must_be_the_reference(op, exact=lambda: True):
    """The binary is the reference mode's bytes (an exact reference: notes 15 to 17), where ``exact()`` says the reference is exact here."""

    def check(args, got):
        if exact():
            assert same_bytes(got, tilefish.run(op, *[a.clone() for a in args], mode="reference"))

    return check


def torch_has_cudas_erff():
    """Whether torch's ``erf`` here is the ``erff`` the IEEE ``erf`` reproduces (CUDA 12.8 to 13.1: tilefish._cudamath.VERIFIED)."""
    from tilefish import _cudamath

    return _cudamath.torch_release() in _cudamath.VERIFIED["erff"]


def args_rmsnorm_ordered(rows, seed):
    return randn((rows, 1024), BF16, seed + rows, scale=4.0), randn((1024,), BF16, seed + rows + 1)


def given_ops():
    """``{name: extern}``: a prebuilt PTX whose ``k: const[i32]`` and ``c: const[i64]`` every call gives (``gpu_kernels_p6.scale_add``). Not in the committed
    fixtures, so only a fresh export has it."""
    import gpu_kernels_p6 as p6

    return {"scale_add": p6.scale_add}


def tma_capable():
    return torch.cuda.get_device_capability()[0] >= 9


def tma_ops():
    """``{name: extern}``: the kernels of ``tma_kernels.py``, whose parameters are TMA descriptors (``TensorDesc``), on sm_90 or newer. Not in the committed
    fixtures, so only a fresh export has them."""
    if not tma_capable():
        return {}
    import tma_kernels as tk

    return tk.ops()


def ws_ops():
    """``{name: extern}``: the warp-specialised kernels of ``ws_kernels.py`` this device runs, on sm_90 or newer. Not in the committed fixtures."""
    if not tma_capable():
        return {}
    import ws_kernels as wk

    return wk.ops(torch.cuda.get_device_capability())


def launch_ops():
    """``{name: extern}``: the kernels of every launch shape (``launch_kernels.py``: a grid that multiplies, a persistent grid, a configuration per
    bucket, thread-block clusters, a global scratch), on sm_90 or newer; ``persistent_pinned`` (declared for 30 SMs) only on a device of 30. Not in
    the committed fixtures, so only a fresh export has them."""
    if not tma_capable():
        return {}
    import launch_kernels as lk

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    return {name: op for name, op in lk.ops().items() if name != "persistent_pinned" or sms == 30}


def cute_ops():
    """``{name: extern}``: the CuTe DSL kernels of ``cute_kernels.py`` this device runs, when the CuTe DSL is installed and ``TILEFISH_CUTLASS_EXAMPLES``
    names the CUTLASS examples (``docs/en/cute.md``); ``{}`` otherwise. Not in the committed fixtures."""
    import importlib.util
    import os

    if importlib.util.find_spec("cutlass") is None or not os.environ.get("TILEFISH_CUTLASS_EXAMPLES"):
        return {}
    import cute_kernels

    return cute_kernels.ops(torch.cuda.get_device_capability())


def args_cute_rows(dtype, inputs):
    def make(rows, seed):
        return tuple(randn((rows, 1024), dtype, seed + 31 * i) for i in range(inputs))

    return make


def args_cute_mn(m, seed):
    return (randn((m, 2048), F16, seed), randn((m, 2048), F16, seed + 1))


def args_cute_gemm(m, seed):
    return (randn((m, 1024), F16, seed, scale=0.5), randn((2048, 1024), F16, seed + 100, scale=0.5))


def must_add(args, got):
    assert same_bytes(got, args[0] + args[1])


def args_flat(shape, seed):
    return (randn(shape, F32, seed),)


def must_be(fn):
    """A check that the result is ``fn`` of the first argument, byte for byte (the kernels of ``launch_kernels.py`` compute torch's rounding)."""

    def check(args, got):
        assert same_bytes(got, fn(args[0]))

    return check


def must_be_scaled(args, got):
    import ws_kernels as wk

    assert same_bytes(got, wk.scaled(args[0]))


def args_tile(shape, seed):
    return (randn(shape, F16, seed),)


def args_wide(shape, seed):
    return (randn(shape, BF16, seed),)


def args_tma_mm(mnk, seed):
    m, n, k = mnk
    return (randn((m, k), F16, seed, scale=0.5), randn((n, k), F16, seed + 100, scale=0.5))


def args_tile_view(first, seed):
    """A column block of a wider tensor: a view whose row stride (512 elements) is not its width (192), starting on a 16-byte boundary."""
    wide = randn((96, 512), F16, seed + first)
    return (wide[:, first : first + 192],)


def must_be_the_tile(args, got):
    assert same_bytes(got, args[0].contiguous())


def must_be_shifted(args, got):
    import tma_kernels as tk

    assert same_bytes(got, tk._shifted(args[0]))


def must_be_a_matmul(args, got):
    a, b = args
    assert torch.allclose(got.float(), (a.double() @ b.double().T).float(), rtol=2e-2, atol=2e-2)


def build_cases():
    cases: "list[Case]" = [
        *plain("softmax", "softmax", args_softmax, ROW_SIZES),
        *plain("layernorm", "layernorm", args_layernorm, ROW_SIZES),
        *plain("residual_add_rmsnorm", "residual_add_rmsnorm", args_residual_add_rmsnorm, (1, 3, 33)),
        *plain("gelu_exact", "gelu_exact", args_gelu, FLAT_SIZES),
        *plain("swiglu", "swiglu", args_swiglu, (1, 3, 33, 130)),
        *[c for d in (96, 512, 1000) for c in plain("bucketed_rms", f"bucketed_rms.Db{d}", args_bucketed(d), (1, 5, 40))],
        *plain("rmsnorm", "rmsnorm", args_rmsnorm, (1, 5, 64)),
        *plain("gelu_erf", "gelu_erf", args_gelu, FLAT_SIZES),
        *plain("axpy", "axpy", args_axpy, FLAT_SIZES),
        *plain("mm", "mm", args_mm, MM_SIZES),  # a tl.dot kernel with more than 48 KiB of dynamic shared memory and a 2-D grid
    ]
    # -- strided views: the head split copies y[s, h, :] = x[s, h, :] for a view x of any strides
    qkv = [(rows, which) for rows in QKV_ROWS for which in (0, 1, 2)]
    for op in ("head_copy", "head_copy16", "head_copy64"):
        cases += plain(op, op, args_qkv, qkv, seeds=(0,), check=must_be_the_copy)
    for op, offsets in (("head_copy", FLAT_OFFSETS), ("head_copy64", FLAT_OFFSETS), ("head_copy16", ALIGNED_OFFSETS)):
        cases += plain(op, op, args_flat_view, offsets, seeds=(0,), check=must_be_the_copy)
    for op in ("head_copy", "head_copy16", "head_copy64"):
        cases += plain(op, op, args_layout, ("transposed", "expanded", "contiguous"), seeds=(0,), check=must_be_the_copy)
    cases += plain("softmax3d", "softmax3d", args_softmax3d, SOFTMAX3D, seeds=(0,), check=must_be_a_softmax)
    # -- device scalars
    cases += [
        Case("masked_rows", "masked_rows", f"n{value}-seed0", lambda value=value: args_masked((value, ()), 0), must_be_masked, ("y",) if value == 0 else ())
        for value in MASKED_N
    ]
    cases.append(Case("masked_rows", "masked_rows", "n7-shape1-seed0", lambda: args_masked((7, (1,)), 0), must_be_masked))
    cases += [
        Case("scale_by", "scale_by", f"{rows}x{scale}-seed0", lambda rows=rows, scale=scale: args_scale_by((rows, scale), 0), must_scale)
        for rows in (1, 20, 65)
        for scale in SCALES
    ]
    cases += plain("scale_flat", "scale_flat", args_scale_flat, (16, 4096, 65536), seeds=(0,))
    # -- prebuilt binaries
    cases += plain("gelu_ptx", "gelu_ptx", args_gelu, (16, 1024, 4096, 100000 - 100000 % 16), seeds=(0, 1), same_as="gelu_exact")
    cases += plain("softmax_ptx", "softmax_ptx", args_softmax, (1, 9, 130), seeds=(0, 1), same_as="softmax")
    cases += plain("axpy_ptx", "axpy_ptx", args_axpy, PTX_SIZES, seeds=(0, 1), check=lambda args, got: same_bytes(got, 2.0 * args[0] + args[1]))
    cases += plain("axpy_cubin", "axpy_cubin", args_axpy, PTX_SIZES, seeds=(0, 1), same_as="axpy_ptx")
    cases += plain("strided_copy", "strided_copy", args_strided_copy, [(rows, first) for rows in (1, 7, 33) for first in (0, 3, 8)], seeds=(0,), check=must_be_the_copy)
    # -- an extern's contraction
    cases += plain("fma_plain", "fma_plain", args_fma, (16, 1040, 65539), seeds=(0, 1), check=must_round_twice)
    cases += plain("fma_fused", "fma_fused", args_fma, (16, 1040, 65539), seeds=(0, 1), check=must_round_once)
    # -- strides that several views share
    for op in ("qkv_sum", "qkv_sum16"):
        cases += [Case(op, op, f"fused-{rows}-seed0", lambda rows=rows: args_qkv_fused(rows, 0), must_sum) for rows in (1, 7, 40)]
        cases += [Case(op, op, f"separate-{rows}-seed0", lambda rows=rows: args_qkv_separate(rows, 0), must_sum) for rows in (1, 7, 40)]
    # -- fixed arguments given per call: one binary (one entry) launched with the values of each call (i32 and i64, either sign, at the edges)
    for k, c in ((3, -2), (-1, 7), (0, 5), (2**31 - 1, -(2**40)), (-(2**31), 2**24)):
        cases += [
            Case("scale_add", "scale_add", f"k{k}-c{c}-{n}", lambda n=n: args_scale_add(n, 0), must_scale_add(k, c), given={"k": k, "c": c})
            for n in (1, 1000)
        ]
    # -- a dimension only the Out tensor determines: B is the size of the mask the call is given
    for op, sizes in (("key_mask", (8, 24)), ("key_mask_any", (1, 130, 1000))):
        cases += [
            Case(op, op, f"B{b}-n{n}", lambda n=n: (n_tok(n),), must_mask, may_be_zero=("mask",) if n >= b else (), outputs=mask_of(b))
            for b in sizes
            for n in (0, 5, b, b + 3)
        ]
    # -- Gluon kernels: one binary per bucket of the columns, over two views of one tensor and over two tensors with the same stride
    for op in ("row_dot", "row_dot_fma"):
        for c in (128, 256):
            cases += plain(op, f"{op}.Cb{c}", args_halves, [(rows, c, fused) for rows in (1, 7, 40) for fused in (True, False)], seeds=(0,), check=must_be_a_row_dot)
    # -- an implementation per architecture: the device's, which gives the bytes of its tiling declared alone
    cases += plain("row_sum", "row_sum", args_rows, (1, 2, 7, 40, 1000), seeds=(0, 1), check=must_be_this_tiling)
    # -- an Out that may be written over an input (MayAlias): launched apart here; in place in the plan residual_chain
    cases += plain("add_into", "add_into", args_add_into, (8, 24), seeds=(0, 1), check=must_add_into)
    # -- a 64-bit dimension scalar, null pointers (a Triton kernel and a prebuilt PTX that reads the bias only when it is not null), and the specialisation of
    # a lowered kernel for a first row that starts off 16 bytes (M3.5)
    cases += plain("add_one_wide", "add_one_wide", args_bytes, (1, 1000, 65539), seeds=(0,), check=must_add_one)
    for op in ("scale_null", "scale_null_ptx"):
        cases += plain(op, op, args_scale_null, (1, 1000, 65539), seeds=(0,), check=must_double)
    for op in ("scale_bias", "scale_bias_ptx"):
        cases += plain(op, op, args_scale_bias, (1, 1000, 65539), seeds=(0,), check=must_double_and_add)
    cases += plain("add_rows_ua", "add_rows__ua0", args_plane_rows, (5, 8, 13), seeds=(0,), check=must_add_rows)
    # -- generated ops: the patches of a 1-D convolution in both column orders, over channel-last views, offsets and contiguous tensors
    tap, channel = generated_ops()["im2col1d_tap"].name, generated_ops()["im2col1d_channel"].name
    cases += plain("im2col1d_tap", tap, args_channel_last, ((1, 1), (2, 19), (3, 100)), seeds=(0,), check=must_be_patches(7, 1, 3, (18, 0), "tap"))
    sizes = [(n, c, length, sliced) for n, c, length in ((1, 1, 1), (2, 40, 33), (3, 300, 64)) for sliced in (False, True)]
    cases += plain("im2col1d_channel", channel, args_ncl, sizes, seeds=(0,), check=must_be_patches(3, 2, 1, (2, 5), "channel"))
    # -- TMA descriptors (sm_90 and newer): the edge tiles of sizes that are no multiple of the block, a negative row coordinate (zeros), a block wider
    # than its box, a matmul of swizzled tiles, a descriptor of a view, a Gluon kernel; every map is encoded by the host from the tensor of the launch
    cases += plain("tile_copy", "tile_copy", args_tile, ((64, 64), (100, 72), (300, 520), (7, 8)), seeds=(0,), check=must_be_the_tile)
    cases += plain("shift_rows", "shift_rows", args_tile, ((1, 128), (3, 128)), seeds=(0,), check=must_be_shifted, may_be_zero=("y",))  # every row before the first
    cases += plain("shift_rows", "shift_rows", args_tile, ((65, 128), (200, 64)), seeds=(0,), check=must_be_shifted)
    cases += plain("wide_copy", "wide_copy", args_wide, ((32, 256), (33, 264), (96, 512)), seeds=(0,), check=must_be_the_tile)
    cases += plain("tma_matmul", "tma_matmul", args_tma_mm, ((128, 128, 64), (200, 136, 72), (64, 64, 512), (256, 384, 192)), seeds=(0,), check=must_be_a_matmul)
    cases += plain("tile_copy_view", "tile_copy_view", args_tile_view, (0, 8, 136), seeds=(0,), check=must_be_the_tile)
    cases += plain("gluon_tile_copy", "gluon_tile_copy", args_tile, ((64, 64), (130, 200)), seeds=(0,), check=must_be_the_tile)
    # -- generated ops: the overlap-add of a 1-D transposed convolution, f32 with a bias to [N, C, Lo] and bf16 to a channel-last [N, Lo, C]
    op = generated_ops()["col2im1d_channel"]
    sizes = [(1, 1, "contiguous"), (2, 33, "contiguous"), (2, 33, "offset"), (3, 50, "transposed"), (1, 7, "offset")]
    for c in (1, 24, 1100):  # a runtime channel count: one lane, one block, two blocks
        check = must_be_col2im(op, 4, 2, 1, (1, 1), 0, "channel", "ncl")
        cases += plain("col2im1d_channel", op.name, args_cols(F32, c, 4, True), sizes, seeds=(c,), check=check)
    op = generated_ops()["col2im1d_tap"]
    sizes = [(1, 1, "contiguous"), (2, 19, "transposed"), (3, 40, "transposed"), (2, 25, "offset")]
    cases += plain("col2im1d_tap", op.name, args_cols(BF16, 64, 7, False), sizes, seeds=(0,), check=must_be_col2im(op, 7, 3, 2, (2, 5), 1, "tap", "nlc"))
    # -- broadcasts along any axis: a mask of the keys per head over [4, L, L], a row per chunk over the middle axis, a causal mask from coordinates
    cases += plain("key_mask_heads", "key_mask_heads", args_heads, (1, 7, 33, 130), seeds=(0,), check=must_mask_keys)
    cases += plain("middle_rows", "middle_rows", args_middle, ((1, 1, 1), (2, 5, 7), (3, 40, 64)), seeds=(0,), check=must_scale_the_middle)
    cases += plain("causal_heads", "causal_heads", lambda length, seed: args_heads(length, seed)[:1], (1, 7, 33), seeds=(0,), check=must_be_causal)
    # -- IEEE math: inline PTX of CUDA's expf, sqrtf, rsqrtf, sinf, torch's silu and IEEE division, on random bit patterns; a row kernel per bucket
    cases += plain("math_ieee", "math_ieee", lambda n, seed: (f32_words(n, seed),), (6, 1000, 1 << 20), seeds=(0, 1), check=must_be_torchs_exp)
    cases += plain("div_ieee", "div_ieee", lambda n, seed: (f32_words(n, seed), f32_words(n, seed + 7)), (6, 1000, 1 << 20), seeds=(0, 1), check=must_divide)
    for cols in (96, 1000):
        cases += plain("periodic", f"periodic.Db{cols}", args_periodic, ((1, cols), (40, cols)), seeds=(0,), check=must_be_periodic)
    # -- tanh: libdevice's tanhf (FTZ) on random bit patterns; a bias and a tanh of bf16 rows in IEEE math
    tanh_check = must_be_torchs_tanh_but_on_a_subnormal
    cases += plain("tanh_fast", "tanh_fast", lambda n, seed: (f32_words(n, seed),), (6, 1000, 1 << 20), seeds=(0, 1), check=tanh_check)
    cases += plain("tanh_rows", "tanh_rows", args_tanh_rows, (1, 7, 300), seeds=(0,), check=must_be_a_tanh_of_rows)
    # -- the primitives of notes 15 to 17: CUDA's erff, an fma, CUDA's negation, an rmsnorm whose sum of squares is an ordered fma sum
    prims = primitive_ops()
    erf_check = must_be_the_reference(prims["erf_ieee"], torch_has_cudas_erff)
    cases += plain("erf_ieee", "erf_ieee", lambda n, seed: (f32_words(n, seed),), (6, 1000, 1 << 20), seeds=(0, 1), check=erf_check)
    fma_args = lambda n, seed: (f32_words(n, seed), f32_words(n, seed + 3), f32_words(n, seed + 5))  # noqa: E731
    cases += plain("fma3", "fma3", fma_args, (6, 1000, 1 << 20), seeds=(0,), check=must_be_the_reference(prims["fma3"]))
    cases += plain("neg_f32", "neg_f32", lambda n, seed: (f32_words(n, seed),), (6, 1 << 20), seeds=(0,), check=must_be_the_reference(prims["neg_f32"]))
    rms_check = must_be_the_reference(prims["rmsnorm_ordered"])
    cases += plain("rmsnorm_ordered", "rmsnorm_ordered", args_rmsnorm_ordered, (1, 7, 300), seeds=(0,), check=rms_check)
    # -- warp-specialised kernels (sm_90 and newer; the tcgen05 matmuls on sm_100 and sm_103): launched with the block of all their partitions
    cases += plain("ws_scale", "ws_scale", args_tile, ((64, 64), (130, 200), (256, 512)), seeds=(0,), check=must_be_scaled)
    mm_sizes = ((128, 128, 64), (200, 136, 72), (64, 64, 512), (256, 384, 192))
    for key in ("tl_ws_matmul", "ws_matmul", "ws_matmul_wide"):
        cases += plain(key, key, args_tma_mm, mm_sizes, seeds=(0,), check=must_be_a_matmul)
    # -- launch shapes (sm_90 and newer): a grid that multiplies two dimensions, a persistent grid (one program per SM), a configuration per bucket,
    # thread-block clusters (a Triton kernel of two CTAs per program, a prebuilt PTX that reads its partner's shared memory), a global scratch
    # (device-side TMA descriptors), each the bytes of torch's arithmetic
    cases += plain("product_scale", "product_scale", args_flat, ((1, 1), (7, 300), (513, 515)), seeds=(0,), check=must_be(lambda x: x * 2 + 1))
    cases += plain("persistent_scale", "persistent_scale", args_flat, ((1,), (30 * 1024 + 1,), (1 << 22,)), seeds=(0,), check=must_be(lambda x: x * 2 + 0.25))
    cases += plain("persistent_pinned", "persistent_pinned", args_flat, ((1000,), (70000,)), seeds=(0,), check=must_be(lambda x: x * 2 + 0.25))
    for rows in (64, 4096):
        cases += plain("rows_by_bucket", f"rows_by_bucket.TB{rows}", args_flat, ((rows, 128),), seeds=(0, 1), check=must_be(lambda x: x - x.max(dim=1, keepdim=True).values))
    cases += plain("cluster_scale", "cluster_scale", args_flat, ((1,), (1000,), (65537,)), seeds=(0,), check=must_be(lambda x: x * 2 + 1))
    # (one element: block 0 reads block 1's shared memory, which holds no element of x, so y is a zero, rank 0 added)
    cases += plain("cluster_swap", "cluster_swap", args_flat, ((1,),), seeds=(0,), check=must_be(swap_reference), may_be_zero=("y",))
    cases += plain("cluster_swap", "cluster_swap", args_flat, ((200,), (1000,), (70000,)), seeds=(0,), check=must_be(swap_reference))
    cases += plain("desc_scale", "desc_scale", args_flat, ((1, 64), (100, 64), (1000, 64)), seeds=(0,), check=must_be(lambda x: x * 2))
    cases += plain("pdl_scale", "pdl_scale", args_flat, ((1,), (1000,), (65537,)), seeds=(0,), check=must_be(lambda x: x * 2 + 1))
    cases += plain("cluster_pdl_scale", "cluster_pdl_scale", args_flat, ((1,), (1000,), (65537,)), seeds=(0,), check=must_be(lambda x: x * 2 + 1))
    # -- CuTe DSL kernels (cute_kernels.py, with the DSL and the CUTLASS examples): one binary per bucket, each launched with the parameters, grid and
    # cluster of the compiled host function (pointers, the TMA descriptors the DSL encoded, constant bytes)
    for rows in (64, 4096):
        cases += plain("cute_add", f"cute_add.R{rows}", args_cute_rows(F16, 2), (rows,), seeds=(0, 1), check=must_add)
        cases += plain("cute_leaky_relu", f"cute_leaky_relu.R{rows}", args_cute_rows(F32, 1), (rows,), seeds=(0,))
    for m in (256, 1024, 4096):
        cases += plain("cute_add_mn", f"cute_add_mn.M{m}", args_cute_mn, (m,), seeds=(0,), check=must_add)
        cases += plain("cute_gemm", f"cute_gemm.M{m}", args_cute_gemm, (m,), seeds=(0, 1), check=must_be_a_matmul)
        cases += plain("cute_gemm_dense", f"cute_gemm_dense.M{m}", args_cute_gemm, (m,), seeds=(0,), check=must_be_a_matmul)
    return cases


def swap_reference(x):
    import launch_kernels as lk

    return lk.swap_reference(x)


def scratch_bytes(op, args):
    """The global scratch a launch of ``op`` on ``args`` is given (``global_scratch`` per CTA of its grid of programs; 0 for a kernel without one), what
    the Rust gate allocates for the case."""
    from tilefish.runtime import _prepare, _target

    prep = _prepare(_target(op), tuple(args), {})
    return prep.spec.global_scratch * math.prod(prep.grid) * prep.spec.num_ctas


OPTION_N, OPTION_K = 1024, 4096
ODD_N, ODD_K = 96, 9  # a K whose rows do not start on 16 bytes
OPTION_SHAPES = {"gemm_torch": (OPTION_N, OPTION_K), "gemm_imported": (OPTION_N, OPTION_K), "gemm_k9": (ODD_N, ODD_K)}


def option_ops():
    """``{name: library op}`` of the options of a GEMM declaration, for the device this runs on: ``gemm_torch`` (``heuristic="torch"``, torch's
    reduction) and ``gemm_imported`` (``algos=``: the torch posture's algorithm with a split-K whose partial sums are bf16, OUTPUT_TYPE at M = 32
    and INPLACE at M = 64, and the posture's own at M = 320; ``allow_bf16_reduction=True``). Empty when the library takes no such split-K here."""
    from tilefish import Dim, Tensor, _cublaslt, bf16, f32

    M = Dim("M", buckets=list(GEMM_M))
    configs = {}
    for m, scheme in zip(GEMM_M, (4, 1, None)):
        base = _cublaslt.algo_info(
            _cublaslt.pin_algo(m, OPTION_N, OPTION_K, True, heuristic="torch", allow_bf16_reduction=True, workspace_bytes=1 << 20).algo_hex
        )
        if scheme is None:
            configs[(m, OPTION_N, OPTION_K, True)] = base
            continue
        for splitk in (2, 3, 4):
            cfg = {**base, "splitk_num": splitk, "reduction_scheme": scheme}
            try:
                _cublaslt.check_algo(m, OPTION_N, OPTION_K, True, _cublaslt.encode_algo(cfg), workspace_bytes=1 << 20, allow_bf16_reduction=True)
            except tilefish.TilefishRuntimeError:
                continue
            configs[(m, OPTION_N, OPTION_K, True)] = cfg
            break
        else:
            return {}
    major, minor = torch.cuda.get_device_capability()
    table = tilefish.AlgoTable(f"sm_{major * 10 + minor}", torch.cuda.get_device_properties(0).multi_processor_count, _cublaslt.version(), configs)

    def declare(name, n=OPTION_N, k=OPTION_K, **kw):
        @tilefish.library(name, acc=f32, impl="cublaslt.gemm_bias", **kw)
        def gemm_bias(a: Tensor[M, k, bf16], b: Tensor[n, k, bf16], bias: Tensor[n, bf16]) -> Tensor[M, n, bf16]: ...

        return gemm_bias

    return {
        "gemm_torch": declare("gemm_torch", heuristic="torch", allow_bf16_reduction=True),
        "gemm_imported": declare("gemm_imported", algos=table, allow_bf16_reduction=True, workspace_bytes=1 << 20),
        "gemm_k9": declare("gemm_k9", ODD_N, ODD_K, heuristic="torch", allow_bf16_reduction=True),
    }


def option_cases(declared):
    return [
        Case(name, f"{name}.M{m}", f"seed{seed}", lambda spec=(m, *OPTION_SHAPES[name], True), seed=seed: operands(spec, seed), kind="gemm")
        for name in OPTION_SHAPES
        if name in declared
        for m in GEMM_M
        for seed in (0,)
    ]


# (name: (dtype, out, layout, bias, N, K, options)): GEMMs of the forms of section 9.2 of the manifest schema, on a fresh export
F16_FORMS = {
    "gemm_f16_tn": ("f16", "f16", "TN", False, 3072, 1024, {"workspace_bytes": 64 << 20}),
    "gemm_f16_nn_bias": ("f16", "f16", "NN", True, 1536, 7168, {"heuristic": "torch", "allow_f16_reduction": True}),
    "gemm_f16_f32": ("f16", "f32", "TN", True, 1024, 3072, {}),
    "gemm_bf16_nn_f32": ("bf16", "f32", "NN", False, 640, 96, {}),
    "gemm_f16_t16": ("f16", "f16", "TN", True, 1536, 3072, {"sm_count_target": 16}),  # pinned for a partition of 16 SMs (section 9.3)
    # f32 operands and result, TF32 off (section 9.2)
    "gemm_f32_tn": ("f32", "f32", "TN", False, 3072, 1024, {}),
    "gemm_f32_tn_bias": ("f32", "f32", "TN", True, 1024, 3072, {"workspace_bytes": 64 << 20}),
    "gemm_f32_nn_bias": ("f32", "f32", "NN", True, 1536, 7168, {"heuristic": "torch", "allow_f32_reduction": True}),
    "gemm_f32_tn_torch": ("f32", "f32", "TN", False, 1024, 4096, {"heuristic": "torch", "allow_f32_reduction": True}),
    # a stored [K, M] (the layouts TT and NT), of every operand type
    "gemm_bf16_tt": ("bf16", "bf16", "TT", False, 1024, 1024, {"heuristic": "torch", "allow_bf16_reduction": True}),
    "gemm_f16_nt_bias": ("f16", "f16", "NT", True, 1536, 3072, {}),
    "gemm_f32_tt_k8": ("f32", "f32", "TT", False, 1024, 8, {"heuristic": "torch", "allow_f32_reduction": True}),
    "gemm_f32_nt": ("f32", "f32", "NT", True, 96, 672, {}),
}


def f16_ops():
    """``{name: library op}`` of :data:`F16_FORMS`, over the buckets ``GEMM_M`` of ``M``."""
    from tilefish import Dim, Tensor, bf16, f16, f32

    M = Dim("M", buckets=list(GEMM_M))
    types = {"bf16": bf16, "f16": f16, "f32": f32}
    out = {}
    for name, (dtype, result, layout, bias, n, k, kw) in F16_FORMS.items():
        t, d = types[dtype], types[result]
        b0, b1 = (n, k) if layout[0] == "T" else (k, n)
        a0, a1 = (M, k) if layout[1] == "N" else (k, M)
        impl = "cublaslt.gemm_bias" if bias else "cublaslt.gemm"
        if bias:

            def fn(a: Tensor[a0, a1, t], b: Tensor[b0, b1, t], bias: Tensor[n, d]) -> Tensor[M, n, d]: ...

        else:

            def fn(a: Tensor[a0, a1, t], b: Tensor[b0, b1, t]) -> Tensor[M, n, d]: ...

        out[name] = tilefish.library(name, acc=f32, impl=impl, layout=layout, **kw)(fn)
    return out


def f16_operands(name, m, seed):
    dtype, result, layout, bias, n, k, _ = F16_FORMS[name]
    t, d = TORCH_OF[dtype], TORCH_OF[result]
    a = randn((m, k) if layout[1] == "N" else (k, m), t, seed + m)
    b = randn((n, k) if layout[0] == "T" else (k, n), t, seed + m + 1, scale=1 / k**0.5)
    return (a, b, randn((n,), d, seed + m + 2)) if bias else (a, b)


def must_be_torchs(layout):
    """The ``"torch"`` posture's result is ``torch.addmm`` (``torch.mm`` without a bias) byte for byte, in f16, or in f32 with TF32 off."""

    def check(args, got):
        a, b, *bias = args
        rhs = b.t() if layout[0] == "T" else b
        a = a if layout[1] == "N" else a.t()  # a stored [K, M]: torch's mm of the transposed view
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            want = torch.addmm(bias[0], a, rhs) if bias else torch.mm(a, rhs)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        assert same_bytes(got, want), f"not torch.{'addmm' if bias else 'mm'}'s bytes"

    return check


# (name: (dtype, layout, epilogue, beta, N, K, options)): GEMMs with a cuBLASLt epilogue (impl cublaslt.matmul, section 9.5 of the manifest schema), on
# a fresh export; each pin is verified at the export and records a canary (but the one with canary=False), which every load in Rust and C++ runs
MATMUL_FORMS = {
    "mm_none": ("f16", "NT", "none", 0, 1024, 1024, {}),
    "mm_bias": ("bf16", "TN", "bias", 0, 1536, 512, {}),
    "mm_relu": ("f16", "TN", "relu", 0, 3072, 1024, {}),
    "mm_relu_bias": ("bf16", "TN", "relu_bias", 0, 1024, 3072, {"heuristic": "torch", "allow_bf16_reduction": True}),
    "mm_none_c": ("bf16", "TN", "none", 1, 1024, 3072, {}),
    "mm_bias_c": ("f16", "TN", "bias", 1, 1536, 512, {}),
    "mm_relu_c": ("f16", "NN", "relu", 1, 3072, 1024, {"heuristic": "torch"}),
    "mm_relu_bias_c": ("bf16", "TN", "relu_bias", 1, 3072, 1024, {"sm_count_target": 16}),
    "mm_relu_tt_c": ("bf16", "TT", "relu", 1, 1024, 1024, {}),
    # no canary, and contract="measured-exact" declared: a bias (not a ReLU, which cuBLASLt 12.8.4 computes with a NaN to 0 on sm_120, binary-defined)
    "mm_bias_plain": ("f16", "TN", "bias", 0, 1536, 512, {"canary": False, "contract": "measured-exact"}),
}


def matmul_op(name, dtype, layout, epilogue, beta, n, k, M, **kw):
    """A ``cublaslt.matmul`` over ``M``: ``a`` (``[M, K]``, ``[K, M]`` for TT and NT), ``b`` (``[N, K]``, ``[K, N]`` for NN and NT), the ``bias [N]`` of an
    epilogue with one and ``c [M, N]`` of ``beta`` 1, to ``[M, N]``, all of ``dtype``."""
    import inspect

    from tilefish import bf16, f16, f32

    t = {"bf16": bf16, "f16": f16}[dtype]
    params = {
        "a": tilefish.Tensor[M, k, t] if layout[1] == "N" else tilefish.Tensor[k, M, t],
        "b": tilefish.Tensor[n, k, t] if layout[0] == "T" else tilefish.Tensor[k, n, t],
    }
    if epilogue in ("bias", "relu_bias"):
        params["bias"] = tilefish.Tensor[n, t]
    if beta:
        params["c"] = tilefish.Tensor[M, n, t]

    def fn(*args): ...

    fn.__signature__ = inspect.Signature(
        [inspect.Parameter(p, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=v) for p, v in params.items()],
        return_annotation=tilefish.Tensor[M, n, t],
    )
    return tilefish.library(name, acc=f32, impl="cublaslt.matmul", epilogue=epilogue, beta=beta, layout=layout, **kw)(fn)


def matmul_ops():
    """``{name: library op}`` of :data:`MATMUL_FORMS`, over the buckets ``GEMM_M`` of ``M``."""
    from tilefish import Dim

    M = Dim("M", buckets=list(GEMM_M))
    return {name: matmul_op(name, dtype, layout, ep, beta, n, k, M, **kw) for name, (dtype, layout, ep, beta, n, k, kw) in MATMUL_FORMS.items()}


def matmul_operands(name, m, seed):
    dtype, layout, epilogue, beta, n, k, _ = MATMUL_FORMS[name]
    t = TORCH_OF[dtype]
    out = [randn((m, k) if layout[1] == "N" else (k, m), t, seed + m), randn((n, k) if layout[0] == "T" else (k, n), t, seed + m + 1, scale=1 / k**0.5)]
    if epilogue in ("bias", "relu_bias"):
        out.append(randn((n,), t, seed + m + 2))
    if beta:
        out.append(randn((m, n), t, seed + m + 3))
    return tuple(out)


def must_be_nonnegative(args, got):
    """A ReLU epilogue leaves no negative element (on these operands, no NaN either)."""
    assert bool((got.float() >= 0).all()), "a ReLU epilogue left a negative element"


def matmul_cases(declared):
    return [
        Case(
            name,
            f"{name}.M{m}",
            "seed0",
            lambda name=name, m=m: matmul_operands(name, m, 0),
            kind="gemm",
            check=must_be_nonnegative if MATMUL_FORMS[name][2].startswith("relu") else None,
        )
        for name in MATMUL_FORMS
        if name in declared
        for m in GEMM_M
    ]


def conv_ops():
    """The cuDNN convolutions of ``conv_kernels`` (both APIs, both layouts, one and two spatial axes, f16, bf16 and f32)."""
    import conv_kernels as ck

    return dict(ck.CONVS)


def conv_cases(declared):
    import conv_kernels as ck

    out = []
    for name, op in ck.CONVS.items():
        if name not in declared:
            continue
        bucketed = any(d.free_dims() for p in op.signature.params for d in p.type.shape)
        for values in ({"T": 64}, {"T": 646}) if bucketed else ({},):
            stem = name + "".join(f".{k}{v}" for k, v in values.items())
            out.append(Case(name, stem, "seed0", lambda op=op, values=values: ck.operands(op, values, seed=len(op.name)), kind="conv"))
    return out


def f16_cases(declared):
    return [
        Case(
            name,
            f"{name}.M{m}",
            "seed0",
            lambda name=name, m=m: f16_operands(name, m, 0),
            kind="gemm",
            check=must_be_torchs(F16_FORMS[name][2]) if F16_FORMS[name][6].get("heuristic") == "torch" else None,
        )
        for name in F16_FORMS
        if name in declared
        for m in GEMM_M
    ]


def gemm_cases():
    return [
        Case(
            gemm_name(n, k, bias),
            f"{gemm_name(n, k, bias)}.M{m}",
            f"seed{seed}",
            lambda spec=(m, n, k, bias), seed=seed: operands(spec, seed),
            kind="gemm",
        )
        for n, k in GEMM_SHAPES
        for bias in (False, True)
        for m in GEMM_M
        for seed in (0,)
    ]


# -- views and bytes -------------------------------------------------------------------------------------------------------------------------


def raw(t):
    """The bytes of a tensor as one contiguous tensor (a tensor of any rank, a scalar too)."""
    return t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()


def is_view(t):
    """Whether Rust is given the storage and builds the view over it (anything that is not a plain tensor of its own contiguous storage)."""
    return bool(t._is_view() or not t.is_contiguous() or t.storage_offset() != 0)


def storage_bytes(t):
    """The bytes of the whole storage that ``t`` is a view of."""
    storage = t.untyped_storage()
    everything = torch.empty(0, dtype=torch.uint8, device=t.device).set_(storage, 0, (storage.nbytes(),))
    return everything.cpu().numpy().tobytes()


def describe(t):
    """``(fields of its tensor entry, the bytes of its files)``: a plain tensor, or a view of its whole storage."""
    if is_view(t):
        data = storage_bytes(t)
        return {"shape": list(t.shape), "strides": [int(s) for s in t.stride()], "offset": int(t.storage_offset()), "nbytes": len(data)}, data
    data = raw(t)
    return {"shape": list(t.shape), "nbytes": len(data)}, data


def expected_pin(manifest_dir):
    """The digest ``expected.json`` (next to the fixture directories, which the Rust tests check as well) has for a fixture directory."""
    expected = pathlib.Path(manifest_dir).resolve().parent / "expected.json"
    try:
        return json.loads(expected.read_text())["fixtures"][pathlib.Path(manifest_dir).resolve().name]["manifest_digest"]
    except (OSError, KeyError, ValueError):
        sys.exit(f"--manifest needs --pin <the manifest's digest> ({expected} has none for {manifest_dir})")


def library_abi(op):
    """``(tensors, inputs, outputs)`` of a library op, like ``abi_of``: the pointers ``a``, ``b``, ``bias`` when it has one, and ``out``."""
    names = [p.name for p in op.signature.params]
    return [(n, "in") for n in names] + [("out", "out")], names, ["out"]


def prepare(work, manifest_dir=None, pin=None):
    work = pathlib.Path(work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    major, minor = torch.cuda.get_device_capability()
    cap = major * 10 + minor
    arch = f"sm_{cap}"
    sources = work / "sources"
    if manifest_dir is not None:  # the prebuilt sources the manifest was made from (the PTX of a Triton build, a cubin): declared as they are
        committed = pathlib.Path(manifest_dir).resolve().parent / "sources" / pathlib.Path(manifest_dir).resolve().name
        if committed.is_dir():
            shutil.copytree(committed, sources)
    declared = {**ops(), **gpu_ops(sources, cap, reuse=manifest_dir is not None), **library_ops()}
    if manifest_dir is None:  # (a committed fixture has none of them: the GEMMs of other options, the Gluon kernels)
        declared.update(option_ops())
        declared.update(gluon_ops())
        declared.update(per_arch_ops())
        declared.update(given_ops())
        declared.update(generated_ops())
        declared.update(f16_ops())
        declared.update(tma_ops())
        declared.update(broadcast_ops())
        declared.update(ieee_ops())
        declared.update(tanh_ops())
        declared.update(primitive_ops())
        declared.update(ws_ops())
        declared.update(conv_ops())
        declared.update(launch_ops())
        declared.update(matmul_ops())
        declared.update(cute_ops())
    all_ops = list(declared.values())
    if manifest_dir is None:
        manifest = runtime.export(all_ops, work / "manifest", arch=cap)
        manifest_ref = "manifest"
    else:
        manifest = Manifest.load(manifest_dir, pin=pin or expected_pin(manifest_dir))  # the emitter and the replay both take a pinned manifest
        manifest_ref = str(pathlib.Path(manifest_dir).resolve())
    digest = manifest.digest
    directory = manifest_dir or work / "manifest"
    # embedded: the generated module also carries the manifest and the cubins (include_bytes!), which the Rust test runs too
    rust.emit(manifest, work / "generated.rs", ops=all_ops, embed=True)
    cpp.emit(manifest, work / "generated.hpp", ops=all_ops, embed=True)  # and generated_embedded.cpp: the C++ gate's launchers
    cases, skipped, tensors_total = [], [], 0
    for case in [*build_cases(), *gemm_cases(), *option_cases(declared), *f16_cases(declared), *conv_cases(declared), *matmul_cases(declared)]:
        if manifest.get(case.stem, arch) is None and manifest.library_entry(case.stem, arch) is None:
            skipped.append(case.stem)
            continue
        op = declared[case.op]
        library = case.kind in ("gemm", "conv")
        tensors, inputs, outputs = library_abi(op) if library else abi_of(op)
        (work / "cases" / case.id).mkdir(parents=True)
        args = case.make()
        # an argument that is a view is given as it is (a strided pointer only reads); a plain tensor is cloned, so an in-place one keeps its input
        given = [a if is_view(a) else a.clone() for a in args]
        extra = {} if case.outputs is None else {"outputs": case.outputs(args)}
        result = tilefish.run(op, *given, mode="replay", manifest=directory, pin=digest, **(case.given or {}), **extra)
        results = [] if result is None else (list(result) if isinstance(result, tuple) else [result])
        assert len(results) == len(outputs), (case.id, len(results), outputs)
        if library:  # the pin made in memory runs the algorithm the manifest records: the same bytes
            assert same_bytes(results[0], tilefish.run(op, *given)), f"{case.id}: replay and jit differ"
        verify(case, declared, args, results, directory, digest)
        post = {**dict(zip(inputs, given)), **dict(zip(outputs, results))}
        entries = []
        for name, access in tensors:
            t = post[name]
            fields, expect = describe(t)
            entry = {"name": name, "role": access, "dtype": DTYPES[t.dtype], **fields, "expect": f"cases/{case.id}/{name}.expect.bin"}
            (work / entry["expect"]).write_bytes(expect)
            if access != "out":
                entry["input"] = f"cases/{case.id}/{name}.in.bin"
                (work / entry["input"]).write_bytes(describe(args[inputs.index(name)])[1])
            if name in case.may_be_zero:
                entry["may_be_zero"] = True
            entries.append(entry)
        tensors_total += len(entries)
        record = {"id": case.id, "launcher": rust._camel(case.stem), "stem": case.stem, "kind": case.kind, "tensors": entries}
        lib_entry = manifest.library_entry(case.stem, arch) if case.kind == "gemm" else None
        if lib_entry is not None and lib_entry["impl"] == "cublaslt.matmul":  # what the C++ gate holds tilefish_gemm_epilogue to
            record["epilogue"], record["beta"], record["canary"] = lib_entry["epilogue"], lib_entry["beta"], "canary" in lib_entry
        if case.given:
            record["given"] = case.given
        if not library and getattr(op, "global_scratch", 0):  # the scratch tensor a launch of the case is given (the Rust test allocates it)
            record["global_scratch"] = scratch_bytes(op, given)
        cases.append(record)
    if not cases:
        sys.exit(f"no case has a binary in the manifest for {arch}")
    doc = {"arch": arch, "digest": digest, "manifest": manifest_ref}
    versions = sorted({e["cublaslt_version"] for e in manifest.library_entries if e["arch"] == arch and "cublaslt_version" in e})
    if versions:
        doc["cublaslt_version"] = versions[0] if len(versions) == 1 else versions
    cudnn = sorted({e["cudnn_version"] for e in manifest.library_entries if e["arch"] == arch and "cudnn_version" in e})
    if cudnn:
        doc["cudnn_version"] = cudnn[0]
    doc["cases"] = cases
    (work / "cases.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    note = f" ({len(skipped)} cases skipped: the manifest has no binary of {sorted(set(skipped))[:6]}...)" if skipped else ""
    print(f"prepared {len(cases)} cases ({tensors_total} tensors) for {arch}, manifest digest {digest}{note}", file=sys.stderr)


def verify(case, declared, args, results, directory, digest):
    """What Python holds true of the result, beyond the bytes Rust must reproduce."""
    if case.check is not None:
        case.check(tuple(args), results[0])
    if case.same_as is not None:  # the PTX of a Triton build (or a cubin made from a PTX) gives the bytes of the other path
        other = tilefish.run(declared[case.same_as], *[a if is_view(a) else a.clone() for a in args], mode="replay", manifest=directory, pin=digest)
        assert same_bytes(results[0], other), f"{case.id}: not the bytes of {case.same_as}"


# -- launch plans ------------------------------------------------------------------------------------------------------------------------------


def pm_stages():
    import plan_model as pm

    return pm.STAGES


def stage_cases(directory, pin):
    """The cases of the three stages of ``plan_model`` (``M`` in every bucket, two values of ``n``): ``[(stage, make_cases)]``, the inputs of a stage the
    outputs of Python's replay of the stage before (each on its own arena). The same three stages on one shared arena (``share_arena``) must give the
    same bytes, or the gate is not prepared."""
    import plan_model as pm

    weights = pm.weights(seed=5)
    opts = dict(mode="replay", plan=directory, pin=pin)
    shared = runtime.share_arena(pm.STAGES, **opts)
    cases = {g.name: [] for g in pm.STAGES}
    for m in pm.BUCKETS:
        for n in (m, m // 3 + 1):
            label = f"M{m}-n{n}"
            x = pm.activations(m, seed=200 + m + n)
            nt = torch.tensor([n], dtype=I32, device="cuda")
            w = {k: weights[k] for k in pm.STAGE_WEIGHTS["stage_attn"]}
            a = tilefish.run(pm.stage_attn, x, nt, *w.values(), **opts)
            cases["stage_attn"].append((label, {"x": x, "n": nt, **w}))
            w = {k: weights[k] for k in pm.STAGE_WEIGHTS["stage_mix"]}
            r, h2 = tilefish.run(pm.stage_mix, a, x, *w.values(), **opts)
            cases["stage_mix"].append((label, {"a": a, "x": x, **w}))
            w = {k: weights[k] for k in pm.STAGE_WEIGHTS["stage_ffn"]}
            y = tilefish.run(pm.stage_ffn, r, h2, *w.values(), **opts)
            cases["stage_ffn"].append((label, {"r": r, "h2": h2, **w}))
            sa = shared.run(pm.stage_attn, x, nt, *[weights[k] for k in pm.STAGE_WEIGHTS["stage_attn"]])
            sr, sh2 = shared.run(pm.stage_mix, sa, x, *[weights[k] for k in pm.STAGE_WEIGHTS["stage_mix"]])
            sy = shared.run(pm.stage_ffn, sr, sh2, *[weights[k] for k in pm.STAGE_WEIGHTS["stage_ffn"]])
            for what, got, want in (("a", sa, a), ("r", sr, r), ("h2", sh2, h2), ("y", sy, y)):
                if not same_bytes(got, want):
                    raise RuntimeError(f"{label}: the stages on one shared arena give other bytes for '{what}' than on separate arenas")
    return [(g, lambda name=g.name: cases[name]) for g in pm.STAGES]


def plan_graphs():
    """``(name, graph, reuse, the arguments of each case)``: the plans the gate exports. A case is ``(label, {parameter: tensor})``, the
    parameters in the order of the graph's signature (a ``DevScalar`` as a CUDA tensor of one element)."""
    import plan_model as pm

    weights = pm.weights()
    n_values = {32: (32, 5), 64: (64, 17), 128: (128, 77)}  # all the keys, and some of them

    def block_cases():
        out = []
        for m in pm.BUCKETS:
            for n in n_values[m]:
                x = pm.activations(m, seed=m + n)
                out.append((f"M{m}-n{n}", {"x": x, "n": torch.tensor([n], dtype=I32, device="cuda"), **weights}))
        return out

    layers = 4
    deep = pm.deep_block(layers)
    _, stacked = pm.stacked_weights(layers)

    def deep_cases():
        out = []
        for m in pm.BUCKETS:
            for n in (m - 3, m // 2):
                x = pm.activations(m, seed=60 + m + n)
                out.append((f"M{m}-n{n}", {"x": x, "n": torch.tensor([n], dtype=I32, device="cuda"), **stacked}))
        return out

    def prebuilt_cases():
        out = []
        for b in (8, 24):
            for seed in (0, 1):
                args = {"x": randn((b, 64), F32, seed=b + seed), "y": randn((b, 64), F32, seed=b + seed + 1), "w": randn((b, 128), BF16, seed=b + seed + 2)}
                out.append((f"B{b}-seed{seed}", args))
        return out

    def accumulate_cases():
        out = []
        for q in (16, 32):
            for seed in (0, 1):
                out.append((f"Q{q}-seed{seed}", {"a": randn((q, 128), F32, seed=q + seed), "state": randn((q, 128), F32, seed=q + seed + 7)}))
        return out

    import gluon_kernels as gk
    import gpu_kernels_p4 as p4
    import per_arch_kernels as pk

    def scaled_cases():
        return [(f"Rb{rb}-seed{seed}", {"x": randn((rb, 1024), F32, seed=40 + rb + seed)}) for rb in (8, 24) for seed in (0, 1)]

    def fused_qkv_cases():
        return [(f"Rb{rb}-seed{seed}", {"x": randn((rb, 768), BF16, seed=rb + seed)}) for rb in (8, 24) for seed in (0, 1)]

    def halves_dot_cases():
        return [(f"Rb{rb}-seed{seed}", {"x": randn((rb, 256), F32, seed=rb + seed)}) for rb in (8, 24) for seed in (0, 1)]

    def mask_rows_cases():
        return [
            (f"Rb{rb}-n{n}", {"x": randn((rb, 64), F32, seed=rb + n), "n": torch.tensor([n], dtype=I32, device="cuda")})
            for rb in (8, 24)
            for n in (0, 5, rb)
        ]

    import gpu_kernels_p5 as p5

    def copy_cases():
        return [
            (f"Rb{rb}-seed{seed}", {"x": randn((2, rb, 64), F32, seed=rb + seed), "state": randn((rb, 64), F32, seed=rb + seed + 9)})
            for rb in (8, 24)
            for seed in (0, 1)
        ]

    def view_cases():
        return [(f"Rb{rb}-seed{seed}", {"x": randn((2, rb, 64), F32, seed=rb + seed + 30)}) for rb in (8, 24) for seed in (0, 1)]

    def residual_cases():
        return [(f"Rb{rb}-seed{seed}", {"x": randn((rb, 64), F32, seed=rb + seed)}) for rb in (8, 24) for seed in (0, 1)]

    import gpu_kernels_p6 as p6

    def weighted_cases():  # the same weights in every case (what a host binds once), another input each time
        w, b = randn((16, 64), F32, seed=70), randn((16, 64), F32, seed=71)
        return [(f"seed{seed}", {"x": randn((16, 64), F32, seed=72 + seed), "w": w, "b": b}) for seed in range(3)]

    def given_cases():
        return [(f"Rg{rg}-seed{seed}", {"x": randn((rg, 64), F32, seed=80 + rg + seed)}) for rg in (8, 24) for seed in (0, 1)]

    tma = []
    if tma_capable():  # TMA descriptors in steps: of arena buffers and of the caller's output, and of a view of the caller's input
        import tma_kernels as tk

        def chain_cases():
            return [(f"Rb{rb}-seed{seed}", {"x": randn((rb, 256), F16, seed=90 + rb + seed)}) for rb in (64, 192) for seed in (0, 1)]

        def tma_view_cases():
            return [(f"Rb{rb}-seed{seed}", {"x": randn((rb, 512), F16, seed=95 + rb + seed)}) for rb in (64, 192) for seed in (0, 1)]

        tma = [
            ("tma_chain", tk.tma_chain, False, chain_cases),
            ("tma_chain-reuse", tk.tma_chain, True, chain_cases),
            ("tma_view", tk.tma_view, False, tma_view_cases),
        ]
        # warp-specialised steps: a block of all the partitions of the kernel, next to a plain step's (and, with tcgen05, two of them)
        import ws_kernels as wk

        def ws_chain_cases():
            return [(f"Rb{rb}-seed{seed}", {"x": randn((rb, 256), F16, seed=100 + rb + seed)}) for rb in (64, 192) for seed in (0, 1)]

        def ws_mm_cases():
            b = randn((128, 192), F16, seed=110, scale=0.5)
            return [(f"Mb{mb}-seed{seed}", {"a": randn((mb, 192), F16, seed=111 + mb + seed, scale=0.5), "b": b}) for mb in (128, 256) for seed in (0, 1)]

        tma.append(("ws_chain", wk.ws_chain, False, ws_chain_cases))
        if wk.tcgen05(torch.cuda.get_device_capability()):
            tma.append(("ws_mm_chain", wk.ws_mm_chain, False, ws_mm_cases))
        # launch shapes in steps: a grid that multiplies, a persistent grid, a configuration per bucket, clusters (a Triton step and a prebuilt
        # one), and two steps whose global scratch is the plan's workspace
        import launch_kernels as lk

        def grid_cases():
            return [(f"Rb{r}-Cb{c}", {"x": randn((r, c), F32, seed=130 + r + c)}) for r in (8, 33) for c in (32, 100)]

        def flat_cases():
            return [(f"Nb{n}-seed{seed}", {"x": randn((n,), F32, seed=140 + n % 97 + seed)}) for n in (1000, 70000) for seed in (0, 1)]

        def bucket_cases():
            return [(f"TB{t}-seed{seed}", {"x": randn((t, 128), F32, seed=150 + t + seed)}) for t in (64, 4096) for seed in (0, 1)]

        def scratch_cases():
            return [(f"Mb{m}-seed{seed}", {"x": randn((m, 64), F32, seed=160 + m + seed)}) for m in (64, 1000) for seed in (0, 1)]

        tma += [
            ("grid_plan", lk.grid_plan, False, grid_cases),
            ("persistent_plan", lk.persistent_plan, False, flat_cases),
            ("bucket_plan", lk.bucket_plan, False, bucket_cases),
            ("cluster_plan", lk.cluster_plan, False, flat_cases),
            ("scratch_plan", lk.scratch_plan, False, scratch_cases),
            ("pdl_plan", lk.pdl_plan, False, flat_cases),
        ]

    cute = cute_ops()
    if "cute_gemm" in cute:  # a CuTe GEMM step and a CuTe add step (cute_kernels.py)
        import cute_kernels as cutek

        def cute_chain_cases():
            b = randn((2048, 1024), F16, seed=180, scale=0.5)
            return [
                (f"M{m}-seed{seed}", {"a": randn((m, 1024), F16, seed=181 + m + seed, scale=0.5), "b": b, "r": randn((m, 2048), F16, seed=182 + m + seed)})
                for m in (256, 1024)
                for seed in (0, 1)
            ]

        tma.append(("cute_chain", cutek.gemm_then_add, False, cute_chain_cases))

    import gpu_kernels_p7 as p7

    def attention_mask_cases():
        return [
            (
                f"Lb{lb}-seed{seed}",
                {"q": randn((4, lb, 1), F32, seed=100 + lb + seed), "k": randn((4, 1, lb), F32, seed=200 + lb + seed), "keep": keep_mask((4, 1, lb), lb + seed)},
            )
            for lb in (8, 24)
            for seed in (0, 1)
        ]

    import gpu_kernels_plans as kp

    def strided_store_cases():  # the caller's InOut tensors get a transpose and a column block (launches of tilefish.contiguous)
        return [
            (
                f"Rs{rs}-seed{seed}",
                {"x": randn((rs, 64), F32, seed=130 + rs + seed), "tr": randn((64, rs), F32, seed=131 + rs + seed), "cols": randn((rs, 32), F32, seed=132 + rs + seed)},
            )
            for rs in (8, 24)
            for seed in (0, 1)
        ]

    def memset_cases():  # the caller's InOut tensor is zeroed by a memset before it is updated (its input bytes are not zero)
        return [(f"Rs{rs}-seed{seed}", {"x": randn((rs, 64), F32, seed=140 + rs + seed), "state": randn((rs, 64), F32, seed=141 + rs + seed)}) for rs in (8, 24) for seed in (0, 1)]

    import fusion_graphs as fg  # graphs whose bodies compute: their arithmetic is fused regions, kernel steps of generated kernels

    def fused_cases(graph):
        from tilefish._launch import eval_dim

        dtypes = {"f32": F32, "bf16": BF16, "f16": F16}

        def make():
            out = []
            for combo in tilefish._plan.bucket_combinations(tilefish.plan(graph).dims):
                dims = {d: combo[d.name] for p in graph.signature.tensor_inputs for s in p.type.shape for d in s.free_dims() if d.name in combo}
                for seed in (0, 1):
                    args = {}
                    for k, p in enumerate(graph.signature.tensor_inputs):
                        if p.is_devscalar:
                            args[p.name] = torch.tensor([5 + 300 * seed], dtype=I32, device="cuda")
                            continue
                        shape = tuple(eval_dim(s, dims) for s in p.type.shape)
                        # a parameter of a static shape is a weight, which a host binds once: the same tensor in every case
                        s = 170 + k + (seed * 10 if p.type.free_dims() else 0)
                        name = p.type.dtype.name
                        if name == "u8":
                            gen = torch.Generator(device="cuda").manual_seed(s)
                            args[p.name] = torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.int32).to(torch.uint8)
                        elif name == "i32":  # row indices (a gather's): most in range, some out of it on both sides
                            gen = torch.Generator(device="cuda").manual_seed(s)
                            args[p.name] = torch.randint(-3, 56, shape, generator=gen, device="cuda", dtype=torch.int32)
                        else:
                            args[p.name] = randn(shape, dtypes[name], seed=s, scale=4.0)
                    out.append(("-".join(f"{n}{v}" for n, v in combo.items()) + f"-seed{seed}", args))
            return out

        return make

    fused = [(f"fused_{name}", fg.CASES[name][0], False, fused_cases(fg.CASES[name][0])) for name in sorted(fg.CASES)]
    # docs/en/rfcs/0003-epilogue-fusion.md, E1: the patterns fused into the example externs' epilogue hooks (each one kernel step of a generated entry:
    # nothing new for a host), exact and on the accumulator; the Gluon GEMM's on sm_100 and sm_103
    import epilogue_graphs as epg

    major, minor = torch.cuda.get_device_capability()
    cap = major * 10 + minor
    externs = epg.examples(cap)
    epi = epg.build(externs, prefix="gate_epi")
    fused += [
        (f"fused_epi_{name}" + ("" if mode == "fused" else "_acc"), epi[name][mode], False, fused_cases(epi[name][mode]))
        for name in sorted(epi)
        for mode in ("fused", "acc")
        if not (name == "add_norm" and mode == "acc")  # (its residual add is in bf16: nothing for R_acc to rewrite, the same plan)
    ]
    # E1 and E2 in one graph (RFC 0003, "E1 and E2 together"): a cuBLASLt GEMM and its bias as one cublaslt.matmul (epilogues="library", its canary
    # at the load) and the example GEMM with a bias + SiLU in its value="acc" hook (a tilefish.fused(epilogues="accumulator") scope)
    mixed = epg.mixed(externs[0], epg.cublaslt_up("gate_mix_up"), "gate_epi_mixed")
    fused.append(("fused_epi_mixed", mixed, False, fused_cases(mixed)))
    if cap in (100, 103):
        import epilogue_gemm as ex

        gl_body, gl_params = epg.bodies(ex.gluon_gemm(name="gate_gluon_gemm"), None, None)["periodic"]
        for mode in ("fused", "acc"):
            g = epg.graph_of(gl_body, gl_params, epg.MODES[mode], f"gate_epi_gluon_periodic_{mode}")
            fused.append(("fused_epi_gluon_periodic" + ("" if mode == "fused" else "_acc"), g, False, fused_cases(g)))
    if cap in (100, 103, 120):
        # RFC 0003, X8: the persistent, warp-specialised GEMM of python/examples/persistent_gemm.py (Gluon on sm_100 and sm_103: a persistent grid,
        # TMA descriptors in and out, two epilogue partitions; its Triton form on sm_120), a bias + GELU and the dual GEMM's SwiGLU in its hooks
        examples = str(pathlib.Path(__file__).resolve().parents[1] / "examples")
        if examples not in sys.path:
            sys.path.insert(0, examples)
        import persistent_gemm as pgm

        sms = torch.cuda.get_device_properties(0).multi_processor_count
        pge = (pgm.gemm(cap, M=epg.T, n=256, k=256, sm_count=sms, name="gate_pgemm"),
               pgm.gemm(cap, M=epg.T, n=512, k=256, split=2, sm_count=sms, name="gate_pgemm_dual"))  # fmt: skip
        pg_bodies = epg.bodies(*pge, None)
        for name in ("bias_gelu", "swiglu"):
            for mode in ("fused", "acc"):
                g = epg.graph_of(*pg_bodies[name], epg.MODES[mode], f"gate_epi_pgemm_{name}_{mode}")
                fused.append((f"fused_epi_pgemm_{name}" + ("" if mode == "fused" else "_acc"), g, False, fused_cases(g)))

    import conv_kernels as ck

    def conv_chain_cases():
        _, w1 = ck.operands(ck.conv_k7, {"T": 64}, seed=120)
        _, w2 = ck.operands(ck.conv_k7_dil, {"T": 64}, seed=121)
        return [(f"T{t}-seed{seed}", {"x": ck.operands(ck.conv_k7, {"T": t}, seed=122 + t + seed)[0], "w1": w1, "w2": w2}) for t in (64, 646) for seed in (0, 1)]

    # two GEMMs with a cuBLASLt epilogue (cublaslt.matmul): h = relu((x @ w_up^T + r) + b_up), then h @ w_down^T + x; their canaries run when a host
    # loads the plan's GEMMs, and their workspace is the arena's
    from tilefish import Dim, Tensor, bf16

    MP = Dim("M", buckets=[32, 64])
    mm_up = matmul_op("plan_mm_up", "bf16", "TN", "relu_bias", 1, 512, 256, MP)
    mm_down = matmul_op("plan_mm_down", "bf16", "TN", "none", 1, 256, 512, MP)

    @tilefish.graph
    def epilogue_chain(
        x: Tensor[MP, 256, bf16], w_up: Tensor[512, 256, bf16], b_up: Tensor[512, bf16], r: Tensor[MP, 512, bf16], w_down: Tensor[256, 512, bf16]
    ) -> Tensor[MP, 256, bf16]:
        h = mm_up(x, w_up, b_up, r)
        return mm_down(h, w_down, x)

    def epilogue_chain_cases():
        w_up, b_up = randn((512, 256), BF16, seed=170, scale=256**-0.5), randn((512,), BF16, seed=171)
        w_down = randn((256, 512), BF16, seed=172, scale=512**-0.5)
        return [
            (f"M{m}-seed{seed}", {"x": randn((m, 256), BF16, seed=173 + m + seed), "w_up": w_up, "b_up": b_up, "r": randn((m, 512), BF16, seed=174 + m + seed), "w_down": w_down})
            for m in (32, 64)
            for seed in (0, 1)
        ]

    return [
        ("block", pm.block, False, block_cases),
        ("conv_chain", ck.conv_chain, False, conv_chain_cases),  # two cuDNN convolutions, a backend pin and a legacy one, the workspace in the arena
        ("epilogue_chain", epilogue_chain, False, epilogue_chain_cases),  # two cuBLASLt matmuls with epilogues and c, canaries at the load
        ("block-reuse", pm.block, True, block_cases),
        (f"deep{layers}", deep, False, deep_cases),
        (f"deep{layers}-reuse", deep, True, deep_cases),
        ("prebuilt", pm.prebuilt, False, prebuilt_cases),
        ("accumulate", pm.accumulate, False, accumulate_cases),
        ("fused_qkv", p4.fused_qkv, False, fused_qkv_cases),  # one step that reads three views with one stride pair
        ("mask_rows", p4.mask_rows, False, mask_rows_cases),  # a step whose B only its Out buffer determines
        ("halves_dot", gk.halves_dot, False, halves_dot_cases),  # a Gluon step over two views of an intermediate
        ("scaled_row_sum", pk.scaled_row_sum, False, scaled_cases),  # a step of the implementation of the device's architecture
        ("residual_chain", p5.residual_chain, False, residual_cases),  # two steps whose Out is written over their input (MayAlias)
        ("residual_chain-reuse", p5.residual_chain, True, residual_cases),
        ("copy_steps", p5.copy_steps, False, copy_cases),  # a copy of a dense view into the arena and a store into an InOut parameter
        ("view_returns", p5.view_returns, False, view_cases),  # a reshape of a result returned (no copy), a dense view of a parameter and a value twice (copies)
        ("weighted", p6.static_affine, False, weighted_cases),  # a static graph that declares its roles: weights bound once (PlanRun::bind_weights)
        ("given_steps", p6.two_scales, False, given_cases),  # one prebuilt binary, two steps with the values each call gives (one of them the bucket's)
        ("strided_returns", p6.strided_returns, False, given_cases),  # a transpose and a column block materialised by tilefish.contiguous, a row copied
        # [4, Lb, Lb] buffers (the stride Lb*Lb): broadcasts along the middle axis, a transpose to tilefish.contiguous, a head at the offset Lb*Lb
        ("product_strides", p7.attention_mask, False, attention_mask_cases),
        ("product_strides-reuse", p7.attention_mask, True, attention_mask_cases),
        ("strided_store", kp.strided_store, False, strided_store_cases),  # views that are not dense stored into InOut parameters (tilefish.contiguous)
        ("memset_steps", kp.memset_steps, False, memset_cases),  # memset steps: the returned value's buffer and the caller's InOut tensor zeroed
    ] + fused + tma


TAPPED = ("block-reuse",)  # the plans whose cases also record debug taps (intermediates whose bytes later steps reuse)


def record_taps(work, exported, graph, args, params, bucket, case_id):
    """Python's replay of a case with ``taps=``: every intermediate of the plan after the last step that writes it, and ``t2`` after step 3 (a step given);
    ``[{"buffer", "after", "dtype", "shape", "expect"}]`` for ``gpu_plan_gate.rs``, which launches the same taps with ``PlanRun::launch_tapped``."""
    doc = exported.doc
    specs = [b["name"] for b in doc["buffers"] if b["role"] == "intermediate"] + [("t2", 3)]
    taps = {}
    for spec in specs:
        name = spec if isinstance(spec, str) else spec[0]
        dtype = next(b["dtype"] for b in doc["buffers"] if b["name"] == name)
        taps[spec] = torch.full(exported.shape_of(name, **bucket), 7.0, dtype=TORCH_OF[dtype], device="cuda")
    given = [args[b["name"]].clone() for b in params]
    tilefish.run(graph, *given, mode="replay", plan=exported.directory, pin=exported.digest, taps=taps)
    torch.cuda.synchronize()
    out = []
    for spec, t in taps.items():
        name, after = (spec, None) if isinstance(spec, str) else spec
        path = f"plans/cases/{case_id}/tap-{name}-{after}.expect.bin"
        (work / path).write_bytes(raw(t))
        out.append({"buffer": name, "after": after, "dtype": DTYPES[t.dtype], "shape": list(t.shape), "expect": path})
    return out


def write_fused_runners(work, fused):
    """The C++ runners of the fused plans (``fused_*``: ``(name, the plan exported)`` each): ``tilefish.hosts.cpp.emit_plan`` writes one per plan
    to ``WORK/fused_runners/<name>.hpp`` (namespace ``gate_<name>``), and ``WORK/fused_runners.hpp``, code of the gate and not of the emitter, includes
    them and has per plan a function template that loads the plan through its runner and hands ``each`` a launch: given the tensors of a case by
    name (a ``(tilefish::Region, tilefish::Dims)`` each) and its device scalars by name, it fills the runner's typed ``Externals`` and ``Scalars``
    and launches. ``run(name, ...)`` picks the plan; the test ``fused_runners`` of ``cpp_gate.cpp`` runs every case of every fused plan with it."""
    import re

    out = [
        "// Written by python/tests/rust_gate.py prepare (write_fused_runners): the fused plans of the gate through the runners tilefish.hosts.cpp.emit_plan\n",
        "// wrote for them (fused_runners/<plan>.hpp). Test code of the gate: a case's tensors go into each runner's typed Externals and Scalars.\n",
        "#pragma once\n\n#include <cstddef>\n#include <cstdint>\n#include <string>\n\n",
    ]
    funcs, names = [], []
    for name, exported in fused:
        namespace = f"gate_{name}"
        header = cpp.emit_plan(exported, work / "fused_runners" / f"{name}.hpp", namespace=namespace)
        cls = re.search(r"^class (\w+) \{$", header.read_text(), re.M).group(1)
        out.append(f'#include "fused_runners/{name}.hpp"\n')
        doc = exported.doc
        tensors = []
        for b in doc["buffers"]:
            if b["role"] in ("input", "weight", "inout", "output"):
                kind = "TensorMut" if b["role"] in ("inout", "output") else "TensorRef"
                tensors.append(f'tilefish::{kind}<{cpp.CPP_ELEMENTS[b["dtype"]]}>(t("{b["name"]}").first, t("{b["name"]}").second)')
        ints = {"i32": "int32_t", "i64": "int64_t", "u8": "uint8_t"}
        scalars = [f'static_cast<{ints[b["dtype"]]}>(v("{b["name"]}"))' for b in doc["buffers"] if b["role"] == "devscalar"]
        funcs.append(
            f"/// `{name}` (graph `{doc['graph']}`): its plan loaded through `{namespace}::{cls}`, and `each(launch)`.\n"
            "template <class Each>\n"
            f"void {name}(const std::string& directory, const tilefish::Context& ctx, CUstream stream, Each&& each) {{\n"
            f"    using P = {namespace}::{cls};\n"
            "    P plan = P::load(directory, ctx, stream);\n"
            "    each([&](const auto& t, const auto& v) {\n"
            "        (void)t;\n        (void)v;\n"
            "        P::Externals e{\n" + "".join(f"            {x},\n" for x in tensors) + "        };\n"
            "        P::Scalars s{" + ", ".join(scalars) + "};\n"
            "        plan.launch(stream, e, s);\n"
            "    });\n"
            "}\n\n"
        )
        names.append(name)
    out.append("\nnamespace fused_runners {\n\n")
    out.extend(funcs)
    out.append("/// The fused plans of the gate.\n")
    out.append(f"constexpr std::size_t COUNT = {len(names)};\n\n")
    out.append("/// Run plan `name` through its runner (see above); false if the gate has no runner of that name.\n")
    out.append("template <class Each>\nbool run(const std::string& name, const std::string& directory, const tilefish::Context& ctx, CUstream stream, Each&& each) {\n")
    for n in names:
        out.append(f'    if (name == "{n}") {{\n        {n}(directory, ctx, stream, each);\n        return true;\n    }}\n')
    out.append("    return false;\n}\n\n}  // namespace fused_runners\n")
    (work / "fused_runners.hpp").write_text("".join(out), encoding="utf-8")


def prepare_plans(work, locked=None, lock=None):
    """Export the plans of :func:`plan_graphs` to ``WORK/plans/<name>`` and run every case through ``tilefish.run(..., mode="replay", plan=...)`` with
    the pin; write ``WORK/plans.json`` for ``gpu_gate.rs``. ``locked`` (with ``lock``, its lock file) is the directory of the plan set of
    ``locked_graphs`` a locked export wrote (on a machine without a GPU), which the gate takes instead of exporting the set::

        {"plans": [{"name", "dir", "digest", "graph", "reuse", "arena_bytes", "cases": [{"id", "bucket": {dim: value}, "devscalars": {name: int},
          "externals": [{"name", "role", "dtype", "shape", "input"?, "expect"?}]}]}]}

    An external of role ``input``, ``weight`` or ``inout`` has ``input`` (its bytes before the call; a weight's file is shared by the cases of a
    plan); an ``output`` and an ``inout`` have ``expect``, the bytes Python's replay left in it (an ``inout`` is updated in place)."""
    work = pathlib.Path(work).resolve()
    root = work / "plans"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    plans = []
    total = 0
    exports = []  # (name, graph, reuse, make_cases, directory, the plan exported, the pin a replay is given, the entry's extra fields)
    for name, graph, reuse, make_cases in plan_graphs():
        directory = root / name
        exported = runtime.export(graph, directory, reuse=reuse)
        exports.append((name, graph, reuse, make_cases, directory, exported, exported.digest, {"dir": f"plans/{name}"}))
        if name == "block":
            cpp.emit_plan(exported, work / "block_runner.hpp")  # the C++ gate runs the block through its generated runner too
    write_fused_runners(work, [(e[0], e[5]) for e in exports if e[0].startswith("fused_")])  # and every fused plan through its own
    # a plan set: the plans of one stage per key (gpu_kernels_p6.tile_chain) over one manifest, replayed through the set's pin
    import gpu_kernels_p6 as p6

    set_dir = root / "set"
    planset = runtime.export([p6.TILES[t] for t in (1, 2, 3)], set_dir)
    for t in (1, 2, 3):
        g = p6.TILES[t]

        def tiles_cases(t=t):
            return [(f"seed{seed}", {"x": randn((t * 64,), F32, seed=90 + 3 * t + seed)}) for seed in (0, 1)]

        extra = {"dir": f"plans/set/{g.name}.plan.json", "set": "plans/set", "set_digest": planset.digest}
        exports.append((f"set-{g.name}", g, False, tiles_cases, set_dir, planset[g.name], planset.digest, extra))
    # an arena shared by the plans of a set: the block of plan_model cut into three stages, each stage's inputs the outputs Python's replay of
    # the stage before gave; gpu_plan_gate.rs runs them one after the other on one SharedArena (and each on its own arena, as every plan)
    stages_dir = root / "shared"
    stages = runtime.export(pm_stages(), stages_dir)
    for g, make_cases in stage_cases(stages_dir, stages.digest):
        extra = {"dir": f"plans/shared/{g.name}.plan.json", "set": "plans/shared", "set_digest": stages.digest, "shared": True}
        exports.append((f"shared-{g.name}", g, False, make_cases, stages_dir, stages[g.name], stages.digest, extra))
    # the plan set of locked_graphs (a step of every kind of callee an export builds or pins): exported here, or with --locked the directory a
    # locked export wrote on a machine without a GPU (docs/en/guide/locked-export.md), held to its lock and replayed under the set digest the lock records
    locked_dir = root / "locked"
    lg_graphs = ()
    if tma_capable():  # (a step of the set has device-side TMA descriptors: sm_90 or newer)
        import locked_graphs as lg  # (it assembles its cubin extern with ptxas, for the architectures that ptxas can target)

        arch = "sm_{}{}".format(*torch.cuda.get_device_capability())
        if arch not in lg.CUBINS:
            print(f"the locked set is not run: its cubin extern has no cubin for {arch} (the ptxas found cannot target it)", file=sys.stderr)
        else:
            lg_graphs = lg.GRAPHS
    if locked is not None and not lg_graphs:
        sys.exit("--locked: the locked set does not run on this device (it needs sm_90 or newer, and a cubin of its architecture)")
    if lg_graphs and locked is None:
        locked_set = runtime.export(list(lg.GRAPHS), locked_dir)
    elif lg_graphs:
        from tilefish import _lock

        held = _lock.read_lock(lock)
        shutil.copytree(locked, locked_dir)
        _lock.verify_tree(locked_dir, held)
        set_pin = held.doc["digests"].get("set")
        if set_pin is None:
            sys.exit(f"--lock {lock} is the lock of one graph or of kernels, not of the plan set of locked_graphs")
        index = tilefish._plan.read_plan_set(locked_dir, pin=set_pin)
        locked_set = tilefish._plan.PlanSet(index, locked_dir, {g.name: tilefish._plan.load_plan(locked_dir, g, pin=set_pin) for g in lg.GRAPHS})
        print(f"the locked set: {locked} ({len(held.doc['files'])} files, the lock's), set digest {set_pin}", file=sys.stderr)
    for g in lg_graphs:
        extra = {"dir": f"plans/locked/{g.name}.plan.json", "set": "plans/locked", "set_digest": locked_set.digest}
        exports.append((f"locked-{g.name}", g, False, lambda g=g: lg.cases(g), locked_dir, locked_set[g.name], locked_set.digest, extra))
    for name, graph, reuse, make_cases, directory, exported, pin, extra in exports:
        doc = exported.doc
        params = [b for b in doc["buffers"] if b["role"] in ("input", "weight", "inout", "devscalar")]
        shared = {}  # a weight's file, written once per plan
        cases = []
        for label, args in make_cases():
            case_id = f"{name}-{label}"
            case_dir = root / "cases" / case_id
            case_dir.mkdir(parents=True)
            given = [args[b["name"]].clone() for b in params]  # a fresh tensor per call: an inout one is updated in place
            before = {b["name"]: raw(args[b["name"]]) for b in params}
            result = tilefish.run(graph, *given, mode="replay", plan=directory, pin=pin)
            results = list(result) if isinstance(result, tuple) else [result]
            after = {b["name"]: t for b, t in zip(params, given)}
            after.update(zip(doc["outputs"], results))
            values = {}
            dims = {}
            externals = []
            for b in doc["buffers"]:
                role = b["role"]
                if role == "devscalar":
                    values[b["name"]] = int(args[b["name"]].reshape(()).item())
                    continue
                if role not in ("input", "weight", "inout", "output"):
                    continue
                t = after[b["name"]]
                entry = {"name": b["name"], "role": role, "dtype": DTYPES[t.dtype], "shape": list(t.shape)}
                if role in ("input", "weight", "inout"):
                    if role == "weight":
                        if b["name"] not in shared:
                            shared[b["name"]] = f"plans/weights/{name}/{b['name']}.bin"
                            (work / shared[b["name"]]).parent.mkdir(parents=True, exist_ok=True)
                            (work / shared[b["name"]]).write_bytes(before[b["name"]])
                        entry["input"] = shared[b["name"]]
                    else:
                        entry["input"] = f"plans/cases/{case_id}/{b['name']}.in.bin"
                        (work / entry["input"]).write_bytes(before[b["name"]])
                if role in ("inout", "output"):
                    entry["expect"] = f"plans/cases/{case_id}/{b['name']}.expect.bin"
                    (work / entry["expect"]).write_bytes(raw(t))
                externals.append(entry)
            for b in doc["buffers"]:
                for d, e in zip(b["shape"], after[b["name"]].shape if b["name"] in after else ()):
                    if isinstance(d, str) and d in doc["dims"]:
                        dims[d] = int(e)
            bucket = next(bk["values"] for bk in doc["buckets"] if all(bk["values"][k] == v for k, v in dims.items()))
            record = {"id": case_id, "bucket": bucket, "devscalars": values, "externals": externals}
            if name in TAPPED:  # debug taps: every intermediate after the last step that writes it, and one after a step given
                record["taps"] = record_taps(work, exported, graph, args, params, bucket, case_id)
            cases.append(record)
            total += 1
        plans.append(
            {"name": name, **extra, "digest": exported.digest, "graph": doc["graph"], "reuse": reuse, "arena_bytes": doc["arena_bytes"], "cases": cases}
        )
    carried = prepare_carried(work, root)
    (work / "plans.json").write_text(json.dumps({"plans": plans, "carried": carried}, indent=1) + "\n", encoding="utf-8")
    print(f"prepared {len(plans)} plans and {total} cases of plan replay, and {len(carried['calls'])} calls handing carried buffers on", file=sys.stderr)


# the calls of the plans of gpu_kernels_plans.CARRIED_SET, one after the other on one shared arena: each (graph, its arguments: name -> (shape, seed))
CARRIED_CALLS = [
    ("stage_a", {"x": ((8, 64), 150)}),  # h = 3x (8 rows)
    ("stage_b", {}),  # reads h: no argument
    ("stage_update", {"y": ((8, 64), 151)}),  # h += y
    ("stage_chain", {}),  # 3h + 1 through an intermediate of the plan's own region
    ("stage_g", {"x": ((24, 64), 152)}),  # g = x + 1: another carried buffer, h untouched
    ("stage_b", {}),
    ("stage_zero", {"x": ((24, 64), 153)}),  # h = 0 (24 rows)
    ("stage_update", {"y": ((24, 64), 154)}),
    ("stage_b", {}),
    ("stage_a", {"x": ((24, 64), 155)}),
    ("stage_chain", {}),
]


def prepare_carried(work, root):
    """The plans of ``gpu_kernels_plans.CARRIED_SET`` exported as a plan set to ``WORK/plans/carried`` and called one after the other on one shared arena
    through Python's replay (:data:`CARRIED_CALLS`): each stage hands its carried buffers to the next. ``gpu_plan_gate.rs`` makes the same calls on one
    ``SharedArena`` (launched, and captured and replayed), against these bytes::

        {"dir", "set_digest", "graphs": [...], "calls": [{"id", "graph", "externals": [{"name", "role", "dtype", "shape", "input"?, "expect"?}]}]}
    """
    import gpu_kernels_plans as kp

    directory = root / "carried"
    planset = runtime.export(list(kp.CARRIED_SET), directory)
    s = runtime.share_arena(list(kp.CARRIED_SET), mode="replay", plan=directory, pin=planset.digest)
    calls = []
    for i, (name, args) in enumerate(CARRIED_CALLS):
        g = getattr(kp, name)
        given = {n: randn(shape, F32, seed=seed) for n, (shape, seed) in args.items()}
        result = s.run(g, **{n: t.clone() for n, t in given.items()})
        results = list(result) if isinstance(result, tuple) else [result]
        doc = planset[name].doc
        case_id = f"carried-{i}-{name}"
        case_dir = root / "cases" / case_id
        case_dir.mkdir(parents=True)
        externals = []
        for n, t in given.items():
            path = f"plans/cases/{case_id}/{n}.in.bin"
            (work / path).write_bytes(raw(t))
            externals.append({"name": n, "role": "input", "dtype": DTYPES[t.dtype], "shape": list(t.shape), "input": path})
        for n, t in zip(doc["outputs"], results):
            path = f"plans/cases/{case_id}/{n}.expect.bin"
            (work / path).write_bytes(raw(t))
            externals.append({"name": n, "role": "output", "dtype": DTYPES[t.dtype], "shape": list(t.shape), "expect": path})
        calls.append({"id": case_id, "graph": name, "externals": externals})
    return {"dir": "plans/carried", "set_digest": planset.digest, "graphs": [g.name for g in kp.CARRIED_SET], "calls": calls}


def compare_plans(work, host="rust"):
    """The outputs (and in-place tensors) the Rust plan wrote, for its launch (``rust_plans``) and its CUDA graph replay (``rust_plans_graph``), and for
    the plans of a shared arena their launches and replays one after the other on one ``SharedArena`` (``rust_shared``, ``rust_shared_graph``), against
    what Python's plan replay left; with ``host="cpp"``, what the C++ gate wrote (``cpp_plans``, ..., and ``cpp_fused_runners``: the fused plans through
    their generated runners). Returns ``(passed, cases, failures)``."""
    path = work / "plans.json"
    if not path.exists():
        return 0, 0, []
    doc = json.loads(path.read_text(encoding="utf-8"))
    failed, passed, count = [], 0, 0
    subdirs = [f"{host}_plans", f"{host}_plans_graph", f"{host}_shared", f"{host}_shared_graph"] + (["cpp_fused_runners"] if host == "cpp" else [])
    for subdir in subdirs:
        for plan in doc["plans"]:
            if subdir.startswith(f"{host}_shared") and not plan.get("shared"):
                continue  # the plans of the shared arena run again, one after the other on one SharedArena (launched, and replayed)
            if subdir == "cpp_fused_runners" and not plan["name"].startswith("fused_"):
                continue  # the fused plans again, each through the runner tilefish.hosts.cpp.emit_plan wrote for it
            for case in plan["cases"]:
                count += 1
                bad = []
                for t in case["externals"]:
                    if "expect" not in t:
                        continue
                    expect = (work / t["expect"]).read_bytes()
                    got_path = work / subdir / case["id"] / f"{t['name']}.bin"
                    got = got_path.read_bytes() if got_path.exists() else None
                    if got != expect:
                        bad.append(f"{t['name']} ({'missing' if got is None else sum(a != b for a, b in zip(got, expect))} bytes differ)")
                    elif not any(expect):
                        bad.append(f"{t['name']} is all zeros")
                if bad:
                    failed.append((f"{subdir}/{case['id']}", bad))
                else:
                    passed += 1
    carried = doc.get("carried")
    for subdir in (f"{host}_carried", f"{host}_carried_graph") if carried else ():  # the calls handing carried buffers on, launched and replayed
        for call in carried["calls"]:
            count += 1
            bad = []
            for t in call["externals"]:
                if "expect" not in t:
                    continue
                expect = (work / t["expect"]).read_bytes()
                got_path = work / subdir / call["id"] / f"{t['name']}.bin"
                got = got_path.read_bytes() if got_path.exists() else None
                if got != expect:
                    bad.append(f"{t['name']} ({'missing' if got is None else sum(a != b for a, b in zip(got, expect))} bytes differ)")
            if bad:
                failed.append((f"{subdir}/{call['id']}", bad))
            else:
                passed += 1
    return passed, count, failed


def compare(work, host="rust"):
    """Every file the Rust test (or, with ``host="cpp"``, the C++ gate) wrote, from the manifest directory and from the embedded manifest, against
    what replay left."""
    work = pathlib.Path(work).resolve()
    doc = json.loads((work / "cases.json").read_text(encoding="utf-8"))
    failed, tensors, total = [], 0, 0
    passed = {}
    for subdir in (host, f"{host}_embedded"):
        passed[subdir] = 0
        for case in doc["cases"]:
            bad = []
            for t in case["tensors"]:
                expect = (work / t["expect"]).read_bytes()
                path = work / subdir / case["id"] / f"{t['name']}.bin"
                got = path.read_bytes() if path.exists() else None
                tensors += 1
                total += len(expect)
                if got != expect:
                    bad.append(f"{t['name']} ({'missing' if got is None else sum(a != b for a, b in zip(got, expect))} bytes differ)")
                elif t["role"] == "out" and not t.get("may_be_zero") and not any(expect):
                    bad.append(f"{t['name']} is all zeros: the kernel wrote nothing")
            if bad:
                failed.append((f"{subdir}/{case['id']}", bad))
            else:
                passed[subdir] += 1
    for case_id, bad in failed:
        print(f"FAIL {case_id}: {'; '.join(bad)}")
    n = len(doc["cases"])
    print(
        f"{host} vs replay: {passed[host]} of {n} cases byte-identical with the manifest directory, "
        f"{passed[f'{host}_embedded']} of {n} with the embedded manifest ({tensors} tensors, {total} bytes compared)"
    )
    plan_passed, plan_cases, plan_failed = compare_plans(work, host)
    for case_id, bad in plan_failed:
        print(f"FAIL {case_id}: {'; '.join(bad)}")
    if plan_cases:
        print(
            f"{host} plan vs python plan replay: {plan_passed} of {plan_cases} cases byte-identical (the launch and the CUDA graph replay of each case; the "
            "cases of the plans of a shared arena again, one plan after the other on one SharedArena)"
        )
    inst_passed, inst_cases, inst_failed = compare_instrumented(work, host)
    for case_id, bad in inst_failed:
        print(f"FAIL {case_id}: {'; '.join(bad)}")
    if inst_cases:
        print(
            f"{host} instrumented vs python: {inst_passed} of {inst_cases} cases (the outputs the production bytes, with a probe buffer and without one; "
            "the records Python's, warp by warp; the instrumented plan launched, replayed and instantiated without probes)"
        )
    return 0 if not failed and not plan_failed and not inst_failed else 1


# -- instrumented binaries (docs/en/instrument.md) -------------------------------------------------------------------------------------------------


def prepare_instrumented(work):
    """The instrumented export of ``rust_gate_probed.ops()`` (``WORK/instrumented/manifest``) and the instrumented plan of ``probed_chain``
    (``WORK/instrumented/plan``), each case replayed by Python with ``probes=`` (its outputs checked to be the bytes of the production build, which records
    nothing) and its records saved; ``WORK/instrumented.json`` for ``gpu_instrument_gate.rs``::

        {"arch", "manifest", "digest", "cases": [{"id", "stem", "tensors": [...as cases.json...], "probes"}],
         "plan": {"dir", "digest", "bucket": {dim: value}, "externals": [{"name", "role", "dtype", "shape", "input"?, "expect"?}], "probes"}}

    ``probes`` is the file of Python's records of the case (``tilefish.probe-trace.v1``). Nothing on a device older than sm_90 (the kernels use TMA)."""
    work = pathlib.Path(work).resolve()
    if not tma_capable():
        print("no instrumented cases: the probed kernels use TMA (sm_90 or newer)", file=sys.stderr)
        return
    import rust_gate_probed as rp

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major * 10 + minor}"
    root = work / "instrumented"
    if root.exists():
        shutil.rmtree(root)
    declared = rp.ops()
    inst = runtime.export(list(declared.values()), root / "manifest", instrument=True)
    assert inst.instrumented and all("instrument" in e for e in inst.doc["kernels"])
    cases = []
    for case_id, name, args in (
        ("ws_scale_probed-256x1024", "ws_scale_probed", (randn((256, 1024), F16, seed=41),)),
        ("ws_scale_probed-130x200", "ws_scale_probed", (randn((130, 200), F16, seed=42),)),
        ("scale_add_probed-65536", "scale_add_probed", (randn((65536,), F32, seed=43), randn((65536,), F32, seed=44))),
    ):
        op = declared[name]
        tensors, inputs, outputs = abi_of(op)
        want = tilefish.run(op, *[a.clone() for a in args])  # the production build: its probes are nothing
        rec = tilefish.Probes()
        got = tilefish.run(op, *[a.clone() for a in args], mode="replay", manifest=root / "manifest", pin=inst.digest, probes=rec)
        assert same_bytes(got, want), f"{case_id}: the instrumented variant does not give the production bytes"
        assert len(rec.launches) == 1 and not rec.launches[0].missing, case_id
        case_dir = root / "cases" / case_id
        case_dir.mkdir(parents=True)
        rec.trace().save(case_dir / "python_probes.json")
        post = {**dict(zip(inputs, args)), **dict(zip(outputs, [got]))}
        entries = []
        for tname, access in tensors:
            fields, expect = describe(post[tname])
            entry = {"name": tname, "role": access, "dtype": DTYPES[post[tname].dtype], **fields, "expect": f"instrumented/cases/{case_id}/{tname}.expect.bin"}
            (work / entry["expect"]).write_bytes(expect)
            if access != "out":
                entry["input"] = f"instrumented/cases/{case_id}/{tname}.in.bin"
                (work / entry["input"]).write_bytes(describe(args[inputs.index(tname)])[1])
            entries.append(entry)
        cases.append({"id": case_id, "stem": _stem_of(inst, name, arch), "tensors": entries,
                      "probes": f"instrumented/cases/{case_id}/python_probes.json"})
    # the instrumented plan: two instrumented steps
    plan = runtime.export(rp.probed_chain, root / "plan", instrument=True)
    x = randn((192, 512), F16, seed=45)
    want = tilefish.run(rp.probed_chain, x.clone())
    rec = tilefish.Probes()
    got = tilefish.run(rp.probed_chain, x.clone(), mode="replay", plan=root / "plan", pin=plan.digest, probes=rec)
    assert same_bytes(got, want), "probed_chain: the instrumented plan does not give the production bytes"
    assert [launch.step for launch in rec.launches] == [0, 1], [launch.step for launch in rec.launches]
    (root / "plan_case").mkdir(parents=True)
    rec.trace().save(root / "plan_case" / "python_probes.json")
    (root / "plan_case" / "x.in.bin").write_bytes(raw(x))
    (root / "plan_case" / "out0.expect.bin").write_bytes(raw(got))
    doc = plan.doc
    bucket = doc["buckets"][0]["values"]
    externals = [
        {"name": "x", "role": "input", "dtype": "f16", "shape": list(x.shape), "input": "instrumented/plan_case/x.in.bin"},
        {"name": doc["outputs"][0], "role": "output", "dtype": "f16", "shape": list(got.shape), "expect": "instrumented/plan_case/out0.expect.bin"},
    ]
    record = {
        "arch": arch,
        "manifest": "instrumented/manifest",
        "digest": inst.digest,
        "cases": cases,
        "plan": {"dir": "instrumented/plan", "digest": plan.digest, "bucket": bucket, "externals": externals, "probes": "instrumented/plan_case/python_probes.json"},
    }
    (work / "instrumented.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"prepared {len(cases)} instrumented cases and the instrumented plan probed_chain (manifest digest {inst.digest})", file=sys.stderr)


def _stem_of(manifest, op_name, arch):
    """The stem of the one binary of ``op_name`` on ``arch`` in ``manifest``."""
    (stem,) = [e["stem"] for e in manifest.doc["kernels"] if e["op"] == op_name and e["arch"] == arch]
    return stem


def _same_records(name, got, want):
    """What two collections of one launch's records must share, warp by warp (``tilefish._probes.Launch``): the binary, its grid, block and probes,
    and every warp with its role and its probes in the same order (the times differ). Returns the problems."""
    bad = []
    for field in ("stem", "arch", "grid", "block", "capacity", "probes", "graph", "step"):
        if getattr(got, field) != getattr(want, field):
            bad.append(f"{name}: {field} is {getattr(got, field)!r}, Python's {getattr(want, field)!r}")
    if got.missing or want.missing:
        bad.append(f"{name}: warp slots without records: {got.missing[:4]} (Python: {want.missing[:4]})")
    g = {(w.cta, w.warp): w for w in got.warps}
    p = {(w.cta, w.warp): w for w in want.warps}
    if set(g) != set(p):
        bad.append(f"{name}: {len(g)} warps recorded, Python's {len(p)}")
        return bad
    for key, w in p.items():
        r = g[key]
        if [x[0] for x in r.records] != [x[0] for x in w.records] or r.count != w.count:
            bad.append(f"{name}: CTA {key[0]} warp {key[1]} recorded {[x[0] for x in r.records][:12]} ({r.count}), Python {[x[0] for x in w.records][:12]} ({w.count})")
            break
        if got.role_of(r) != want.role_of(w):
            bad.append(f"{name}: CTA {key[0]} warp {key[1]} has role {got.role_of(r)!r}, Python's {want.role_of(w)!r}")
            break
        if not r.records or r.records[0][0] != 0 or r.records[-1][0] != 1:
            bad.append(f"{name}: CTA {key[0]} warp {key[1]} does not run from @begin to @end")
            break
    return bad


def compare_instrumented(work, host="rust"):
    """The outputs of the Rust host's instrumented launches (with a probe buffer, and without one) and of its instrumented plan (launched, and replayed)
    against the production bytes, and its records against Python's (:func:`_same_records`). Returns ``(passed, cases, failures)``."""
    path = work / "instrumented.json"
    if not path.exists() or host != "rust":  # (the C++ host refuses an instrumented export)
        return 0, 0, []
    from tilefish._probes import ProbeTrace

    doc = json.loads(path.read_text(encoding="utf-8"))
    out = work / "rust_instrumented"
    failed, passed, count = [], 0, 0
    traces = {}
    for name in ("probes.json", "plan_probes.json", "plan_graph_probes.json"):
        try:
            traces[name] = ProbeTrace.load(out / name)
        except Exception as e:  # noqa: BLE001 - a missing or malformed file is a failure of the gate
            failed.append((f"rust_instrumented/{name}", [f"{type(e).__name__}: {e}"]))
    rust_launches = traces["probes.json"].launches if "probes.json" in traces else []
    for k, case in enumerate(doc["cases"]):
        count += 1
        bad = []
        for t in case["tensors"]:
            expect = (work / t["expect"]).read_bytes()
            for suffix in ("", ".null"):  # with a probe buffer, and launched without one (the profile scratch null: nothing recorded)
                got_path = out / case["id"] / f"{t['name']}{suffix}.bin"
                got = got_path.read_bytes() if got_path.exists() else None
                if got != expect:
                    bad.append(f"{t['name']}{suffix} ({'missing' if got is None else sum(a != b for a, b in zip(got, expect))} bytes differ)")
        want = ProbeTrace.load(work / case["probes"]).launches[0]
        if k < len(rust_launches):
            bad += _same_records(case["id"], rust_launches[k], want)
        else:
            bad.append(f"{case['id']}: the Rust trace has no launch of it")
        if bad:
            failed.append((f"rust_instrumented/{case['id']}", bad))
        else:
            passed += 1
    plan = doc["plan"]
    want = ProbeTrace.load(work / plan["probes"]).launches
    for label, trace, suffix in (("launch", "plan_probes.json", ""), ("graph replay", "plan_graph_probes.json", ".graph"), ("no probes", None, ".null")):
        count += 1
        bad = []
        for t in plan["externals"]:
            if "expect" not in t:
                continue
            expect = (work / t["expect"]).read_bytes()
            got_path = out / "plan" / f"{t['name']}{suffix}.bin"
            got = got_path.read_bytes() if got_path.exists() else None
            if got != expect:
                bad.append(f"{t['name']} ({'missing' if got is None else sum(a != b for a, b in zip(got, expect))} bytes differ)")
        if trace is not None and trace in traces:
            launches = traces[trace].launches
            if len(launches) != len(want):
                bad.append(f"{len(launches)} instrumented steps collected, Python's {len(want)}")
            for got_launch, want_launch in zip(launches, want):
                bad += _same_records(f"step {want_launch.step}", got_launch, want_launch)
                if got_launch.bucket != want_launch.bucket:
                    bad.append(f"step {want_launch.step}: bucket {got_launch.bucket}, Python's {want_launch.bucket}")
        if bad:
            failed.append((f"rust_instrumented/plan ({label})", bad))
        else:
            passed += 1
    return passed, count, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("work", type=pathlib.Path)
    p.add_argument("--manifest", type=pathlib.Path, help="use this manifest directory instead of exporting one")
    p.add_argument("--pin", help="the digest of --manifest (default: the one expected.json next to a fixture directory has)")
    p.add_argument(
        "--locked", type=pathlib.Path, help="the plan set of locked_graphs as a locked export wrote it (no GPU), instead of exporting it here (with --lock)"
    )
    p.add_argument("--lock", type=pathlib.Path, help="the lock file of --locked: the directory is held to it, and replayed under its set digest")
    c = sub.add_parser("compare")
    c.add_argument("work", type=pathlib.Path)
    c.add_argument("--host", choices=("rust", "cpp"), default="rust", help="whose files to compare: the Rust test's, or the C++ gate's")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if (args.locked is None) != (args.lock is None):
            sys.exit("--locked and --lock go together: the directory of a locked export and its lock file")
        prepare(args.work, args.manifest, args.pin)
        # The GEMM whose pinned algorithm needs a workspace (gpu_gate.rs reads WORK/workspace_case); after prepare, which empties WORK.
        import rust_workspace_case

        rust_workspace_case.main(args.work)
        prepare_plans(args.work, args.locked, args.lock)  # the launch plans (gpu_gate.rs reads WORK/plans.json)
        prepare_instrumented(args.work)  # the instrumented binaries and plan (gpu_instrument_gate.rs reads WORK/instrumented.json)
        return 0
    return compare(args.work, args.host)


if __name__ == "__main__":
    sys.exit(main())
