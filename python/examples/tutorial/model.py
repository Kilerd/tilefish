import tilefish
from tilefish import Dim, Out, Tensor, bf16, const, f32

T = Dim("T", buckets=[16, 64, 256])  # tokens: a runtime size; each bucket gets its own launches and GEMM pins
D = Dim("D", 512)                    # model width: static, compiled into the binaries


@tilefish.kernel
def rmsnorm(x: Tensor[T, D, bf16], w: Tensor[D, bf16]) -> Tensor[T, D, bf16]:
    v = x.to(f32)
    ms = tilefish.mean(v * v, axis=-1, keepdims=True)
    return (v * tilefish.rsqrt(ms + 1e-6) * w.to(f32)).to(bf16)


@tilefish.extern(triton="kernels:silu", num_warps=4, grid=lambda n, BLOCK: (tilefish.cdiv(n, BLOCK),))
def silu(x: Tensor[T, D, bf16], y: Out[Tensor[T, D, bf16]], n: T * D, BLOCK: const = 1024): ...


@tilefish.library("proj", acc=f32, impl="cublaslt.gemm_bias", heuristic="torch", allow_bf16_reduction=True)
def proj(a: Tensor[T, D, bf16], w: Tensor[D, D, bf16], bias: Tensor[D, bf16]) -> Tensor[T, D, bf16]: ...


@tilefish.graph(inputs=("x",))
def block(x: Tensor[T, D, bf16], w_norm: Tensor[D, bf16], w: Tensor[D, D, bf16], b: Tensor[D, bf16]):
    h = silu(proj(rmsnorm(x, w_norm), w, b))
    return (x.to(f32) + h.to(f32)).to(bf16)
