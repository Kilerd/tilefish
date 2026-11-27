import tilefish
from tilefish import Dim, Out, StrideOf, Strided, Tensor, bf16, const, f32

T = Dim("T", buckets=[16, 64, 256])  # the same T as model.py
D, H, HD = 256, 4, 64                # width, heads, size of a head


@tilefish.library("qkv", acc=f32, impl="cublaslt.gemm_bias", heuristic="torch", allow_bf16_reduction=True)
def qkv(a: Tensor[T, D, bf16], w: Tensor[3 * D, D, bf16], bias: Tensor[3 * D, bf16]) -> Tensor[T, 3 * D, bf16]: ...


@tilefish.library("out_proj", acc=f32, impl="cublaslt.gemm_bias", heuristic="torch", allow_bf16_reduction=True)
def out_proj(a: Tensor[T, D, bf16], w: Tensor[D, D, bf16], bias: Tensor[D, bf16]) -> Tensor[T, D, bf16]: ...


head = Strided[Tensor[H, T, HD, bf16], 16]  # a view: the [H, T, HD] heads of q, k or v inside the qkv result, read where they are


@tilefish.extern(triton="attention_kernel:causal_attention", num_warps=4, grid=lambda T, BLOCK, H: (tilefish.cdiv(T, BLOCK), H))
def attention(
    q: head, k: head, v: head, o: Out[Tensor[T, D, bf16]],
    s_head: StrideOf(("q", "k", "v"), 0), s_tok: StrideOf(("q", "k", "v"), 1), n: T,
    H: const = H, HD: const = HD, BLOCK: const = 64, SCALE: const[f32] = HD**-0.5,
): ...


def layer_norm(x, w, b):
    v = x.to(f32)
    mu = tilefish.mean(v, -1, keepdims=True, order=tilefish.tree(256))  # order=: a fixed order of adds, so it can fuse
    xc = v - mu
    var = tilefish.mean(xc * xc, -1, keepdims=True, order=tilefish.tree(256))
    return (xc * tilefish.rsqrt(var + 1e-5) * w.to(f32) + b.to(f32)).to(bf16)


@tilefish.graph(inputs=("x",))
def attn_block(x: Tensor[T, D, bf16], w_qkv: Tensor[3 * D, D, bf16], b_qkv: Tensor[3 * D, bf16],
               w_o: Tensor[D, D, bf16], b_o: Tensor[D, bf16], ln_w: Tensor[D, bf16], ln_b: Tensor[D, bf16]):
    heads = qkv(x, w_qkv, b_qkv).reshape(T, 3, H, HD)                  # views: nothing is copied
    q, k, v = (heads.select(1, i).permute(1, 0, 2) for i in range(3))  # each [H, T, HD]
    h = x + out_proj(attention(q, k, v), w_o, b_o)                     # the residual add...
    return layer_norm(h, ln_w, ln_b)                                    # ...and the norm: one fused kernel
