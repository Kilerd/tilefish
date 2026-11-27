import triton
import triton.language as tl


@triton.jit
def causal_attention(q, k, v, o, s_head, s_tok, n, H: tl.constexpr, HD: tl.constexpr, BLOCK: tl.constexpr, SCALE: tl.constexpr):
    # one program per BLOCK queries of one head: an online softmax over the keys up to the diagonal
    m = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    d = tl.arange(0, HD)
    qv = tl.load(q + h * s_head + m[:, None] * s_tok + d[None, :], mask=m[:, None] < n, other=0.0)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    total = tl.zeros([BLOCK], tl.float32)
    acc = tl.zeros([BLOCK, HD], tl.float32)
    for start in range(0, tl.minimum((tl.program_id(0) + 1) * BLOCK, n), BLOCK):
        j = start + tl.arange(0, BLOCK)
        kt = tl.load(k + h * s_head + j[None, :] * s_tok + d[:, None], mask=j[None, :] < n, other=0.0)
        s = tl.where((j[None, :] < n) & (m[:, None] >= j[None, :]), tl.dot(qv, kt) * SCALE, float("-inf"))
        new = tl.maximum(best, tl.max(s, 1))
        p = tl.exp(s - new[:, None])
        alpha = tl.exp(best - new)
        total = total * alpha + tl.sum(p, 1)
        vv = tl.load(v + h * s_head + j[:, None] * s_tok + d[None, :], mask=j[:, None] < n, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        best = new
    tl.store(o + m[:, None] * (H * HD) + h * HD + d[None, :], (acc / total[:, None]).to(tl.bfloat16), mask=m[:, None] < n)
