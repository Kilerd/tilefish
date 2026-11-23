"""A causal flash-attention forward in Triton, for ``scaled_dot_product_attention`` of the torch capture (an experiment).

One program per (block of ``BLOCK_M`` queries, head): an online softmax over blocks of ``BLOCK_N`` keys up to the diagonal, f32 accumulation,
``P`` rounded to the input type before its product with ``V`` (16-bit inputs), the output rounded once. q, k and v are strided ``[H, T, D]`` views
(their head and token strides are arguments); the output is dense ``[T, H, D]`` (``OUT_THD``, torch's memory order of the result) or ``[H, T, D]``.
Importing this module imports Triton; the declaration (``attention.py``) names it as a string.
"""

import triton
import triton.language as tl


@triton.jit
def causal_attention(
    q, k, v, o,
    q_s0, q_s1, k_s0, k_s1, v_s0, v_s1,
    n_tok,
    H: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    IEEE: tl.constexpr, OUT_THD: tl.constexpr, CAUSAL: tl.constexpr, SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    row_ok = offs_m < n_tok
    qv = tl.load(q + h * q_s0 + offs_m[:, None] * q_s1 + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    if CAUSAL:
        hi = tl.minimum((pid_m + 1) * BLOCK_M, n_tok)
    else:
        hi = n_tok
    for start in range(0, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        col_ok = offs_n < n_tok
        kt = tl.load(k + h * k_s0 + offs_n[None, :] * k_s1 + offs_d[:, None], mask=col_ok[None, :], other=0.0)  # [D, BLOCK_N]
        if IEEE:
            s = tl.dot(qv, kt, input_precision="ieee")
        else:
            s = tl.dot(qv, kt)
        s = s * SCALE
        keep = col_ok[None, :]
        if CAUSAL:
            keep = keep & (offs_m[:, None] >= offs_n[None, :])
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        vv = tl.load(v + h * v_s0 + offs_n[:, None] * v_s1 + offs_d[None, :], mask=col_ok[:, None], other=0.0)  # [BLOCK_N, D]
        if IEEE:
            acc += tl.dot(p, vv, input_precision="ieee")
        else:
            acc += tl.dot(p.to(vv.dtype), vv)
        m_i = m_new
    acc = acc / l_i[:, None]
    if OUT_THD:
        at = offs_m[:, None] * (H * D) + h * D + offs_d[None, :]
    else:
        at = h * n_tok * D + offs_m[:, None] * D + offs_d[None, :]
    tl.store(o + at, acc.to(o.dtype.element_ty), mask=row_ok[:, None])
