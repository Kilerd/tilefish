"""Causal attention for the GPT-2 example: a flash-attention forward in Triton (the hand-written kernel of the port).

One program per block of ``BLOCK_M`` queries and one head: an online softmax over blocks of ``BLOCK_N`` keys up to the diagonal, f32
accumulation, ``P`` rounded to the input type before its product with ``V`` (16-bit inputs), the output rounded once. ``q``, ``k`` and ``v`` are
strided ``[H, T, HD]`` views of the fused projection (one head stride and one token stride for all three); ``o`` is dense ``[T, H * HD]``,
the layout ``c_proj`` reads. It is not torch's attention kernel, so its bytes are not torch's: it is compared within a tolerance
(``docs/en/guide/migrate.md``). Adapted from the spike of branch ``exp/torch-superset``. Importing this module imports Triton; the declaration in
``model.py`` names it as a string, so the model is declared without Triton.
"""

import triton
import triton.language as tl


@triton.jit
def causal_attention(
    q, k, v, o,
    s_head, s_tok,
    n_tok,
    H: tl.constexpr, HD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SCALE: tl.constexpr, IEEE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HD)
    row_ok = offs_m < n_tok
    qv = tl.load(q + h * s_head + offs_m[:, None] * s_tok + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HD], tl.float32)
    hi = tl.minimum((pid_m + 1) * BLOCK_M, n_tok)  # causal: no key after the block's last query
    for start in range(0, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        col_ok = offs_n < n_tok
        kt = tl.load(k + h * s_head + offs_n[None, :] * s_tok + offs_d[:, None], mask=col_ok[None, :], other=0.0)  # [HD, BLOCK_N]
        if IEEE:
            s = tl.dot(qv, kt, input_precision="ieee")
        else:
            s = tl.dot(qv, kt)
        s = s * SCALE
        keep = col_ok[None, :] & (offs_m[:, None] >= offs_n[None, :])
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        vv = tl.load(v + h * s_head + offs_n[:, None] * s_tok + offs_d[None, :], mask=col_ok[:, None], other=0.0)  # [BLOCK_N, HD]
        if IEEE:
            acc += tl.dot(p, vv, input_precision="ieee")
        else:
            acc += tl.dot(p.to(vv.dtype), vv)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(o + offs_m[:, None] * (H * HD) + h * HD + offs_d[None, :], acc.to(o.dtype.element_ty), mask=row_ok[:, None])
