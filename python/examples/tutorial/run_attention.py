import torch
import torch.nn.functional as F

import tilefish
from attention_block import attn_block, out_proj

g = torch.Generator(device="cuda").manual_seed(0)


def randn(*shape, scale=1.0):
    return scale * torch.randn(*shape, generator=g, device="cuda", dtype=torch.bfloat16)


x = randn(64, 256)
w = {"w_qkv": randn(768, 256, scale=256**-0.5), "b_qkv": randn(768, scale=0.1), "w_o": randn(256, 256, scale=256**-0.5),
     "b_o": randn(256, scale=0.1), "ln_w": 1 + randn(256, scale=0.1), "ln_b": randn(256, scale=0.1)}

# the block in torch, keeping the output of each op
ref = {"qkv": F.linear(x, w["w_qkv"], w["b_qkv"])}
q, k, v = ref["qkv"].view(64, 3, 4, 64).permute(1, 2, 0, 3)  # each [H, T, HD]
ref["attention"] = F.scaled_dot_product_attention(q, k, v, is_causal=True).permute(1, 0, 2).reshape(64, 256)
ref["out_proj"] = F.linear(ref["attention"], w["w_o"], w["b_o"])
ref["block"] = F.layer_norm(x + ref["out_proj"], (256,), w["ln_w"], w["ln_b"], eps=1e-5)

# which buffer of the plan each op writes, read off the plan's steps at T = 64
plan = tilefish.plan(attn_block)
steps = {s["entry"].split(".")[0]: {a["name"]: a["binding"] for a in s["args"]} for s in plan.steps(T=64)}
for op, args in steps.items():
    print(f"{op:<18} {args}")
buffer = {"qkv": steps["qkv"]["out"], "attention": steps["attention"]["o"], "out_proj": steps["out_proj"]["out"]}
taps = {b: torch.empty(plan.shape_of(b, T=64), dtype=torch.bfloat16, device="cuda") for b in buffer.values()}

y = tilefish.run(attn_block, x, **w, taps=taps)  # taps: copies of those buffers, made during the run
got = {name: taps[b] for name, b in buffer.items()} | {"block": y}
for name in ("qkv", "attention", "out_proj", "block"):
    diff = (got[name].float() - ref[name].float()).abs().max().item()
    print(f"{name:<9} {buffer.get(name, 'out0'):<4} elements equal {(got[name] == ref[name]).float().mean().item():.4f}, max |diff| {diff:.4f}")
print("out_proj alone on torch's input, equal to F.linear:",
      torch.equal(tilefish.run(out_proj, ref["attention"], w["w_o"], w["b_o"]), ref["out_proj"]))
