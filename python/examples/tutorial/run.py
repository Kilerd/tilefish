import torch
import torch.nn.functional as F

import tilefish
from data import make
from model import block, proj

x, wts = make(tokens=64)
y = tilefish.run(block, x, **wts)  # jit: every binary built in memory, the plan run on the GPU

# the same block written in torch
h = F.rms_norm(x, (512,), wts["w_norm"], eps=1e-6)
ref = x + F.silu(F.linear(h, wts["w"], wts["b"]))

print("block, max |tilefish - torch|:", (y.float() - ref.float()).abs().max().item())
print("block, elements equal:", (y == ref).float().mean().item())
print("proj alone, bytes equal to F.linear:", torch.equal(tilefish.run(proj, h, wts["w"], wts["b"]), F.linear(h, wts["w"], wts["b"])))
