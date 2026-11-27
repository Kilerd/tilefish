import pathlib

import torch

import tilefish
from data import make
from model import block

p = tilefish.runtime.export(block, "build/")  # cubins, manifest.json, plan.json: every bucket of T
pathlib.Path("plan.pin").write_text(p.digest + "\n")  # the pin: keep it outside build/, where you trust it
print("exported", p)
print("plan digest", p.digest)

x, wts = make(tokens=64)
y = tilefish.run(block, x, **wts, mode="replay", plan="build/", pin=p.digest)  # the files on disk, verified first
print("replay equals jit:", torch.equal(y, tilefish.run(block, x, **wts)))

bound = tilefish.runtime.bind_weights(block, wts, mode="replay", plan="build/", pin=p.digest)  # the weights, once
print("weights bound once, same bytes:", torch.equal(bound.run(x), y))

data = pathlib.Path("data")  # raw bytes for the Rust and C++ hosts
data.mkdir(exist_ok=True)
for name, t in {"x": x, **wts, "y": y}.items():
    (data / f"{name}.bin").write_bytes(t.cpu().view(torch.uint8).numpy().tobytes())
