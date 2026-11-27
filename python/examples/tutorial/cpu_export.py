import pathlib

import tilefish
from model import block

p = tilefish.runtime.export(block, "build-cpu/", lock="block.lock.json")  # no GPU needed: the device's facts come from the lock
print("same plan digest as the GPU export:", p.digest == pathlib.Path("plan.pin").read_text().strip())
