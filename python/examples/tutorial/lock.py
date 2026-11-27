import tilefish

tilefish.runtime.write_lock("build/", "block.lock.json")  # on the GPU, after export.py: commit this file
print("wrote block.lock.json")
