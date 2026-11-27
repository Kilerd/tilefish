"""Export the port's plans, replay them, and write what the Rust runner reads (``docs/en/guide/migrate.md``, step 5).

    python -m gpt2.export build/ --dtype bf16
    cargo run --release --manifest-path gpt2/runner/Cargo.toml -- build/ $(cat build/plan.pin)

``build/plan/`` is the export (cubins, ``manifest.json``, ``plan.json``: one plan per bucket of ``T``), ``build/plan.pin`` the plan's digest,
``build/weights/`` the weights as raw bytes and ``build/cases/`` a prompt per bucket with the logits Python's replay computed for it;
``build/cases.json`` lists them. With ``--bench``, each bucket is also timed: the plan captured in a CUDA graph against the torch model.
"""

import argparse
import json
import pathlib
import time

import torch

import tilefish

from .model import Config, build, weights_of
from .verify import hf_model, prompt


def raw(t):
    return t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def timed(fn, reps=50):
    """Milliseconds per call of ``fn`` (CUDA events, after a warm-up)."""
    for _ in range(5):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("directory")
    ap.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    ap.add_argument("--random", action="store_true", help="a small random model instead of the Hugging Face weights")
    ap.add_argument("--layers", type=int, default=2, help="the layers of the random model")
    ap.add_argument("--pad-vocab", type=int, default=1, help="pad wte to a multiple of this (64: the lm_head GEMM gets an aligned N)")
    ap.add_argument("--bench", action="store_true", help="time each bucket: the plan in a CUDA graph, and the torch model")
    a = ap.parse_args(argv)
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[a.dtype]
    hf = hf_model(dtype, a.layers if a.random else None)
    cfg = Config.of(hf.config, buckets=(16, 64) if a.random else None, pad_vocab=a.pad_vocab)
    m = build(cfg, {"bf16": tilefish.bf16, "f32": tilefish.f32}[a.dtype])
    w = weights_of(hf, cfg)
    out = pathlib.Path(a.directory)

    t0 = time.time()
    p = tilefish.runtime.export(m.gpt2, out / "plan", reuse=True)  # every bucket of T; intermediates share bytes; regions verified
    (out / "plan.pin").write_text(p.digest + "\n")
    steps = p.steps(T=cfg.buckets[0])
    kinds = {k: sum(1 for s in steps if s["kind"] == k) for k in ("library", "kernel")}
    print(f"exported {p} in {time.time() - t0:.0f} s: per bucket {len(steps)} steps, {kinds['library']} cuBLASLt GEMMs and {kinds['kernel']} "
          f"kernels; arena {p.arena_bytes / 2**20:.1f} MiB; pin {p.digest}")

    bound = tilefish.runtime.bind_weights(m.gpt2, w, mode="replay", plan=out / "plan", pin=p.digest)  # the weights, bound once
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "cases").mkdir(exist_ok=True)
    doc = {"dtype": a.dtype, "vocab": cfg.vocab_size, "weights": [], "cases": []}
    results = {"plan": p, "replay_equals_jit": {}}
    for name, t in w.items():
        (out / "weights" / f"{name}.bin").write_bytes(raw(t))
        doc["weights"].append({"name": name, "shape": list(t.shape), "file": f"weights/{name}.bin"})
    for tokens in cfg.buckets:
        idx = prompt(hf, tokens)
        logits = bound.run(idx)  # replay: the exported files, verified against the pin
        same = torch.equal(logits, tilefish.run(m.gpt2, idx, **w))  # jit: the same binaries built in memory
        results["replay_equals_jit"][tokens] = same
        (out / "cases" / f"T{tokens}.idx.bin").write_bytes(raw(idx))
        (out / "cases" / f"T{tokens}.logits.bin").write_bytes(raw(logits))
        doc["cases"].append({"tokens": tokens, "idx": f"cases/T{tokens}.idx.bin", "logits": f"cases/T{tokens}.logits.bin"})
        line = f"T={tokens}: replay equals jit: {same}"
        if a.bench:
            cap = bound.capture(idx)
            with torch.no_grad():
                eager = timed(lambda: hf(idx[None]))
            line += f"; ms per forward: tilefish (CUDA graph) {timed(cap.replay):.3f}, torch eager {eager:.3f}"
        print(line)
    (out / "cases.json").write_text(json.dumps(doc, indent=1) + "\n")
    return results


if __name__ == "__main__":
    main()
