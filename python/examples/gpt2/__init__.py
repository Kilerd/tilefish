"""GPT-2 hand-ported to tilefish: the worked example of ``docs/en/guide/migrate.md``.

From ``python/examples`` (the package is ``gpt2``; it needs ``tilefish[gpu]`` and ``transformers``):

    python -m gpt2.verify --dtype bf16            # every op and every layer against transformers' GPT2LMHeadModel, then the logits
    python -m gpt2.export --dtype bf16 build/     # export the plans for T = 64, 256, 1024, replay them, write the Rust runner's inputs
    cargo run --release --manifest-path gpt2/runner/Cargo.toml -- build/ $(cat build/plan.pin)

``model.py`` is the port and imports neither torch nor Triton; ``attention.py`` is the Triton kernel it declares.
"""
