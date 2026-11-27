"""Verify the port against transformers' GPT2LMHeadModel, op by op, layer by layer, then the logits (``docs/en/guide/migrate.md``, step 4).

    python -m gpt2.verify --dtype bf16                   # GPT-2 small, the Hugging Face weights (openai-community/gpt2)
    python -m gpt2.verify --dtype f32 --tokens 1024
    python -m gpt2.verify --random --layers 2            # a small random model: no download

Four checks, on the same prompt:

1. **Each op alone, on torch's inputs** (forward hooks on the torch modules give every module's input and output): the op of the port is run on
   torch's input and compared with torch's output. This says which ops are torch's bytes and which are within a tolerance, without any drift
   from the ops before them.
2. **Each layer in the plan** (``taps=``: copies of the plan's own buffers, the plan unchanged): every op's output inside the one plan, against
   torch's output of that op. This is the drift of a whole forward, layer by layer; where it jumps, check 1 says which op did it.
3. **The logits**: the largest difference relative to the largest logit, and how often the argmax (the greedy next token) agrees; and the same
   for torch against itself (its eager attention against its SDPA attention), which says how close two implementations of one model get.
4. **Padding**: a prompt shorter than the bucket, right-padded with two different fillers: the logits of its real positions do not depend on
   the padding (every op is per row but the attention, which is causal).
"""

import argparse

import torch

import tilefish
from tilefish import Tensor, i64

from .model import FUSION, Config, build, weights_of

TEXT = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped "
    "into the book her sister was reading, but it had no pictures or conversations in it, \"and what is the use of a book,\" thought Alice, "
    "\"without pictures or conversations?\" So she was considering in her own mind (as well as she could, for the hot day made her feel very "
    "sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies, when "
    "suddenly a White Rabbit with pink eyes ran close by her. "
)


def hf_model(dtype, random_layers=None, attention="sdpa"):
    """transformers' GPT2LMHeadModel in eval mode on the GPU: the Hugging Face weights, or a small random model of ``random_layers`` layers
    (seeded: the same weights at every call). ``attention`` is its ``attn_implementation``, ``"sdpa"`` (the default) or ``"eager"``."""
    from transformers import GPT2Config, GPT2LMHeadModel

    if random_layers is None:
        model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation=attention)
    else:
        torch.manual_seed(0)
        cfg = GPT2Config(n_layer=random_layers, n_head=2, n_embd=128, vocab_size=512, n_positions=128, attn_implementation=attention)
        model = GPT2LMHeadModel(cfg)
    return model.to("cuda", dtype).eval()


def prompt(model, tokens):
    """``tokens`` token ids of the text (repeated as needed) for the Hugging Face model, seeded random ids for a random one."""
    if model.config.vocab_size == 50257:
        from transformers import AutoTokenizer

        ids = AutoTokenizer.from_pretrained("openai-community/gpt2")(TEXT)["input_ids"]
        return torch.tensor((ids * (tokens // len(ids) + 1))[:tokens], device="cuda")
    g = torch.Generator(device="cuda").manual_seed(1)
    return torch.randint(0, model.config.vocab_size, (tokens,), generator=g, device="cuda")


def torch_activations(model, idx):
    """Every module's input and output in one forward of the torch model (forward hooks), and the logits."""
    acts = {}

    def keep(name, inputs=False):
        def hook(module, args, out=None):
            t = args[0] if inputs else out
            t = t[0] if isinstance(t, tuple) else t
            acts[name] = t.detach().reshape(-1, t.shape[-1])  # [1, T, C] -> [T, C], as the port has it

        return hook

    t = model.transformer
    handles = [t.h[0].register_forward_pre_hook(keep("embed", inputs=True)), t.ln_f.register_forward_hook(keep("ln_f"))]
    for i, b in enumerate(t.h):
        handles += [
            b.ln_1.register_forward_hook(keep(f"{i}.ln_1")), b.attn.c_attn.register_forward_hook(keep(f"{i}.c_attn")),
            b.attn.c_proj.register_forward_pre_hook(keep(f"{i}.attention", inputs=True)), b.attn.c_proj.register_forward_hook(keep(f"{i}.attn_proj")),
            b.ln_2.register_forward_hook(keep(f"{i}.ln_2")), b.mlp.c_fc.register_forward_hook(keep(f"{i}.c_fc")),
            b.mlp.act.register_forward_hook(keep(f"{i}.gelu")), b.mlp.c_proj.register_forward_hook(keep(f"{i}.mlp_proj")),
            b.register_forward_hook(keep(f"{i}.out")),
        ]
    with torch.no_grad():
        acts["logits"] = model(idx[None]).logits[0]
    for h in handles:
        h.remove()
    return acts


def compare(got, ref):
    """``(fraction of elements with equal bytes, largest |difference| / largest |reference|)``."""
    got, ref = got.reshape(ref.shape), ref
    bits = torch.int16 if ref.element_size() == 2 else torch.int32
    equal = int((got.view(bits) == ref.view(bits)).sum()) / ref.numel()  # counted in integers: a float mean of 10**7 ones is not 1
    return equal, ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


def line(name, result):
    eq, rel = result
    return f"  {name:<12} {'identical' if eq == 1.0 else f'{eq:7.2%} equal'}   max rel {rel:.1e}"


def check_ops(m, w, acts, idx, layers):
    """Check 1: each op of the port alone, on torch's input."""
    L = m.cfg.n_layer

    @tilefish.graph(name="embed_alone", fusion=FUSION)
    def embed_alone(idx: Tensor[m.T, i64], wte: Tensor[m.Vp, m.D, m.dt], wpe: Tensor[m.P, m.D, m.dt]):
        return m.embed(idx, wte, wpe)

    @tilefish.graph(name="ln_alone", fusion=FUSION)
    def ln_alone(x: Tensor[m.T, m.D, m.dt], w: Tensor[m.D, m.dt], b: Tensor[m.D, m.dt]):
        return m.layer_norm(x, w, b)

    @tilefish.graph(name="gelu_alone", fusion=FUSION)
    def gelu_alone(x: Tensor[m.T, 4 * m.D, m.dt]):
        return m.gelu_new(x)

    @tilefish.graph(name="add_alone", fusion=FUSION)
    def add_alone(x: Tensor[m.T, m.D, m.dt], y: Tensor[m.T, m.D, m.dt]):
        return x + y

    results = {}

    def check(name, got, ref):
        results[name] = compare(got, ref)
        print(line(name.split(".")[-1], results[name]))

    print("1. each op alone, on torch's input:")
    check("embed", tilefish.run(embed_alone, idx, w["wte"], w["wpe"]), acts["embed"])
    for i in layers:
        x_in = acts["embed"] if i == 0 else acts[f"{i - 1}.out"]
        qkv = acts[f"{i}.c_attn"].reshape(-1, 3, m.H, m.HD)
        q, k, v = (qkv[:, j].permute(1, 0, 2) for j in range(3))  # torch views: their pointers and strides go to the kernel
        mid = tilefish.run(add_alone, x_in, acts[f"{i}.attn_proj"])  # the residual stream between attention and MLP
        print(f" layer {i}:")
        check(f"{i}.ln_1", tilefish.run(ln_alone, x_in, w["ln_1_w"][i], w["ln_1_b"][i]), acts[f"{i}.ln_1"])
        check(f"{i}.c_attn", tilefish.run(m.c_attn, acts[f"{i}.ln_1"], w["attn_w"][i], w["attn_b"][i]), acts[f"{i}.c_attn"])
        check(f"{i}.attention", tilefish.run(m.attention, q, k, v), acts[f"{i}.attention"])
        check(f"{i}.attn_proj", tilefish.run(m.attn_proj, acts[f"{i}.attention"], w["attn_proj_w"][i], w["attn_proj_b"][i]), acts[f"{i}.attn_proj"])
        check(f"{i}.ln_2", tilefish.run(ln_alone, mid, w["ln_2_w"][i], w["ln_2_b"][i]), acts[f"{i}.ln_2"])
        check(f"{i}.c_fc", tilefish.run(m.c_fc, acts[f"{i}.ln_2"], w["fc_w"][i], w["fc_b"][i]), acts[f"{i}.c_fc"])
        check(f"{i}.gelu", tilefish.run(gelu_alone, acts[f"{i}.c_fc"]), acts[f"{i}.gelu"])
        check(f"{i}.mlp_proj", tilefish.run(m.mlp_proj, acts[f"{i}.gelu"], w["mlp_proj_w"][i], w["mlp_proj_b"][i]), acts[f"{i}.mlp_proj"])
        check(f"{i}.residual", tilefish.run(add_alone, mid, acts[f"{i}.mlp_proj"]), acts[f"{i}.out"])
    check("ln_f", tilefish.run(ln_alone, acts[f"{L - 1}.out"], w["ln_f_w"], w["ln_f_b"]), acts["ln_f"])
    check("lm_head", tilefish.run(m.lm_head, acts["ln_f"], w["wte"])[:, : m.V], acts["logits"])  # the real vocabulary's columns
    return results


def plan_taps(plan, tokens):
    """``{torch activation name: plan buffer}`` for the taps of check 2, read off the plan's steps: each GEMM's input and output, and the residual
    stream (the other output of the fused add + layer norm after each MLP)."""
    steps = plan.steps(T=tokens)
    taps, layer = {}, {"c_attn": -1}
    names = {"c_attn": ("ln_1", "c_attn"), "attn_proj": ("attention", "attn_proj"), "c_fc": ("ln_2", "c_fc"), "mlp_proj": ("gelu", "mlp_proj")}
    for n, s in enumerate(steps):
        op = s["entry"].split(".")[0]
        args = {a["name"]: a["binding"] for a in s["args"]}
        if op == "c_attn":
            layer["c_attn"] += 1
        i = layer["c_attn"]
        if op in names:
            taps[f"{i}.{names[op][0]}"], taps[f"{i}.{names[op][1]}"] = args["a"], args["out"]
        if op == "mlp_proj" and n + 2 < len(steps) and steps[n + 2]["entry"].startswith("c_attn"):
            nxt = {a["binding"] for a in steps[n + 2]["args"]}
            outs = [a["binding"] for a in steps[n + 1]["args"] if a["name"].startswith("out") and a["binding"] not in nxt]
            taps[f"{i}.out"] = outs[0]
        if op == "lm_head":
            taps["ln_f"] = args["a"]
    return taps


def check_layers(m, w, acts, idx):
    """Check 2: every op's output inside the plan of the whole model (taps), against torch's."""
    plan = tilefish.plan(m.gpt2)
    taps = plan_taps(plan, idx.shape[0])
    tensors = {buf: torch.empty(plan.shape_of(buf, T=idx.shape[0]), dtype=acts["logits"].dtype, device="cuda") for buf in set(taps.values())}
    logits = tilefish.run(m.gpt2, idx, **w, taps=tensors)
    print("2. each layer inside the plan (taps), against torch:")
    for i in range(m.cfg.n_layer):
        cells = [f"{k}: {compare(tensors[taps[f'{i}.{k}']], acts[f'{i}.{k}'])[1]:.1e}" for k in ("ln_1", "attention", "gelu", "out") if f"{i}.{k}" in taps]
        print(f"  layer {i:2}  max rel  " + "  ".join(cells))
    print(line("ln_f", compare(tensors[taps["ln_f"]], acts["ln_f"])))
    return logits


def check_logits(logits, ref, baseline):
    """Check 3: the logits, and torch against itself (its eager attention against its SDPA attention): how far two torch runs of the same
    model already are."""
    def summary(got):
        eq, rel = compare(got, ref)
        differ = (got.float().argmax(-1) != ref.float().argmax(-1)).nonzero().flatten()
        best = ref.float()[differ].topk(2, -1).values
        tie = f" (where not, torch's two best logits are at most {(best[:, 0] - best[:, 1]).max().item():.2g} apart)" if len(differ) else ""
        return (f"{eq:.1%} of the elements equal, max |diff| {(got.float() - ref.float()).abs().max().item():.3g} (rel {rel:.1e}); "
                f"argmax agrees at {ref.shape[0] - len(differ)} of {ref.shape[0]} positions{tie}"), (ref.shape[0] - len(differ)) / ref.shape[0], rel

    text, agree, rel = summary(logits)
    print(f"3. logits [{ref.shape[0]}, {ref.shape[1]}], max |logit| {ref.float().abs().max().item():.3g}:")
    print(f"  tilefish     {text}")
    print(f"  torch eager  {summary(baseline)[0]}")
    return agree, rel


def check_padding(m, w, hf, tokens):
    """Check 4: ``tokens - 37`` real tokens right-padded to the bucket with zeros, then with random ids: the real positions' logits are the same."""
    n = tokens - 37
    a, b = prompt(hf, tokens), prompt(hf, tokens)
    a[n:] = 0
    b[n:] = torch.randint(0, m.cfg.vocab_size, (tokens - n,), generator=torch.Generator(device="cuda").manual_seed(2), device="cuda")
    same = torch.equal(tilefish.run(m.gpt2, a, **w)[:n], tilefish.run(m.gpt2, b, **w)[:n])
    print(f"4. padding: {n} tokens padded to the bucket T = {tokens} with zeros, then with random ids: the logits of the {n} real positions are "
          f"{'identical' if same else 'DIFFERENT'}")
    return same


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    ap.add_argument("--tokens", type=int, default=256, help="the prompt's length: one of the plan's buckets")
    ap.add_argument("--random", action="store_true", help="a small random model instead of the Hugging Face weights")
    ap.add_argument("--layers", type=int, default=2, help="the layers of the random model")
    ap.add_argument("--pad-vocab", type=int, default=1, help="pad wte to a multiple of this (64: the lm_head GEMM gets an aligned N)")
    ap.add_argument("--all-layers", action="store_true", help="check 1 for every layer (default: the first and the last)")
    a = ap.parse_args(argv)
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[a.dtype]
    hf = hf_model(dtype, a.layers if a.random else None)
    cfg = Config.of(hf.config, buckets=(16, 64) if a.random else None, pad_vocab=a.pad_vocab)
    m = build(cfg, {"bf16": tilefish.bf16, "f32": tilefish.f32}[a.dtype])
    w = weights_of(hf, cfg)
    idx = prompt(hf, a.tokens)
    acts = torch_activations(hf, idx)
    layers = range(cfg.n_layer) if a.all_layers else sorted({0, cfg.n_layer - 1})
    print(f"GPT-2 {cfg.n_layer} layers, {a.dtype}, T = {a.tokens}, {'random weights' if a.random else 'openai-community/gpt2'}; "
          f"torch {torch.__version__}, {torch.cuda.get_device_name()}")
    ops = check_ops(m, w, acts, idx, layers)
    logits = check_layers(m, w, acts, idx)
    with torch.no_grad():
        eager = hf_model(dtype, a.layers if a.random else None, attention="eager")(idx[None]).logits[0]
    agree, rel = check_logits(logits, acts["logits"], eager)
    padding = check_padding(m, w, hf, a.tokens)
    return {"ops": ops, "argmax_agreement": agree, "logits_rel": rel, "padding": padding}


if __name__ == "__main__":
    main()
