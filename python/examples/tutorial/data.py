import torch


def make(tokens=64, seed=0):
    """Seeded test data on the GPU: an input x and the block's three weights."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.bfloat16)

    x = randn(tokens, 512)
    weights = {"w_norm": 1 + 0.1 * randn(512), "w": randn(512, 512) / 512**0.5, "b": 0.1 * randn(512)}
    return x, weights
