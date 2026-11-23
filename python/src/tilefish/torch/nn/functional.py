"""``tilefish.torch.nn.functional``: ``torch.nn.functional`` itself (every name is torch's object). See :mod:`tilefish.torch`."""

import torch.nn.functional as _F
from torch.nn.functional import *  # noqa: F401,F403


def __getattr__(name: str):
    return getattr(_F, name)


def __dir__():
    return sorted(dir(_F))
