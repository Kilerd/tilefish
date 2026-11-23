"""``tilefish.torch.nn``: ``torch.nn`` itself (every name is torch's object). See :mod:`tilefish.torch`."""

import torch.nn as _nn
from torch.nn import *  # noqa: F401,F403

from . import functional  # noqa: E402,F401


def __getattr__(name: str):
    return getattr(_nn, name)


def __dir__():
    return sorted(set(dir(_nn)) | {"functional"})
