"""``from tilefish import torch``: torch itself, under a tilefish import (an experiment, branch ``exp/torch-superset``).

Every name is torch's own object (``tilefish.torch.nn.Module is torch.nn.Module``), so code written against torch runs eagerly exactly as
it does with ``import torch``: nothing here wraps, copies or reimplements the torch API. What tilefish adds is outside this namespace, so it
never shadows a torch name: :func:`tilefish.from_torch` captures a module's forward (``torch.export`` to core ATen) and maps it to a
``@tilefish.graph`` (``tilefish._torchcap``).

The three import lines of a torch model become::

    from tilefish import torch
    from tilefish.torch import nn
    from tilefish.torch.nn import functional as F
"""

import torch as _torch
from torch import *  # noqa: F401,F403  (torch's __all__: Tensor, tensor, zeros, ...)

from . import nn as nn  # noqa: E402  (the submodule proxy, so `tilefish.torch.nn.functional` imports)

__version__ = _torch.__version__


def __getattr__(name: str):  # everything torch has that its __all__ does not list (cuda, amp, backends, _C, ...)
    return getattr(_torch, name)


def __dir__():
    return sorted(set(dir(_torch)) | {"nn"})
