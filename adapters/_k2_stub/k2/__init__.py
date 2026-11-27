"""Minimal inference-only stand-in for k2, used by adapters/auden.py when k2 is not installed (the ``auden``
package imports k2 unconditionally). Only the two forward ops the ASR inference path calls are implemented, with
the same formulas as the pure-PyTorch path in auden's ``zipformer/utils/scaling.py``:
  swoosh_l(x) = log(1 + exp(x - 4)) - 0.08 x - 0.035
  swoosh_r(x) = log(1 + exp(x - 1)) - 0.08 x - 0.313261687
Anything else raises when called (it is only needed for training).
"""
import torch


def swoosh_l_forward(x):
    return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 4.0) - 0.08 * x - 0.035


def swoosh_r_forward(x):
    return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 1.0) - 0.08 * x - 0.313261687


class RaggedTensor:  # only evaluated as a type annotation
    def __init__(self, *a, **k):
        raise NotImplementedError("k2 stand-in: RaggedTensor is a type placeholder only")


def __getattr__(name):
    def _unavailable(*a, **k):
        raise NotImplementedError(f"k2 stand-in does not implement k2.{name} (inference only)")
    return _unavailable
