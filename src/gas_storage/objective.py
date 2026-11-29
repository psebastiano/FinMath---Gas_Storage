"""Utility and training loss."""
import math

import torch
from torch import Tensor


def exp_utility(w: Tensor, r: float) -> Tensor:
    """U(w) = (1 - exp(-r w)) / r."""
    #Here w is the final wealth at the end of the year.
    #the error goes backward only one per year at end, not everyday.
    return (1.0 - torch.exp(-r * w))/r


def loss_fn(pnl: Tensor, r: float) -> Tensor:
    """Same optimum as -mean U(W) (the paper's criterion, with its sign typo fixed), but numerically stable.

    -mean U(W) = (mean exp(-rW) - 1) / r is increasing in mean exp(-rW), and so is
    log mean exp(-rW) = logsumexp(-rW) - log B.  Minimizing either gives the same strategy,
    but logsumexp never computes exp of a huge number (SFMod: |rW| ~ 200 before training -> inf).
    The value is -(certainty equivalent), in units of pnl_scale.
    """
    return (torch.logsumexp(-r * pnl, dim=0) - math.log(pnl.numel())) / r
