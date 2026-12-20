"""Oracle and statistical checks.

The baselines (backdoor regression with a known graph, PC then regression) come
with milestone 3.
"""

from __future__ import annotations

import math

import torch
from prior import Task
from torch import Tensor

LOG_2PI = math.log(2 * math.pi)


def oracle_nll(task: Task) -> Tensor:
    """(b, q) NLL of the true query samples under the exact do-distribution.

    In the task's standardised units, averaged over each query's samples.
    """
    sd = task.oracle_sd[..., None]
    z = (task.query_samples - task.oracle_mean[..., None]) / sd
    return (0.5 * z**2 + sd.log() + 0.5 * LOG_2PI).mean(-1)


def ks_statistic(samples: Tensor, mean: Tensor, sd: Tensor) -> Tensor:
    """(m,) one-sample KS statistics of (m, s) samples against N(mean, sd)."""
    s = samples.shape[-1]
    z = ((samples - mean[:, None]) / sd[:, None]).double()
    cdf = torch.special.ndtr(z).sort(-1).values
    rank = torch.arange(1, s + 1, dtype=torch.float64, device=samples.device)
    return torch.maximum(rank / s - cdf, cdf - (rank - 1) / s).amax(-1)


def kolmogorov_pvalue(statistic: Tensor, n: int) -> Tensor:
    """Asymptotic KS p-value, with Stephens' (1970) small-sample correction."""
    root = math.sqrt(n)
    lam = (root + 0.12 + 0.11 / root) * statistic.double()
    k = torch.arange(1, 101, dtype=torch.float64, device=statistic.device)
    terms = 2 * (-1) ** (k - 1) * torch.exp(-2 * k**2 * lam[..., None] ** 2)
    return terms.sum(-1).clamp(0, 1)


def uniformity_pvalue(pvalues: Tensor) -> float:
    """KS p-value of a set of p-values against Uniform(0, 1)."""
    p = pvalues.double().flatten().sort().values
    n = p.numel()
    rank = torch.arange(1, n + 1, dtype=torch.float64)
    statistic = torch.maximum(rank / n - p, p - (rank - 1) / n).max()
    return float(kolmogorov_pvalue(statistic, n))
