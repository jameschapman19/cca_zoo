"""The classical baseline for joint densities: a Gaussian copula fitted per task.

Each column's marginal is a Gaussian kernel density estimate with the
normal-reference bandwidth 1.06 sd n^(-1/5), mixed with weight DEFENSIVE with a
Gaussian three times as wide as the column, so cells beyond the context keep a
sensible density; without it a few such cells dominate the average. Leave-one-
out bandwidths and Silverman's robust rule both did worse on the prior. The
marginal CDFs map columns to normal scores, whose correlation matrix is shrunk
towards the identity, R = (1 - lam) C + lam I, with lam chosen by 5-fold
cross-validated log-likelihood on the context. This is the joint-density
analogue of cross-validated ridge CCA: the best a careful analyst gets from the
context without a learned model, and like the joint head it conditions exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

LOG2PI = math.log(2 * math.pi)
SHRINKAGE = torch.linspace(0, 0.95, 20)
FOLDS = 5
DEFENSIVE = 0.01


@dataclass
class Copula:
    """Fitted copulas for a batch of tasks, with the Joint interface."""

    data: torch.Tensor  # (b, n, c) the context the kernels sit on
    rows: torch.Tensor  # (b, n) context rows that exist
    columns: torch.Tensor  # (b, c)
    bandwidth: torch.Tensor  # (b, c)
    correlation: torch.Tensor  # (b, c, c), identity on padded columns

    def warp(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normal scores z (b, m, c) and log dz/dx (b, m, c), zero when padded."""
        return _warp(self.data, self.rows, self.bandwidth, x, self.columns)

    def log_prob(
        self, x: torch.Tensor, shown: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Log p (b, m) of the cells of x (b, m, c) that ``shown`` marks."""
        shown = (
            self.columns[:, None] if shown is None else shown & self.columns[:, None]
        )
        z, log = self.warp(x)
        return _gaussian(z, self.correlation, shown) + (log * shown).sum(-1)

    def conditional(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Log p (b, m) of the ``hidden`` cells (b, 1 or m, c) given the rest."""
        rest = self.columns[:, None] & ~hidden
        return self.log_prob(x) - self.log_prob(x, rest)


def _moments(data: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Each column's mean and sd (b, c) over existing rows, and the row count."""
    count = rows.sum(1, keepdim=True)
    mean = (data * rows[..., None]).sum(1) / count
    var = (((data - mean[:, None]) * rows[..., None]) ** 2).sum(1) / (count - 1)
    return mean, var.sqrt().clamp_min(1e-6), count


def _warp(
    data: torch.Tensor,
    rows: torch.Tensor,
    bandwidth: torch.Tensor,
    x: torch.Tensor,
    columns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores of x (b, m, c) under the marginals fitted to the rows of data.

    Works in log space, so cells far beyond every kernel keep finite scores.
    """
    mean, sd, count = _moments(data, rows)
    keep, wide = math.log(1 - DEFENSIVE), math.log(DEFENSIVE)
    log_w = keep + (rows / count).log()[:, None, :, None]  # (b, 1, n, 1)
    u = (x[:, :, None] - data[:, None]) / bandwidth[:, None, None]  # (b, m, n, c)
    v = (x - mean[:, None]) / (3 * sd[:, None])  # (b, m, c)

    def tail(sign: int) -> torch.Tensor:
        kernels = torch.logsumexp(log_w + torch.special.log_ndtr(sign * u), 2)
        return torch.logaddexp(kernels, wide + torch.special.log_ndtr(sign * v))

    log_low, log_high = tail(1), tail(-1)
    z = torch.where(
        log_low < log_high,
        torch.special.ndtri(log_low.clamp_min(-700).exp()),
        -torch.special.ndtri(log_high.clamp_min(-700).exp()),
    )
    kernels = torch.logsumexp(log_w - 0.5 * u**2, 2) - bandwidth[:, None].log()
    broad = wide - 0.5 * v**2 - (3 * sd[:, None]).log()
    log = torch.logaddexp(kernels, broad) + 0.5 * z**2
    exists = columns[:, None]
    return z * exists, log * exists


def _gaussian(
    z: torch.Tensor, correlation: torch.Tensor, shown: torch.Tensor
) -> torch.Tensor:
    """Log N(z_shown; 0, R_shown) for rows z (..., m, c) and R (..., c, c).

    ``shown`` is (..., 1 or m, c); hidden cells are marginalised out. A singular
    R, as at zero shrinkage when two columns have identical ranks, has no
    density: -inf, so cross-validation never picks it.
    """
    on = shown.to(z.dtype)
    cov = correlation[..., None, :, :] * on[..., :, None] * on[..., None, :]
    cov = cov + torch.diag_embed(1 - on)
    chol, singular = torch.linalg.cholesky_ex(cov)
    white = torch.linalg.solve_triangular(chol, (z * on)[..., None], upper=False)
    logdet = 2 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
    logp = -0.5 * ((white[..., 0] ** 2).sum(-1) + logdet + LOG2PI * on.sum(-1))
    return torch.where(singular == 0, logp, -torch.inf)


def _correlation(
    z: torch.Tensor, rows: torch.Tensor, columns: torch.Tensor
) -> torch.Tensor:
    """Correlation (b, c, c) of normal scores over existing rows; identity padded."""
    zr = torch.where(rows[..., None], z, 0.0)
    second = zr.mT @ zr / rows.sum(1)[:, None, None]
    scale = torch.diagonal(second, dim1=1, dim2=2).clamp_min(1e-12).rsqrt()
    corr = second * scale[:, :, None] * scale[:, None, :]
    block = columns[:, :, None] & columns[:, None, :]
    eye = torch.eye(z.shape[-1], dtype=z.dtype)
    return torch.where(block, corr, eye)


def _bandwidth(data: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Normal-reference bandwidths (b, c) over existing rows."""
    _, sd, count = _moments(data, rows)
    return 1.06 * sd * count**-0.2


def _shrink(corr: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """(1 - lam) C + lam I, broadcasting lam over leading dimensions."""
    eye = torch.eye(corr.shape[-1], dtype=corr.dtype)
    lam = lam[..., None, None]
    return (1 - lam) * corr + lam * eye


def fit(context: torch.Tensor, rows: torch.Tensor, columns: torch.Tensor) -> Copula:
    """Copulas for contexts (b, n, c) with every existing row fully observed.

    Shrinkage is chosen per task by FOLDS-fold cross-validated log-likelihood,
    refitting the kernels on each fold's training rows.
    """
    data = context.double()
    fold = torch.arange(data.shape[1]) % FOLDS
    shrinkage = SHRINKAGE.to(data.dtype)
    scores = torch.zeros(data.shape[0], len(shrinkage), dtype=data.dtype)
    shown = columns[:, None, None]  # (b, 1, 1, c)
    for k in range(FOLDS):
        train, test = rows & (fold != k), rows & (fold == k)
        z, _ = _warp(data, train, _bandwidth(data, train), data, columns)
        cov = _shrink(_correlation(z, train, columns)[:, None], shrinkage)
        logp = _gaussian(z[:, None], cov, shown)  # (b, L, n)
        scores += torch.where(test[:, None], logp, 0.0).sum(-1)
    best = shrinkage[scores.argmax(1)]
    h = _bandwidth(data, rows)
    z, _ = _warp(data, rows, h, data, columns)
    return Copula(data, rows, columns, h, _shrink(_correlation(z, rows, columns), best))
