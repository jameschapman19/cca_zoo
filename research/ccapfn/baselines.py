"""Classical CCA baselines that a CCAPFN should beat, batched over tasks.

Ridge CCA with its shrinkage chosen by 5-fold cross-validation on the
context rows, on the raw views or after a rank-based normal-scores transform
per column (copula CCA). Both are things a practitioner could run on the
context alone, so a model that had learnt the prior would beat them.
"""

from __future__ import annotations

import torch


def correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Correlation of matching rows' entries, (t, m) -> (t,)."""
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)


GRID = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99)


def ridge_cca(
    x: torch.Tensor, y: torch.Tensor, shrinkage: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched ridge CCA's leading weights and the training means.

    It works in float64: with fewer rows than features and little shrinkage,
    float32 whitening is too ill-conditioned. Even in float64 LAPACK's SVD can
    fail to converge there, so the leading singular pair of the whitened
    cross-covariance comes from the top eigenvector of its Gram matrix.
    """
    x, y = x.double(), y.double()
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    n = x.shape[1] - 1

    def inv_sqrt(c: torch.Tensor) -> torch.Tensor:
        diag = torch.diag_embed(torch.diagonal(c, dim1=1, dim2=2))
        vals, vecs = torch.linalg.eigh((1 - shrinkage) * c + shrinkage * diag)
        return vecs @ torch.diag_embed(vals.clamp_min(1e-8) ** -0.5) @ vecs.mT

    wx = inv_sqrt((x - mx).mT @ (x - mx) / n)
    wy = inv_sqrt((y - my).mT @ (y - my) / n)
    m = wx @ ((x - mx).mT @ (y - my) / n) @ wy
    right = torch.linalg.eigh(m.mT @ m).eigenvectors[..., -1:]
    left = m @ right
    left = left / left.norm(dim=1, keepdim=True)
    return wx @ left, wy @ right, mx, my


def heldout_by_shrinkage(
    x: torch.Tensor, y: torch.Tensor, xt: torch.Tensor, yt: torch.Tensor
) -> torch.Tensor:
    """Held-out correlation of ridge CCA's first pair, (len(GRID), b)."""
    scores = []
    for s in GRID:
        wx, wy, mx, my = ridge_cca(x, y, s)
        scores.append(correlation(((xt - mx) @ wx)[..., 0], ((yt - my) @ wy)[..., 0]))
    return torch.stack(scores)


def normal_scores(
    context: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normal scores of context and other rows by their rank among context rows."""
    ordered = context.sort(1).values.mT.contiguous()
    n = context.shape[1]

    def transform(t: torch.Tensor) -> torch.Tensor:
        t = t.mT.contiguous()
        below = torch.searchsorted(ordered, t, right=False)
        upto = torch.searchsorted(ordered, t, right=True)
        return torch.special.ndtri((below + upto + 1) / (2 * (n + 1))).mT

    return transform(context), transform(rows)


def cv_rho1(
    x: torch.Tensor, y: torch.Tensor, shrinkage: float = 0.1, folds: int = 5
) -> torch.Tensor:
    """Cross-validated correlation of ridge CCA's first pair."""
    fold = torch.arange(x.shape[1]) % folds
    u = torch.zeros(x.shape[:2], dtype=torch.float64)
    v = torch.zeros(x.shape[:2], dtype=torch.float64)
    for f in range(folds):
        train, test = fold != f, fold == f
        wx, wy, mx, my = ridge_cca(x[:, train], y[:, train], shrinkage)
        u[:, test] = ((x[:, test] - mx) @ wx)[..., 0]
        v[:, test] = ((y[:, test] - my) @ wy)[..., 0]
    return correlation(u, v)


def tuned_ridge(
    x: torch.Tensor, y: torch.Tensor, xt: torch.Tensor, yt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Held-out correlation of ridge CCA at a cross-validated and the best shrinkage.

    The first chooses the shrinkage by 5-fold cross-validation on the context
    rows, as a practitioner can; the second chooses it on the held-out rows, an
    optimistic bound. Each is (b,).
    """
    heldout = heldout_by_shrinkage(x, y, xt, yt)
    chosen = torch.stack([cv_rho1(x, y, s) for s in GRID]).argmax(0)
    return heldout.gather(0, chosen[None])[0], heldout.amax(0)
