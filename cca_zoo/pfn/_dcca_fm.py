"""Deep CCA with a shared Kumo Tabular row encoder and a closed-form CCA layer.

Both views pass through one pretrained row encoder, whose representations of a
row depend on the context rows in its table. A trainable head maps them to
``dim`` features. A ridge-CCA layer is fitted to the context rows' features,
and the loss is the correlation of the resulting scores on the held-out query
rows, so the encoder is trained for features whose CCA generalises.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from sdm import Task
from sdm.models.kumo.tabular.model import KumoTabular

from cca_zoo.pfn._scm_prior import CCATaskSampler

_CLIP = 8.0


def _inverse_sqrt(cov: torch.Tensor, shrinkage: float) -> torch.Tensor:
    """Inverse square root of ``cov`` shrunk towards a scaled identity."""
    d = cov.shape[0]
    shrunk = (1 - shrinkage) * cov + shrinkage * cov.trace() / d * torch.eye(
        d, dtype=cov.dtype
    )
    values, vectors = torch.linalg.eigh(shrunk)
    return vectors @ torch.diag(values.clamp_min(1e-10).rsqrt()) @ vectors.T


@torch.no_grad()
def ridge_cca(
    fx: torch.Tensor, fy: torch.Tensor, k: int, shrinkage: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Means and weights of ridge CCA of the rows of ``fx`` and ``fy``.

    Returns ``(mean_x, mean_y, Wx, Wy)``, with weights of shape (features, k).
    """
    fx, fy = fx.double(), fy.double()
    mx, my = fx.mean(0), fy.mean(0)
    cx, cy = fx - mx, fy - my
    m = fx.shape[0] - 1
    tx = _inverse_sqrt(cx.T @ cx / m, shrinkage)
    ty = _inverse_sqrt(cy.T @ cy / m, shrinkage)
    u, _, vh = torch.linalg.svd(tx @ (cx.T @ cy / m) @ ty)
    return mx, my, tx @ u[:, :k], ty @ vh.T[:, :k]


def correlations(zx: torch.Tensor, zy: torch.Tensor) -> torch.Tensor:
    """Signed correlation of each column of ``zx`` with the same column of ``zy``."""
    zx, zy = zx - zx.mean(0), zy - zy.mean(0)
    return (zx * zy).sum(0) / (zx.norm(dim=0) * zy.norm(dim=0)).clamp_min(1e-8)


class KumoDCCA(nn.Module):
    """Shared Kumo row encoder, a linear head and a ridge-CCA layer.

    Args:
        dim: Features per view fed to the CCA layer.
        n_components: Canonical variates.
        shrinkage: Ridge shrinkage of the CCA layer.
        size: Kumo size to start from.
    """

    def __init__(
        self,
        dim: int = 32,
        n_components: int = 3,
        shrinkage: float = 0.2,
        size: str = "small",
    ) -> None:
        super().__init__()
        base = KumoTabular(task="regression", size=size, device="cpu").models[
            Task.regression
        ]
        self.row_embedding, self.row_project = base.row_embedding, base.row_project
        self.head = nn.Linear(self.row_project_channels(base), dim)
        self.n_components, self.shrinkage = n_components, shrinkage

    @staticmethod
    def row_project_channels(base: nn.Module) -> int:
        """Width of the row representations."""
        return base.icl_block.head[0].in_features

    def features(self, view: torch.Tensor, n_context: int) -> torch.Tensor:
        """Features (rows, dim) of one view, standardised by its context rows."""
        context = view[:n_context]
        scaled = ((view - context.mean(0)) / context.std(0).clamp_min(1e-6)).clamp(
            -_CLIP, _CLIP
        )
        mask = torch.zeros(view.shape[1], dtype=torch.bool)
        encoded = self.row_embedding(scaled, scaled.new_zeros(n_context), mask)
        return self.head(self.row_project(encoded))

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, n_context: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores of the query rows, CCA fitted to the context rows."""
        fx, fy = self.features(x, n_context), self.features(y, n_context)
        mx, my, wx, wy = ridge_cca(
            fx[:n_context], fy[:n_context], self.n_components, self.shrinkage
        )
        return (fx[n_context:] - mx.float()) @ wx.float(), (
            fy[n_context:] - my.float()
        ) @ wy.float()


def fine_tune(
    model: KumoDCCA,
    sampler: CCATaskSampler,
    steps: int = 160,
    accumulate: int = 4,
    head_lr: float = 1e-3,
    encoder_lr: float = 1e-5,
    freeze_steps: int = 20,
    decay: bool = True,
    seed: int = 0,
    validate: Callable[[KumoDCCA], str] | None = None,
    validate_every: int = 20,
    log: Callable[[str], None] = print,
) -> KumoDCCA:
    """Train for held-out correlation; ``validate`` returns a line to log.

    With ``decay`` the learning rates follow a cosine to zero over ``steps``.
    """
    g = torch.Generator().manual_seed(seed)
    encoder = [*model.row_embedding.parameters(), *model.row_project.parameters()]
    opt = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": head_lr},
            {"params": encoder, "lr": encoder_lr},
        ],
        weight_decay=0.01,
    )
    schedule = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if decay else None
    )
    running = 0.0
    for step in range(1, steps + 1):
        model.train()
        for p in encoder:
            p.requires_grad_(step > freeze_steps)
        opt.zero_grad()
        for _ in range(accumulate):
            x, y = sampler.sample(g)
            n_context = int(0.6 * x.shape[0])
            zx, zy = model(x, y, n_context)
            loss = -correlations(zx, zy).mean() / accumulate
            loss.backward()
            running += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if schedule is not None:
            schedule.step()
        if step % validate_every == 0:
            model.eval()
            line = "" if validate is None else validate(model)
            log(f"step {step} train corr {-running / validate_every:.3f} {line}")
            running = 0.0
    return model.eval()
