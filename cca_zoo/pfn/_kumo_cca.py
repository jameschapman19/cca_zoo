"""A two-tower CCA model fine-tuned from NVIDIA's Kumo Tabular regressor.

Both views go through one shared copy of Kumo's row encoder. In the in-context
stage each view's rows are scored given the *other* view's row representations
as the context rows' "label", where Kumo itself adds a scalar label embedding.
The 999-quantile head becomes a ``n_outputs``-wide score head.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from sdm import Task
from sdm.models.kumo.tabular.model import KumoTabular

from cca_zoo.pfn._scm_prior import CCATaskSampler

_CLIP = 8.0


def ey_loss(zx: torch.Tensor, zy: torch.Tensor) -> torch.Tensor:
    """Eckart-Young loss ``-2 tr(Cxy) + tr(Cxx Cyy)`` of two score matrices (n, k)."""
    zx, zy = zx - zx.mean(0), zy - zy.mean(0)
    m = zx.shape[0] - 1
    cxy, cxx, cyy = zx.T @ zy / m, zx.T @ zx / m, zy.T @ zy / m
    return -2 * torch.trace(cxy) + (cxx * cyy).sum()


def ordered_ey_loss(zx: torch.Tensor, zy: torch.Tensor) -> torch.Tensor:
    """Mean EY loss over nested prefixes of components, which orders them."""
    k = zx.shape[1]
    return torch.stack(
        [ey_loss(zx[:, : j + 1], zy[:, : j + 1]) for j in range(k)]
    ).mean()


class KumoCCA(nn.Module):
    """Kumo Tabular with a vector label and a score head, for two views.

    Args:
        n_outputs: Scores produced per view.
        size: Kumo size to start from; only ``"small"`` is tested.
    """

    def __init__(self, n_outputs: int = 8, size: str = "small") -> None:
        super().__init__()
        base = KumoTabular(task="regression", size=size, device="cpu").models[
            Task.regression
        ]
        self.row_embedding, self.row_project, self.icl_block = (
            base.row_embedding,
            base.row_project,
            base.icl_block,
        )
        channels = self.icl_block.head[0].in_features
        self.n_outputs = n_outputs
        self.icl_block.head[2] = nn.Linear(
            self.icl_block.head[2].in_features, n_outputs
        )
        self.label_projection = nn.Linear(channels, channels, bias=False)
        self.view_embedding = nn.Embedding(2, channels)
        nn.init.normal_(self.label_projection.weight, std=0.02)
        nn.init.zeros_(self.view_embedding.weight)

    def new_parameters(self) -> list[nn.Parameter]:
        """Parameters that do not come from the pretrained checkpoint."""
        return [
            *self.label_projection.parameters(),
            *self.view_embedding.parameters(),
            *self.icl_block.head[2].parameters(),
        ]

    @staticmethod
    def _prepare(view: torch.Tensor, n_context: int) -> torch.Tensor:
        """Standardise by the context rows and clip."""
        context = view[:n_context]
        scaled = (view - context.mean(0)) / context.std(0).clamp_min(1e-6)
        return scaled.clamp(-_CLIP, _CLIP)

    def _represent(self, view: torch.Tensor, n_context: int) -> torch.Tensor:
        """Row representations (rows, channels); the zero labels add nothing."""
        mask = torch.zeros(view.shape[1], dtype=torch.bool)
        encoded = self.row_embedding(view, view.new_zeros(n_context), mask)
        return self.row_project(encoded)

    def _tower(
        self, own: torch.Tensor, other: torch.Tensor, view: int, n_context: int
    ) -> torch.Tensor:
        h = own + self.view_embedding.weight[view]
        label = self.label_projection(other[:n_context])
        h = torch.cat([h[:n_context] + label, h[n_context:]], dim=0)
        return self.icl_block(h, h.new_zeros(n_context))

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, n_context: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores of the query rows (the rows after ``n_context``) of each view.

        Args:
            x: First view, (rows, p), context rows first.
            y: Second view, (rows, q).
            n_context: Rows used as context.

        Returns:
            ``(zx, zy)``, each (rows - n_context, n_outputs).
        """
        rx = self._represent(self._prepare(x, n_context), n_context)
        ry = self._represent(self._prepare(y, n_context), n_context)
        return self._tower(rx, ry, 0, n_context), self._tower(ry, rx, 1, n_context)


def split(
    task: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """A task and the number of context rows, 60% of them."""
    x, y = task
    return x, y, int(0.6 * x.shape[0])


def fine_tune(
    model: KumoCCA,
    sampler: CCATaskSampler,
    steps: int = 200,
    accumulate: int = 4,
    head_lr: float = 1e-3,
    backbone_lr: float = 1e-5,
    freeze_steps: int = 50,
    seed: int = 0,
    log: Callable[[str], None] = print,
    log_every: int = 10,
) -> KumoCCA:
    """Fine-tune on ``sampler``'s tasks; pretrained parts thaw after ``freeze_steps``."""
    g = torch.Generator().manual_seed(seed)
    new = {id(p) for p in model.new_parameters()}
    old = [p for p in model.parameters() if id(p) not in new]
    opt = torch.optim.AdamW(
        [
            {"params": model.new_parameters(), "lr": head_lr},
            {"params": old, "lr": backbone_lr},
        ],
        weight_decay=0.01,
    )
    model.train()
    running = 0.0
    for step in range(1, steps + 1):
        for p in old:
            p.requires_grad_(step > freeze_steps)
        opt.zero_grad()
        for _ in range(accumulate):
            x, y, n_context = split(sampler.sample(g))
            zx, zy = model(x, y, n_context)
            loss = ordered_ey_loss(zx, zy) / accumulate
            loss.backward()
            running += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0:
            log(f"step {step} loss {running / log_every:.4f}")
            running = 0.0
    return model.eval()
