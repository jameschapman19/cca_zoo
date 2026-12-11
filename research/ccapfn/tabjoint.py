"""TabPFN v2's frozen network under the anchored head: one consistent joint.

TabPFN v2 (Prior Labs; Apache 2.0 with an attribution requirement) runs
unchanged in two batched passes, over the context rows only:

1. Marginals. Each column in turn is TabPFN's target, with one uninformative
   feature (normal quantiles in a fixed shuffled order) and a query row at
   that feature's median. Its logits give the column's bar distribution, so
   the column's warp to normal scores (``joint.Bars``).
2. Cards. Each column in turn is the target with every other column as a
   feature. The target's last-layer embedding in each context row is that
   cell's card, (b, n, c, EMBED).

Trainable row-and-column attention layers turn the cards into the anchored
head's row representations and, through a summary row, its column tokens.
The head splits the context rows across K Gaussian components over the
normal scores by regularised EM. Nothing here sees a query row's values, so
every query, under any mask, is exact arithmetic on one joint density.
"""

from __future__ import annotations

from functools import cache

import torch
from joint import AnchoredHead, Bars, Joint
from model import Layer, moments
from torch import nn

EMBED = 192  # TabPFN v2's embedding width
PROBLEMS = 512  # TabPFN problems per pass, to bound its memory


@cache
def tabpfn(device: torch.device) -> tuple[nn.Module, torch.Tensor]:
    """TabPFN v2's regression network, frozen, and its standardised borders."""
    from tabpfn.model_loading import load_model_criterion_config

    models, criterion, *_ = load_model_criterion_config(
        None,
        check_bar_distribution_criterion=True,
        estimator_type="regressor",
        version="v2",
        download_if_not_exists=True,
    )
    network = models[0].to(device).eval().requires_grad_(False)
    return network, criterion.borders.to(device, torch.float64)


def _passes(
    network: nn.Module, x: torch.Tensor, y: torch.Tensor, embeddings: bool
) -> torch.Tensor:
    """TabPFN on problems x (R, P, f), y (n, P), PROBLEMS at a time.

    Returns the test rows' logits (R - n, P, B) or the training rows' target
    embeddings (n, P, EMBED).
    """
    parts = []
    for xs, ys in zip(x.split(PROBLEMS, 1), y.split(PROBLEMS, 1), strict=True):
        out = network(xs, ys, only_return_standard_out=not embeddings)
        parts.append(out["train_embeddings"] if embeddings else out)
    return torch.cat(parts, 1)


def marginal_logits(network: nn.Module, standard: torch.Tensor) -> torch.Tensor:
    """Each column's marginal logits (b, c, B).

    ``standard`` (b, n, c) holds the standardised context values, NaN where
    unobserved.
    """
    b, n, c = standard.shape
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    spread = torch.special.ndtri((order + 0.5) / n).to(standard)
    feature = torch.cat([spread, spread.new_zeros(1)])[:, None, None]
    y = standard.permute(1, 0, 2).reshape(n, b * c)
    logits = _passes(network, feature.expand(n + 1, b * c, 1), y, embeddings=False)
    return logits[0].view(b, c, -1)


def cell_cards(network: nn.Module, standard: torch.Tensor) -> torch.Tensor:
    """Cards (b, n, c, EMBED): each cell's embedding as the target of the rest.

    ``standard`` (b, n, c) holds the standardised context values, zero in
    padded columns and NaN where unobserved.
    """
    b, n, c = standard.shape
    alone = torch.eye(c, dtype=torch.bool, device=standard.device)
    x = torch.where(alone[None, :, None], 0.0, standard[:, None])  # (b, c, n, c)
    x = x.reshape(b * c, n, c).transpose(0, 1)
    y = standard.permute(1, 0, 2).reshape(n, b * c)
    cards = _passes(network, x, y, embeddings=True)
    return cards.view(n, b, c, EMBED).transpose(0, 1)


class TabJoint(nn.Module):
    """TabPFN v2's marginals and cards, adapter layers and the anchored head.

    Only the adapter and the head train; TabPFN stays out of the state dict.
    """

    def __init__(
        self,
        d: int = 128,
        layers: int = 2,
        heads: int = 4,
        components: int = 16,
        steps: int = 2,
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(EMBED), nn.Linear(EMBED, d))
        self.summary = nn.Parameter(torch.randn(d) * 0.02)
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = AnchoredHead(d, components, steps, warps=False)

    def forward(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        columns: torch.Tensor,
        views: int | None = None,
    ) -> Joint:
        """The joint of each task's rows, from its context alone.

        ``views`` is accepted for the trainers' common call and not used.
        """
        network, borders = tabpfn(context.device)
        b, n, c = context.shape
        mean, std = moments(context, observed)
        standard = (context - mean[:, None]) / std[:, None]
        standard = torch.where(observed, standard, torch.nan)
        standard = torch.where(columns[:, None], standard, 0.0).float()
        with torch.no_grad():
            logits = marginal_logits(network, standard)
            cards = cell_cards(network, standard)
        h = self.embed(cards.float())
        h = torch.cat([h, self.summary.expand(b, 1, c, -1)], 1)
        rows = observed.any(2)
        for layer in self.layers:
            h, _ = layer.context(h, n, columns, rows)
        h = self.norm(h)
        marginal = Bars(mean.double(), std.double(), columns, logits.double(), borders)
        return self.head.fit(marginal, h[:, -1], h[:, :-1], context, observed)

    def fresh_parameters(self) -> list[nn.Parameter]:
        """Every trainable parameter: none comes from a warm start."""
        return list(self.parameters())
