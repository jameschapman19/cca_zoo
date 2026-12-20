"""TabPFN v2's frozen network under a consistent head: one exact joint.

TabPFN v2 (Prior Labs; Apache 2.0 with an attribution requirement) runs
unchanged in two batched passes, over the context rows only:

1. Marginals. Each column in turn is TabPFN's target, with one uninformative
   feature (normal quantiles in a fixed shuffled order) and a query row at
   that feature's median. Its logits give the column's bar distribution, so
   the column's warp to normal scores (``joint.Bars``).
2. Cards. Each column in turn is the target with every other column as a
   feature. The target's last-layer embedding in each context row is that
   cell's card, (b, n, c, EMBED).

Trainable row-and-column attention layers turn the cards into the head's
row representations and, through a summary row, its column tokens.
With ``tune``, the cards come from a trainable copy of TabPFN instead, so its
features can learn the joint structure its single-target pretraining never
asked for, while the marginals stay with the frozen original.
The anchored head splits the context rows across K Gaussian components over
the normal scores by regularised EM; the kernel head gives every context row
its own component; the tilted head fits K full-covariance clusters by neural
EM (joint.CensusHead). Nothing here sees a query row's values, so
every query, under any mask, is exact arithmetic on one joint density.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from functools import cache

import torch
from joint import JITTER, AnchoredHead, Bars, CensusHead, Joint, KernelHead
from model import Layer, moments
from torch import nn
from torch.utils.checkpoint import checkpoint

EMBED = 192  # TabPFN v2's embedding width
PROBLEMS = 512  # TabPFN problems per pass, to bound its memory
TRAINED_CELLS = 65_536  # rows x features per pass when gradients flow:
# about 0.35 GB each at 256 rows and 16 columns in half precision, recomputed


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
    network: nn.Module, x: torch.Tensor, y: torch.Tensor, out: str
) -> torch.Tensor:
    """TabPFN on problems x (R, P, f), y (n, P), a bounded number at a time.

    ``out`` picks what comes back: the test rows' "logits" (R - n, P, B), the
    training rows' "target" embeddings (n, P, EMBED), or their "features"
    groups' embeddings from the last block (n, P, groups, EMBED). When gradients
    flow, each pass keeps only its inputs and output and is recomputed in the
    backward pass.
    """

    def run(xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        if out == "logits":
            return network(xs, ys, only_return_standard_out=True)
        if out == "target":
            return network(xs, ys, only_return_standard_out=False)["train_embeddings"]
        last = []
        hook = network.blocks[-1].register_forward_hook(
            lambda _module, _inputs, output: last.append(output[0])
        )
        try:  # a checkpoint's recompute stops early by raising: the hook must go
            network(xs, ys, only_return_standard_out=False)
        finally:
            hook.remove()
        return last[0][:, : ys.shape[0], :-1].transpose(0, 1)

    trained = torch.is_grad_enabled() and any(
        p.requires_grad for p in network.parameters()
    )
    size = max(1, TRAINED_CELLS // (x.shape[0] * x.shape[2])) if trained else PROBLEMS
    parts = [
        checkpoint(run, xs, ys, use_reentrant=False) if trained else run(xs, ys)
        for xs, ys in zip(x.split(size, 1), y.split(size, 1), strict=True)
    ]
    return torch.cat(parts, 1)


def hot_deck(standard: torch.Tensor) -> torch.Tensor:
    """``standard`` (b, n, c) with each NaN drawn from its column's observed values.

    Hot-deck imputation: TabPFN needs every target, and draws keep each
    column's observed distribution. With 30% of a column missing it costs its
    marginal about 0.01 nats per value, against 0.05 for passing NaN targets.
    A column with nothing observed is filled with zeros, its standardised mean.
    """
    b, n, c = standard.shape
    seen = ~standard.isnan()
    weights = seen.mT.reshape(b * c, n).float()
    weights = torch.where(weights.sum(1, keepdim=True) > 0, weights, 1.0)
    picks = torch.multinomial(weights, n, replacement=True)
    donors = standard.mT.reshape(b * c, n).gather(1, picks).view(b, c, n).mT
    return torch.where(seen, standard, donors).nan_to_num(0.0)


def by_length(
    make: Callable[[torch.Tensor], torch.Tensor],
    standard: torch.Tensor,
    lengths: torch.Tensor,
    rows: bool,
) -> torch.Tensor:
    """``make`` on each group of tasks with the same number of real rows.

    TabPFN takes no row mask, so each group is cut to its own rows rather than
    passing padded rows; with ``rows`` the output's row axis (1) is padded back
    with zeros. Outputs come back in task order.
    """
    n = standard.shape[1]
    outs, tasks = [], []
    for length in lengths.unique().tolist():
        group = (lengths == length).nonzero()[:, 0]
        out = make(standard[group, :length])
        if rows:
            out = nn.functional.pad(out, (0, 0, 0, 0, 0, n - length))
        outs.append(out)
        tasks.append(group)
    return torch.cat(outs)[torch.cat(tasks).argsort()]


def marginal_logits(network: nn.Module, standard: torch.Tensor) -> torch.Tensor:
    """Each column's marginal logits (b, c, B).

    ``standard`` (b, n, c) holds the standardised context values, NaN where
    unobserved; those targets are hot-decked.
    """
    b, n, c = standard.shape
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    spread = torch.special.ndtri((order + 0.5) / n).to(standard)
    feature = torch.cat([spread, spread.new_zeros(1)])[:, None, None]
    y = hot_deck(standard).permute(1, 0, 2).reshape(n, b * c)
    logits = _passes(network, feature.expand(n + 1, b * c, 1), y, "logits")
    return logits[0].view(b, c, -1)


def cell_cards(network: nn.Module, standard: torch.Tensor) -> torch.Tensor:
    """Cards (b, n, c, EMBED): each cell's embedding as the target of the rest.

    ``standard`` (b, n, c) holds the standardised context values, zero in
    padded columns and NaN where unobserved: NaN features stay for TabPFN to
    handle, and NaN targets are hot-decked.
    """
    b, n, c = standard.shape
    alone = torch.eye(c, dtype=torch.bool, device=standard.device)
    x = torch.where(alone[None, :, None], 0.0, standard[:, None])  # (b, c, n, c)
    x = x.reshape(b * c, n, c).transpose(0, 1)
    y = hot_deck(standard).permute(1, 0, 2).reshape(n, b * c)
    cards = _passes(network, x, y, "target")
    return cards.view(n, b, c, EMBED).transpose(0, 1)


def table_cards(network: nn.Module, standard: torch.Tensor) -> torch.Tensor:
    """Cards (b, n, c, EMBED) from one pass: each cell's feature embedding.

    Every column gets a feature group of its own, beside a constant zero, and
    the target is the context's leading principal component, scaled to unit
    variance, so the network describes each cell against the table's main axis.
    ``standard`` is as for ``cell_cards``.
    """
    b, n, c = standard.shape
    u = torch.linalg.svd(standard.nan_to_num(0.0), full_matrices=False)[0]
    y = (u[..., 0] * math.sqrt(n)).T  # (n, b)
    x = torch.stack([standard, torch.zeros_like(standard)], -1).view(b, n, 2 * c)
    cards = _passes(network, x.transpose(0, 1), y, "features")  # (n, b, c, EMBED)
    return cards.transpose(0, 1)


class TabJoint(nn.Module):
    """TabPFN v2's marginals and cards, adapter layers and a joint head.

    The adapter and the head train. TabPFN stays frozen and out of the state
    dict, unless ``tune``: then a copy of it makes the cards, trains, and is
    saved; ``fresh_parameters`` leaves it out, so it can take its own rate.
    """

    def __init__(
        self,
        d: int = 128,
        layers: int = 2,
        heads: int = 4,
        components: int = 16,
        steps: int = 2,
        tune: bool = False,
        head: str = "anchored",
        cards: str = "columns",
    ) -> None:
        super().__init__()
        self.tune = tune
        self.make_cards = {"columns": cell_cards, "table": table_cards}[cards]
        if tune:
            self.cards = copy.deepcopy(tabpfn(torch.device("cpu"))[0])
            self.cards.requires_grad_(True)
        self.embed = nn.Sequential(nn.LayerNorm(EMBED), nn.Linear(EMBED, d))
        self.summary = nn.Parameter(torch.randn(d) * 0.02)
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        heads_ = {
            "anchored": lambda: AnchoredHead(d, components, steps, warps=False),
            "kernel": lambda: KernelHead(d, warps=False),
            "simple": lambda: KernelHead(d, warps=False, simple=True),
            "tails": lambda: KernelHead(d, warps=False, simple=True, centre=True),
            "tilted": lambda: CensusHead(d, components, steps, tilt=True, warps=False),
            "tilted_t": lambda: CensusHead(
                d, components, steps, tilt=True, warps=False, tails=True
            ),
            "tilted_low": lambda: CensusHead(
                d, components, steps, tilt=True, warps=False, tails=True, floor=JITTER
            ),
        }
        self.head = heads_[head]()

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
        lengths = observed.any(-1) * torch.arange(1, n + 1, device=context.device)
        lengths = lengths.amax(1)  # each task's rows up to its last observed one
        with torch.no_grad():
            logits = by_length(
                lambda part: marginal_logits(network, part), standard, lengths, False
            )
            if not self.tune:
                cards = by_length(
                    lambda part: self.make_cards(network, part), standard, lengths, True
                )
        if self.tune:
            cards = by_length(
                lambda part: self.make_cards(self.cards, part), standard, lengths, True
            )
        h = self.embed(cards.float())
        h = torch.cat([h, self.summary.expand(b, 1, c, -1)], 1)
        rows = observed.any(2)
        for layer in self.layers:
            h, _ = layer.context(h, n, columns, rows)
        h = self.norm(h)
        marginal = Bars(mean.double(), std.double(), columns, logits.double(), borders)
        return self.head.fit(marginal, h[:, -1], h[:, :-1], context, observed)

    def fresh_parameters(self) -> list[nn.Parameter]:
        """Every parameter but the tuned TabPFN copy's: none is pretrained."""
        tuned = {id(p) for p in self.cards.parameters()} if self.tune else set()
        return [p for p in self.parameters() if id(p) not in tuned]

    def train(self, mode: bool = True) -> TabJoint:
        """Set training mode, keeping the tuned TabPFN copy in inference mode.

        TabPFN was pretrained and is used in inference mode; only its weights
        change here.
        """
        super().train(mode)
        if self.tune:
            self.cards.eval()
        return self
