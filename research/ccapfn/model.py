"""A multiview CCAPFN: one transformer over a table holding every view.

Context rows show every view they have. Each held-out row appears once per
view with only that view visible, so a row's score in one view never sees its
other views. Layers alternate attention across a row's cells and across rows,
where rows attend to context rows only. Columns and views get random identity
embeddings drawn afresh for every task, so the model takes any number of views
of any widths and treats both columns and views as unordered.

Heads:

* scores: K per held-out row and view, from that row's cells of that view,
  trained with the Eckart-Young loss for generalised eigenproblems, whose
  minimum is at the top eigenvectors of (cross-view, within-view) covariances;
* spectrum: quantiles of each component's normalised eigenvalue and the
  probability it is real, from a summary row;
* members: for each component and view, the probability the view shares it.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn.functional as F
from prior import K_MAX, REAL
from torch import nn

QUANTILES = (0.1, 0.5, 0.9)


class Layer(nn.Module):
    """Attention across a row's cells, then across rows (to context rows only)."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.col_qkv, self.col_out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.row_qkv, self.row_out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def _attend(
        self,
        h: torch.Tensor,
        qkv: nn.Linear,
        out: nn.Linear,
        keys: int,
        allowed: torch.Tensor,
    ) -> torch.Tensor:
        s, t, d = h.shape
        q, k, v = (
            qkv(h).view(s, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        )
        o = F.scaled_dot_product_attention(
            q, k[:, :, :keys], v[:, :, :keys], attn_mask=allowed
        )
        return out(o.transpose(1, 2).reshape(s, t, d))

    def forward(
        self, x: torch.Tensor, n_ctx: int, columns: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        """Update (b, rows, columns, d) cells; the first n_ctx rows are context.

        ``columns`` (b, c) and ``rows`` (b, n_ctx) mark which keys exist.
        """
        b, r, c, d = x.shape
        h = self.norms[0](x).reshape(b * r, c, d)
        allowed = columns[:, None, None, None].expand(b, r, 1, 1, c)
        x = x + self._attend(
            h, self.col_qkv, self.col_out, c, allowed.reshape(b * r, 1, 1, c)
        ).view(b, r, c, d)
        h = self.norms[1](x).transpose(1, 2).reshape(b * c, r, d)
        allowed = rows[:, None, None, None].expand(b, c, 1, 1, n_ctx)
        x = x + self._attend(
            h, self.row_qkv, self.row_out, n_ctx, allowed.reshape(b * c, 1, 1, n_ctx)
        ).view(b, c, r, d).transpose(1, 2)
        return x + self.mlp(self.norms[2](x))


class CCAPFN(nn.Module):
    """Joint-table transformer with score, spectrum and membership heads."""

    def __init__(self, d: int = 128, layers: int = 6, heads: int = 4) -> None:
        super().__init__()
        self.value = nn.Linear(1, d)
        self.masked = nn.Parameter(torch.randn(d) * 0.02)
        self.summary = nn.Parameter(torch.randn(d) * 0.02)
        self.view = nn.Linear(16, d)
        self.column = nn.Linear(16, d)
        self.layers = nn.ModuleList([Layer(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.score = nn.Linear(d, K_MAX)
        self.spectrum = nn.Sequential(
            nn.Linear(2 * d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, K_MAX * (len(QUANTILES) + 1)),
        )
        self.members = nn.Sequential(
            nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, K_MAX)
        )

    def forward(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        queries: torch.Tensor,
        columns: torch.Tensor,
        views: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scores, spectrum quantiles and logits, and membership logits.

        Returns scores (b, M, m, K), quantiles (b, K, 3), real logits (b, K) and
        membership logits (b, K, M). Inputs: context and observed (b, n, c),
        queries (b, m, c) and columns (b, c), with c = M * P and view v in
        columns v*P to (v+1)*P.
        """
        b, n, c = context.shape
        m, device = queries.shape[1], context.device
        view_of = torch.arange(c, device=device) // (c // views)
        count = observed.sum(1).clamp_min(2)
        mean = (context * observed).sum(1) / count
        var = (((context - mean[:, None]) * observed) ** 2).sum(1) / (count - 1)
        std = var.sqrt() + 1e-6

        def standard(t: torch.Tensor) -> torch.Tensor:
            return ((t - mean[:, None]) / std[:, None]).clamp(-8, 8)

        own = view_of == torch.arange(views, device=device)[:, None]  # (M, c)
        copies = standard(queries)[:, None].expand(b, views, m, c)
        shown = (own[None, :, None] & columns[:, None, None]).expand(b, views, m, c)
        values = torch.cat(
            [
                standard(context),
                copies.reshape(b, views * m, c),
                torch.zeros(b, 1, c, device=device),
            ],
            1,
        )
        shown = torch.cat(
            [
                observed,
                shown.reshape(b, views * m, c),
                torch.zeros(b, 1, c, dtype=torch.bool, device=device),
            ],
            1,
        )
        tokens = torch.where(
            shown[..., None], self.value(values[..., None]), self.masked
        )
        last = torch.arange(values.shape[1], device=device) == values.shape[1] - 1
        tokens = torch.where(last[None, :, None, None], self.summary, tokens)
        ids = self.view(torch.randn(b, views, 16, device=device))[:, view_of]
        ids = ids + self.column(torch.randn(b, c, 16, device=device))
        h = tokens + ids[:, None]
        rows = observed.any(2)
        for layer in self.layers:
            h = layer(h, n, columns, rows)
        h = self.norm(h)
        mine = (own[None] & columns[:, None]).to(h.dtype)  # (b, M, c)
        cells = h[:, n : n + views * m].reshape(b, views, m, c, -1)
        pooled = torch.einsum("bvmcd,bvc->bvmd", cells, mine)
        scores = self.score(pooled / mine.sum(-1)[:, :, None, None])
        per_view = torch.einsum("bcd,bvc->bvd", h[:, -1], mine)
        per_view = per_view / mine.sum(-1)[..., None]
        both = torch.cat([per_view.mean(1), per_view.amax(1)], -1)
        out = self.spectrum(both).view(b, K_MAX, len(QUANTILES) + 1)
        members = self.members(
            torch.cat([per_view, both[:, None].expand(-1, views, -1)], -1)
        )
        return scores, _monotone(out[..., :-1]), out[..., -1], members.mT


def _monotone(raw: torch.Tensor) -> torch.Tensor:
    """Increasing quantiles in [0, 1] from unconstrained outputs."""
    steps = F.softmax(torch.cat([raw, torch.zeros_like(raw[..., :1])], -1), -1)
    return steps.cumsum(-1)[..., :-1]


def warm_start(model: CCAPFN, checkpoint: Path) -> None:
    """Load a checkpoint into ``model``: a CCAPFN's whole, or run 4's shared parts.

    A CCAPFN checkpoint may have fewer layers than ``model``, by a whole factor
    k: its layer i becomes layer k * i, and the layers in between start as the
    identity (their output projections are zero), so the deeper model computes
    the same function as the checkpoint until training moves them.

    From the two-view toy (run 4), the X score head becomes the shared score
    head; its two-entry view embedding and Y score head have no counterpart,
    and the membership head and random view embedding start fresh.
    """
    state = torch.load(checkpoint, map_location="cpu")["model"]
    if "score.weight" in state:
        have = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("layers."))
        step, rest = divmod(len(model.layers), have)
        assert not rest, (have, len(model.layers))
        state = {
            re.sub(r"^layers\.(\d+)\.", lambda m: f"layers.{int(m[1]) * step}.", k): v
            for k, v in state.items()
        }
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
        assert all(int(k.split(".")[1]) % step for k in missing), missing
        for i, layer in enumerate(model.layers):
            if i % step:
                for out in (layer.col_out, layer.row_out, layer.mlp[2]):
                    nn.init.zeros_(out.weight)
                    nn.init.zeros_(out.bias)
        return
    state = {
        k.replace("score_x", "score"): v
        for k, v in state.items()
        if not k.startswith(("view.", "score_y"))
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert {k.split(".")[0] for k in missing} == {"view", "members"}, missing


# ---------------------------------------------------------------- losses


def _covariances(scores: torch.Tensor, standardise: bool = False) -> torch.Tensor:
    """(b, M, M, K, K) covariances between views' scores (b, M, m, K)."""
    s = scores.float()
    s = s - s.mean(2, keepdim=True)
    if standardise:
        s = s / s.std(2, keepdim=True).clamp_min(1e-6)
    return torch.einsum("bvmi,bwmj->bvwij", s, s) / (s.shape[2] - 1)


def _split(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed cross-view (A) and within-view (B) blocks, each (b, K, K)."""
    within = torch.diagonal(cov, dim1=1, dim2=2).sum(-1)
    return cov.sum((1, 2)) - within, within


def ey_loss(scores: torch.Tensor) -> torch.Tensor:
    """Eckart-Young loss for the generalised eigenproblem, over nested prefixes.

    ``-2 tr(A) + tr(B B)`` on the scores' cross-view (A) and within-view (B)
    covariances has its minimum, ``-sum(lambda_i^2)``, at the top generalised
    eigenvectors; nested prefixes order them. Dividing by (M - 1)^2 puts tasks
    with different numbers of views on one scale; for two views the minimum is
    ``-sum(rho_i^2)``.
    """
    cross, within = _split(_covariances(scores))
    losses = [
        -2 * torch.diagonal(cross[:, :j, :j], dim1=1, dim2=2).sum(-1)
        + (within[:, :j, :j] ** 2).sum((-1, -2))
        for j in range(1, scores.shape[3] + 1)
    ]
    return torch.stack(losses).mean() / (scores.shape[1] - 1) ** 2


def warmup_loss(scores: torch.Tensor) -> torch.Tensor:
    """Scale-free stand-in for the EY loss, used first to move off its saddle.

    On standardised scores, over nested prefixes: minus twice the cross-view
    correlations averaged over ordered view pairs, plus the squared within-view
    correlations between components averaged over views. For two views this is
    the toy's warm-up loss.
    """
    views, k = scores.shape[1], scores.shape[3]
    corr = _covariances(scores, standardise=True)
    cross, _ = _split(corr)
    own = torch.diagonal(corr, dim1=1, dim2=2).permute(0, 3, 1, 2)
    off = 1 - torch.eye(k, device=scores.device)
    losses = [
        -2
        * torch.diagonal(cross[:, :j, :j], dim1=1, dim2=2).sum(-1)
        / (views * (views - 1))
        + (own[:, :, :j, :j] ** 2 * off[:j, :j]).sum((1, 2, 3)) / views
        for j in range(1, k + 1)
    ]
    return torch.stack(losses).mean()


def spectrum_loss(
    quantiles: torch.Tensor,
    logits: torch.Tensor,
    member_logits: torch.Tensor,
    strength: torch.Tensor,
    members: torch.Tensor,
) -> torch.Tensor:
    """Spectrum loss: pinball, then BCE on reality and on membership.

    Pinball loss on each component's quantiles, BCE on whether it is real, and
    BCE on which views share each real component.
    """
    levels = torch.tensor(QUANTILES, device=strength.device)
    error = strength[..., None] - quantiles.float()
    pinball = torch.maximum(levels * error, (levels - 1) * error).mean(-1)
    real = strength >= REAL
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), real.float(), reduction="none"
    )
    share = F.binary_cross_entropy_with_logits(
        member_logits.float(), members.float(), reduction="none"
    ).mean(-1)
    return (pinball + 0.1 * bce + 0.1 * share * real).mean()
