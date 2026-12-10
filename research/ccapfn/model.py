"""A multiview CCAPFN: one transformer over a table holding every view.

Context rows show every view they have, and their cells attend to the whole
row. Held-out rows show every view too, but each cell attends only to its own
view's cells of that row, so a row's score in one view never sees its other
views. Layers alternate attention across a row's cells and across rows, where
rows attend to context rows only. Columns and views get random identity
embeddings drawn afresh for every task, so the model takes any number of views
of any widths and treats both columns and views as unordered.

Nothing about the context depends on the held-out rows, so ``fit`` runs the
context once and keeps each layer's keys and values, and ``transform`` scores
any number of held-out rows against them; ``forward`` does both.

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
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from prior import K_MAX, REAL
from torch import nn

QUANTILES = (0.1, 0.5, 0.9)
KeysValues = tuple[torch.Tensor, torch.Tensor]


class Layer(nn.Module):
    """Attention across a row's cells, then across rows (to context rows only)."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.col_qkv, self.col_out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.row_qkv, self.row_out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        """(s, t, d) to (s, heads, t, d / heads)."""
        s, n, d = t.shape
        return t.view(s, n, self.heads, d // self.heads).transpose(1, 2)

    def _cells(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """Attention among (s, c, d) cells, to the cells ``keys`` (s, c) marks."""
        s, c, d = h.shape
        q, k, v = (self._split(t) for t in self.col_qkv(h).chunk(3, -1))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=keys[:, None, None])
        return self.col_out(o.transpose(1, 2).reshape(s, c, d))

    def _rows(
        self, q: torch.Tensor, kv: KeysValues, rows: torch.Tensor
    ) -> torch.Tensor:
        """Attention from (b * c, heads, t, .) queries to the context rows.

        ``rows`` (b, n) marks the context rows that exist.
        """
        s, _, t, _ = q.shape
        keys = rows.repeat_interleave(s // rows.shape[0], 0)[:, None, None]
        o = F.scaled_dot_product_attention(q, *kv, attn_mask=keys)
        return self.row_out(o.transpose(1, 2).reshape(s, t, -1))

    def context(
        self, x: torch.Tensor, n: int, columns: torch.Tensor, rows: torch.Tensor
    ) -> tuple[torch.Tensor, KeysValues]:
        """Update the n context rows and the summary row, x (b, n + 1, c, d).

        Returns them and this layer's keys and values over the context rows,
        each (b * c, heads, n, d / heads). ``columns`` (b, c) and ``rows``
        (b, n) mark which columns and context rows exist.
        """
        b, r, c, d = x.shape
        keys = columns[:, None].expand(b, r, c).reshape(b * r, c)
        x = x + self._cells(self.norms[0](x).reshape(b * r, c, d), keys).view(x.shape)
        h = self.norms[1](x).transpose(1, 2).reshape(b * c, r, d)
        q, k, v = (self._split(t) for t in self.row_qkv(h).chunk(3, -1))
        kv = (k[:, :, :n], v[:, :, :n])
        x = x + self._rows(q, kv, rows).view(b, c, r, d).transpose(1, 2)
        return x + self.mlp(self.norms[2](x)), kv

    def held_out(
        self,
        x: torch.Tensor,
        views: int,
        columns: torch.Tensor,
        rows: torch.Tensor,
        kv: KeysValues,
    ) -> torch.Tensor:
        """Update held-out rows x (b, m, c, d), each view's cells on their own."""
        b, m, c, d = x.shape
        width = c // views
        keys = columns.view(b, 1, views, width).expand(b, m, views, width)
        h = self.norms[0](x).reshape(b * m * views, width, d)
        x = x + self._cells(h, keys.reshape(-1, width)).view(x.shape)
        h = self.norms[1](x).transpose(1, 2).reshape(b * c, m, d)
        q = self._split(F.linear(h, self.row_qkv.weight[:d], self.row_qkv.bias[:d]))
        x = x + self._rows(q, kv, rows).view(b, c, m, d).transpose(1, 2)
        return x + self.mlp(self.norms[2](x))


def _standard(t: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Rows (b, ., c) standardised by context statistics, clipped to [-8, 8]."""
    return ((t - mean[:, None]) / std[:, None]).clamp(-8, 8)


def moments(
    context: torch.Tensor, observed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each column's mean and spread (b, c) over its observed context rows."""
    count = observed.sum(1).clamp_min(2)
    mean = (context * observed).sum(1) / count
    var = (((context - mean[:, None]) * observed) ** 2).sum(1) / (count - 1)
    return mean, var.sqrt() + 1e-6


def _own(columns: torch.Tensor, views: int) -> torch.Tensor:
    """(b, M, c) indicator of each view's existing columns."""
    c = columns.shape[1]
    view_of = torch.arange(c, device=columns.device) // (c // views)
    own = view_of == torch.arange(views, device=columns.device)[:, None]
    return own[None] & columns[:, None]


@dataclass
class Fitted:
    """A batch of contexts run through the model, ready to score held-out rows."""

    mean: torch.Tensor  # (b, c) context means and spreads, for standardising
    std: torch.Tensor
    ids: torch.Tensor  # (b, c, d) the view and column embeddings drawn
    columns: torch.Tensor  # (b, c)
    rows: torch.Tensor  # (b, n) context rows that exist
    views: int
    keys: list[KeysValues]  # per layer, over the context rows
    quantiles: torch.Tensor  # (b, K, 3)
    logits: torch.Tensor  # (b, K) whether each component is real
    members: torch.Tensor  # (b, K, M) membership logits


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
        fitted = self.fit(context, observed, columns, views)
        scores = self.transform(fitted, queries)
        return scores, fitted.quantiles, fitted.logits, fitted.members

    def encode(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        columns: torch.Tensor,
        views: int,
    ) -> tuple[torch.Tensor, ...]:
        """Run the context rows and the summary row through every layer.

        Returns the final stream h (b, n + 1, c, d), the context moments (b, c),
        the identity embeddings, the rows that exist and each layer's keys.
        """
        b, n, c = context.shape
        device = context.device
        mean, std = moments(context, observed)
        view_of = torch.arange(c, device=device) // (c // views)
        # The residual stream is float32 under autocast; XLA's autocast would
        # otherwise leave it in bfloat16, which its layer norm rejects.
        ids = self.view(torch.randn(b, views, 16, device=device))[:, view_of]
        ids = (ids + self.column(torch.randn(b, c, 16, device=device))).float()
        values = self.value(_standard(context, mean, std)[..., None]).float()
        tokens = torch.where(observed[..., None], values, self.masked)
        h = torch.cat([tokens, self.summary.expand(b, 1, c, -1)], 1) + ids[:, None]
        rows, keys = observed.any(2), []
        for layer in self.layers:
            h, kv = layer.context(h, n, columns, rows)
            keys.append(kv)
        return h, mean, std, ids, rows, keys

    def fit(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        columns: torch.Tensor,
        views: int,
    ) -> Fitted:
        """Encode the context, then read the spectrum and memberships."""
        h, mean, std, ids, rows, keys = self.encode(context, observed, columns, views)
        b = context.shape[0]
        mine = _own(columns, views).to(h.dtype)
        per_view = torch.einsum("bcd,bvc->bvd", self.norm(h[:, -1]), mine)
        per_view = per_view / mine.sum(-1)[..., None]
        both = torch.cat([per_view.mean(1), per_view.amax(1)], -1)
        out = self.spectrum(both).view(b, K_MAX, len(QUANTILES) + 1)
        members = self.members(
            torch.cat([per_view, both[:, None].expand(-1, views, -1)], -1)
        )
        return Fitted(
            mean, std, ids, columns, rows, views, keys,
            _monotone(out[..., :-1]), out[..., -1], members.mT,
        )  # fmt: skip

    def transform(self, fitted: Fitted, queries: torch.Tensor) -> torch.Tensor:
        """Scores (b, M, m, K) of held-out rows (b, m, c) with every view."""
        shown = fitted.columns[:, None, :, None]
        standard = _standard(queries, fitted.mean, fitted.std)
        values = self.value(standard[..., None]).float()
        h = torch.where(shown, values, self.masked) + fitted.ids[:, None]
        for layer, kv in zip(self.layers, fitted.keys, strict=True):
            h = layer.held_out(h, fitted.views, fitted.columns, fitted.rows, kv)
        mine = _own(fitted.columns, fitted.views).to(h.dtype)
        pooled = torch.einsum("bmcd,bvc->bvmd", self.norm(h), mine)
        return self.score(pooled / mine.sum(-1)[:, :, None, None])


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
