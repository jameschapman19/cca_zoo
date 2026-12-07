"""A CCAPFN on a pretrained Kumo-Tabular body.

Kumo-Tabular (NVIDIA; weights under OpenMDW-1.1, code under Apache-2.0, from
the ``structured-data-models`` package) embeds each row of a table with
attention down its columns and across its cells (stage 1), then learns in
context over the row embeddings (stage 2). This keeps both stages and their
weights, and changes only what CCA needs:

* stage 1: a context row is embedded whole, as in Kumo. A held-out row is
  embedded once per view, from that view's cells alone and with its own copy of
  Kumo's readout tokens, laid out as if the view were a table of its own, so a
  view's embedding never sees the row's other views. Every cell still attends
  down its column to the context rows only, as in Kumo.
* a random view embedding, drawn afresh for every task and zero at the start,
  is added to every cell, so that context rows can tell their views apart.
* stage 2 has no labels. Context rows, held-out view embeddings and one summary
  token per view all attend to the context rows only.
* the CCAPFN's score, spectrum and membership heads replace Kumo's quantile
  head, and are trained with the same losses.
* optionally, a cell path: a held-out view's cells after stage 1's last
  column attention are averaged and mapped straight to scores, added to those
  from stage 2. The map starts at zero. A view's score is then a weighted sum
  of its cells, as in the CCAPFN, without first passing through the readout.

With one view and every column present it starts out computing what Kumo
computes for the same table with every target zero. Inputs and outputs are
those of :class:`model.CCAPFN`, so the same training loop drives either.
"""

from __future__ import annotations

from typing import Literal

import torch
from huggingface_hub import hf_hub_download
from model import QUANTILES, _monotone, _standard, moments
from prior import K_MAX
from sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular
from torch import nn

REPOSITORY, REVISION = "nvidia/Kumo-Tabular", "v1.0.1"


def kumo(size: str, pretrained: bool) -> _KumoTabular:
    """Kumo-Tabular's regressor, with its released weights or freshly initialised."""
    body = _KumoTabular(num_classes=0, num_quantiles=999, **MODEL_KWARGS[size])
    if pretrained:
        path = hf_hub_download(REPOSITORY, f"{size}/regressor.pt", revision=REVISION)
        body.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return body


class KumoCCA(nn.Module):
    """Kumo-Tabular's two stages with the CCAPFN's heads."""

    def __init__(
        self,
        size: Literal["small", "medium", "large"] = "small",
        pretrained: bool = True,
        cell_path: bool = False,
    ) -> None:
        super().__init__()
        body = kumo(size, pretrained)
        rows, icl = body.row_embedding, body.icl_block
        self.cells, self.readout = rows.cell_embedding, rows.readout_token
        self.col_blocks, self.row_blocks = rows.col_blocks, rows.row_blocks
        self.row_norm, self.project = rows.norm, body.row_project
        self.icl_layers, self.icl_norm = icl.layers, icl.norm
        d, e = rows.channels, MODEL_KWARGS[size]["icl_channels"]
        self.view = nn.Linear(16, d)
        nn.init.zeros_(self.view.weight)
        nn.init.zeros_(self.view.bias)
        self.summary = nn.Parameter(torch.randn(e) * 0.02)
        self.summary_view = nn.Linear(16, e)
        nn.init.normal_(self.summary_view.weight, std=0.02)
        nn.init.zeros_(self.summary_view.bias)
        self.score = nn.Linear(e, K_MAX)
        self.spectrum = nn.Sequential(
            nn.Linear(2 * e, 2 * e),
            nn.GELU(),
            nn.Linear(2 * e, K_MAX * (len(QUANTILES) + 1)),
        )
        self.members = nn.Sequential(
            nn.Linear(3 * e, e), nn.GELU(), nn.Linear(e, K_MAX)
        )
        self.cell_path = (
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K_MAX)) if cell_path else None
        )
        if cell_path:
            nn.init.zeros_(self.cell_path[1].weight)
            nn.init.zeros_(self.cell_path[1].bias)

    def fresh_parameters(self) -> list[nn.Parameter]:
        """The parameters Kumo has no counterpart for: view codes, summary, heads."""
        new = (self.view, self.summary_view, self.score, self.spectrum, self.members)
        if self.cell_path is not None:
            new = (*new, self.cell_path)
        return [self.summary, *(p for m in new for p in m.parameters())]

    def embed(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        queries: torch.Tensor,
        columns: torch.Tensor,
        views: int,
        view_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage 1's context rows, held-out views, held-out cells and sizes.

        Context rows are (b, n, e), held-out views (b, m, M, e), held-out cells
        after the last column attention (b, m, c, d) and sizes (b,).

        Inputs are those of :meth:`forward`; ``view_ids`` (b, M, 16) are the
        task's random view codes.
        """
        b, n, c = context.shape
        m, p, k = queries.shape[1], c // views, self.readout.shape[0]
        mean, std = moments(context, observed)
        table = torch.cat(
            [
                _standard(context, mean, std).masked_fill(~observed, torch.nan),
                _standard(queries, mean, std),
            ],
            1,
        )
        # Context rows run to the last one with anything observed.
        index = torch.arange(1, n + 1, device=context.device)
        size = (observed.any(2) * index).amax(1).to(torch.int32)
        widths = columns.view(b, views, p).sum(-1).to(torch.int32)
        # Kumo groups each column with two others, wrapping round the table;
        # embedding the views as separate tables keeps every group in one view.
        h = self.cells(
            table.view(b, n + m, views, p).transpose(1, 2),
            torch.zeros(p, dtype=torch.bool, device=context.device),
            train_size=size[:, None],
            num_columns=widths,
        )  # (b, M, r, P, d)
        h = h + self.view(view_ids)[:, :, None, None]
        h = h.transpose(1, 2).flatten(2, 3)  # (b, r, c, d), view-major columns
        # Context rows see their columns packed to the front, views in order, as
        # Kumo would lay out the whole table; held-out views see their own.
        pack = torch.argsort((~columns).to(torch.int8), dim=1, stable=True)
        unpack = torch.argsort(pack, dim=1)
        ctx_keys = (k + columns.sum(1, dtype=torch.int32))[:, None]
        held_keys = (k + widths)[:, None]
        ctx_out = self.readout.to(h.dtype).expand(b, n, k, -1)
        held_out = self.readout.to(h.dtype).expand(b, m, views, k, -1)
        last = len(self.row_blocks) - 1
        for i, (col, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
            h = col(
                query=h.transpose(1, 2),
                key_value=h[:, :n].transpose(1, 2),
                seqused_key_value=size[:, None],
            ).transpose(1, 2)
            ctx = torch.cat([ctx_out, _take(h[:, :n], pack)], 2)
            ctx = row(
                query=ctx[..., :k, :] if i == last else ctx,
                key_value=ctx,
                seqused_key_value=ctx_keys,
            )
            held = torch.cat([held_out, h[:, n:].unflatten(2, (views, p))], 3)
            held = row(
                query=held[..., :k, :] if i == last else held,
                key_value=held,
                seqused_key_value=held_keys,
            )
            ctx_out, held_out = ctx[..., :k, :], held[..., :k, :]
            if i < last:
                h = torch.cat(
                    [_take(ctx[..., k:, :], unpack), held[..., k:, :].flatten(2, 3)], 1
                )
        ctx_out = self.project(self.row_norm(ctx_out).flatten(-2))
        held_out = self.project(self.row_norm(held_out).flatten(-2))
        return ctx_out, held_out, h[:, n:], size

    def forward(
        self,
        context: torch.Tensor,
        observed: torch.Tensor,
        queries: torch.Tensor,
        columns: torch.Tensor,
        views: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scores, spectrum quantiles and logits, and membership logits.

        As :meth:`model.CCAPFN.forward`: scores (b, M, m, K), quantiles (b, K, 3),
        real logits (b, K) and membership logits (b, K, M), from context and
        observed (b, n, c), queries (b, m, c) and columns (b, c), with c = M * P
        and view v in columns v*P to (v+1)*P.
        """
        b, n, _ = context.shape
        m = queries.shape[1]
        view_ids = torch.randn(b, views, 16, device=context.device)
        ctx, held, cells, size = self.embed(
            context, observed, queries, columns, views, view_ids
        )
        summary = self.summary + self.summary_view(view_ids)
        t = torch.cat([ctx, held.flatten(1, 2), summary.to(ctx.dtype)], 1)
        for layer in self.icl_layers:
            t = layer(query=t, key_value=t[:, :n], seqused_key_value=size)
        t = self.icl_norm(t)
        scores = self.score(t[:, n : n + m * views].unflatten(1, (m, views)))
        if self.cell_path is not None:
            scores = scores + self.cell_path(_view_means(cells, columns, views))
        per_view = t[:, n + m * views :]
        both = torch.cat([per_view.mean(1), per_view.amax(1)], -1)
        out = self.spectrum(both).view(b, K_MAX, len(QUANTILES) + 1)
        members = self.members(
            torch.cat([per_view, both[:, None].expand(-1, views, -1)], -1)
        )
        return (
            scores.transpose(1, 2),
            _monotone(out[..., :-1]),
            out[..., -1],
            members.mT,
        )


def _view_means(cells: torch.Tensor, columns: torch.Tensor, views: int) -> torch.Tensor:
    """Each view's mean cell over its present columns, (b, m, M, d).

    Cells are (b, m, c, d) and columns (b, c), view-major.
    """
    own = columns.unflatten(1, (views, -1)).to(cells.dtype)
    total = torch.einsum("bmvpd,bvp->bmvd", cells.unflatten(2, (views, -1)), own)
    return total / own.sum(-1)[:, None, :, None]


def _take(t: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Cells (b, r, c, d) reordered along columns by ``order`` (b, c)."""
    index = order[:, None, :, None].expand(-1, t.shape[1], -1, t.shape[3])
    return t.gather(2, index)
