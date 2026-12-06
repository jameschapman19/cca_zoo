"""A toy CCAPFN: a transformer trained on synthetic two-view tasks to do CCA in context.

The model reads one table holding both views. Context rows show both views; each
query row appears twice, once with only its X cells visible and once with only
its Y cells, so a row's X-score never sees its own Y. Two heads share the
backbone:

* the score head gives K canonical scores per query row, trained with the
  ordered Eckart-Young loss on fresh query rows (no ground truth needed). The
  ``linear`` head reads one weight per column and component from a summary row
  and scores a row as its standardised values times those weights, so the model
  estimates CCA weights and its best loss is the linear one. The ``free`` head
  (runs 3 and 4) scores each query row through the transformer, which lets the
  loss reward nonlinear components, such as Hermite polynomials of the first
  canonical variate, in the later slots;
* the spectrum head reads the context and gives quantiles of each population
  canonical correlation and the probability each component is real, trained
  against the prior's known spectrum.

The prior is linear Gaussian, built in canonical form, so the population
canonical correlations are exact: K latent pairs with chosen correlations,
mixed by random invertible matrices.

Run: python ccapfn_toy.py --device cuda --steps 15000 --out run
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

K_MAX = 4  # components the heads produce
P_MAX = 8  # widest view in the prior
QUANTILES = torch.tensor([0.1, 0.5, 0.9])
REAL = 0.1  # a component with population correlation at least this is "real"


# ---------------------------------------------------------------- prior


def _random_mixing(b: int, p: int, g: torch.Generator) -> torch.Tensor:
    """Random invertible (b, p, p) matrices with condition numbers up to ~30."""
    q1, _ = torch.linalg.qr(torch.randn(b, p, p, generator=g))
    q2, _ = torch.linalg.qr(torch.randn(b, p, p, generator=g))
    scales = torch.exp(torch.empty(b, p).uniform_(-1.7, 1.7, generator=g))
    return q1 @ torch.diag_embed(scales) @ q2


def sample_tasks(
    b: int, n: int, p: int, q: int, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``b`` two-view tasks of ``n`` rows, with their population spectra.

    Returns X (b, n, p), Y (b, n, q) and rho (b, K_MAX), zero-padded.
    """
    lead = min(p, q, K_MAX)
    k = torch.randint(0, lead + 1, (b,), generator=g)
    rho = (torch.rand(b, K_MAX, generator=g) * 0.95).sort(dim=1, descending=True).values
    rho = rho * (torch.arange(K_MAX) < k[:, None])
    a = torch.randn(b, n, p, generator=g)
    y_canon = torch.randn(b, n, q, generator=g)
    corr = rho[:, None, :lead]
    y_canon[..., :lead] = (
        corr * a[..., :lead] + torch.sqrt(1 - corr**2) * y_canon[..., :lead]
    )
    x = a @ _random_mixing(b, p, g) + torch.randn(b, 1, p, generator=g) * 3
    y = y_canon @ _random_mixing(b, q, g) + torch.randn(b, 1, q, generator=g) * 3
    return x, y, rho


# The rich prior keeps the exact ground truth while adding what real views have:
# within-view covariance with a decaying spectrum, shared directions that may sit
# in the high-variance part of it, and invertible nonlinear maps. An invertible
# map of a view changes none of the functions of it that exist, so the maximal
# (nonlinear) canonical correlations stay those of the Gaussian latent: products
# of its canonical correlations (Lancaster). Elementwise maps of the real line are
# monotone, which rank-based (copula) CCA undoes, so some tasks also get coupling
# layers, which mix columns nonlinearly and invertibly.

P_RICH = 32  # widest view in the rich prior
LINEAR, MONOTONE, FLOW = 0, 1, 2  # the nonlinearity a rich task gets


def _structured_mixing(b: int, p: int, g: torch.Generator) -> torch.Tensor:
    """(b, p, p) maps from canonical to observed coordinates, ``x = a @ mix``.

    Within-view variances decay as a power law with a random exponent in [0, 2].
    The canonical coordinates load on the principal axes through an orthogonal
    matrix drawn towards the high-variance axes with a random strength in [0, 2]
    (0 is no preference), so ridge and PCA-style shrinkage help in some tasks.
    """
    decay = torch.rand(b, 1, generator=g) * 2
    variances = torch.arange(1, p + 1) ** -decay
    variances = variances / variances.mean(1, keepdim=True)
    pull = torch.rand(b, 1, 1, generator=g) * 2
    loadings, _ = torch.linalg.qr(
        variances[..., None] ** (pull / 2) * torch.randn(b, p, p, generator=g)
    )
    axes, _ = torch.linalg.qr(torch.randn(b, p, p, generator=g))
    return loadings.mT @ torch.diag_embed(variances.sqrt()) @ axes.mT


def _monotone_warp(z: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """A random increasing map per column, from six families (one is identity)."""
    b, _, p = z.shape
    family = torch.randint(0, 6, (b, 1, p), generator=g)
    s = torch.rand(b, 1, p, generator=g)
    centres = torch.randn(b, 1, p, 3, generator=g)
    heights = torch.rand(b, 1, p, 3, generator=g)
    options = [
        z,
        torch.exp((0.3 + 0.7 * s) * z),
        z + (0.1 + 0.9 * s) * z**3,
        torch.tanh((0.5 + 1.5 * s) * z),
        torch.sign(z) * z.abs() ** (0.5 + 1.5 * s),
        3 * (heights * torch.sigmoid(4 * (z[..., None] - centres))).sum(-1) + 0.1 * z,
    ]
    out = z
    for f, option in enumerate(options):
        out = torch.where(family == f, option, out)
    return out


def _coupling(z: torch.Tensor, g: torch.Generator, layers: int = 2) -> torch.Tensor:
    """Additive coupling layers, invertible whatever the coupling function.

    In each layer a random half of the columns moves by a random function of the
    other half.
    """
    b, _, p = z.shape
    strength = torch.rand(b, 1, 1, generator=g) * 2
    for _ in range(layers):
        moved = torch.rand(b, 1, p, generator=g) < 0.5
        w1 = torch.randn(b, p, 16, generator=g) * 2 / math.sqrt(p)
        c1 = torch.randn(b, 1, 16, generator=g)
        w2 = torch.randn(b, 16, p, generator=g) / 4
        z = z + strength * moved * (torch.tanh((z * ~moved) @ w1 + c1) @ w2)
    return z


def _rich_view(
    canonical: torch.Tensor, kind: torch.Tensor, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Observed view and its linear (pre-nonlinearity) version, both (b, n, p)."""
    b, _, p = canonical.shape
    mix = _structured_mixing(b, p, g)
    linear = canonical @ mix
    z = linear / torch.diagonal(mix.mT @ mix, dim1=1, dim2=2).sqrt()[:, None]
    coupled = _coupling(z, g)
    coupled = coupled / coupled.std(1, keepdim=True)
    z = torch.where((kind == FLOW)[:, None, None], coupled, z)
    z = torch.where((kind >= MONOTONE)[:, None, None], _monotone_warp(z, g), z)
    scale = torch.exp(torch.empty(b, 1, p).uniform_(-1, 1, generator=g))
    return z * scale + torch.randn(b, 1, p, generator=g) * 3, linear


def sample_rich_tasks(
    b: int, n: int, p: int, q: int, g: torch.Generator, kind: int | None = None
) -> tuple[torch.Tensor, ...]:
    """``b`` rich two-view tasks, with ``kind=None`` drawing each task's kind.

    Returns X, Y and rho as ``sample_tasks`` does, then the linear views before
    any nonlinearity and each task's kind.
    """
    lead = min(p, q, K_MAX)
    k = torch.randint(0, lead + 1, (b,), generator=g)
    rho = (torch.rand(b, K_MAX, generator=g) * 0.95).sort(dim=1, descending=True).values
    rho = rho * (torch.arange(K_MAX) < k[:, None])
    a = torch.randn(b, n, p, generator=g)
    y_canon = torch.randn(b, n, q, generator=g)
    corr = rho[:, None, :lead]
    y_canon[..., :lead] = (
        corr * a[..., :lead] + torch.sqrt(1 - corr**2) * y_canon[..., :lead]
    )
    kinds = (
        torch.randint(0, 3, (b,), generator=g)
        if kind is None
        else torch.full((b,), kind)
    )
    x, x_linear = _rich_view(a, kinds, g)
    y, y_linear = _rich_view(y_canon, kinds, g)
    return x, y, rho, x_linear, y_linear, kinds


def maximal_correlations(rho: torch.Tensor) -> torch.Tensor:
    """The K_MAX largest nonlinear canonical correlations of a Gaussian pair.

    They are the products prod_i rho_i^a_i over multi-indices with |a| >= 1; each
    product of degree d is below d - 1 others, so degree K_MAX is enough.
    """
    powers = torch.tensor(
        [
            e
            for e in itertools.product(range(K_MAX + 1), repeat=K_MAX)
            if 1 <= sum(e) <= K_MAX
        ],
        dtype=rho.dtype,
        device=rho.device,
    )
    products = torch.exp(torch.log(rho.clamp_min(1e-30)) @ powers.T)
    return products.topk(K_MAX, dim=1).values


# ---------------------------------------------------------------- model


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
        self, h: torch.Tensor, qkv: nn.Linear, out: nn.Linear, n_keys: int | None
    ) -> torch.Tensor:
        s, t, d = h.shape
        q, k, v = (
            qkv(h).view(s, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        )
        if n_keys is not None:
            k, v = k[:, :, :n_keys], v[:, :, :n_keys]
        o = F.scaled_dot_product_attention(q, k, v)
        return out(o.transpose(1, 2).reshape(s, t, d))

    def forward(self, x: torch.Tensor, n_ctx: int) -> torch.Tensor:
        """Update (b, rows, columns, d) cells; the first n_ctx rows are context."""
        b, r, c, d = x.shape
        h = self.norms[0](x).reshape(b * r, c, d)
        x = x + self._attend(h, self.col_qkv, self.col_out, None).view(b, r, c, d)
        h = self.norms[1](x).transpose(1, 2).reshape(b * c, r, d)
        x = x + self._attend(h, self.row_qkv, self.row_out, n_ctx).view(
            b, c, r, d
        ).transpose(1, 2)
        return x + self.mlp(self.norms[2](x))


class CCAPFN(nn.Module):
    """Joint-table transformer with a score head and a spectrum head."""

    def __init__(
        self, d: int = 128, layers: int = 6, heads: int = 4, *, head: str
    ) -> None:
        super().__init__()
        self.head = head
        self.value = nn.Linear(1, d)
        self.masked = nn.Parameter(torch.randn(d) * 0.02)
        self.summary = nn.Parameter(torch.randn(d) * 0.02)
        self.view = nn.Embedding(2, d)
        self.column = nn.Linear(16, d)
        self.layers = nn.ModuleList([Layer(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        # free: a query row's pooled cells to K scores; linear: a column's
        # summary cell to its K weights
        self.score_x, self.score_y = nn.Linear(d, K_MAX), nn.Linear(d, K_MAX)
        self.spectrum = nn.Sequential(
            nn.Linear(2 * d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, K_MAX * (len(QUANTILES) + 1)),
        )

    def forward(
        self,
        x_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        x_q: torch.Tensor,
        y_q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scores of X-only and Y-only query rows, spectrum quantiles and logits.

        Shapes: x_ctx (b, n, p), y_ctx (b, n, q), x_q (b, m, p), y_q (b, m', q).
        """
        b, n, p = x_ctx.shape
        q, m, m2 = y_ctx.shape[2], x_q.shape[1], y_q.shape[1]
        mean_x, std_x = x_ctx.mean(1, keepdim=True), x_ctx.std(1, keepdim=True) + 1e-6
        mean_y, std_y = y_ctx.mean(1, keepdim=True), y_ctx.std(1, keepdim=True) + 1e-6
        ctx = torch.cat([(x_ctx - mean_x) / std_x, (y_ctx - mean_y) / std_y], 2)
        x_std, y_std = (x_q - mean_x) / std_x, (y_q - mean_y) / std_y
        free = self.head == "free"
        queries = (
            [
                torch.cat([x_std, torch.zeros(b, m, q, device=x_q.device)], 2),
                torch.cat([torch.zeros(b, m2, p, device=y_q.device), y_std], 2),
            ]
            if free
            else []
        )
        values = torch.cat(
            [ctx, *queries, torch.zeros(b, 1, p + q, device=ctx.device)], 1
        )
        tokens = self.value(values.clamp(-8, 8).unsqueeze(-1))
        rows = values.shape[1]
        if free:
            hidden = torch.zeros(rows, p + q, dtype=torch.bool, device=ctx.device)
            hidden[n : n + m, p:] = True
            hidden[n + m : n + m + m2, :p] = True
            tokens = torch.where(hidden[None, :, :, None], self.masked, tokens)
        last = torch.arange(rows, device=ctx.device) == rows - 1
        tokens = torch.where(last[None, :, None, None], self.summary, tokens)
        views = torch.cat([torch.zeros(p), torch.ones(q)]).long().to(ctx.device)
        column_ids = self.column(torch.randn(b, 1, p + q, 16, device=ctx.device))
        h = tokens + self.view(views) + column_ids
        for layer in self.layers:
            h = layer(h, n)
        h = self.norm(h)
        if free:
            u = self.score_x(h[:, n : n + m, :p].mean(2))
            v = self.score_y(h[:, n + m : n + m + m2, p:].mean(2))
        else:
            u = x_std @ self.score_x(h[:, -1, :p])
            v = y_std @ self.score_y(h[:, -1, p:])
        summary = torch.cat([h[:, -1, :p].mean(1), h[:, -1, p:].mean(1)], -1)
        out = self.spectrum(summary).view(b, K_MAX, len(QUANTILES) + 1)
        return u, v, _monotone(out[..., :-1]), out[..., -1]


def _monotone(raw: torch.Tensor) -> torch.Tensor:
    """Increasing quantiles in [0, 1] from unconstrained outputs."""
    steps = F.softmax(torch.cat([raw, torch.zeros_like(raw[..., :1])], -1), -1)
    return steps.cumsum(-1)[..., :-1]


# ---------------------------------------------------------------- losses


def _moments(
    u: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross- and within-view covariances of (b, m, k) score batches."""
    u, v = u - u.mean(1, keepdim=True), v - v.mean(1, keepdim=True)
    m = u.shape[1] - 1
    return u.mT @ v / m, u.mT @ u / m, v.mT @ v / m


def ordered_ey_loss(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Eckart-Young CCA loss averaged over nested prefixes of components; batched.

    ``-2 tr(Cuv) + tr(Cuu Cvv)`` equals ``||A B^T - S||^2 - ||S||^2`` in whitened
    coordinates, with S the cross-covariance, so its minimum, ``-sum(rho_i^2)``,
    is at the canonical subspace, each pair scaled so its covariance is rho_i.
    The nested prefixes order the components. All-zero scores are a saddle.
    """
    cuv, cuu, cvv = _moments(u, v)
    losses = [
        -2 * torch.diagonal(cuv[:, :j, :j], dim1=1, dim2=2).sum(-1)
        + (cuu[:, :j, :j] * cvv[:, :j, :j]).sum((-1, -2))
        for j in range(1, u.shape[2] + 1)
    ]
    return torch.stack(losses).mean()


def warmup_loss(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Scale-free stand-in for the EY loss, used first to move off its saddle.

    On standardised scores: minus twice the summed correlations, plus half the
    squared within-view correlations between components, over nested prefixes.
    Squaring the penalty leaves no degenerate optimum in which a later
    component copies an earlier one with its sign flipped in one view.
    """
    cuv, cuu, cvv = _moments(u, v)
    su = torch.diagonal(cuu, dim1=1, dim2=2).clamp_min(1e-12).sqrt()
    sv = torch.diagonal(cvv, dim1=1, dim2=2).clamp_min(1e-12).sqrt()
    ruv = cuv / (su[:, :, None] * sv[:, None, :])
    ruu = cuu / (su[:, :, None] * su[:, None, :])
    rvv = cvv / (sv[:, :, None] * sv[:, None, :])
    off = 1 - torch.eye(u.shape[2], device=u.device)
    losses = [
        -2 * torch.diagonal(ruv[:, :j, :j], dim1=1, dim2=2).sum(-1)
        + 0.5
        * ((ruu[:, :j, :j] ** 2 + rvv[:, :j, :j] ** 2) * off[:j, :j]).sum((-1, -2))
        for j in range(1, u.shape[2] + 1)
    ]
    return torch.stack(losses).mean()


def spectrum_loss(
    quantiles: torch.Tensor,
    logits: torch.Tensor,
    rho: torch.Tensor,
    exists: torch.Tensor,
) -> torch.Tensor:
    """Pinball loss on each component's quantiles, and BCE on whether it is real."""
    levels = QUANTILES.to(rho.device)
    error = rho[..., None] - quantiles
    pinball = torch.maximum(levels * error, (levels - 1) * error).mean(-1)
    real = (rho >= REAL).float()
    bce = F.binary_cross_entropy_with_logits(logits, real, reduction="none")
    return ((pinball + 0.1 * bce) * exists).sum() / exists.sum()


# ---------------------------------------------------------------- baselines


def linear_cca(
    x: torch.Tensor, y: torch.Tensor, shrinkage: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched ridge CCA: weights, in-sample correlations and the training means."""
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    xc, yc = x - mx, y - my
    n = x.shape[1] - 1

    def inv_sqrt(c: torch.Tensor) -> torch.Tensor:
        c = (1 - shrinkage) * c + shrinkage * torch.diag_embed(
            torch.diagonal(c, dim1=1, dim2=2)
        )
        vals, vecs = torch.linalg.eigh(c)
        return vecs @ torch.diag_embed(vals.clamp_min(1e-8) ** -0.5) @ vecs.mT

    wx, wy = inv_sqrt(xc.mT @ xc / n), inv_sqrt(yc.mT @ yc / n)
    left, s, right = torch.linalg.svd(wx @ (xc.mT @ yc / n) @ wy)
    return wx @ left, wy @ right.mT, s, mx, my


def column_correlations(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Correlation of matching columns, batched: (t, n, k) -> (t, k)."""
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)


# ---------------------------------------------------------------- training


def batch_shape(g: torch.Generator) -> tuple[int, int, int]:
    """Context rows and view widths of one training batch."""
    n = int(torch.randint(24, 257, (1,), generator=g))
    p, q = (int(v) for v in torch.randint(2, P_MAX + 1, (2,), generator=g))
    return n, p, q


def train(args: argparse.Namespace) -> CCAPFN:
    """Fit the model on freshly sampled tasks, checkpointing as it goes."""
    device = torch.device(args.device)
    state = torch.load(args.resume, map_location=device) if args.resume else None
    if state:  # the architecture comes from the checkpoint
        for key in ("d", "layers", "heads"):
            setattr(args, key, state["args"][key])
        args.head = state["args"].get("head", "free")  # older runs had no option
    model = CCAPFN(args.d, args.layers, args.heads, head=args.head).to(device)
    done = 0
    if state:
        model.load_state_dict(state["model"])
        done = state["step"]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, min(500, args.steps // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / warmup)
            * 0.5
            * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
        ),
    )
    g = torch.Generator().manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log, start = [], time.time()
    for step in range(1, args.steps + 1):
        n, p, q = batch_shape(g)
        x, y, rho = sample_tasks(args.batch, n + args.queries, p, q, g)
        x, y, rho = x.to(device), y.to(device), rho.to(device)
        exists = (torch.arange(K_MAX, device=device) < min(p, q)).float().expand_as(rho)
        m = args.queries
        u, v, quantiles, logits = model(
            x[:, :n], y[:, :n], x[:, n : n + m], y[:, n : n + m]
        )
        warming = done + step <= args.score_warmup
        score = (warmup_loss if warming else ordered_ey_loss)(u, v)
        spectrum = spectrum_loss(quantiles, logits, rho, exists)
        loss = score + args.spectrum_weight * spectrum
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        minutes = (time.time() - start) / 60
        last = step == args.steps or minutes > args.max_minutes
        if step % args.log_every == 0 or last:
            entry = {
                "step": done + step,
                "score_loss": float(score.detach()),
                "spectrum_loss": float(spectrum.detach()),
                "minutes": minutes,
            }
            log.append(entry)
            print(json.dumps(entry), flush=True)
        if step % args.save_every == 0 or last:
            torch.save(
                {"model": model.state_dict(), "args": vars(args), "step": done + step},
                out / "ccapfn.pt",
            )
        if last:
            break
    (out / "train_log.json").write_text(json.dumps(log))
    return model


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def evaluate(model: CCAPFN, args: argparse.Namespace) -> dict:
    """Held-out component-1 correlation and spectrum accuracy, against ridge CCA."""
    device = torch.device(args.device)
    model.eval()
    g = torch.Generator().manual_seed(12345)
    results: dict[str, dict] = {}
    for n in (32, 64, 128, 256):
        x, y, rho = sample_tasks(256, n + 256, 8, 8, g)
        x, y, rho = x.to(device), y.to(device), rho.to(device)
        ctx_x, ctx_y = x[:, :n], y[:, :n]
        test_x, test_y = x[:, n : n + 256], y[:, n : n + 256]
        u, v, quantiles, logits = [], [], [], []
        for i in range(0, 256, 32):  # chunks keep memory small
            out = model(
                ctx_x[i : i + 32],
                ctx_y[i : i + 32],
                test_x[i : i + 32],
                test_y[i : i + 32],
            )
            for store, value in zip((u, v, quantiles, logits), out):
                store.append(value)
        u, v, quantiles, logits = (torch.cat(s) for s in (u, v, quantiles, logits))
        entry = {
            "rho1": rho[:, 0].tolist(),
            "pfn_heldout1": column_correlations(u, v)[:, 0].tolist(),
            "pfn_heldout2": column_correlations(u, v)[:, 1].tolist(),
            "pfn_u1_u2": column_correlations(u[..., :1], u[..., 1:2])[:, 0].tolist(),
            "rho2": rho[:, 1].tolist(),
            "pfn_q": quantiles[:, 0].tolist(),
            "pfn_p_real": torch.sigmoid(logits).tolist(),
            "true_rank": (rho >= REAL).sum(1).tolist(),
        }
        for shrinkage in (0.0, 0.1, 0.5):
            wx, wy, s, mx, my = linear_cca(ctx_x, ctx_y, shrinkage)
            a, b = (test_x - mx) @ wx, (test_y - my) @ wy
            held_out = column_correlations(a, b)
            entry[f"cca{shrinkage}_heldout1"] = held_out[:, 0].tolist()
            entry[f"cca{shrinkage}_heldout2"] = held_out[:, 1].tolist()
            entry[f"cca{shrinkage}_insample1"] = s[:, 0].tolist()
        results[str(n)] = entry
        summary = {
            key: round(float(torch.tensor(val).nanmean()), 3)
            for key, val in entry.items()
            if key.endswith(("heldout1", "heldout2")) or key in ("rho1", "rho2")
        }
        summary["pfn_abs_u1_u2"] = round(
            float(torch.tensor(entry["pfn_u1_u2"]).abs().nanmean()), 3
        )
        q = torch.tensor(entry["pfn_q"])
        summary["pfn_median_mae"] = round(
            float((q[:, 1] - rho[:, 0].cpu()).abs().mean()), 3
        )
        summary["insample_cca_mae"] = round(
            float(
                (torch.tensor(entry["cca0.0_insample1"]) - rho[:, 0].cpu()).abs().mean()
            ),
            3,
        )
        summary["pfn_80pct_coverage"] = round(
            float(
                ((rho[:, 0].cpu() >= q[:, 0]) & (rho[:, 0].cpu() <= q[:, 2]))
                .float()
                .mean()
            ),
            3,
        )
        rank = (torch.tensor(entry["pfn_p_real"]) > 0.5).sum(1)
        summary["pfn_rank_accuracy"] = round(
            float((rank == torch.tensor(entry["true_rank"])).float().mean()), 3
        )
        print(n, json.dumps(summary), flush=True)
    Path(args.out, "eval.json").write_text(json.dumps(results))
    return results


def plot(results: dict, out: Path) -> None:
    """Three panels, sized for a slide: scores, spectrum error, intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sizes = [int(n) for n in results]
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.6))
    lines = {
        "toy CCAPFN": "pfn_heldout1",
        "CCA": "cca0.0_heldout1",
        "ridge CCA (0.1)": "cca0.1_heldout1",
        "ridge CCA (0.5)": "cca0.5_heldout1",
    }
    for label, key in lines.items():
        axes[0].plot(
            sizes, [np.nanmean(results[str(n)][key]) for n in sizes], "o-", label=label
        )
    axes[0].plot(
        sizes,
        [np.mean(results[str(n)]["rho1"]) for n in sizes],
        "k--",
        label="population rho_1 (ceiling)",
    )
    axes[0].set(
        xscale="log",
        xlabel="context rows",
        ylabel="held-out correlation, component 1",
        title="Scores",
    )
    axes[0].set_xticks(sizes, [str(n) for n in sizes])
    axes[0].legend(frameon=False, fontsize=8)
    for label, fn in {
        "toy CCAPFN median": lambda e: np.array(e["pfn_q"])[:, 1],
        "in-sample CCA rho_1 (in-sample)": lambda e: np.array(e["cca0.0_insample1"]),
    }.items():
        axes[1].plot(
            sizes,
            [
                np.mean(np.abs(fn(results[str(n)]) - np.array(results[str(n)]["rho1"])))
                for n in sizes
            ],
            "o-",
            label=label,
        )
    axes[1].set(
        xscale="log",
        xlabel="context rows",
        ylabel="mean absolute error of rho_1",
        title="Spectrum",
    )
    axes[1].set_xticks(sizes, [str(n) for n in sizes])
    axes[1].legend(frameon=False, fontsize=8)
    e = results["64"]
    rho, qs, ins = (
        np.array(e["rho1"]),
        np.array(e["pfn_q"]),
        np.array(e["cca0.0_insample1"]),
    )
    axes[2].errorbar(
        rho,
        qs[:, 1],
        yerr=[qs[:, 1] - qs[:, 0], qs[:, 2] - qs[:, 1]],
        fmt="o",
        ms=3,
        alpha=0.5,
        label="toy CCAPFN, 80% interval",
    )
    axes[2].plot(
        rho, ins, "x", ms=4, alpha=0.6, label="in-sample CCA rho_1 (in-sample)"
    )
    axes[2].plot([0, 1], [0, 1], "k--", lw=1)
    axes[2].set(
        xlabel="population rho_1",
        ylabel="estimate",
        title="64 context rows, 8 + 8 features",
    )
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=150)


def main() -> None:
    """Train, evaluate and plot."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument(
        "--head",
        choices=("linear", "free"),
        default="linear",
        help="score query rows by context-estimated weights, or through the network",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--spectrum-weight", type=float, default=1.0)
    parser.add_argument(
        "--score-warmup",
        type=int,
        default=1000,
        help="steps on the scale-free warm-up loss before the EY loss",
    )
    parser.add_argument(
        "--resume",
        help="checkpoint to continue from, with a fresh optimiser and schedule",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=math.inf,
        help="stop training after this long and go on to evaluation",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--out", default="run")
    args = parser.parse_args()
    model = train(args)
    plot(evaluate(model, args), Path(args.out))


if __name__ == "__main__":
    main()
