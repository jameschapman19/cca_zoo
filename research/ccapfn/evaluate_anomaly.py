"""Rank rows as anomalies, and see whether the ranking depends on column order.

Real tables, ``--held-out`` held-out rows per task, of which a share ``--rate``
get a contextual anomaly: one random cell takes the value of the same column in
another held-out row. Every column's marginal is unchanged and only the row's
dependence breaks, so only a model of the dependence can find them. Each scorer
gives every held-out row a whole-row log density; anomalies should score low.

A joint (the copula, our heads, TabJoint, the TabPFN copula and kernel
densities) scores each row once. Chained TabPFN v2 multiplies one-column
regressions along a column order, one fit per column per order, and its score
depends on the order. It runs in ``--orders`` random orders per task, each the
same for all rows. TabPFN's own unsupervised extension averages over orders, so
the log of the mean density over the first K orders is scored too (K = 2, 4, 8),
at K times the fits.

Reported per table: the AUROC of each scorer (for the chain, of its first order
and of each K-order ensemble, and the spread over single orders), and between
pairs of single orders the overlap (Jaccard) of the rows flagged as the lowest
``--flag`` share and the Spearman correlation of the scores, both exactly 1 for
a joint; seconds and TabPFN fits per task.

Run: python evaluate_anomaly.py --model kernel=kernel.pt --baseline tabpfn_chain
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path

import copula
import density_baselines
import numpy as np
import pandas as pd
import torch
from evaluate_joint import load
from evaluate_real import LOW, VIEWS, Table, continuous, fetch, tasks
from joint import JointPFN
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from tabjoint import TabJoint

WIDTH, ROWS, HELD_OUT = 4, 256, 256
ENSEMBLES = (2, 4, 8)


def inject(
    queries: torch.Tensor, columns: torch.Tensor, rate: float, g: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows with one cell swapped in from another held-out row, and their labels.

    Returns the corrupted queries (b, m, c) and labels (b, m), True for anomalies.
    """
    queries = queries.clone()
    b, m, _ = queries.shape
    labels = torch.zeros(b, m, dtype=torch.bool)
    for i in range(b):
        slots = columns[i].nonzero()[:, 0].numpy()
        for r in g.choice(m, round(rate * m), replace=False):
            donor = g.choice(np.delete(np.arange(m), r))
            j = g.choice(slots)
            queries[i, r, j] = queries[i, donor, j]
            labels[i, r] = True
    return queries, labels


def chain(
    context: np.ndarray, held: np.ndarray, order: np.ndarray, g: np.random.Generator
) -> np.ndarray:
    """Whole-row log density (m,) of chained TabPFN along ``order``: one fit per column.

    The first column is regressed on a noise feature, as in density_baselines.tabpfn.
    """
    noise = g.standard_normal((len(context) + len(held), 1))
    out = np.zeros(len(held))
    for k, column in enumerate(order):
        x = context[:, order[:k]] if k else noise[: len(context)]
        x_held = held[:, order[:k]] if k else noise[len(context) :]
        out += density_baselines.tabpfn_log_density(
            x, context[:, column], x_held, held[:, column]
        )
    return out


def score_joint(model: JointPFN | TabJoint | None, t: Table) -> torch.Tensor:
    """Whole-row log densities (b, m) from one fitted joint per task."""
    if model is None:
        fitted = copula.fit(t.context, t.observed.any(2), t.columns)
        return fitted.log_prob(t.queries.double())
    return model(t.context, t.observed, t.columns, VIEWS).log_prob(t.queries).double()


def score_scores(fit: Callable, t: Table, g: np.random.Generator) -> torch.Tensor:
    """Whole-row log densities (b, m) from a density on TabPFN's normal scores."""
    out = torch.zeros(t.queries.shape[:2], dtype=torch.float64)
    for i, present in enumerate(t.columns):
        slots = present.nonzero()[:, 0]
        density = fit(
            t.context[i][:, slots].double().numpy(),
            t.queries[i][:, slots].double().numpy(),
            g,
        )
        out[i] = density.log_prob(torch.ones(1, len(slots), dtype=torch.bool))
    return out


def score_chain(t: Table, orders: int, g: np.random.Generator) -> torch.Tensor:
    """Whole-row log densities (orders, b, m) of chained TabPFN, one order each."""
    out = torch.zeros(orders, *t.queries.shape[:2], dtype=torch.float64)
    for i, present in enumerate(t.columns):
        slots = present.nonzero()[:, 0]
        context = t.context[i][:, slots].double().numpy()
        held = t.queries[i][:, slots].double().numpy()
        for o in range(orders):
            order = g.permutation(len(slots))
            out[o, i] = torch.from_numpy(chain(context, held, order, g))
    return out


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean over tasks of the AUROC of low density (b, m) for anomalies."""
    return float(
        np.mean([roc_auc_score(y, -s) for s, y in zip(scores, labels, strict=True)])
    )


def agreement(scores: torch.Tensor, flag: float) -> tuple[float, float]:
    """Mean over pairs of orders and tasks of flagged-set Jaccard and Spearman."""
    k = max(1, round(flag * scores.shape[2]))
    jaccard, spearman = [], []
    for a, b in itertools.combinations(range(len(scores)), 2):
        for s, u in zip(scores[a], scores[b], strict=True):
            low_s, low_u = set(s.argsort()[:k].tolist()), set(u.argsort()[:k].tolist())
            jaccard.append(len(low_s & low_u) / len(low_s | low_u))
            spearman.append(spearmanr(s, u).statistic)
    return float(np.mean(jaccard)), float(np.mean(spearman))


SCORES = {
    "tabpfn_copula": density_baselines.tabpfn_gaussian,
    "tabpfn_kernel": density_baselines.tabpfn_kernels,
}


def evaluate(
    models: dict[str, JointPFN | TabJoint],
    tables: dict[str, np.ndarray],
    baselines: list[str],
    b: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    """AUROC, order agreement, seconds and fits for every scorer on every table."""
    results = {}
    for name, data in tables.items():
        seed = [sum(map(ord, name)), WIDTH, args.rows]
        t = tasks(data, WIDTH, args.rows, b, np.random.default_rng(seed), args.held_out)
        g = np.random.default_rng([*seed, 2])
        queries, labels = inject(t.queries, t.columns, args.rate, g)
        t = Table(t.context, t.observed, queries, t.columns)
        cell = {"auroc": {}, "seconds": {}, "fits": {}, "agreement": {}}

        def timed(label: str, run: Callable[[], torch.Tensor], fits: int) -> None:
            start = time.perf_counter()
            scores = run()
            cell["seconds"][label] = (time.perf_counter() - start) / b
            cell["fits"][label] = fits
            if scores.dim() == 2:
                cell["auroc"][label] = auroc(scores, labels)
                return
            single = [auroc(s, labels) for s in scores]
            cell["auroc"][label] = single[0]
            cell["auroc"][f"{label}_orders"] = single
            for k in ENSEMBLES:
                if k <= len(scores):
                    mean = torch.logsumexp(scores[:k], 0) - np.log(k)
                    cell["auroc"][f"{label}_x{k}"] = auroc(mean, labels)
            jaccard, spearman = agreement(scores, args.flag)
            cell["agreement"][label] = {"jaccard": jaccard, "spearman": spearman}

        columns = int(t.columns[0].sum())
        timed("copula", lambda: score_joint(None, t), 0)
        on = t.to(device)
        for label, model in models.items():
            label_seed = np.random.default_rng([*seed, sum(map(ord, label))])
            torch.manual_seed(int(label_seed.integers(2**31)))
            fits = 2 * columns if isinstance(model, TabJoint) else 0
            timed(label, lambda model=model: score_joint(model, on).cpu(), fits)
        for label in baselines:
            g_label = np.random.default_rng([*seed, sum(map(ord, label))])
            if label in SCORES:
                fit = SCORES[label]
                timed(label, lambda fit=fit: score_scores(fit, t, g_label), columns)
            else:
                timed(
                    label,
                    lambda: score_chain(t, args.orders, g_label),
                    args.orders * columns,
                )
        cell["columns"], cell["anomalies"] = columns, int(labels.sum())
        results[name] = cell
        print(name, json.dumps({k: cell[k] for k in ("auroc", "seconds")}), flush=True)
    return results


def main() -> None:
    """Parse arguments, fetch the suite, evaluate and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", action="append", default=[], help="LABEL=path/joint.pt"
    )
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        choices=(*SCORES, "tabpfn_chain"),
    )
    parser.add_argument("--shard", default="0/1", help="i/n: every nth table from i")
    parser.add_argument("--tables", nargs="*", help="only these tables")
    parser.add_argument("--tasks", type=int, default=4, help="tasks per table")
    parser.add_argument("--rows", type=int, default=ROWS, help="context rows")
    parser.add_argument("--held-out", type=int, default=HELD_OUT)
    parser.add_argument("--rate", type=float, default=0.1, help="share of anomalies")
    parser.add_argument("--flag", type=float, default=0.1, help="share flagged")
    parser.add_argument("--orders", type=int, default=8, help="chain orders")
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument("--out", default="eval_anomaly")
    parser.add_argument("--device", default="cpu", help="where the models run")
    args = parser.parse_args()
    device = torch.device(args.device)
    models = {
        label: load(Path(path)).to(device)
        for label, path in (m.split("=", 1) for m in args.model)
    }
    shard, shards = map(int, args.shard.split("/"))
    found = sorted(fetch(Path(args.cache)).items())[shard::shards]
    tables = {}
    for name, (path, ignored) in found:
        if args.tables and name not in args.tables:
            continue
        data = continuous(pd.read_parquet(path), ignored)
        if data.shape[1] >= 2 * LOW[WIDTH] and len(data) >= args.rows + args.held_out:
            tables[name] = data
    print(f"{len(tables)} tables:", {k: v.shape for k, v in tables.items()}, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        result = evaluate(models, tables, args.baseline, args.tasks, args, device)
    (out / "evaluation.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
