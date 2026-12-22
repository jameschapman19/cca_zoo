"""Checks the grid does not cover: several components, three views, CPU cost."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ace import ACE, fit_predict, heldout_corr
from problems import signal, warped_gaussian
from tabicl import TabICLRegressor

from cca_zoo.gam import GAMCCA
from cca_zoo.linear import MCCA

OUT = Path(__file__).parent / "extras.jsonl"


def emit(**row: object) -> None:
    """Append one result."""
    with OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _tfm() -> TabICLRegressor:
    return TabICLRegressor(n_estimators=1, random_state=0, n_jobs=4)


def components() -> None:
    """Gaussian correlations (0.9, 0.5): the second nonlinear one is 0.81."""
    for seed in range(5):
        views = warped_gaussian(np.random.default_rng(seed), 3000)
        train, test = [v[:1000] for v in views], [v[1000:] for v in views]
        model = ACE(_tfm(), 2, init="columns", random_state=seed).fit_views(train)
        corr = heldout_corr(*model.transform(test))
        emit(check="components", seed=seed, corr=corr.tolist())


def three_views(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Three views of one variable, hidden additively, as an interaction, or not."""
    z = rng.standard_normal(n)
    noise = lambda: 0.5 * rng.standard_normal(n)  # noqa: E731
    a, b, c = (rng.standard_normal((n, 2)) for _ in range(3))
    first = np.column_stack([z + noise() + 1.5 * np.sin(2 * a[:, 0]), a])
    second = np.column_stack([(z + noise()) * np.sign(b[:, 1]), b])
    third = np.column_stack([z + noise(), c])
    return [first, second, third]


def multiview() -> None:
    """Mean pairwise held-out correlation; the ceiling is 0.8."""
    for seed in range(10):
        views = three_views(2300, np.random.default_rng(seed))
        train, test = [v[:300] for v in views], [v[300:] for v in views]
        fitted = {
            "TFM-ACE": ACE(_tfm(), init="columns", random_state=seed).fit_views(train),
            "MCCA": MCCA().fit(train),
            "GAMCCA": GAMCCA().fit(train),
        }
        for name, model in fitted.items():
            scores = model.transform(test)
            pairs = [(0, 1), (0, 2), (1, 2)]
            corr = np.mean([heldout_corr(scores[i], scores[j]) for i, j in pairs])
            emit(check="multiview", seed=seed, method=name, corr=float(corr))


def cost() -> None:
    """TFM-ACE on four CPU cores, and two ways to permute features."""
    for n in (100, 300, 1000, 3000):
        X, Y = signal(np.random.default_rng(0), n + 2000, 10, "linear", 0.6)
        start = time.perf_counter()
        model = ACE(_tfm(), init="columns").fit_views([X[:n], Y[:n]])
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        model.transform([X[n:], Y[n:]])
        emit(check="cost", n=n, fit_s=fit_s, transform_s=time.perf_counter() - start)
    for p in (10, 100):
        rng = np.random.default_rng(0)
        X, t = rng.standard_normal((300, p)), rng.standard_normal((300, 1))
        rows = X[:100]
        start = time.perf_counter()
        for j in range(p):
            fit_predict(_tfm(), X, t, rows)
        separate = time.perf_counter() - start
        start = time.perf_counter()
        fit_predict(_tfm(), X, t, np.tile(rows, (p, 1)))
        emit(check="importance", p=p, separate_s=separate,
             batched_s=time.perf_counter() - start)  # fmt: skip


if __name__ == "__main__":
    torch.set_num_threads(4)
    for name in sys.argv[1:] or ["cost", "components", "multiview"]:
        {"cost": cost, "components": components, "multiview": multiview}[name]()
