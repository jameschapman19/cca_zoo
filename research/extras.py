"""Checks the grid does not cover: several components, three views, CPU cost."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ace import ACE, fit_predict, heldout_corr
from problems import signal, two_signals, warped_gaussian
from sklearn.model_selection import KFold
from tabicl import TabICLRegressor

from cca_zoo.gam import GAMCCA
from cca_zoo.linear import CCA, MCCA
from cca_zoo.tabular import ACECCA

OUT = Path(__file__).parent / "extras.jsonl"


def emit(**row: object) -> None:
    """Append one result."""
    with OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _tfm() -> TabICLRegressor:
    return TabICLRegressor(n_estimators=1, random_state=0, n_jobs=4)


def components() -> None:
    """Two components, where the right answer for each is known."""
    designs = {
        "warped": lambda rng: warped_gaussian(rng, 3000),
        "two nonlinear": lambda rng: two_signals(rng, 3000),
        "one linear": lambda rng: signal(rng, 3000, 10, "linear", 0.8, sparse=False),
        "one additive": lambda rng: signal(
            rng, 3000, 10, "additive", 0.8, sparse=False
        ),
        "one interaction": lambda rng: signal(
            rng, 3000, 10, "interaction", 0.8, sparse=False
        ),
    }
    for name, design in designs.items():
        for seed in range(5):
            views = design(np.random.default_rng(seed))
            train, test = [v[:1000] for v in views], [v[1000:] for v in views]
            fitted = {
                "TFM-ACE": ACE(_tfm(), 2, init="columns", random_state=seed).fit_views(
                    train
                ),
                "GAMCCA": GAMCCA(2).fit(train),
                "CCA": CCA(2).fit(train),
            }
            for method, model in fitted.items():
                corr = heldout_corr(*model.transform(test)).tolist()
                # A component that was not extracted reports nothing: zero.
                corr += [0.0] * (2 - len(corr))
                emit(check="components", design=name, seed=seed, method=method,
                     corr=corr)  # fmt: skip


RHO4 = np.array([0.8, 0.7, 0.6, 0.5])


def four_gaussian(rng: np.random.Generator, n: int) -> tuple[list, np.ndarray]:
    """Four Gaussian pairs under monotone warps, and view 1's latents.

    The maximal correlations are exactly RHO4, and the product of the first two
    pairs correlates at 0.56, more than the fourth.
    """
    u = rng.standard_normal((n, 4))
    v = RHO4 * u + np.sqrt(1 - RHO4**2) * rng.standard_normal((n, 4))
    a = np.column_stack([np.exp(u), rng.standard_normal((n, 4))])
    b = np.column_stack([v**3, rng.standard_normal((n, 4))])
    return [a, b], u


def four_nonlinear(rng: np.random.Generator, n: int) -> tuple[list, np.ndarray]:
    """Four unrelated nonlinear associations of roughly RHO4, and their values."""
    x = rng.uniform(-2, 2, (n, 4))
    h = np.column_stack(
        [x[:, 0] ** 2, np.cos(2 * x[:, 1]), np.sin(1.5 * x[:, 2]), np.abs(x[:, 3])]
    )
    h = (h - h.mean(0)) / h.std(0)
    y = h + np.sqrt(1 / RHO4**2 - 1) * rng.standard_normal((n, 4))
    a = np.column_stack([x, rng.standard_normal((n, 4))])
    b = np.column_stack([y, rng.standard_normal((n, 4))])
    return [a, b], h


def four() -> None:
    """Four components: whether each association comes back, in order."""
    for seed in range(5):
        for name, design in [
            ("gaussian", four_gaussian),
            ("nonlinear", four_nonlinear),
        ]:
            views, truth = design(np.random.default_rng(seed), 3000)
            train, test = [v[:1000] for v in views], [v[1000:] for v in views]
            fitted = {
                "ACECCA": ACECCA(4, random_state=seed).fit(train),
                "GAMCCA": GAMCCA(4).fit(train),
                "CCA": CCA(4).fit(train),
            }
            for method, model in fitted.items():
                first, second = model.transform(test)
                k = first.shape[1]
                corr = heldout_corr(first, second).tolist() + [0.0] * (4 - k)
                # |correlation| of each component (row) with each latent.
                match = np.abs(np.corrcoef(first.T, truth[1000:].T)[:k, k:])
                emit(check="four", design=name, seed=seed, method=method, corr=corr,
                     match=match.tolist())  # fmt: skip


def added(earlier: np.ndarray, new: np.ndarray, target: np.ndarray) -> list[float]:
    """What ``new`` adds to ``earlier`` in predicting ``target``, out of fold.

    Returns the drop in squared error as a share of the target's variance, and
    its z-score over rows.
    """
    errors = []
    for X in (earlier, np.column_stack([earlier, new])):
        pred = np.empty(len(target))
        for train, test in KFold(5, shuffle=True, random_state=0).split(X):
            pred[test] = fit_predict(_tfm(), X[train], target[train, None], X[test])[
                :, 0
            ]
        errors.append((target - pred) ** 2)
    drop = errors[0] - errors[1]
    z = drop.mean() / drop.std(ddof=1) * np.sqrt(len(drop))
    return [float(drop.mean() / target.var()), float(z)]


def rule() -> None:
    """Whether a conditional-gain rule keeps four real components and no fifth.

    Resumes: cases already in the output are skipped.
    """
    rows = [json.loads(line) for line in OUT.read_text().splitlines()]
    done = {(r["design"], r["n"], r["seed"]) for r in rows if r["check"] == "rule"}
    designs = {"gaussian": four_gaussian, "nonlinear": four_nonlinear}
    for n in (300, 1000):
        for seed in range(5):
            for name, design in designs.items():
                if (name, n, seed) in done:
                    continue
                views, truth = design(np.random.default_rng(seed), n + 2000)
                train, test = [v[:n] for v in views], [v[n:] for v in views]
                model = ACECCA(5, random_state=seed).fit(train)
                f, g = model.training_scores_
                gains = []
                for k in range(1, f.shape[1]):
                    earlier = np.column_stack([f[:, :k], g[:, :k]])
                    gains.append(
                        [added(earlier, f[:, k], g[:, k]),
                         added(earlier, g[:, k], f[:, k])]
                    )  # fmt: skip
                first, second = model.transform(test)
                k = first.shape[1]
                match = np.abs(np.corrcoef(first.T, truth[n:].T)[:k, k:])
                emit(check="rule", design=name, n=n, seed=seed, gains=gains,
                     corr=heldout_corr(first, second).tolist(),
                     match=match.tolist())  # fmt: skip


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
    checks = [cost, components, multiview, four, rule]
    for name in sys.argv[1:] or [check.__name__ for check in checks]:
        {check.__name__: check for check in checks}[name]()
