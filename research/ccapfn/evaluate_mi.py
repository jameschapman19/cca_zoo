"""Mutual information between two views, against its exact value.

In the prior's two-view tasks each factor correlates one canonical coordinate
per view at strength r_k, and every other canonical coordinate is independent
noise. Each view then passes through its own invertible maps (linear, monotone
warps, or coupling flows), which leave mutual information unchanged, so

    I(X1; X2) = -1/2 sum_k log(1 - r_k^2)

exactly, for linear, monotone and flow tasks alike. Every estimator sees the
task's context rows; the density-based ones are then averaged over ``--held-out``
fresh rows of the same task, the standard cross-fitted plug-in.

- A joint (the copula, our heads, TabJoint, the TabPFN copula and kernel
  densities): the mean of log p(x1, x2) - log p(x1) - log p(x2), every term
  from the one fitted joint, so symmetric by construction.
- Chained TabPFN v2: the mean of log p(x2 | x1) - log p(x2), each a chain of
  one-column regressions over view 2 (with and without view 1 as features), and
  the same with the views swapped. Both directions estimate the same number;
  their difference is the chain's inconsistency. 2 (w1 + w2) fits per task.
- Classical, from the context alone: the Gaussian MI of the sample canonical
  correlations on raw values (linear CCA) and on normal scores of ranks
  (nonparanormal), and the KSG nearest-neighbour estimator with k = 3.

Reports the truth and every estimate per task, the bias and mean absolute
error per kind and context size, the chain's asymmetry, and seconds per task.

Run: python evaluate_mi.py --model kernel=kernel.pt --baseline tabpfn_chain
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import copula
import density_baselines
import numpy as np
import torch
from evaluate_joint import load
from joint import JointPFN
from prior import KINDS, Tasks, sample
from scipy.spatial import cKDTree
from scipy.special import digamma, ndtri
from scipy.stats import rankdata
from tabjoint import TabJoint

VIEWS, WIDTH, ROWS, HELD_OUT = 2, 4, (32, 64, 128, 256), 256


def truth(t: Tasks) -> torch.Tensor:
    """Exact I(X1; X2) per task (b,): the strengths are the canonical correlations."""
    return -0.5 * torch.log1p(-(t.strength.double() ** 2)).sum(1)


def view_masks(columns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each view's existing columns (b, 1, c)."""
    first = torch.zeros_like(columns)
    first[:, :WIDTH] = True
    return (columns & first)[:, None], (columns & ~first)[:, None]


def plug_in(
    log_prob: Callable, columns: torch.Tensor, queries: torch.Tensor
) -> torch.Tensor:
    """Mean over rows of log p(x1, x2) - log p(x1) - log p(x2), per task (b,)."""
    one, two = view_masks(columns)
    both = log_prob(queries, None) - log_prob(queries, one) - log_prob(queries, two)
    return both.double().mean(1)


def score_joint(model: JointPFN | TabJoint | None, t: Tasks) -> torch.Tensor:
    """A fitted joint's plug-in MI per task (b,)."""
    if model is None:
        fitted = copula.fit(t.context, t.observed.any(2), t.columns)
        return plug_in(fitted.log_prob, t.columns, t.queries.double())
    fitted = model(t.context, t.observed, t.columns, VIEWS)
    return plug_in(fitted.log_prob, t.columns, t.queries)


def score_scores(fit: Callable, t: Tasks, g: np.random.Generator) -> torch.Tensor:
    """Plug-in MI per task (b,) of a density on TabPFN's normal scores."""
    out = torch.zeros(len(t.columns), dtype=torch.float64)
    for i, present in enumerate(t.columns):
        slots = present.nonzero()[:, 0]
        first = int((slots < WIDTH).sum())
        density = fit(
            t.context[i][:, slots].double().numpy(),
            t.queries[i][:, slots].double().numpy(),
            g,
        )
        one = torch.zeros(1, len(slots), dtype=torch.bool)
        one[:, :first] = True
        out[i] = (
            density.log_prob(torch.ones_like(one))
            - density.log_prob(one)
            - density.log_prob(~one)
        ).mean()
    return out


def conditional_chain(
    context: np.ndarray,
    held: np.ndarray,
    given: np.ndarray,
    target: np.ndarray,
    g: np.random.Generator,
) -> np.ndarray:
    """Log p(x_target | x_given) per row (m,), chained over ``target`` in order.

    With nothing given, the first target column is regressed on a noise feature.
    """
    noise = g.standard_normal((len(context) + len(held), 1))
    out = np.zeros(len(held))
    for k, column in enumerate(target):
        features = np.r_[given, target[:k]].astype(int)
        x = context[:, features] if len(features) else noise[: len(context)]
        x_held = held[:, features] if len(features) else noise[len(context) :]
        out += density_baselines.tabpfn_log_density(
            x, context[:, column], x_held, held[:, column]
        )
    return out


def score_chain(t: Tasks, g: np.random.Generator) -> torch.Tensor:
    """Chained TabPFN's plug-in MI per task in both directions (2, b)."""
    out = torch.zeros(2, len(t.columns), dtype=torch.float64)
    for i, present in enumerate(t.columns):
        slots = present.nonzero()[:, 0].numpy()
        first = int((slots < WIDTH).sum())
        context = t.context[i][:, slots].double().numpy()
        held = t.queries[i][:, slots].double().numpy()
        one, two = np.arange(first), np.arange(first, len(slots))
        for d, (x, y) in enumerate(((one, two), (two, one))):
            order = g.permutation(y)
            given = conditional_chain(context, held, x, order, g)
            alone = conditional_chain(context, held, np.array([], int), order, g)
            out[d, i] = float((given - alone).mean())
    return out


def gaussian_mi(x: np.ndarray, y: np.ndarray) -> float:
    """Gaussian MI of the sample canonical correlations of (x, y)."""
    p = x.shape[1]
    covariance = np.cov(np.c_[x, y], rowvar=False)
    whiten = [np.linalg.cholesky(covariance[s, s]) for s in (np.s_[:p], np.s_[p:])]
    cross = np.linalg.solve(whiten[0], covariance[:p, p:])
    cross = np.linalg.solve(whiten[1], cross.T).T
    rho = np.linalg.svd(cross, compute_uv=False).clip(0, 1 - 1e-9)
    return float(-0.5 * np.log1p(-(rho**2)).sum())


def ksg(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Kraskov-Stoegbauer-Grassberger MI estimate (algorithm 1), max-norm."""
    x, y = ((v - v.mean(0)) / v.std(0) for v in (x, y))
    n = len(x)
    joint = np.c_[x, y]
    eps = cKDTree(joint).query(joint, k + 1, p=np.inf)[0][:, -1]
    counts = [
        np.array(
            [
                len(tree.query_ball_point(v, e - 1e-12, p=np.inf)) - 1
                for v, e in zip(values, eps, strict=True)
            ]
        )
        for tree, values in ((cKDTree(x), x), (cKDTree(y), y))
    ]
    return float(
        digamma(k)
        + digamma(n)
        - np.mean(digamma(counts[0] + 1) + digamma(counts[1] + 1))
    )


def classical(t: Tasks) -> dict[str, torch.Tensor]:
    """Linear CCA, nonparanormal and KSG estimates per task (b,), context only."""
    out = {"linear_cca": [], "nonparanormal": [], "ksg": []}
    for i, present in enumerate(t.columns):
        slots = present.nonzero()[:, 0].numpy()
        first = int((slots < WIDTH).sum())
        data = t.context[i][:, slots].double().numpy()
        scores = ndtri(rankdata(data, axis=0) / (len(data) + 1))
        out["linear_cca"].append(gaussian_mi(data[:, :first], data[:, first:]))
        out["nonparanormal"].append(gaussian_mi(scores[:, :first], scores[:, first:]))
        out["ksg"].append(ksg(data[:, :first], data[:, first:]))
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in out.items()}


SCORES = {
    "tabpfn_copula": density_baselines.tabpfn_gaussian,
    "tabpfn_kernel": density_baselines.tabpfn_kernels,
}


def evaluate(
    models: dict[str, JointPFN | TabJoint],
    baselines: list[str],
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    """Every estimate against the truth, per kind and context size."""
    results = {}
    for kind, rows in itertools.product(args.kinds, args.rows):
        seed = [sum(map(ord, kind)), rows]
        g = torch.Generator().manual_seed(
            int(np.random.default_rng(seed).integers(2**31))
        )
        t = sample(
            args.tasks, rows, WIDTH, VIEWS, args.held_out, g, exact=True,
            kind=KINDS[kind], missing=False,
        )  # fmt: skip
        t = replace(t, queries=t.queries[:, : args.held_out])
        found, seconds = {}, {}

        def timed(label: str, run: Callable[[], torch.Tensor | dict]) -> None:
            start = time.perf_counter()
            value = run()
            seconds[label] = (time.perf_counter() - start) / args.tasks
            if isinstance(value, dict):
                found.update(value)
            elif value.dim() == 2:
                found[f"{label}_12"], found[f"{label}_21"] = value
            else:
                found[label] = value

        timed("copula", lambda: score_joint(None, t))
        timed("classical", lambda: classical(t))
        on = t.to(device)
        for label, model in models.items():
            label_seed = np.random.default_rng([*seed, sum(map(ord, label))])
            torch.manual_seed(int(label_seed.integers(2**31)))
            timed(label, lambda model=model: score_joint(model, on).cpu())
        for label in baselines:
            g_label = np.random.default_rng([*seed, sum(map(ord, label))])
            if label in SCORES:
                fit = SCORES[label]
                timed(label, lambda fit=fit: score_scores(fit, t, g_label))
            else:
                timed(label, lambda: score_chain(t, g_label))
        exact = truth(t)
        cell = {
            "truth": float(exact.mean()),
            "bias": {k: float((v - exact).mean()) for k, v in found.items()},
            "error": {k: float((v - exact).abs().mean()) for k, v in found.items()},
            "seconds": seconds,
            "tasks": {
                "truth": [round(float(x), 5) for x in exact],
                **{k: [round(float(x), 5) for x in v] for k, v in found.items()},
            },
        }
        results[f"{kind}/{rows}"] = cell
        print(f"{kind}/{rows}", json.dumps({k: cell[k] for k in ("truth", "error")}))
    return results


def main() -> None:
    """Parse arguments, evaluate and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", action="append", default=[], help="LABEL=path/joint.pt"
    )
    parser.add_argument(
        "--baseline", action="append", default=[], choices=(*SCORES, "tabpfn_chain")
    )
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    parser.add_argument("--rows", type=int, nargs="+", default=ROWS)
    parser.add_argument("--tasks", type=int, default=16, help="tasks per cell")
    parser.add_argument("--held-out", type=int, default=HELD_OUT)
    parser.add_argument("--out", default="eval_mi")
    parser.add_argument("--device", default="cpu", help="where the models run")
    args = parser.parse_args()
    device = torch.device(args.device)
    models = {
        label: load(Path(path)).to(device)
        for label, path in (m.split("=", 1) for m in args.model)
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        result = evaluate(models, args.baseline, args, device)
    (out / "evaluation.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
