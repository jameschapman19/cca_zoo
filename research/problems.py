"""Synthetic problems with a known maximal correlation."""

from __future__ import annotations

import numpy as np


def _pair(
    rng: np.random.Generator, n: int, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    u = rng.standard_normal(n)
    return u, rho * u + np.sqrt(1 - rho**2) * rng.standard_normal(n)


def _additive(X: np.ndarray) -> np.ndarray:
    a, b, c = X[:, 0], X[:, 1], X[:, 2]
    return (
        (a**2 - 1) / np.sqrt(2)
        + np.sin(2 * b) / np.sqrt((1 - np.exp(-8)) / 2)
        + (np.abs(c) - np.sqrt(2 / np.pi)) / np.sqrt(1 - 2 / np.pi)
    ) / np.sqrt(3)


def signal(
    rng: np.random.Generator, n: int, p: int, kind: str, rho: float, sparse: bool = True
) -> list[np.ndarray]:
    """Two views whose maximal correlation is exactly ``rho`` (0 gives the null).

    View 1 has ``p`` independent N(0, 1) features and a function ``s`` of the
    first few that is exactly or nearly N(0, 1). View 2 holds ``v``, jointly
    Gaussian with ``s`` with correlation ``rho``, among ``min(p, 10)`` features.

    Args:
        rng: Random generator.
        n: Rows.
        p: Features of view 1.
        rho: The maximal correlation.
        kind: ``linear`` (s is a sum of 5 features), ``additive`` (a sum of
            three univariate nonlinear terms) or ``interaction``
            (``x0 * sign(x1)``, exactly N(0, 1), no main effect).
        sparse: Whether ``v`` is one feature of view 2, else rotated into all.
    """
    X = rng.standard_normal((n, p))
    if kind == "linear":
        s = X[:, :5].sum(axis=1) / np.sqrt(5)
    elif kind == "additive":
        s = _additive(X)
    else:
        s = X[:, 0] * np.sign(X[:, 1])
    Y = rng.standard_normal((n, min(p, 10)))
    Y[:, 0] = rho * s + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    if not sparse:
        Y = Y @ np.linalg.qr(rng.standard_normal((Y.shape[1], Y.shape[1])))[0]
    return [X, Y]


def warped_gaussian(
    rng: np.random.Generator, n: int, rhos: tuple[float, ...] = (0.9, 0.5)
) -> list[np.ndarray]:
    """Gaussian views under an invertible nonlinear transform of each view.

    Canonical variables with correlations ``rhos`` are hidden by shearing them
    with functions of nuisance coordinates and rotating; the maximal
    correlations are unchanged.
    """
    pairs = [_pair(rng, n, r) for r in rhos]
    views = []
    for side in (0, 1):
        u = np.column_stack([p[side] for p in pairs])
        a = rng.standard_normal((n, 2))
        sheared = (
            u
            + 1.5
            * np.column_stack([np.sin(2 * a[:, 0]), a[:, 0] * a[:, 1]])[:, : len(rhos)]
        )
        views.append(np.column_stack([sheared, a, rng.standard_normal((n, 2))]))
    return views


def two_signals(
    rng: np.random.Generator, n: int, rhos: tuple[float, float] = (0.8, 0.6)
) -> list[np.ndarray]:
    """Two unrelated nonlinear associations: an additive and an interaction one."""
    X = rng.standard_normal((n, 10))
    signals = (_additive(X), X[:, 3] * np.sign(X[:, 4]))
    Y = rng.standard_normal((n, 10))
    for j, (s, rho) in enumerate(zip(signals, rhos)):
        Y[:, j] = rho * s + np.sqrt(1 - rho**2) * Y[:, j]
    return [X, Y @ np.linalg.qr(rng.standard_normal((10, 10)))[0]]
