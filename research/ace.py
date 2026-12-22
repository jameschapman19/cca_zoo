"""Prototype: cross-fitted alternating conditional expectations (ACE) for CCA.

The population nonlinear CCA solution is the top singular functions of the
conditional expectation operator. ACE finds them by alternately regressing one
view's scores on the other view and whitening; here the regression is any
sklearn regressor, and every training score is an out-of-fold prediction.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import RegressorMixin, clone
from sklearn.model_selection import KFold


def inv_sqrt(S: np.ndarray) -> np.ndarray:
    """Inverse square root of a symmetric positive semi-definite matrix."""
    lam, U = np.linalg.eigh(S)
    return (U / np.sqrt(np.maximum(lam, 1e-12))) @ U.T


def whiten(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(Z, mean, W)`` with ``Z = (M - mean) @ W`` of identity covariance."""
    mean = M.mean(axis=0)
    Mc = M - mean
    W = inv_sqrt(Mc.T @ Mc / (len(M) - 1))
    return Mc @ W, mean, W


def fit_predict(
    regressor: RegressorMixin, X: np.ndarray, T: np.ndarray, Xq: np.ndarray
) -> np.ndarray:
    """Predictions at ``Xq`` of one clone of ``regressor`` per column of ``T``."""
    return np.column_stack([clone(regressor).fit(X, t).predict(Xq) for t in T.T])


def oof_predict(
    regressor: RegressorMixin,
    X: np.ndarray,
    T: np.ndarray,
    folds: int,
    seed: int,
    centre_folds: bool,
) -> np.ndarray:
    """Out-of-fold predictions of ``T`` from ``X``; in-sample if ``folds == 1``."""
    if folds == 1:
        return fit_predict(regressor, X, T, X)
    out = np.empty_like(T)
    for train, test in KFold(folds, shuffle=True, random_state=seed).split(X):
        out[test] = fit_predict(regressor, X[train], T[train], X[test])
        if centre_folds:
            out[test] -= out[test].mean(axis=0)
    return out


def ridge_init(views: list[np.ndarray], k: int, shrinkage: float = 0.5) -> np.ndarray:
    """Scores of the second view's top ridge-CCA directions, to start from."""
    roots = []
    for view in views[:2]:
        U, s, _ = np.linalg.svd(view - view.mean(axis=0), full_matrices=False)
        var = s**2 / (len(view) - 1)
        d = (1 - shrinkage) * var + shrinkage * var.mean()
        roots.append(U * (s / np.sqrt(d)))
    U1, U2 = roots
    _, _, Vt = np.linalg.svd(U1.T @ U2)
    return whiten(U2 @ Vt[:k].T)[0]


class ACE:
    """Cross-fitted ACE.

    ``scores_`` are the out-of-fold training scores. ``transform`` predicts
    new rows from each view's final regression targets.
    """

    def __init__(
        self,
        regressor: RegressorMixin,
        n_components: int = 1,
        folds: int = 5,
        max_iter: int = 10,
        tol: float = 1e-3,
        init: str = "ridge",
        random_state: int = 0,
        centre_folds: bool = True,
        n_start: int = 10,
    ) -> None:
        self.regressor = regressor
        self.n_components = n_components
        self.folds = folds
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state
        self.centre_folds = centre_folds
        self.n_start = n_start

    def fit(self, views: list[np.ndarray]) -> ACE:
        """Fit to views that are already standardised."""
        k, m, n = self.n_components, len(views), len(views[0])
        rng = np.random.default_rng(self.random_state)
        views = [(v - v.mean(0)) / v.std(0) for v in views]
        if self.init == "columns":
            start = self._columns_init(views)
        elif self.init == "ridge":
            start = ridge_init(views, k)
        else:
            start = whiten(views[1] @ rng.standard_normal((views[1].shape[1], k)))[0]
        scores = [start] * m
        self.history_: list[float] = []
        self.targets_: list[np.ndarray] = [start] * m
        self.maps_: list[tuple[np.ndarray, np.ndarray]] = [None] * m  # type: ignore[list-item]
        previous = -np.inf
        for it in range(self.max_iter):
            for i in range(m):
                if it == 0 and i == 1:
                    others = [scores[0]]
                else:
                    others = [scores[j] for j in range(m) if j != i]
                target = sum(others) / len(others)
                pred = oof_predict(
                    self.regressor,
                    views[i],
                    target,
                    self.folds,
                    self.random_state,
                    self.centre_folds,
                )
                scores[i], mean, W = whiten(pred)
                self.targets_[i], self.maps_[i] = target, (mean, W)
            total = sum(
                np.trace(scores[i].T @ scores[j]) / (n - 1)
                for i in range(m)
                for j in range(i + 1, m)
            ) / (m * (m - 1) / 2)
            self.history_.append(float(total))
            if abs(total - previous) < self.tol:
                break
            previous = total
        # Order the components by their cross-fitted correlation.
        C = sum(
            scores[i].T @ scores[j] + scores[j].T @ scores[i]
            for i in range(m)
            for j in range(i + 1, m)
        )
        _, V = np.linalg.eigh(C)
        if m == 2:
            U, _, Vt = np.linalg.svd(scores[0].T @ scores[1])
            self.rotations_ = [U, Vt.T]
        else:
            self.rotations_ = [V[:, ::-1]] * m
        self.scores_ = [s @ R for s, R in zip(scores, self.rotations_)]
        self.train_views_ = views
        return self

    def _columns_init(self, views: list[np.ndarray]) -> np.ndarray:
        """Start from the combination of view 2 that view 1 predicts best.

        View 1 predicts each of view 2's leading principal components out of
        fold; the start is the whitened view-2 side of a ridge CCA between
        those predictions and the components.
        """
        k = self.n_components
        U, s, _ = np.linalg.svd(views[1], full_matrices=False)
        r = max(k, min(self.n_start, int((s > 1e-8 * s[0]).sum())))
        T = U[:, :r] * np.sqrt(len(U) - 1)
        P = oof_predict(
            self.regressor,
            views[0],
            T,
            self.folds,
            self.random_state,
            self.centre_folds,
        )
        Pc = P - P.mean(0)
        C = Pc.T @ T / (len(T) - 1)
        S = Pc.T @ Pc / (len(T) - 1) + 0.1 * np.eye(r)
        _, _, Vt = np.linalg.svd(inv_sqrt(S) @ C)
        return whiten(T @ Vt[:k].T)[0]

    def _standardise(self, views: list[np.ndarray]) -> list[np.ndarray]:
        return [(v - mu) / sd for v, (mu, sd) in zip(views, self.moments_)]

    def fit_views(self, views: list[np.ndarray]) -> ACE:
        """Standardise the views and fit."""
        self.moments_ = [(v.mean(0), v.std(0)) for v in views]
        return self.fit(views)

    def transform(self, views: list[np.ndarray]) -> list[np.ndarray]:
        """Scores of new rows."""
        out = []
        for i, v in enumerate(self._standardise(views)):
            pred = fit_predict(
                self.regressor, self.train_views_[i], self.targets_[i], v
            )
            mean, W = self.maps_[i]
            out.append((pred - mean) @ W @ self.rotations_[i])
        return out


def heldout_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-component Pearson correlation of held-out scores (signed)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))
