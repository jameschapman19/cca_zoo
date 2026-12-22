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
from sklearn.preprocessing import SplineTransformer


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


class Deflation:
    """Remove from a column what smooth functions of earlier scores explain.

    Without this, the second nonlinear component is usually a function of the
    first (for Gaussian latents, its square) rather than a new association.
    """

    def __init__(self, earlier: np.ndarray) -> None:
        self.spline = (
            SplineTransformer(knots="quantile", extrapolation="linear")
            if earlier.size
            else None
        )
        if self.spline is not None:
            self.basis = self.spline.fit_transform(earlier)

    def fit_apply(self, M: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Deflated training column and the coefficients that did it."""
        if self.spline is None:
            return M, None
        coef = np.linalg.lstsq(self.basis, M, rcond=None)[0]
        return M - self.basis @ coef, coef

    def apply(
        self, M: np.ndarray, earlier: np.ndarray, coef: np.ndarray | None
    ) -> np.ndarray:
        """Deflate a new column with the training coefficients."""
        if self.spline is None:
            return M
        return M - self.spline.transform(earlier) @ coef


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
    """Cross-fitted ACE, one component at a time.

    ``scores_`` are the out-of-fold training scores. ``transform`` predicts
    new rows from each component's final regression targets. Each component
    after the first is deflated against smooth functions of the earlier ones.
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
        views = [(v - v.mean(0)) / v.std(0) for v in views]
        self.train_views_ = views
        self.scores_ = [np.empty((len(v), 0)) for v in views]
        self.components_: list[list[tuple]] = []
        self._in_sample = [np.empty((len(v), 0)) for v in views]
        self.history_: list[float] = []
        rng = np.random.default_rng(self.random_state)
        for c in range(self.n_components):
            self._fit_component(views, c, rng)
            if len(self.components_) == c:
                break
        return self

    def _oof(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        return oof_predict(
            self.regressor,
            X,
            T,
            self.folds,
            self.random_state,
            self.centre_folds,
        )

    def _fit_component(
        self, views: list[np.ndarray], c: int, rng: np.random.Generator
    ) -> None:
        m, n = len(views), len(views[0])
        deflations = [Deflation(s) for s in self.scores_]
        if self.init == "columns":
            start = self._columns_init(views, deflations)
        else:
            if self.init == "ridge":
                start = ridge_init(views, c + 1)[:, c:]
            else:
                start = views[1] @ rng.standard_normal((views[1].shape[1], 1))
            start = whiten(deflations[1].fit_apply(start)[0])[0]
        scores = [start] * m
        fitted: list[tuple] = [()] * m
        previous = -np.inf
        for it in range(self.max_iter):
            for i in range(m):
                if it == 0 and i == 1:
                    others = [scores[0]]
                else:
                    others = [scores[j] for j in range(m) if j != i]
                target = sum(others) / len(others)
                pred, coef = deflations[i].fit_apply(self._oof(views[i], target))
                scores[i], mean, W = whiten(pred)
                fitted[i] = (target, coef, mean, W, deflations[i])
            total = sum(
                (scores[i].T @ scores[j]).item() / (n - 1)
                for i in range(m)
                for j in range(i + 1, m)
            ) / (m * (m - 1) / 2)
            self.history_.append(total)
            previous_total = total
            if abs(total - previous) < self.tol:
                break
            previous = total
        if c and previous_total <= 0:
            return
        # Deflate new rows with coefficients fitted to predictions made as
        # theirs are, with every row as context.
        for i in range(m):
            target, _, mean, W, _ = fitted[i]
            pred = fit_predict(self.regressor, views[i], target, views[i])
            deflation = Deflation(self._in_sample[i])
            pred, coef = deflation.fit_apply(pred)
            fitted[i] = (target, coef, mean, W, deflation)
            self._in_sample[i] = np.hstack([self._in_sample[i], (pred - mean) @ W])
        self.components_.append(fitted)
        self.scores_ = [np.hstack([s, z]) for s, z in zip(self.scores_, scores)]

    def _columns_init(
        self, views: list[np.ndarray], deflations: list[Deflation]
    ) -> np.ndarray:
        """Start from the combination of view 2 that view 1 predicts best.

        View 1 predicts each of view 2's leading principal components out of
        fold; the start is the whitened view-2 side of a ridge CCA between
        those predictions and the components.
        """
        U, s, _ = np.linalg.svd(views[1], full_matrices=False)
        r = min(self.n_start, int((s > 1e-8 * s[0]).sum()))
        T = U[:, :r] * np.sqrt(len(U) - 1)
        P = deflations[0].fit_apply(self._oof(views[0], T))[0]
        T = deflations[1].fit_apply(T)[0]
        Pc = P - P.mean(0)
        C = Pc.T @ T / (len(T) - 1)
        S = Pc.T @ Pc / (len(T) - 1) + 0.1 * np.eye(r)
        _, _, Vt = np.linalg.svd(inv_sqrt(S) @ C)
        return whiten(T @ Vt[:1].T)[0]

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
            scores = np.empty((len(v), 0))
            for fitted in self.components_:
                target, coef, mean, W, deflation = fitted[i]
                pred = fit_predict(self.regressor, self.train_views_[i], target, v)
                pred = deflation.apply(pred, scores, coef)
                scores = np.hstack([scores, (pred - mean) @ W])
            out.append(scores)
        return out


def heldout_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-component Pearson correlation of held-out scores (signed)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))
