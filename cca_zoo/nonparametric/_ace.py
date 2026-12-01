"""CCA by alternating conditional expectations, with any regressor as the smoother."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import RegressorMixin, clone
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.utils._param_validation import HasMethods, Interval

from cca_zoo._base import BaseModel
from cca_zoo._utils._convergence import warn_if_not_converged
from cca_zoo._utils._param_constraints import RANDOM_STATE
from cca_zoo.linear import RidgeCCA


def _default_regressor() -> Any:
    """TabPFN's regressor, which needs the ``tabpfn`` package and its licence token."""
    try:
        from tabpfn import TabPFNRegressor
    except ImportError as error:
        raise ImportError(
            "ACECCA's default regressor needs tabpfn: pip install tabpfn. "
            "Or pass any scikit-learn regressor as `regressor`."
        ) from error
    return TabPFNRegressor(device="cpu", n_estimators=1)


def _standardise(
    scores: np.ndarray, previous: list[np.ndarray]
) -> tuple[np.ndarray, float, float]:
    """``scores`` orthogonalised to ``previous``, then centred and unit-variance.

    Returns the standardised scores and the mean and standard deviation of the
    orthogonalised ones, which :meth:`ACECCA.transform` applies to new data.
    """
    out = scores - scores.mean()
    for p in previous:
        out = out - p * (p @ out) / (p @ p)
    mean, std = float(out.mean()), float(out.std())
    return (out - mean) / std, mean, std


class ACECCA(BaseModel):
    r"""Nonlinear CCA of two views by alternating conditional expectations.

    Starting from a score of the second view, each iteration regresses it on the
    first view, standardises the out-of-fold predictions as the first view's
    score, regresses that on the second view, and so on. With a linear
    regressor this is the power iteration for CCA; with a flexible one it
    maximises the correlation between $f(X_1)$ and $g(X_2)$ over smooth
    functions (Breiman & Friedman's ACE). Each further component is
    orthogonal to the earlier ones in the training scores.

    The regressor is the smoother, so a pretrained tabular foundation model
    such as TabPFN can be used with no fitting beyond handing it the training
    rows as context. Predictions used in the iteration are cross-fitted, since
    in-sample ones would inflate the correlation.

    Args:
        n_components: Number of latent dimensions. Default is 1.
        center: Whether to centre each view. Default is True.
        regressor: A scikit-learn regressor, cloned for each fit. None uses
            ``tabpfn.TabPFNRegressor`` on the CPU, which needs the ``tabpfn``
            package and a licence token (``TABPFN_TOKEN``).
        n_splits: Folds of the cross-fitted predictions. Default is 5.
        max_iter: Maximum alternations per component. Default is 10.
        tol: Stop when the correlation changes by less than this. Default is 1e-3.
        random_state: Seed for the folds. Default is 0.

    Attributes:
        correlations_: Cross-fitted canonical correlation of each component.
        n_iter_: Most alternations used by any component.

    References:
        Breiman, L., & Friedman, J. H. (1985). Estimating optimal
        transformations for multiple regression and correlation. JASA, 80(391).

    Examples:
        >>> import numpy as np
        >>> from sklearn.ensemble import ExtraTreesRegressor
        >>> from cca_zoo.nonparametric import ACECCA
        >>> rng = np.random.default_rng(0)
        >>> z = rng.standard_normal(200)
        >>> X1 = np.c_[z**2, rng.standard_normal(200)]
        >>> X2 = np.c_[np.sin(z), rng.standard_normal(200)]
        >>> model = ACECCA(regressor=ExtraTreesRegressor(20)).fit([X1, X2])
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseModel._parameter_constraints,
        "regressor": [HasMethods(["fit", "predict"]), None],
        "n_splits": [Interval(Integral, 2, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "random_state": RANDOM_STATE,
    }
    _components_bounded_by_features: ClassVar[bool] = False

    def __init__(
        self,
        n_components: int = 1,
        *,
        center: bool = True,
        regressor: RegressorMixin | None = None,
        n_splits: int = 5,
        max_iter: int = 10,
        tol: float = 1e-3,
        random_state: int | np.random.RandomState | None = 0,
    ) -> None:
        super().__init__(n_components=n_components, center=center)
        self.regressor = regressor
        self.n_splits = n_splits
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _smooth(self, base: Any, X: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Out-of-fold predictions of ``target`` from ``X``."""
        folds = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
        predicted: np.ndarray = cross_val_predict(clone(base), X, target, cv=folds)
        return predicted

    def fit(self, views: list[ArrayLike], y: None = None) -> ACECCA:
        """Fit the model.

        Args:
            views: Arrays of shape (n_samples, n_features_i), one per view.
            y: Ignored.

        Returns:
            self.

        Raises:
            ValueError: If there are not exactly two views, or there are fewer
                samples than ``n_splits``.
        """
        centred = self._setup_fit(views)
        if self.n_views_ != 2:
            raise ValueError(
                f"{type(self).__name__} requires exactly 2 views, got "
                f"{self.n_views_}. Use MCCA for more than 2 views."
            )
        if self.n_samples_ < self.n_splits:
            raise ValueError(
                f"n_splits={self.n_splits} must be at most the number of "
                f"samples, {self.n_samples_}."
            )
        base = self.regressor if self.regressor is not None else _default_regressor()
        X, Y = centred
        # Start from the linear canonical variates, which are unit-free.
        scaled = [v / np.where(v.std(axis=0) > 0, v.std(axis=0), 1.0) for v in (X, Y)]
        start = RidgeCCA(self.n_components, shrinkage=0.1).fit(scaled)
        linear = start.transform(scaled)[1]
        scores: list[list[np.ndarray]] = [[], []]
        self.regressors_: list[list[Any]] = [[], []]
        self._standardisers: list[list[tuple[float, float]]] = [[], []]
        self.correlations_ = np.zeros(self.n_components)
        n_iter, converged = 0, True
        for c in range(self.n_components):
            v, _, _ = _standardise(linear[:, c], scores[1])
            previous = -np.inf
            for iteration in range(1, self.max_iter + 1):
                u, mu, su = _standardise(self._smooth(base, X, v), scores[0])
                v, mv, sv = _standardise(self._smooth(base, Y, u), scores[1])
                correlation = float(u @ v) / (len(u) - 1)
                if abs(correlation - previous) < self.tol:
                    break
                previous = correlation
            else:
                converged = False
            n_iter = max(n_iter, iteration)
            self.correlations_[c] = correlation
            for i, (view, target, moments) in enumerate(
                ((X, v, (mu, su)), (Y, u, (mv, sv)))
            ):
                self.regressors_[i].append(clone(base).fit(view, target))
                self._standardisers[i].append(moments)
                scores[i].append(target)
        self.n_iter_: int = n_iter
        warn_if_not_converged(self, converged)
        self._fit_maps_and_importances(centred)
        return self

    def _transform_view(self, view: int, centred: np.ndarray) -> np.ndarray:
        """Each component's standardised regression prediction from one view."""
        out = np.empty((len(centred), len(self.regressors_[view])))
        for c, reg in enumerate(self.regressors_[view]):
            mean, std = self._standardisers[view][c]
            out[:, c] = (reg.predict(centred) - mean) / std
        return out
