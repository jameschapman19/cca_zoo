"""CCA from one regression of a view on the other, solved in closed form."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, ClassVar, Literal

import numpy as np
import scipy.linalg
from numpy.typing import ArrayLike
from sklearn.base import RegressorMixin, clone
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.multioutput import MultiOutputRegressor
from sklearn.utils import get_tags
from sklearn.utils._param_validation import HasMethods, Interval, StrOptions

from cca_zoo._base import BaseModel
from cca_zoo._utils._param_constraints import RANDOM_STATE
from cca_zoo.nonparametric._ace import _default_regressor, _whitener


def _as_target(target: np.ndarray) -> np.ndarray:
    """A single target as a vector, which single-output regressors expect."""
    return target[:, 0] if target.shape[1] == 1 else target


class ConditionalExpectationCCA(BaseModel):
    r"""Nonlinear CCA from the conditional expectation of one view given the other.

    For a linear score $Y w$ of one view, the function of the other view most
    correlated with it is its conditional expectation,
    $E[Y w \mid X] = E[Y \mid X]\, w$. So one regression of every column of
    $Y$ on $X$ gives every component at once: the directions solve the
    generalised eigenproblem

    $$\operatorname{Cov}(\hat Y, Y)\, w = \rho^2 \operatorname{Cov}(Y)\, w,$$

    with $\hat Y$ the cross-fitted predictions, and the scores are
    $\hat Y w$ and $Y w$. This is the leading singular subspace of the
    conditional expectation operator restricted to linear functions of $Y$:
    nonlinear in the smoothed view, linear and interpretable in the other.

    Unlike :class:`ACECCA` there is no alternation, so no convergence to
    track; the components come out uncorrelated and ordered, and a component
    with no shared signal shows a negative cross-fitted correlation. The cost
    is one cross-fitted regression per target column, or one per fold for a
    regressor with native multi-output support such as a random forest.

    Args:
        n_components: Number of latent dimensions. Default is 1.
        center: Whether to centre each view. Default is True.
        regressor: A scikit-learn regressor, cloned for each fit. One without
            multi-output support is fitted per target column. None uses
            :class:`KumoSmoother`, which needs
            ``pip install structured-data-models``.
        smoothed_view: The view entered through the regressor, 0 or 1; the
            other enters linearly. ``"auto"`` fits both and keeps the one with
            the larger total cross-fitted correlation. Default is ``"auto"``.
        shrinkage: Shrinkage of the linear view's correlation matrix towards
            the identity, in [0, 1]. Default is 0.1.
        n_splits: Folds of the cross-fitted predictions. Default is 5.
        min_correlation: Components after the first whose cross-fitted
            correlation is at most this are dropped, with every later one.
            None keeps all ``n_components``. Default is 0.
        random_state: Seed for the folds. Default is 0.

    Attributes:
        smoothed_view_: The view entered through the regressor.
        regressor_: The regressor fitted on all rows, from the smoothed view to
            the standardised columns of the linear one.
        linear_weights_: The linear view's weights, shape
            (n_features, n_components): its scores are its centred features
            times these, less a constant.
        correlations_: Cross-fitted canonical correlation of each kept
            component.
        cross_covariance_: Cross-covariance of the two views' cross-fitted
            scores, shape (n_components, n_components).

    References:
        Breiman, L., & Friedman, J. H. (1985). Estimating optimal
        transformations for multiple regression and correlation. JASA, 80(391).

    Examples:
        >>> import numpy as np
        >>> from sklearn.ensemble import ExtraTreesRegressor
        >>> from cca_zoo.nonparametric import ConditionalExpectationCCA
        >>> rng = np.random.default_rng(0)
        >>> z = rng.standard_normal(200)
        >>> X1 = np.c_[z**2, rng.standard_normal(200)]
        >>> X2 = np.c_[z, rng.standard_normal(200)]
        >>> model = ConditionalExpectationCCA(
        ...     regressor=ExtraTreesRegressor(20)
        ... ).fit([X1, X2])
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseModel._parameter_constraints,
        "regressor": [HasMethods(["fit", "predict"]), None],
        "smoothed_view": [
            StrOptions({"auto"}),
            Interval(Integral, 0, 1, closed="both"),
        ],
        "shrinkage": [Interval(Real, 0, 1, closed="both")],
        "n_splits": [Interval(Integral, 2, None, closed="left")],
        "min_correlation": [Interval(Real, -1, 1, closed="both"), None],
        "random_state": RANDOM_STATE,
    }

    def __init__(
        self,
        n_components: int = 1,
        *,
        center: bool = True,
        regressor: RegressorMixin | None = None,
        smoothed_view: Literal["auto", 0, 1] = "auto",
        shrinkage: float = 0.1,
        n_splits: int = 5,
        min_correlation: float | None = 0.0,
        random_state: int | np.random.RandomState | None = 0,
    ) -> None:
        super().__init__(n_components=n_components, center=center)
        self.regressor = regressor
        self.smoothed_view = smoothed_view
        self.shrinkage = shrinkage
        self.n_splits = n_splits
        self.min_correlation = min_correlation
        self.random_state = random_state

    def fit(self, views: list[ArrayLike], y: None = None) -> ConditionalExpectationCCA:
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
        base = (
            self.regressor
            if self.regressor is not None
            else _default_regressor(type(self).__name__)
        )
        if not get_tags(base).target_tags.multi_output:
            base = MultiOutputRegressor(base)
        candidates = (0, 1) if self.smoothed_view == "auto" else (self.smoothed_view,)
        solutions = [self._solve(base, centred, s) for s in candidates]
        best = max(solutions, key=lambda solution: solution["correlations"].sum())
        self.smoothed_view_: int = best["smoothed_view"]
        self.regressor_ = best["regressor"]
        self._scale, self._directions = best["scale"], best["directions"]
        self._whiteners = best["whiteners"]
        self.linear_weights_ = (
            self._directions / self._scale[:, None]
        ) @ self._whiteners[1 - self.smoothed_view_][1]
        self.correlations_ = best["correlations"]
        self.cross_covariance_ = best["cross_covariance"]
        # The smoothed view's training scores are the cross-fitted ones: a
        # regressor given a training row as context would return its own target.
        self._training = (centred[self.smoothed_view_], best["smoothed_scores"])
        self._fit_maps_and_importances(centred)
        del self._training
        return self

    def _solve(
        self, base: Any, centred: list[np.ndarray], smoothed: int
    ) -> dict[str, Any]:
        """Every component with ``smoothed`` as the view entered nonlinearly."""
        source, linear = centred[smoothed], centred[1 - smoothed]
        n = len(source)
        scale = linear.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        target = linear / scale
        folds = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
        predicted = cross_val_predict(
            clone(base), source, _as_target(target), cv=folds
        ).reshape(n, -1)
        pc, tc = predicted - predicted.mean(axis=0), target - target.mean(axis=0)
        cross = (pc.T @ tc + tc.T @ pc) / (2 * (n - 1))
        cov = tc.T @ tc / (n - 1)
        cov = (1 - self.shrinkage) * cov + self.shrinkage * np.diag(np.diag(cov))
        _, vectors = scipy.linalg.eigh(cross, cov)
        directions = vectors[:, ::-1][:, : self.n_components]
        raw = {smoothed: predicted @ directions, 1 - smoothed: target @ directions}
        whiteners = {i: _whitener(r) for i, r in raw.items()}
        scores = {i: (r - whiteners[i][0]) @ whiteners[i][1] for i, r in raw.items()}
        correlations = np.einsum("ij,ij->j", scores[0], scores[1]) / (n - 1)
        if self.min_correlation is not None:
            weak = np.flatnonzero(correlations[1:] <= self.min_correlation)
            if weak.size:
                kept = 1 + int(weak[0])
                directions = directions[:, :kept]
                raw = {i: r[:, :kept] for i, r in raw.items()}
                whiteners = {i: _whitener(r) for i, r in raw.items()}
                scores = {
                    i: (r - whiteners[i][0]) @ whiteners[i][1] for i, r in raw.items()
                }
        regressor = clone(base).fit(source, _as_target(target))
        # The smoothed view is centred on the fitted regressor's own
        # predictions, so its training scores have mean 0.
        fitted = regressor.predict(source).reshape(n, -1) @ directions
        whiteners[smoothed] = (fitted.mean(axis=0), whiteners[smoothed][1])
        cross_covariance = scores[0].T @ scores[1] / (n - 1)
        return {
            "smoothed_view": smoothed,
            "regressor": regressor,
            "scale": scale,
            "directions": directions,
            "whiteners": whiteners,
            "smoothed_scores": scores[smoothed],
            "cross_covariance": cross_covariance,
            "correlations": np.diag(cross_covariance).copy(),
        }

    def _transform_view(self, view: int, centred: np.ndarray) -> np.ndarray:
        """Whitened scores: the regression's predictions, or a linear projection."""
        if view == self.smoothed_view_:
            training = getattr(self, "_training", None)
            if training is not None and centred is training[0]:
                return training[1]
            raw = self.regressor_.predict(centred).reshape(len(centred), -1)
        else:
            raw = centred / self._scale
        mean, matrix = self._whiteners[view]
        scores: np.ndarray = (raw @ self._directions - mean) @ matrix
        return scores
