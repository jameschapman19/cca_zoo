"""CCA by alternating conditional expectations, with any regressor as the smoother."""

from __future__ import annotations

import importlib.util
from functools import cache
from numbers import Integral, Real
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.utils._param_validation import HasMethods, Interval

from cca_zoo._base import BaseModel
from cca_zoo._utils._convergence import warn_if_not_converged
from cca_zoo._utils._param_constraints import RANDOM_STATE
from cca_zoo.linear import RidgeCCA


class TabDPTSmoother(RegressorMixin, BaseEstimator):
    """TabDPT, the open-weight tabular foundation model, as a scikit-learn regressor.

    Fitting hands the rows to the pretrained transformer as context; prediction
    is one forward pass per ensemble member. Needs ``pip install tabdpt``; the
    Apache-2.0 weights are downloaded from the Hugging Face Hub on first use.

    Args:
        n_ensembles: Forward passes averaged per prediction, each with its own
            preprocessing of the context. Default is 2.
        context_size: Rows used as context; None uses the library default.
        seed: Seed of the ensemble's preprocessing. Default is 0.

    References:
        Ma, J., et al. (2024). TabDPT: Scaling tabular foundation models.
        arXiv:2410.18164.
    """

    def __init__(
        self, n_ensembles: int = 2, context_size: int | None = None, seed: int = 0
    ) -> None:
        self.n_ensembles = n_ensembles
        self.context_size = context_size
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> TabDPTSmoother:
        """Hand ``X`` and ``y`` to the model as its context."""
        from tabdpt import TabDPTRegressor

        self.model_ = TabDPTRegressor(device="cpu", compile=False, verbose=False)
        self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions for ``X`` given the context."""
        predicted: np.ndarray = self.model_.predict(
            X,
            n_ensembles=self.n_ensembles,
            context_size=self.context_size,
            seed=self.seed,
        )
        return predicted


@cache
def _kumo_model(size: str) -> Any:
    """NVIDIA's pretrained Kumo Tabular regressor of ``size``, loaded once."""
    import sdm

    return sdm.models.KumoTabular(task="regression", size=size, device="cpu")


class KumoSmoother(RegressorMixin, BaseEstimator):
    """NVIDIA's Kumo Tabular, an open-weight tabular foundation model, as a regressor.

    Fitting hands the rows to the pretrained transformer as context; prediction
    is the mean of the 999 quantiles it returns. Needs
    ``pip install structured-data-models``; the OpenMDW-1.1 weights are
    downloaded from the Hugging Face Hub on first use.

    Args:
        size: ``"small"``, ``"medium"`` or ``"large"``. Default is ``"small"``.
        num_estimators: Forward passes averaged per prediction, each with its
            own preprocessing of the context. Default is 2.
        seed: Seed of the ensemble's preprocessing. Default is 0.
    """

    def __init__(
        self,
        size: Literal["small", "medium", "large"] = "small",
        num_estimators: int = 2,
        seed: int = 0,
    ) -> None:
        self.size = size
        self.num_estimators = num_estimators
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> KumoSmoother:
        """Hand ``X`` and ``y`` to the model as its context."""
        import torch

        self.context_ = torch.as_tensor(X, dtype=torch.float32)
        self.targets_ = torch.as_tensor(y, dtype=torch.float32)[:, None]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions for ``X`` given the context."""
        import torch

        with torch.no_grad():
            quantiles = _kumo_model(self.size)(
                x_context=self.context_,
                y_context=self.targets_,
                x_query=torch.as_tensor(X, dtype=torch.float32),
                num_estimators=self.num_estimators,
                generator=torch.Generator().manual_seed(self.seed),
            )
        predicted: np.ndarray = quantiles.to_pandas().to_numpy().mean(axis=1)
        return predicted


def _default_regressor(owner: str) -> KumoSmoother:
    """Kumo Tabular (small), which needs the ``structured-data-models`` package."""
    if importlib.util.find_spec("sdm") is None:
        raise ImportError(
            f"{owner}'s default regressor needs structured-data-models: "
            "pip install structured-data-models. Or pass any scikit-learn "
            "regressor as `regressor`."
        )
    return KumoSmoother()


def _orthogonalise(scores: np.ndarray, previous: list[np.ndarray]) -> np.ndarray:
    """``scores`` centred, orthogonal to ``previous`` and at unit variance."""
    out = scores - scores.mean()
    if previous:
        basis = np.column_stack(previous)
        out = out - basis @ np.linalg.lstsq(basis, out, rcond=None)[0]
    return out / max(float(out.std()), 1e-12)


def _whitener(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and matrix giving ``raw`` uncorrelated, unit-variance columns.

    The Cholesky factor keeps the first column's direction and orthogonalises
    each later column to the ones before it, so components stay ordered.
    """
    mean = raw.mean(axis=0)
    cov = np.atleast_2d(np.cov(raw, rowvar=False))
    jitter = 1e-10 * max(float(np.trace(cov)), 1e-12) * np.eye(len(cov))
    chol = np.linalg.cholesky(cov + jitter)
    return mean, np.linalg.inv(chol).T


class ACECCA(BaseModel):
    r"""Nonlinear CCA of two views by alternating conditional expectations.

    Starting from a score of the second view, each iteration regresses it on the
    first view, standardises the out-of-fold predictions as the first view's
    score, regresses that on the second view, and so on. With a linear
    regressor this is the power iteration for CCA; with a flexible one it
    maximises the correlation between $f(X_1)$ and $g(X_2)$ over smooth
    functions (Breiman & Friedman's ACE).

    Each further component's targets are made uncorrelated with the earlier
    components' targets in both views, and the final scores are whitened with
    the covariance of the cross-fitted ones, so a view's scores are
    uncorrelated and ordered. This is second-order orthogonality, as in CCA:
    nonlinear scores that are uncorrelated can still be dependent.

    The regressor is the smoother, so a pretrained tabular foundation model
    such as Kumo Tabular or TabDPT can be used with no fitting beyond handing
    it the training rows as context. Predictions used in the iteration are
    cross-fitted, since in-sample ones would inflate the correlation.

    Args:
        n_components: Number of latent dimensions. Default is 1.
        center: Whether to centre each view. Default is True.
        regressor: A scikit-learn regressor, cloned for each fit. None uses
            :class:`KumoSmoother`, NVIDIA's open-weight small Kumo Tabular
            foundation model on the CPU, which needs
            ``pip install structured-data-models``. :class:`TabDPTSmoother` is
            the Apache-2.0 alternative.
        n_splits: Folds of the cross-fitted predictions. Default is 5.
        max_iter: Maximum alternations per component. Default is 10.
        tol: Stop when the correlation changes by less than this. Default is 1e-3.
        min_correlation: A component after the first whose cross-fitted
            correlation is at most this ends the fit, and it and every later
            one is dropped: a component with no shared signal drifts to a
            negative cross-fitted correlation. None keeps all
            ``n_components``. Default is 0.
        random_state: Seed for the folds. Default is 0.

    Attributes:
        correlations_: Cross-fitted canonical correlation of each kept
            component.
        cross_covariance_: Cross-covariance of the two views' cross-fitted
            scores, shape (n_components, n_components). Both views' scores are
            uncorrelated across components, so off-diagonal entries show how
            far the components are from jointly orthogonal.
        convergence_: One array per component tried, its correlation after each
            alternation, to see whether it settled. Includes the dropped
            component that ended the fit, if any.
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
        "min_correlation": [Interval(Real, -1, 1, closed="both"), None],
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
        min_correlation: float | None = 0.0,
        random_state: int | np.random.RandomState | None = 0,
    ) -> None:
        super().__init__(n_components=n_components, center=center)
        self.regressor = regressor
        self.n_splits = n_splits
        self.max_iter = max_iter
        self.tol = tol
        self.min_correlation = min_correlation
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
        base = (
            self.regressor
            if self.regressor is not None
            else _default_regressor(type(self).__name__)
        )
        X, Y = centred
        # Start from the linear canonical variates, which are unit-free.
        scaled = [v / np.where(v.std(axis=0) > 0, v.std(axis=0), 1.0) for v in (X, Y)]
        start = RidgeCCA(self.n_components, shrinkage=0.1).fit(scaled)
        linear = start.transform(scaled)[1]
        # Targets of earlier components, in both views: every new score is made
        # orthogonal to all of them, so within- and across-view scores of
        # different components are uncorrelated on the training rows.
        previous: list[np.ndarray] = []
        self.regressors_: list[list[Any]] = [[], []]
        raw: list[list[np.ndarray]] = [[], []]
        self.convergence_: list[np.ndarray] = []
        n_iter, converged = 0, True
        for c in range(self.n_components):
            v = _orthogonalise(linear[:, c], previous)
            history: list[float] = []
            for iteration in range(1, self.max_iter + 1):
                from_x = self._smooth(base, X, v)
                u = _orthogonalise(from_x, previous)
                from_y = self._smooth(base, Y, u)
                v = _orthogonalise(from_y, previous)
                history.append(float(u @ v) / (len(u) - 1))
                if iteration > 1 and abs(history[-1] - history[-2]) < self.tol:
                    break
            else:
                converged = False
            n_iter = max(n_iter, iteration)
            self.convergence_.append(np.array(history))
            if (
                c > 0
                and self.min_correlation is not None
                and history[-1] <= self.min_correlation
            ):
                break
            for i, (view, target, cross_fitted) in enumerate(
                ((X, v, from_x), (Y, u, from_y))
            ):
                self.regressors_[i].append(clone(base).fit(view, target))
                raw[i].append(cross_fitted)
            previous += [u, v]
        self.n_iter_: int = n_iter
        warn_if_not_converged(self, converged)
        # Scale and rotation come from the cross-fitted scores; the centre from
        # the fitted regressors' own predictions, so training scores have mean 0.
        cross_fitted = [_whitener(np.column_stack(r)) for r in raw]
        self._whiteners = [
            (np.column_stack([r.predict(v) for r in regs]).mean(axis=0), matrix)
            for v, regs, (_, matrix) in zip(centred, self.regressors_, cross_fitted)
        ]
        scores = [
            (np.column_stack(r) - mean) @ matrix
            for r, (mean, matrix) in zip(raw, cross_fitted)
        ]
        self.cross_covariance_ = scores[0].T @ scores[1] / (len(X) - 1)
        self.correlations_ = np.diag(self.cross_covariance_).copy()
        # The maps back to the views are fitted on the cross-fitted scores: a
        # regressor given a training row as context would return its own target.
        self._training = [
            (view, score) for view, score in zip(centred, scores, strict=True)
        ]
        self._fit_maps_and_importances(centred)
        del self._training
        return self

    def _transform_view(self, view: int, centred: np.ndarray) -> np.ndarray:
        """Each component's regression prediction from one view, whitened."""
        training = getattr(self, "_training", None)
        if training is not None and centred is training[view][0]:
            return training[view][1]
        raw = np.column_stack([r.predict(centred) for r in self.regressors_[view]])
        mean, matrix = self._whiteners[view]
        scores: np.ndarray = (raw - mean) @ matrix
        return scores
