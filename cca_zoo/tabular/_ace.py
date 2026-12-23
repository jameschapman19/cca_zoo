"""Alternating conditional expectations with any regressor, by default TabICL."""

from __future__ import annotations

import importlib.util
import math
import warnings
from collections.abc import Iterator
from numbers import Real
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import HasMethods, Interval

from cca_zoo._base import _PERMUTATION_SAMPLES, BaseModel
from cca_zoo._utils._param_constraints import POSITIVE_INT, RANDOM_STATE

# Principal components of view 2 from which each component's start is chosen.
_N_START = 10
# Rows sent to the regressor at once when permuting features for importances.
_BATCH_ROWS = 5000

_Deflation = tuple[SplineTransformer | None, np.ndarray | None]


def _tabicl(seed: int) -> Any:
    """The default regressor, TabICLv2 (BSD-3 code and weights)."""
    if importlib.util.find_spec("tabicl") is None:
        raise ImportError(
            "ACECCA's default regressor requires the tfm extra: "
            "pip install 'cca-zoo[tfm]'."
        )
    from tabicl import TabICLRegressor

    return TabICLRegressor(n_estimators=1, random_state=seed)


def _fit_predict(
    regressor: Any, X: np.ndarray, t: np.ndarray, Xq: np.ndarray
) -> np.ndarray:
    """Predictions at ``Xq`` of a clone of ``regressor`` fitted to ``(X, t)``."""
    pred = clone(regressor).fit(X, t).predict(Xq)
    return np.asarray(pred, dtype=np.float64).ravel()


def _inverse_std(x: np.ndarray) -> float:
    """One over the standard deviation, bounded for a constant ``x``."""
    return 1.0 / math.sqrt(max(float(x.var(ddof=1)), 1e-12))


def _whitened(x: np.ndarray) -> np.ndarray:
    """``x`` with zero mean and unit variance."""
    return (x - x.mean()) * _inverse_std(x)


def _deflate(
    values: np.ndarray, earlier: np.ndarray, deflation: _Deflation
) -> np.ndarray:
    """Remove what the fitted smooth functions of ``earlier`` scores explain."""
    spline, coef = deflation
    if spline is None:
        return values
    return np.asarray(values - spline.transform(earlier) @ coef)


class _Deflator:
    """Least-squares removal of smooth functions of one view's earlier scores."""

    def __init__(self, earlier: np.ndarray) -> None:
        self.spline: SplineTransformer | None = None
        if earlier.shape[1]:
            self.spline = SplineTransformer(knots="quantile", extrapolation="linear")
            self.basis = self.spline.fit_transform(earlier)

    def __call__(self, values: np.ndarray) -> tuple[np.ndarray, _Deflation]:
        """The deflated training values and what deflates new ones alike."""
        if self.spline is None:
            return values, (None, None)
        coef = np.linalg.lstsq(self.basis, values, rcond=None)[0]
        return values - self.basis @ coef, (self.spline, coef)


class ACECCA(BaseModel):
    r"""Nonlinear CCA by alternating conditional expectations (ACE).

    The leading pair of functions maximising ``corr(f(X1), g(X2))`` satisfies
    :math:`E[g \mid X_1] = \rho f` and :math:`E[f \mid X_2] = \rho g`. ACE
    alternates those two regressions, standardising in between. Here the
    regression is any sklearn regressor, by default the tabular foundation model
    TabICLv2, and every training score is predicted out of fold, with each
    fold's mean removed so that fold effects cannot feed back into the next
    regression. With more than two views each regresses on the mean of the
    others' scores, maximising the sum of pairwise correlations.

    Components are extracted one at a time. Each is deflated against spline
    functions of the earlier ones, so that it is a new association rather than
    a transform of an earlier one; an association that is a smooth function of
    an earlier score is therefore not reported. The splines are additive, so a
    product of earlier components is not removed and can be reported as a new
    one. Extraction stops early, leaving
    ``n_components_`` below ``n_components``, at a later component whose
    out-of-fold correlation is not positive. ``transform`` predicts new rows
    with every training row as context.

    Args:
        n_components: Number of latent dimensions. Default is 1.
        regressor: Regressor fitted to one target column at a time. None is
            TabICLv2, from the ``tfm`` extra. Default is None.
        folds: Cross-fitting folds. 1 regresses in-sample, which gives CCA
            with a linear regressor and overfits badly with a flexible one.
            Default is 5.
        max_iter: Most sweeps over the views for each component. Default is 10.
        tol: Stop when the training correlation changes by less than this.
            Default is 1e-3.
        center: Whether to centre each view. Default is True.
        random_state: Seed for the folds, the default regressor and the
            importances. Default is None.

    Attributes:
        training_scores_: Out-of-fold scores of the training rows, one array
            per view; ``transform`` of the training rows is optimistic.
        regressor_: The regressor cloned for every regression.
        n_iter_: Most sweeps over the views taken by any component.

    References:
        Blau, Y. & Michaeli, T. (2017). Non-redundant spectral
        dimensionality reduction. arXiv:1612.03412. Requires each coordinate
        to be unpredictable from the earlier ones; the spline deflation here
        approximates that.

        Sprekeler, H., Zito, T. & Wiskott, L. (2014). An extension of slow
        feature analysis for nonlinear blind source separation. JMLR 15,
        921-947. Extracts sources one at a time, removing nonlinear functions
        of the earlier ones.

        Breiman, L. & Friedman, J. H. (1985). Estimating optimal
        transformations for multiple regression and correlation. *JASA*, 80,
        580-598.

        Qu, J. et al. (2026). TabICLv2: A better, faster, scalable, and open
        tabular foundation model. arXiv:2602.11139.

    Examples:
        >>> import numpy as np
        >>> from sklearn.neighbors import KNeighborsRegressor
        >>> from cca_zoo.tabular import ACECCA
        >>> rng = np.random.default_rng(0)
        >>> z = rng.uniform(-2, 2, (200, 1))
        >>> views = [z + 0.1 * rng.standard_normal((200, 1)), z**2]
        >>> model = ACECCA(regressor=KNeighborsRegressor(), random_state=0)
        >>> bool(model.fit(views).score(views) > 0.9)
        True
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseModel._parameter_constraints,
        "regressor": [None, HasMethods(["fit", "predict"])],
        "folds": POSITIVE_INT,
        "max_iter": POSITIVE_INT,
        "tol": [Interval(Real, 0, None, closed="left")],
        "random_state": RANDOM_STATE,
    }

    def __init__(
        self,
        n_components: int = 1,
        regressor: Any = None,
        folds: int = 5,
        max_iter: int = 10,
        tol: float = 1e-3,
        center: bool = True,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        super().__init__(n_components=n_components, center=center)
        self.regressor = regressor
        self.folds = folds
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, views: list[ArrayLike], y: None = None) -> ACECCA:
        """Fit the model.

        Args:
            views: Arrays of shape (n_samples, n_features_i), one per view.
            y: Ignored.

        Returns:
            self.
        """
        centred = self._setup_fit(views)
        self._seed = int(check_random_state(self.random_state).randint(2**31 - 1))
        self.regressor_ = (
            _tabicl(self._seed) if self.regressor is None else self.regressor
        )
        self._scales = [np.where(v.std(0) > 0, v.std(0), 1.0) for v in centred]
        self._context = [v / s for v, s in zip(centred, self._scales)]
        n = self.n_samples_
        self.training_scores_ = [np.empty((n, 0)) for _ in centred]
        in_sample = [np.empty((n, 0)) for _ in centred]
        self._targets = [np.empty((n, 0)) for _ in centred]
        self._deflations: list[list[_Deflation]] = [[] for _ in centred]
        self._offsets: list[list[float]] = [[] for _ in centred]
        self._gains: list[list[float]] = [[] for _ in centred]
        self.n_iter_ = 0
        for component in range(self.n_components):
            deflators = [_Deflator(s) for s in self.training_scores_]
            fitted, correlation = self._alternate(deflators)
            # Conditional expectations cannot correlate negatively, so what
            # does out of fold, once earlier components are removed, is noise
            # or their remainder.
            if component and correlation <= 0:
                break
            for i, (target, scores, gain) in enumerate(fitted):
                # ``transform`` deflates predictions made with every row as
                # context, so its coefficients are fitted to those, not to the
                # out-of-fold ones: the mismatch would leak the earlier
                # components back in.
                pred = _fit_predict(
                    self.regressor_, self._context[i], target, self._context[i]
                )
                pred, deflation = _Deflator(in_sample[i])(pred)
                offset = float(pred.mean())
                self._targets[i] = np.column_stack([self._targets[i], target])
                self._deflations[i].append(deflation)
                self._offsets[i].append(offset)
                self._gains[i].append(gain)
                in_sample[i] = np.column_stack([in_sample[i], (pred - offset) * gain])
                self.training_scores_[i] = np.column_stack(
                    [self.training_scores_[i], scores]
                )
        self._fit_maps_and_importances(centred, self.training_scores_)
        return self

    def _splits(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """The cross-fitting (context rows, predicted rows) pairs."""
        rows = np.arange(self.n_samples_)
        if self.folds == 1:
            yield rows, rows
        else:
            folds = KFold(self.folds, shuffle=True, random_state=self._seed)
            yield from folds.split(rows)

    def _out_of_fold(self, view: int, target: np.ndarray) -> np.ndarray:
        """Each row of ``target`` predicted from the view without seeing it."""
        X = self._context[view]
        pred = np.empty(self.n_samples_)
        for train, test in self._splits():
            pred[test] = _fit_predict(self.regressor_, X[train], target[train], X[test])
            if self.folds > 1:
                pred[test] -= pred[test].mean()
        return pred

    def _start(self, deflators: list[_Deflator]) -> np.ndarray:
        """The combination of view 2's components that view 1 predicts best.

        View 1 predicts each of view 2's leading principal components out of
        fold; the start is the view-2 side of a ridge CCA between those
        predictions and the components. Scores drawn at random often miss the
        dependence altogether.
        """
        second = self._context[1]
        U, s, _ = np.linalg.svd(second - second.mean(0), full_matrices=False)
        rank = max(1, min(_N_START, int((s > 1e-8 * s[0]).sum())))
        T = U[:, :rank] * math.sqrt(self.n_samples_ - 1)
        P = np.column_stack([self._out_of_fold(0, t) for t in T.T])
        P, T = deflators[0](P)[0], deflators[1](T)[0]
        P = P - P.mean(0)
        C = P.T @ T / (self.n_samples_ - 1)
        lam, V = np.linalg.eigh(P.T @ P / (self.n_samples_ - 1) + 0.1 * np.eye(rank))
        _, _, Vt = np.linalg.svd((V / np.sqrt(lam)) @ V.T @ C)
        return _whitened(T @ Vt[0])

    def _alternate(
        self, deflators: list[_Deflator]
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], float]:
        """One component: each view's (target, scores, gain), and their correlation."""
        start = self._start(deflators)
        scores = [start] * self.n_views_
        fitted: list[tuple[np.ndarray, np.ndarray, float]] = []
        previous = -np.inf
        for sweep in range(1, self.max_iter + 1):
            fitted = []
            for i in range(self.n_views_):
                # View 2 still holds the start, so view 1 first regresses on it.
                others = [s for j, s in enumerate(scores) if j != i]
                if sweep == 1 and i == 1:
                    others = [scores[0]]
                target = np.mean(others, axis=0)
                pred = deflators[i](self._out_of_fold(i, target))[0]
                scores[i] = _whitened(pred)
                fitted.append((target, scores[i], _inverse_std(pred)))
            total = float(np.mean(np.corrcoef(scores)[np.triu_indices(len(scores), 1)]))
            if abs(total - previous) < self.tol:
                break
            previous = total
        else:
            warnings.warn(
                f"ACECCA did not converge in max_iter={self.max_iter} sweeps.",
                ConvergenceWarning,
                stacklevel=3,
            )
        self.n_iter_ = max(self.n_iter_, sweep)
        return fitted, total

    def _encode(
        self, view: int, queries: np.ndarray, rows: np.ndarray | slice = slice(None)
    ) -> np.ndarray:
        """Scores of standardised ``queries`` with training ``rows`` as context."""
        X, targets = self._context[view][rows], self._targets[view][rows]
        scores = np.empty((len(queries), 0))
        for k, deflation in enumerate(self._deflations[view]):
            pred = _fit_predict(self.regressor_, X, targets[:, k], queries)
            pred = _deflate(pred, scores, deflation)
            column = (pred - self._offsets[view][k]) * self._gains[view][k]
            scores = np.column_stack([scores, column])
        return scores

    def _transform_view(self, view: int, centred: np.ndarray) -> np.ndarray:
        return self._encode(view, centred / self._scales[view])

    def _feature_importances(self, views: list[np.ndarray]) -> list[np.ndarray]:
        """Permutation importances on one held-out fold, batched by feature.

        Rows in the context are partly memorised, so the permuted rows are
        ones outside it, and many permutations share each pass of the
        regressor.
        """
        rng = check_random_state(self._seed)
        train, test = next(self._splits())
        test = test[:_PERMUTATION_SAMPLES]
        order = rng.permutation(len(test))
        importances = []
        for i, view in enumerate(views):
            held = view[test] / self._scales[i]
            base = self._encode(i, held, train)
            p = view.shape[1]
            step = max(1, _BATCH_ROWS // len(test))
            changes = []
            for first in range(0, p, step):
                block = range(first, min(first + step, p))
                permuted = np.tile(held, (len(block), 1, 1))
                for copy, j in zip(permuted, block):
                    copy[:, j] = held[order, j]
                scores = self._encode(i, permuted.reshape(-1, p), train)
                moved = scores.reshape(len(block), len(test), -1) - base
                changes.append((moved**2).sum(axis=2).mean(axis=1))
            importances.append(np.concatenate(changes))
        return importances
