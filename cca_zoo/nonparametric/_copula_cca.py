"""Gaussian-copula CCA."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from cca_zoo._base import BaseModel
from cca_zoo._utils._param_constraints import RIDGE_PARAMETER
from cca_zoo._utils._validation import perview_parameter
from cca_zoo.linear import MCCA


class _NormalScores:
    """Per-feature rank-based map to standard-normal scores.

    Each feature's training values are sent to ``Phi^{-1}(rank / (n + 1))``
    (the van der Waerden score, with ties given their average rank). New
    values are interpolated linearly between the training values and clamped
    to the extreme scores outside their range, so the map is monotone and
    unaffected by outliers beyond the training sample.
    """

    def __init__(self, X: np.ndarray) -> None:
        n = X.shape[0]
        self.knots_: list[np.ndarray] = []
        self.scores_: list[np.ndarray] = []
        for column in X.T:
            values, counts = np.unique(column, return_counts=True)
            average_rank = np.cumsum(counts) - (counts - 1) / 2
            self.knots_.append(values)
            self.scores_.append(norm.ppf(average_rank / (n + 1)))

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Normal scores of ``X``, shape (n, p)."""
        return np.column_stack(
            [np.interp(x, k, s) for x, k, s in zip(X.T, self.knots_, self.scores_)]
        )


class CopulaCCA(BaseModel):
    r"""CCA under a Gaussian copula: linear CCA of rank-based normal scores.

    Each feature is replaced by its normal score, $\Phi^{-1}(\hat F_j(x))$
    with $\hat F_j$ the empirical distribution function, and the scores are
    fitted by :class:`~cca_zoo.linear.MCCA`. Canonical correlations are then
    those of the Gaussian copula: invariant to any monotone transformation
    of any feature, and robust to heavy tails and outliers in the margins,
    while the dependence between views is still linear in the scores.
    The scores are standardised only approximately, so ``shrinkage`` is
    applied to their covariance as in ``MCCA``.

    Args:
        n_components: Number of latent dimensions. Default is 1.
        center: Whether to centre each view's scores. Default is True.
        shrinkage: Shrinkage of each view's score covariance towards the
            identity, in ``[0, 1]``: 0 is CCA and 1 is PLS. Per-view.
            Default is 0.

    Attributes:
        weights_: Weight matrix of each view's normal scores, shape
            (n_features_i, n_components).
        scorers_: Fitted per-view normal-score maps.

    References:
        Liu, H., Lafferty, J., & Wasserman, L. (2009). The nonparanormal:
        Semiparametric estimation of high dimensional undirected graphs.
        Journal of Machine Learning Research, 10, 2295-2328.

        Hoff, P. D. (2007). Extending the rank likelihood for semiparametric
        copula estimation. The Annals of Applied Statistics, 1(1), 265-283.

        van der Waerden, B. L. (1952). Order tests for the two-sample
        problem and their power. Indagationes Mathematicae, 14, 453-458.

    Examples:
        >>> import numpy as np
        >>> from cca_zoo.nonparametric import CopulaCCA
        >>> rng = np.random.default_rng(0)
        >>> z = rng.standard_normal((200, 1))
        >>> X1 = np.exp(z + rng.standard_normal((200, 3)))
        >>> X2 = z**3 + rng.standard_normal((200, 2))
        >>> model = CopulaCCA(shrinkage=0.1).fit([X1, X2])
        >>> model.transform([X1, X2])[0].shape
        (200, 1)
    """

    _parameter_constraints: ClassVar[dict[str, list[Any]]] = {
        **BaseModel._parameter_constraints,
        "shrinkage": RIDGE_PARAMETER,
    }

    def __init__(
        self,
        n_components: int = 1,
        *,
        center: bool = True,
        shrinkage: float | list[float] = 0.0,
    ) -> None:
        super().__init__(n_components=n_components, center=center)
        self.shrinkage = shrinkage

    def fit(self, views: list[ArrayLike], y: None = None) -> CopulaCCA:
        """Fit the model.

        Args:
            views: Arrays of shape (n_samples, n_features_i), one per view.
            y: Ignored.

        Returns:
            self.
        """
        views_ = self._setup_fit(views)
        perview_parameter("shrinkage", self.shrinkage, 0.0, self.n_views_)
        self.scorers_: list[_NormalScores] = [
            _NormalScores(v + m) for v, m in zip(views_, self.means_)
        ]
        scores = [
            s.transform(v + m) for s, v, m in zip(self.scorers_, views_, self.means_)
        ]
        cca = MCCA(
            n_components=self.n_components,
            center=self.center,
            shrinkage=self.shrinkage,
        ).fit([*scores])
        self.weights_: list[Any] = cca.weights_
        self._score_means_: list[np.ndarray] = cca.means_
        self._fit_maps_and_importances(views_)
        return self

    def _transform_view(self, view: int, centred: np.ndarray) -> np.ndarray:
        raw = centred + self.means_[view]
        scores = self.scorers_[view].transform(raw) - self._score_means_[view]
        result: np.ndarray = scores @ self.weights_[view]
        return result
