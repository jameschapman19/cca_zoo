"""ConditionalExpectationCCA: every component from one cross-fitted regression."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

from cca_zoo.linear import CCA
from cca_zoo.nonparametric import ConditionalExpectationCCA, KumoSmoother


def _quadratic_views(n: int, seed: int = 0) -> list[np.ndarray]:
    """A squared latent against its cosine: the cosine is a function of the square."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    noise = rng.standard_normal((n, 6))
    return [
        np.c_[z**2 + 0.3 * noise[:, 0], noise[:, 1:3]],
        np.c_[np.cos(2 * z) + 0.3 * noise[:, 3], noise[:, 4:6]],
    ]


def _two_factor_views(n: int, seed: int = 0) -> list[np.ndarray]:
    """Two shared factors, each a nonlinear function in the first view only."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    noise = rng.standard_normal((n, 8))
    return [
        np.c_[np.sin(2 * z[:, 0]), np.abs(z[:, 1]), noise[:, :2]] + 0.2 * noise[:, 2:6],
        np.c_[np.sin(2 * z[:, 0]), np.abs(z[:, 1]), noise[:, 6:8]],
    ]


def _trees() -> ExtraTreesRegressor:
    return ExtraTreesRegressor(50, min_samples_leaf=5, random_state=0)


def _held_out_correlations(
    model: ConditionalExpectationCCA, views: list[np.ndarray], n_train: int
) -> np.ndarray:
    a, b = model.fit([v[:n_train] for v in views]).transform(
        [v[n_train:] for v in views]
    )
    return np.array([np.corrcoef(a[:, c], b[:, c])[0, 1] for c in range(a.shape[1])])


def test_a_linear_regressor_is_linear_cca() -> None:
    """Linear smoothing gives CCA's subspace, at cross-fitted correlations."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 4))
    Y = X[:, :3] @ rng.standard_normal((3, 3)) + rng.standard_normal((2000, 3))
    model = ConditionalExpectationCCA(
        3, regressor=LinearRegression(), shrinkage=0, min_correlation=None
    ).fit([X, Y])
    linear = CCA(3).fit([X, Y])
    for got, want in zip(model.transform([X, Y]), linear.transform([X, Y])):
        for c in range(3):
            assert abs(np.corrcoef(got[:, c], want[:, c])[0, 1]) > 0.99


def test_a_flexible_regressor_finds_the_nonlinear_link() -> None:
    """The view the other is a function of is the one smoothed."""
    model = ConditionalExpectationCCA(regressor=_trees())
    flexible = _held_out_correlations(model, _quadratic_views(400), 300)[0]
    assert model.smoothed_view_ == 0
    linear = ConditionalExpectationCCA(regressor=LinearRegression())
    assert (
        flexible > _held_out_correlations(linear, _quadratic_views(400), 300)[0] + 0.3
    )


def test_every_component_comes_from_one_regression() -> None:
    """Two nonlinear factors, recovered together, uncorrelated and ordered."""
    model = ConditionalExpectationCCA(2, regressor=_trees())
    held_out = _held_out_correlations(model, _two_factor_views(900), 600)
    assert np.all(held_out > 0.6)
    assert model.correlations_[0] >= model.correlations_[1]
    off_diagonal = model.cross_covariance_ - np.diag(np.diag(model.cross_covariance_))
    assert np.abs(off_diagonal).max() < 0.1


def test_a_component_without_signal_is_dropped() -> None:
    """One shared factor, three components asked for: the noise ones go."""
    views = _quadratic_views(300)
    model = ConditionalExpectationCCA(3, regressor=_trees()).fit(views)
    assert model.n_components_ < 3
    assert np.all(model.correlations_ > 0)
    kept = ConditionalExpectationCCA(3, regressor=_trees(), min_correlation=None)
    assert kept.fit(views).n_components_ == 3


def test_the_linear_view_scores_are_its_weights() -> None:
    """The linear view's scores are its centred features times linear_weights_."""
    views = _quadratic_views(300)
    model = ConditionalExpectationCCA(regressor=_trees()).fit(views)
    linear = 1 - model.smoothed_view_
    held_out = _quadratic_views(100, seed=1)
    scores = model.transform(held_out)[linear]
    projected = (held_out[linear] - model.means_[linear]) @ model.linear_weights_
    np.testing.assert_allclose(scores - scores.mean(0), projected - projected.mean(0))


def test_a_single_output_regressor_is_fitted_per_column() -> None:
    """A regressor without multi-output support still smooths every column."""
    model = ConditionalExpectationCCA(regressor=SVR(), smoothed_view=0)
    assert _held_out_correlations(model, _quadratic_views(400), 300)[0] > 0.6


def test_the_reported_correlation_is_cross_fitted() -> None:
    """A memorising regressor matches its training rows; the fit does not count it."""
    views = _quadratic_views(300)
    memorising = ExtraTreesRegressor(50, min_samples_leaf=1, random_state=0)
    model = ConditionalExpectationCCA(regressor=memorising, smoothed_view=0).fit(views)
    a, b = model.transform(views)
    assert np.corrcoef(a[:, 0], b[:, 0])[0, 1] > 0.95
    assert model.correlations_[0] < 0.9


@pytest.mark.slow
def test_kumo_finds_the_link() -> None:
    """The open-weight foundation model, one forward pass per column and fold."""
    pytest.importorskip("sdm")
    model = ConditionalExpectationCCA(regressor=KumoSmoother(), smoothed_view=0)
    assert _held_out_correlations(model, _quadratic_views(400), 300)[0] > 0.7
