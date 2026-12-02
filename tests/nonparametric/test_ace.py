"""ACECCA: alternating regression finds dependence a linear model cannot."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression

from cca_zoo.linear import RidgeCCA
from cca_zoo.nonparametric import ACECCA, KumoSmoother, TabDPTSmoother


def _quadratic_views(n: int, seed: int = 0) -> list[np.ndarray]:
    """One view's squared latent against another's cosine of it: no linear link."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    noise = rng.standard_normal((n, 6))
    return [
        np.c_[z**2 + 0.3 * noise[:, 0], noise[:, 1:3]],
        np.c_[np.cos(2 * z) + 0.3 * noise[:, 3], noise[:, 4:6]],
    ]


def _held_out_correlation(model: ACECCA, n: int = 300) -> float:
    views = _quadratic_views(n)
    train, test = [v[:200] for v in views], [v[200:] for v in views]
    a, b = model.fit(train).transform(test)
    return abs(np.corrcoef(a[:, 0], b[:, 0])[0, 1])


def test_a_linear_regressor_is_linear_cca() -> None:
    """With linear smoothing the alternation is CCA's power iteration."""
    views = _quadratic_views(300)
    ace = ACECCA(regressor=LinearRegression(), max_iter=50, tol=1e-9).fit(views)
    linear = RidgeCCA(1).fit(views)
    got = [s[:, 0] for s in ace.transform(views)]
    want = [s[:, 0] for s in linear.transform(views)]
    for g, w in zip(got, want):
        assert abs(np.corrcoef(g, w)[0, 1]) > 0.99


def test_a_flexible_regressor_finds_the_nonlinear_link() -> None:
    """Held-out correlation far beyond what any linear projection gives."""
    flexible = ACECCA(regressor=ExtraTreesRegressor(50, min_samples_leaf=5))
    assert _held_out_correlation(flexible) > 0.6
    assert _held_out_correlation(ACECCA(regressor=LinearRegression())) < 0.4


@pytest.mark.slow
@pytest.mark.parametrize(
    ("package", "smoother"),
    [("sdm", None), ("sdm", KumoSmoother()), ("tabdpt", TabDPTSmoother())],
    ids=["default", "kumo", "tabdpt"],
)
def test_a_foundation_model_finds_the_link(
    package: str, smoother: KumoSmoother | TabDPTSmoother | None
) -> None:
    """The open-weight models find the link; with no regressor given, Kumo is used."""
    pytest.importorskip(package)
    assert _held_out_correlation(ACECCA(regressor=smoother, max_iter=2)) > 0.7


def _two_factor_views(n: int, seed: int = 0) -> list[np.ndarray]:
    """Two shared nonlinear factors, each seen through a different feature."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    noise = rng.standard_normal((n, 8))
    return [
        np.c_[
            z[:, 0] ** 2 + 0.3 * noise[:, 0], z[:, 1] + 0.3 * noise[:, 1], noise[:, 2:4]
        ],
        np.c_[
            np.cos(2 * z[:, 0]) + 0.3 * noise[:, 4],
            np.tanh(2 * z[:, 1]) + 0.3 * noise[:, 5],
            noise[:, 6:8],
        ],
    ]


def _trees() -> ExtraTreesRegressor:
    return ExtraTreesRegressor(50, min_samples_leaf=5, random_state=0)


def test_convergence_is_tracked_per_component() -> None:
    """One correlation per alternation for each component, within max_iter."""
    model = ACECCA(2, regressor=_trees(), max_iter=5).fit(_two_factor_views(300))
    assert len(model.convergence_) == 2
    assert all(1 <= len(c) <= 5 for c in model.convergence_)
    assert model.n_iter_ == max(len(c) for c in model.convergence_)
    # The reported correlation is the cross-fitted score correlation, which
    # tracks the last alternation's.
    for history, reported in zip(model.convergence_, model.correlations_):
        assert abs(history[-1] - reported) < 0.15


def test_components_are_uncorrelated_in_both_views() -> None:
    """Different components are uncorrelated within and across views."""
    views = _two_factor_views(400)
    model = ACECCA(2, regressor=_trees()).fit(views)
    off_diagonal = model.cross_covariance_ - np.diag(np.diag(model.cross_covariance_))
    assert np.abs(off_diagonal).max() < 0.1
    held_out = _two_factor_views(1000, seed=1)
    for scores in model.transform(held_out):
        assert abs(np.corrcoef(scores.T)[0, 1]) < 0.25


def test_a_component_without_signal_is_dropped() -> None:
    """One shared factor, three components asked for: the noise ones end the fit."""
    views = _quadratic_views(300)
    model = ACECCA(3, regressor=_trees()).fit(views)
    assert model.n_components_ < 3
    assert all(model.correlations_ > 0)
    assert len(model.convergence_) == model.n_components_ + 1
    assert (
        ACECCA(3, regressor=_trees(), min_correlation=None).fit(views).n_components_
        == 3
    )


def test_maps_back_to_the_views_use_cross_fitted_scores() -> None:
    """A regressor that memorises its context would give the maps in-sample scores."""
    views = _quadratic_views(300)
    model = ACECCA(regressor=ExtraTreesRegressor(50, min_samples_leaf=1)).fit(views)
    centred = views[0] - model.means_[0]
    in_sample = model.transform(views)[0]
    from_in_sample = np.linalg.lstsq(in_sample, centred, rcond=None)[0]
    assert not np.allclose(model._inverse_maps_[0], from_in_sample, atol=1e-3)
