"""ACECCA: cross-fitting, nonlinear signals, components and the default regressor."""

from __future__ import annotations

import os
import sys
import types
from collections.abc import Callable
from importlib.machinery import ModuleSpec

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

import cca_zoo.tabular._ace
from cca_zoo.linear import CCA
from cca_zoo.tabular import ACECCA


def _knn(**kwargs: object) -> ACECCA:
    return ACECCA(regressor=KNeighborsRegressor(10), random_state=0, **kwargs)


def _splines(**kwargs: object) -> ACECCA:
    """A smooth regressor accurate enough to leave nothing of a component behind."""
    regressor = make_pipeline(SplineTransformer(), Ridge(1e-3))
    return ACECCA(regressor=regressor, random_state=0, **kwargs)


def _linear(**kwargs: object) -> ACECCA:
    return ACECCA(regressor=LinearRegression(), random_state=0, **kwargs)


def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(a.T, b.T)])


def _noise(n: int = 2200) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.standard_normal((n, 3)), rng.standard_normal((n, 3))]


def test_independent_views_do_not_correlate() -> None:
    """In-sample regression manufactures correlation on noise; cross-fitting not."""
    views = _noise()
    train, test = [v[:200] for v in views], [v[200:] for v in views]
    neighbours = KNeighborsRegressor(3)
    crossed = ACECCA(regressor=neighbours, random_state=0).fit(train)
    in_sample = ACECCA(regressor=neighbours, folds=1, random_state=0).fit(train)
    assert _corr(*in_sample.training_scores_)[0] > 0.6
    assert _corr(*crossed.training_scores_)[0] < 0.4
    assert abs(_corr(*crossed.transform(test))[0]) < 0.1


def _squared(n: int = 1200) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    z = rng.uniform(-2, 2, n)
    return [
        np.column_stack([z, rng.standard_normal(n)]),
        np.column_stack([z**2 + 0.3 * rng.standard_normal(n), rng.standard_normal(n)]),
    ]


def test_finds_a_nonlinear_signal_that_cca_misses() -> None:
    """A squared relationship is invisible to linear CCA."""
    views = _squared()
    train, test = [v[:400] for v in views], [v[400:] for v in views]
    assert _corr(*_knn().fit(train).transform(test))[0] > 0.9
    assert abs(_corr(*CCA().fit(train).transform(test))[0]) < 0.2


@pytest.mark.parametrize("make", [_splines, _linear])
def test_one_association_gives_one_component(make: Callable[..., ACECCA]) -> None:
    """A second component is neither the first's square nor its remainder."""
    rng = np.random.default_rng(0)
    u = rng.standard_normal((2000, 1))
    views = [
        np.hstack([u, rng.standard_normal((2000, 1))]),
        np.hstack([u + 0.2 * rng.standard_normal((2000, 1)), rng.random((2000, 1))]),
    ]
    train, test = [v[:1000] for v in views], [v[1000:] for v in views]
    model = make(n_components=2).fit(train)
    correlations = _corr(*model.transform(test))
    assert correlations[0] > 0.9
    assert model.n_components_ == len(correlations) == 1


def test_finds_two_separate_associations() -> None:
    """Each of two unrelated nonlinear associations is one component."""
    rng = np.random.default_rng(0)
    a, b = rng.uniform(-2, 2, (2, 1500))
    views = [
        np.column_stack([a, b]),
        np.column_stack([a**2, np.cos(2 * b)]) + 0.2 * rng.standard_normal((1500, 2)),
    ]
    train, test = [v[:600] for v in views], [v[600:] for v in views]
    model = _knn(n_components=2).fit(train)
    assert model.n_components_ == 2
    assert np.all(_corr(*model.transform(test)) > 0.6)


def test_three_views() -> None:
    """Each view regresses on the mean of the others."""
    rng = np.random.default_rng(0)
    z = rng.uniform(-2, 2, (900, 1))
    views = [
        f + 0.2 * rng.standard_normal((900, 1)) for f in (z, z**2, np.abs(z) ** 0.5)
    ]
    train, test = [v[:300] for v in views], [v[300:] for v in views]
    assert _knn().fit(train).score(test) > 0.6


def test_maps_are_fitted_on_out_of_fold_scores() -> None:
    """The maps back to the views do not use the optimistic in-sample scores."""
    views = _noise(200)
    model = _knn(folds=5).fit(views)
    for scores, view, inverted in zip(
        model.training_scores_,
        views,
        model.inverse_transform(model.training_scores_),
    ):
        centred = view - view.mean(axis=0)
        expected = scores @ np.linalg.lstsq(scores, centred, rcond=None)[0]
        np.testing.assert_allclose(inverted, expected + view.mean(axis=0))


def test_importances_find_the_signal_in_any_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The informative feature ranks first, however the permutations are batched."""
    views = _squared(400)
    whole = _knn().fit(views).feature_importances_per_view_
    assert [int(np.argmax(imp)) for imp in whole] == [0, 0]
    monkeypatch.setattr(cca_zoo.tabular._ace, "_BATCH_ROWS", 1)
    for a, b in zip(_knn().fit(views).feature_importances_per_view_, whole):
        np.testing.assert_allclose(a, b)


class _StubTabICL(LinearRegression):
    def __init__(self, n_estimators: int = 8, random_state: int = 0) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.random_state = random_state


def test_the_default_regressor_is_tabicl(monkeypatch: pytest.MonkeyPatch) -> None:
    """regressor=None builds a one-estimator TabICL, without its weights here."""
    stub = types.ModuleType("tabicl")
    stub.__spec__ = ModuleSpec("tabicl", None)
    stub.TabICLRegressor = _StubTabICL  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tabicl", stub)
    model = ACECCA(random_state=0).fit(_noise(50))
    assert isinstance(model.regressor_, _StubTabICL)
    assert model.regressor_.n_estimators == 1


def test_the_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without tabicl, the default regressor says which extra to install."""
    monkeypatch.setitem(sys.modules, "tabicl", None)
    with pytest.raises(ImportError, match=r"cca-zoo\[tfm\]"):
        ACECCA().fit(_noise(50))


@pytest.mark.slow
@pytest.mark.skipif(
    "CCA_ZOO_CHECKPOINT_TESTS" not in os.environ,
    reason="downloads model weights; set CCA_ZOO_CHECKPOINT_TESTS=1",
)
def test_tabicl_finds_an_interaction() -> None:
    """The default regressor recovers x0 * sign(x1), which has no main effect."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 5))
    y = 0.8 * X[:, 0] * np.sign(X[:, 1]) + 0.6 * rng.standard_normal(2000)
    Y = np.column_stack([y, rng.standard_normal((2000, 2))])
    model = ACECCA(random_state=0).fit([X[:1000], Y[:1000]])
    assert _corr(*model.transform([X[1000:], Y[1000:]]))[0] > 0.7
