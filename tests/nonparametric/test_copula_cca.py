"""CopulaCCA: CCA of rank-based normal scores."""

from __future__ import annotations

import numpy as np

from cca_zoo.linear import CCA
from cca_zoo.nonparametric import CopulaCCA


def _views(n: int = 300) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    z = rng.standard_normal((n, 1))
    return [
        z + 0.5 * rng.standard_normal((n, 3)),
        z + 0.5 * rng.standard_normal((n, 2)),
    ]


def test_invariant_to_monotone_transforms_of_features() -> None:
    """Strictly increasing maps of any feature leave the scores unchanged."""
    x1, x2 = _views()
    base = CopulaCCA().fit([x1, x2]).transform([x1, x2])
    warped = [np.exp(x1), x2**3]
    scores = CopulaCCA().fit(warped).transform(warped)
    for a, b in zip(base, scores):
        np.testing.assert_allclose(a, b, atol=1e-8)


def test_beats_cca_under_heavy_tailed_monotone_distortion() -> None:
    """Out-of-sample, the copula recovers a correlation that CCA loses to the margins."""
    x1, x2 = _views(600)
    distort = lambda v: np.sinh(2 * v)  # noqa: E731
    train = [distort(x1[:300]), distort(x2[:300])]
    test = [distort(x1[300:]), distort(x2[300:])]
    assert CopulaCCA().fit(train).score(test) > CCA().fit(train).score(test)


def test_extrapolates_by_clamping() -> None:
    """Values beyond the training range take the extreme score."""
    x1, x2 = _views()
    model = CopulaCCA().fit([x1, x2])
    far = model.transform([x1.max(axis=0, keepdims=True) + 100, x2[:1]])[0]
    edge = model.transform([x1.max(axis=0, keepdims=True), x2[:1]])[0]
    np.testing.assert_allclose(far, edge)
