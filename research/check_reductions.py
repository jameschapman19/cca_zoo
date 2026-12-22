"""Reproduce the quick checks of direction A."""

from __future__ import annotations

import numpy as np
from ace import ACE, heldout_corr, whiten
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from cca_zoo.linear import CCA

rng = np.random.default_rng(0)
z = rng.standard_normal((200, 2))
X = z @ rng.standard_normal((2, 6)) + 2 * rng.standard_normal((200, 6))
Y = z @ rng.standard_normal((2, 5)) + 2 * rng.standard_normal((200, 5))

ols = ACE(LinearRegression(), 2, folds=1, max_iter=200, tol=1e-14).fit_views([X, Y])
exact = CCA(2).fit([X, Y]).transform([X, Y])
print("OLS ACE  ", heldout_corr(*ols.scores_))
print("exact CCA", heldout_corr(*exact))

noise = [rng.standard_normal((200, 5)) for _ in range(2)]
forest = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=4)
for folds in (1, 5):
    m = ACE(forest, folds=folds, init="random").fit_views(noise)
    print(f"noise, forest, folds={folds}", heldout_corr(*m.scores_))

u = rng.standard_normal(200)
X = rng.standard_normal((200, 5))
Y = rng.standard_normal((200, 5))
X[:, 0] = u
Y[:, 0] = u**2 + 0.5 * rng.standard_normal(200)
print("nonlinear, linear CCA", heldout_corr(*CCA(1).fit([X, Y]).transform([X, Y])))
m = ACE(forest, folds=5, init="random").fit_views([X, Y])
print("nonlinear, cross-fitted forest", heldout_corr(*m.scores_))
