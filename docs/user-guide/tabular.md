# Tabular foundation models

`ACECCA` finds nonlinear associations between blocks of tabular variables. It alternates two
regressions, each view predicting the other view's score (alternating conditional expectations,
Breiman and Friedman 1985), with the pretrained in-context regressor TabICLv2 by default. Every
training score is predicted out of fold. No network is trained.

```bash
pip install "cca-zoo[tfm]"   # TabICLv2: BSD-3 code and weights, downloaded on first use
```

```python
from cca_zoo.tabular import ACECCA

model = ACECCA(random_state=0).fit([X_train, Y_train])
scores = model.transform([X_test, Y_test])
```

## When to use it

Use it with **1,000 or more rows, around 10 features per view, and a relationship that may not be
linear**. In simulations in that regime it matched the best tuned baseline on linear signal and
beat all of them on additive and interaction signal.

## When to use something else

| Situation | Use |
|---|---|
| A few hundred rows or fewer | [`CCA` or `RidgeCCA`](linear.md), or [`GAMCCA`](gam.md) for additive effects |
| A linear relationship | [`CCA`](linear.md): faster, with weights to read |
| Hundreds of features | [sparse](sparse.md) or [linear](linear.md) methods; `ACECCA` failed at 500 |
| Monotone warping of linear structure | [`GAMCCA`](gam.md) |
| Fast `transform`, or a model without the training data | anything else: every prediction rereads the training rows |

## Cost

On four CPU cores a fit took 40 to 180 seconds, and transforming 2,000 rows took 2.5 to 9
seconds. Feature importances add one permutation of every feature, about 24 seconds at 100
features.

## Components

Components are extracted one at a time, and each has what smooth functions of the earlier ones
explain removed from it. A second component is therefore a different association, not the square
of the first; equally, a real association that happens to be a smooth function of an earlier
score is not reported. The smooth functions are additive: a product of two earlier
components is not removed, and can be reported as a third one when it correlates more strongly
than any real association left. Fewer than `n_components` may come back (`n_components_`): extraction
stops at a later component whose out-of-fold correlation is not positive. That rule is not a
significance test, so check any later component on held-out data. It is also not canonical
correlation analysis' ordering of a joint subspace.

## Testing significance

`transform` on training rows is optimistic, and `permutation_test_significance` would refit the
model hundreds of times. Hold rows out, then permute the pairing of the held-out scores:

```python
import numpy as np

a, b = (z[:, 0] for z in model.transform([X_test, Y_test]))
observed = np.corrcoef(a, b)[0, 1]
rng = np.random.default_rng(0)
null = [np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(999)]
p_value = (1 + sum(r >= observed for r in null)) / 1000
```

## Another regressor

Any sklearn regressor can replace TabICL, for example
`ACECCA(regressor=RandomForestRegressor())`. In the benchmarks a random forest in the same loop
was well behind TabICL. A rough regressor, such as nearest neighbours, also leaves part of an
earlier component behind, which can then be reported as a second one.
