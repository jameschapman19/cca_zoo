"""Every method behind one interface, tuned with the same budget.

A method is a list of configurations. Each is fitted on 75% of the training
rows and scored by held-out correlation on the rest; the best is refitted on
all of them. TFM-ACE has one configuration, so it is not tuned.
"""

from __future__ import annotations

import contextlib
import itertools
import time
from collections.abc import Callable

import numpy as np
import torch
from ace import ACE, heldout_corr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.gaussian_process.kernels import RBF
from sklearn.pipeline import make_pipeline
from tabicl import TabICLRegressor
from torch import nn

from cca_zoo.deep import DCCAEY
from cca_zoo.gam import GAMCCA
from cca_zoo.gp import GaussianProcessCCA
from cca_zoo.linear import CCA, RidgeCCA
from cca_zoo.nonparametric import KCCA
from cca_zoo.tree import XGBoostCCA

# Slow methods are tuned on at most this many rows, then refitted on all.
TUNE_ROWS = 1000
SCREEN = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
Views = list[np.ndarray]


def _tensor(view: np.ndarray) -> torch.Tensor:
    return torch.tensor(view, dtype=torch.float32, device=DEVICE)


class Sklearn:
    """A cca_zoo model."""

    def __init__(self, make: Callable[[Views], object]) -> None:
        self.make = make

    def fit(self, views: Views, seed: int) -> None:
        """Fit the model."""
        self.model = self.make(views).fit(views)

    def transform(self, views: Views) -> Views:
        """Scores of new rows."""
        return self.model.transform(views)


class Ace:
    """Cross-fitted ACE around any regressor."""

    def __init__(self, regressor: Callable[[int], object], **kwargs: object) -> None:
        self.regressor = regressor
        self.kwargs = {"init": "columns"} | kwargs

    def fit(self, views: Views, seed: int) -> None:
        """Fit the model."""
        width = max(v.shape[1] for v in views)
        reg = self.regressor(seed)
        if width > SCREEN:
            reg = make_pipeline(Screen(SCREEN), reg)
        self.model = ACE(reg, random_state=seed, **self.kwargs).fit_views(views)

    def transform(self, views: Views) -> Views:
        """Scores of new rows."""
        return self.model.transform(views)


class Screen(SelectKBest):
    """Keep the ``k`` features most correlated with the target, if wider."""

    def __init__(self, k: int = SCREEN) -> None:
        super().__init__(f_regression, k=k)

    def fit(self, X: np.ndarray, y: np.ndarray) -> Screen:
        """Fit the screen."""
        if X.shape[1] <= self.k:
            self.scores_ = np.ones(X.shape[1])
            self.n_features_in_ = X.shape[1]
            return self
        return super().fit(X, y)

    def _get_support_mask(self) -> np.ndarray:
        if len(self.scores_) <= self.k:
            return np.ones(len(self.scores_), dtype=bool)
        return super()._get_support_mask()


class FTTransformer(nn.Module):
    """A small FT-Transformer (Gorishniy et al. 2021): one token per feature."""

    def __init__(self, p: int, d: int, layers: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(p, d) / d**0.5)
        self.bias = nn.Parameter(torch.randn(p, d) / d**0.5)
        self.cls = nn.Parameter(torch.randn(1, 1, d) / d**0.5)
        block = nn.TransformerEncoderLayer(
            d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """One output per row."""
        tokens = x[:, :, None] * self.weight + self.bias
        cls = self.cls.expand(len(x), -1, -1)
        return self.head(self.blocks(torch.cat([cls, tokens], 1))[:, 0])


class Deep:
    """DCCAEY, early-stopped on the inner split; the refit reuses its step count."""

    MAX_STEPS = 600

    def __init__(
        self, encoder: Callable[[int], nn.Module], lr: float, decay: float
    ) -> None:
        self.encoder, self.lr, self.decay = encoder, lr, decay
        self.steps: int | None = None

    def fit(self, views: Views, seed: int, valid: Views | None = None) -> None:
        """Fit the model."""
        torch.manual_seed(seed)
        tensors = [_tensor(v) for v in views]
        model = DCCAEY(1, [self.encoder(v.shape[1]) for v in views])
        model.to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), self.lr, weight_decay=self.decay)
        gen = torch.Generator().manual_seed(seed)
        n, batch = len(tensors[0]), 256
        best, best_step, order, at = -np.inf, 0, torch.empty(0), 0
        steps = self.steps or self.MAX_STEPS
        self.model = model
        for step in range(1, steps + 1):
            if at + min(batch, n) > len(order):
                order, at = torch.randperm(n, generator=gen), 0
            idx = order[at : at + batch].to(DEVICE)
            at += batch
            model.train()
            opt.zero_grad()
            model.loss({"views": [t[idx] for t in tensors]})["objective"].backward()
            opt.step()
            if valid is not None and step % 20 == 0:
                score = heldout_corr(*self.transform(valid))[0]
                if score > best:
                    best, best_step = score, step
                elif step - best_step >= 100:
                    break
        if valid is not None:
            self.steps = best_step

    def transform(self, views: Views) -> Views:
        """Scores of new rows."""
        self.model.eval()
        with torch.no_grad():
            return [z.cpu().numpy() for z in self.model([_tensor(v) for v in views])]


def _grid(**axes: list[object]) -> list[dict[str, object]]:
    return [dict(zip(axes, values)) for values in itertools.product(*axes.values())]


def _tabicl(seed: int) -> TabICLRegressor:
    return TabICLRegressor(n_estimators=1, random_state=seed, n_jobs=1)


def _forest(leaf: int, features: float) -> Callable[[int], RandomForestRegressor]:
    return lambda seed: RandomForestRegressor(
        50, min_samples_leaf=leaf, max_features=features, random_state=seed
    )


def _gp(c: dict[str, object]) -> Callable[[Views], object]:
    return lambda views: GaussianProcessCCA(
        kernel=[RBF(c["scale"] * v.shape[1] ** 0.5) for v in views],
        alpha=c["alpha"],
        n_inducing=300,
        random_state=0,
    )


def _kcca(c: dict[str, object]) -> Callable[[Views], object]:
    return lambda views: KCCA(
        kernel="rbf",
        shrinkage=c["shrinkage"],
        gamma=[c["scale"] / v.shape[1] for v in views],
    )


def _c_cca() -> list[object]:
    """Configurations."""
    return [Sklearn(lambda v: CCA())]


def _c_ridgecca() -> list[object]:
    """Configurations."""
    return [
        Sklearn(lambda v, a=a: RidgeCCA(shrinkage=a)) for a in np.logspace(-3, 0, 8)
    ]


def _c_kcca() -> list[object]:
    """Configurations."""
    grid = _grid(shrinkage=[0.02, 0.1, 0.4, 0.8], scale=[0.3, 1.0])
    return [Sklearn(_kcca(c)) for c in grid]


def _c_gamcca() -> list[object]:
    """Configurations."""
    grid = _grid(sp=[1e-3, 1e-1, 1e1, 1e3], k=[6, 10])
    return [Sklearn(lambda v, c=c: GAMCCA(**c)) for c in grid]


def _c_gpcca() -> list[object]:
    """Configurations."""
    grid = _grid(scale=[0.5, 1.0, 2.0, 4.0], alpha=[0.01, 0.1])
    return [Sklearn(_gp(c)) for c in grid]


def _c_xgboostcca() -> list[object]:
    """Configurations."""
    grid = _grid(max_depth=[1, 3], n_estimators=[200, 1000], learning_rate=[0.05, 0.2])
    return [Sklearn(lambda v, c=c: XGBoostCCA(random_state=0, **c)) for c in grid]


def _c_dcca_mlp() -> list[object]:
    """Configurations."""
    return [
        Deep(
            lambda p, w=c["width"]: nn.Sequential(
                nn.Linear(p, w),
                nn.ReLU(),
                nn.Linear(w, w),
                nn.ReLU(),
                nn.Linear(w, 1),
            ),
            c["lr"],
            c["decay"],
        )
        for c in _grid(width=[32, 128], lr=[1e-3, 1e-2], decay=[1e-4, 1e-1])
    ]


def _c_dcca_ft() -> list[object]:
    """Configurations."""
    return [
        Deep(
            lambda p, d=c["d"], n=c["layers"]: FTTransformer(p, d, n),
            c["lr"],
            1e-4,
        )
        for c in _grid(d=[16, 32], layers=[1, 2], lr=[1e-3, 5e-3])
    ]


def _c_ace_rf() -> list[object]:
    """Configurations."""
    return [Ace(_forest(**c)) for c in _grid(leaf=[3, 20], features=[0.33, 1.0])]


def _c_ace_tfm() -> list[object]:
    """Configurations."""
    return [Ace(_tabicl)]


def _c_in_sample() -> list[object]:
    """Configurations."""
    return [Ace(_tabicl, folds=1)]


def _c_no_fold_centring() -> list[object]:
    """Configurations."""
    return [Ace(_tabicl, centre_folds=False)]


def _c_random_start() -> list[object]:
    """Configurations."""
    return [Ace(_tabicl, init="random")]


_CANDIDATES: dict[str, Callable[[], list[object]]] = {
    "CCA": _c_cca,
    "RidgeCCA": _c_ridgecca,
    "KCCA": _c_kcca,
    "GAMCCA": _c_gamcca,
    "GPCCA": _c_gpcca,
    "XGBoostCCA": _c_xgboostcca,
    "DCCA-MLP": _c_dcca_mlp,
    "DCCA-FT": _c_dcca_ft,
    "ACE-RF": _c_ace_rf,
    "ACE-TFM": _c_ace_tfm,
    "in-sample": _c_in_sample,
    "no fold-centring": _c_no_fold_centring,
    "random start": _c_random_start,
}


def candidates(name: str) -> list[object]:
    """The configurations of a method, as unfitted models."""
    return _CANDIDATES[name]()


def permutation_p(a: np.ndarray, b: np.ndarray, seed: int) -> float:
    """One-sided p-value of held-out scores' correlation, permuting test rows.

    Exact when the views are independent, because the fitted functions never
    saw the test rows.
    """
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    rng = np.random.default_rng(seed)
    null = np.array([a @ rng.permutation(b) for _ in range(999)])
    return float((1 + (null >= a @ b).sum()) / 1000)


def _tuning_score(model: object, inner: Views, valid: Views, seed: int) -> float:
    """Validation correlation of one configuration; NaN if it cannot be fitted.

    GaussianProcessCCA can raise on a numerically rank-deficient kernel (its
    rank threshold keeps a null direction); such a configuration is skipped.
    """
    with contextlib.suppress(np.linalg.LinAlgError):
        if isinstance(model, Deep):
            model.fit(inner, seed, valid)
        else:
            model.fit(inner, seed)
        return float(heldout_corr(*model.transform(valid))[0])
    return float("nan")


def evaluate(name: str, train: Views, test: Views, seed: int) -> dict[str, float]:
    """Tune, refit and score one method; returns the test correlation and times."""
    torch.set_num_threads(1)
    mean = [v.mean(0) for v in train]
    std = [v.std(0) + 1e-12 for v in train]
    train = [(v - m) / s for v, m, s in zip(train, mean, std)]
    test = [(v - m) / s for v, m, s in zip(test, mean, std)]
    models = candidates(name)
    start = time.perf_counter()
    best = models[0]
    if len(models) > 1:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(train[0]))[:TUNE_ROWS]
        cut = int(0.75 * len(order))
        inner = [v[order[:cut]] for v in train]
        valid = [v[order[cut:]] for v in train]
        scores = [_tuning_score(m, inner, valid, seed) for m in models]
        best = models[int(np.nanargmax(scores))]
    best.fit(train, seed)
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    scores = best.transform(test)
    transform_s = time.perf_counter() - start
    result = {
        "corr": float(heldout_corr(*scores)[0]),
        "p_value": permutation_p(scores[0][:, 0], scores[1][:, 0], seed),
        "fit_s": fit_s,
        "transform_s": transform_s,
    }
    if isinstance(best, Ace):
        result["train_corr"] = float(heldout_corr(*best.model.scores_)[0])
        result["n_iter"] = len(best.model.history_)
    return result
