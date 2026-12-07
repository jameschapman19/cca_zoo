"""CCAPFN on data: fit on the rows of each view, then score new rows.

``fit`` pads the views to one width and runs the rows through the model once,
keeping each layer's keys and values, so ``transform`` scores any number of new
rows without running the fitted rows again. ``fit`` also distils the model's
scores of the fitted rows into linear weights per view, by least squares, so the
components can be read and applied without the model. ``r2_`` is the share of
each score the weights explain: below one where the model found nonlinear
components.

The model was trained on up to 256 rows and 32 features per view. It runs
beyond that, untested. Missing values (NaN) are allowed in ``fit``, not in
``transform``.

Run: python estimator.py run/ccapfn.pt   (a check on tasks from the prior)
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from model import CCAPFN
from prior import LINEAR, sample


class InContextCCA:
    """A CCAPFN checkpoint behind fit and transform, for one task at a time.

    After ``fit``: ``spectrum_`` (K, 3) holds the 10, 50 and 90% quantiles of
    each component's normalised eigenvalue (the canonical correlation, for two
    views); ``real_`` (K,) the probability each component is real;
    ``members_`` (K, M) the probability each view shares it; ``weights_`` and
    ``intercepts_``, per view, the linear map from raw features to scores.
    """

    def __init__(
        self, checkpoint: Path, device: str = "cpu", seed: int = 0, batch: int = 1024
    ) -> None:
        state = torch.load(checkpoint, map_location="cpu")
        args = state["args"]
        self.model = CCAPFN(args["d"], args["layers"], args["heads"])
        self.model.load_state_dict(state["model"])
        self.model.eval().to(device)
        self.device, self.seed, self.batch = torch.device(device), seed, batch

    def _table(
        self, views: Sequence[np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Views side by side, each padded to the widest: values, observed, columns."""
        if len({v.shape[0] for v in views}) != 1:
            raise ValueError("every view needs the same rows")
        width = max(v.shape[1] for v in views)
        values = np.zeros((views[0].shape[0], len(views) * width), np.float32)
        columns = np.zeros(len(views) * width, bool)
        for i, v in enumerate(views):
            values[:, i * width : i * width + v.shape[1]] = v
            columns[i * width : i * width + v.shape[1]] = True
        observed = ~np.isnan(values) & columns
        return tuple(
            torch.from_numpy(t)[None].to(self.device)
            for t in (np.nan_to_num(values), observed, columns)
        )

    @torch.inference_mode()
    def fit(self, views: Sequence[np.ndarray]) -> InContextCCA:
        """Run the rows of ``views`` (each rows x features) through the model."""
        self.widths_ = [v.shape[1] for v in views]
        values, observed, columns = self._table(views)
        torch.manual_seed(self.seed)  # the random view and column embeddings
        self.fitted_ = self.model.fit(values, observed, columns, len(views))
        self.spectrum_ = self.fitted_.quantiles[0].cpu().numpy()
        self.real_ = torch.sigmoid(self.fitted_.logits[0]).cpu().numpy()
        self.members_ = torch.sigmoid(self.fitted_.members[0]).cpu().numpy()
        complete = (observed | ~columns)[0].all(1).cpu().numpy()
        scores = self.transform([v[complete] for v in views])
        self.weights_, self.intercepts_, self.r2_ = [], [], []
        for v, s in zip(views, scores, strict=True):
            x = np.c_[v[complete], np.ones(complete.sum())].astype(np.float64)
            coef = np.linalg.lstsq(x, s, rcond=None)[0]
            residual = s - x @ coef
            self.weights_.append(coef[:-1])
            self.intercepts_.append(coef[-1])
            self.r2_.append(1 - residual.var(0) / s.var(0))
        self.r2_ = np.array(self.r2_)
        return self

    @torch.inference_mode()
    def transform(self, views: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Each view's scores (rows x K) for rows with every value present."""
        if [v.shape[1] for v in views] != self.widths_:
            raise ValueError(f"views must have the fitted widths {self.widths_}")
        values, observed, columns = self._table(views)
        if not bool((observed | ~columns).all()):
            raise ValueError("transform needs every value of every row")
        scores = [
            self.model.transform(self.fitted_, part)[0]
            for part in values.split(self.batch, 1)
        ]
        return list(torch.cat(scores, 1).float().cpu().numpy())

    def linear(self, views: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Each view's scores from the distilled linear weights alone."""
        return [
            v @ w + c
            for v, w, c in zip(views, self.weights_, self.intercepts_, strict=True)
        ]


def correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of matching columns of (rows, K) arrays."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def main() -> None:
    """Fit and transform tasks from the prior, as a check of the interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tasks", type=int, default=4)
    args = parser.parse_args()
    cca = InContextCCA(args.checkpoint)
    g = torch.Generator().manual_seed(7)
    tasks = sample(args.tasks, 128, 8, 2, 2048, g, exact=True, kind=LINEAR)
    for t in range(args.tasks):
        fit = [tasks.context[t, :, :8].numpy(), tasks.context[t, :, 8:].numpy()]
        new = [tasks.queries[t, :, :8].numpy(), tasks.queries[t, :, 8:].numpy()]
        start = time.perf_counter()
        cca.fit(fit)
        fitted = time.perf_counter()
        u, v = cca.transform(new)
        done = time.perf_counter()
        lu, lv = cca.linear(new)
        print(
            f"task {t}: true {np.round(tasks.strength[t].numpy(), 2)}"
            f" | median {np.round(cca.spectrum_[:, 1], 2)}"
            f" | P(real) {np.round(cca.real_, 2)}\n"
            f"  held-out corr {np.round(correlation(u, v), 2)}"
            f" | from linear weights {np.round(correlation(lu, lv), 2)}"
            f" | weights' R2 {np.round(cca.r2_.min(0), 2)}\n"
            f"  fit {1e3 * (fitted - start):.0f} ms on 128 rows,"
            f" transform {1e3 * (done - fitted):.0f} ms on {len(u)} rows"
        )


if __name__ == "__main__":
    main()
