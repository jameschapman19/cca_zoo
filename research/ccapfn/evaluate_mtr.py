"""Joint multi-target prediction on the Mulan collection: who captures the dependence?

Each table's targets are predicted jointly given its features, from a context of
its own rows, and every method returns joint samples of the targets for each
held-out row:

- ``independent``: TabPFN v2 per target, each target drawn on its own;
- ``chain_k``: TabPFN v2 as a chain in the k-th random order, each step fitted
  on the features and the earlier targets and fed the earlier *sampled* values;
- ``mixture``: the chains' samples pooled, an equal mixture over the random
  orders, itself a valid joint and order-robust for free;
- ``copula``: the independent marginals joined by a Gaussian copula whose
  correlation is estimated from out-of-fold PITs on the context;
- ``tabjoint``: TabJoint's conditional samples of the targets given the
  features. Its head takes at most 16 columns, so it sees the targets and the
  16 - T features most correlated with them; skipped where T > 14.

Targets are standardised by their context moments before scoring, so no target
swamps the rest. Scores per held-out row, lower better: CRPS per target, CRPS of
every pairwise difference and of the scaled sum (where a product of marginals
fails), the variogram score of order 0.5 (Scheuerer and Hamill 2015), and the
energy score, kept for reference only since it barely penalises a wrong
dependence structure (Pinson and Tastu 2013). Each table's residual dependence,
the mean absolute correlation of the out-of-fold normal scores of its targets
given the features, says how much there is to capture.

Run: python evaluate_mtr.py OUT --tables enb,slump
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

API = "https://www.openml.org/api/v1/json"
TABLES = {  # Mulan multi-target regression tables on OpenML
    "andro": 41474, "atp1d": 41475, "atp7d": 41476, "edm": 41477, "enb": 41478,
    "jura": 41479, "osales": 41482, "rf1": 41483, "rf2": 41484, "scm1d": 41485,
    "scm20d": 41486, "scpf": 41487, "sf1": 41488, "sf2": 41489, "slump": 41490,
    "wq": 41491,
}  # fmt: skip
CONTEXT, TEST, SAMPLES, ORDERS, SPLITS, FOLDS = 512, 64, 64, 4, 2, 5
FEATURES = 500  # TabPFN v2's tested feature count
ESTIMATORS = 2
TABJOINT_COLUMNS = 16


def _get(url: str) -> dict:
    out = subprocess.run(
        ["curl", "-sf", "-m", "120", url], capture_output=True, check=True
    )
    return json.loads(out.stdout)


def table(name: str, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    """Features (n, p) and targets (n, T) of a table's complete rows."""
    cache.mkdir(parents=True, exist_ok=True)
    meta = _get(f"{API}/data/{TABLES[name]}")["data_set_description"]
    path = cache / f"{TABLES[name]}.pq"
    if not path.exists():
        subprocess.run(
            ["curl", "-sf", "-m", "300", "-o", str(path), meta["parquet_url"]],
            check=True,
        )
    frame = pd.read_parquet(path)
    targets = meta["default_target_attribute"].split(",")
    features = frame.drop(columns=targets)
    named = features.select_dtypes(exclude="number").columns
    codes = {
        c: features[c].astype("category").cat.codes.replace(-1, np.nan) for c in named
    }
    features = features.assign(**codes).astype(float)  # categories as their codes
    features = features.loc[:, features.isna().mean() <= 0.1]
    features = features.loc[:, features.nunique() > 1]
    both = pd.concat([features, frame[targets].astype(float)], axis=1).dropna()
    return both[features.columns].to_numpy(float), both[targets].to_numpy(float)


def regressor() -> object:
    """A TabPFN v2 regressor on CPU."""
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, device="cpu", random_state=0, n_estimators=ESTIMATORS
    )


def predict(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> tuple:
    """TabPFN's bar logits (q, bars) for ``query`` and the bars' borders."""
    out = regressor().fit(x, y).predict(query, output_type="full")
    return out["logits"].double().cpu(), out["criterion"].borders.double().cpu()


def cdf(logits: torch.Tensor, borders: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each row's predictive CDF at y (q,), linear within a bar."""
    probs = logits.softmax(-1)
    cum = torch.cat(
        [torch.zeros(len(probs), 1, dtype=probs.dtype), probs.cumsum(-1)], -1
    )
    i = (torch.searchsorted(borders, y.contiguous()) - 1).clamp(0, len(borders) - 2)
    within = ((y - borders[i]) / (borders[i + 1] - borders[i])).clamp(0, 1)
    rows = torch.arange(len(y))
    return cum[rows, i] + within * probs[rows, i]


def icdf(logits: torch.Tensor, borders: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Each row's predictive quantiles at u (q, k), linear within a bar."""
    probs = logits.softmax(-1)
    cum = probs.cumsum(-1)
    i = torch.searchsorted(cum, u.contiguous()).clamp(0, probs.shape[1] - 1)
    before = torch.cat([torch.zeros(len(cum), 1, dtype=cum.dtype), cum], -1).gather(
        1, i
    )
    share = ((u - before) / probs.gather(1, i)).clamp(0, 1)
    return borders[i] + share * (borders[i + 1] - borders[i])


def draw(
    logits: torch.Tensor, borders: torch.Tensor, k: int, g: torch.Generator
) -> torch.Tensor:
    """Draw k (q, k) from each row's predictive distribution."""
    u = torch.rand(len(logits), k, generator=g, dtype=torch.float64)
    return icdf(logits, borders, u.clamp(1e-6, 1 - 1e-6))


def independent(
    xc: np.ndarray, yc: np.ndarray, xq: np.ndarray, g: torch.Generator
) -> tuple[np.ndarray, list]:
    """Samples (m, S, T) with every target drawn alone, and each target's bars."""
    bars = [predict(xc, yc[:, j], xq) for j in range(yc.shape[1])]
    drawn = np.stack([draw(*b, SAMPLES, g).numpy() for b in bars], -1)
    return drawn, bars


def chain(
    xc: np.ndarray,
    yc: np.ndarray,
    xq: np.ndarray,
    order: np.ndarray,
    g: torch.Generator,
) -> np.ndarray:
    """Samples (m, S, T) from TabPFN chained in ``order``, fed sampled values."""
    m, t = len(xq), yc.shape[1]
    out = np.zeros((m * SAMPLES, t))
    query = np.repeat(xq, SAMPLES, 0)
    for step, j in enumerate(order):
        before = list(order[:step])
        logits, borders = predict(
            np.c_[xc, yc[:, before]], yc[:, j], np.c_[query, out[:, before]]
        )
        out[:, j] = draw(logits, borders, 1, g)[:, 0].numpy()
    return out.reshape(m, SAMPLES, t)


def copula(
    xc: np.ndarray, yc: np.ndarray, bars: list, g: torch.Generator
) -> tuple[np.ndarray, float]:
    """Samples (m, S, T) joining ``bars`` by a Gaussian copula fitted out of fold.

    Also the residual dependence: the mean absolute off-diagonal correlation of
    the context targets' out-of-fold normal scores.
    """
    n, t = yc.shape
    folds = np.arange(n) % FOLDS
    z = np.zeros((n, t))
    for f in range(FOLDS):
        held = folds == f
        for j in range(t):
            logits, borders = predict(xc[~held], yc[~held, j], xc[held])
            u = cdf(logits, borders, torch.from_numpy(yc[held, j]))
            z[held, j] = norm.ppf(u.clamp(1e-4, 1 - 1e-4).numpy())
    corr = np.corrcoef(z.T)
    off = np.abs(corr[~np.eye(t, dtype=bool)]).mean()
    chol = np.linalg.cholesky(0.99 * corr + 0.01 * np.eye(t))
    m = len(bars[0][0])
    white = torch.randn(m, SAMPLES, t, generator=g, dtype=torch.float64).numpy()
    u = torch.from_numpy(norm.cdf(white @ chol.T)).clamp(1e-6, 1 - 1e-6)
    drawn = np.stack([icdf(*bars[j], u[..., j]).numpy() for j in range(t)], -1)
    return drawn, float(off)


def tabjoint(
    model: torch.nn.Module, xc: np.ndarray, yc: np.ndarray, xq: np.ndarray, seed: int
) -> np.ndarray:
    """Samples (m, S, T) of TabJoint's targets given the most related features."""
    from api import TableJoint

    t = yc.shape[1]
    keep = TABJOINT_COLUMNS - t
    related = np.abs(np.nan_to_num(
        np.corrcoef(np.c_[xc, yc].T)[: xc.shape[1], xc.shape[1]:]
    )).mean(1)  # fmt: skip
    picked = np.argsort(-related)[:keep]
    names = [f"x{i}" for i in picked] + [f"y{j}" for j in range(t)]
    joint = TableJoint.fit(model, pd.DataFrame(np.c_[xc[:, picked], yc], columns=names))
    query = np.c_[
        np.repeat(xq[:, picked], SAMPLES, 0), np.full((len(xq) * SAMPLES, t), np.nan)
    ]
    drawn = joint.impute(pd.DataFrame(query, columns=names), seed)
    return drawn[names[len(picked) :]].to_numpy().reshape(len(xq), SAMPLES, t)


def crps(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample CRPS (m,) of samples (m, S) at y (m,)."""
    s = np.sort(samples, 1)
    k = s.shape[1]
    spread = (2 * np.arange(1, k + 1) - k - 1) @ s.T / k**2
    return np.abs(samples - y[:, None]).mean(1) - spread


def scores(samples: np.ndarray, y: np.ndarray) -> dict[str, list[float]]:
    """Per-row scores of joint samples (m, S, T) at targets y (m, T)."""
    t = samples.shape[2]
    i, j = np.triu_indices(t, 1)
    marginal = np.mean([crps(samples[..., a], y[:, a]) for a in range(t)], 0)
    diff = np.mean(
        [
            crps(samples[..., a] - samples[..., b], y[:, a] - y[:, b])
            for a, b in zip(i, j)
        ],
        0,
    )
    total = crps(samples.sum(-1) / np.sqrt(t), y.sum(-1) / np.sqrt(t))
    observed = np.abs(y[:, i] - y[:, j]) ** 0.5
    expected = (np.abs(samples[..., i] - samples[..., j]) ** 0.5).mean(1)
    variogram = ((observed - expected) ** 2).mean(-1)
    near = np.linalg.norm(samples - y[:, None], axis=-1).mean(1)
    half = SAMPLES // 2
    apart = np.linalg.norm(
        samples[:, :half] - samples[:, half : 2 * half], axis=-1
    ).mean(1)
    energy = (near - 0.5 * apart) / np.sqrt(t)
    out = {
        "crps": marginal,
        "diff": diff,
        "sum": total,
        "variogram": variogram,
        "energy": energy,
    }
    return {k: [round(float(v), 5) for v in a] for k, a in out.items()}


def main() -> None:
    """Score every method on the named tables, writing as each split finishes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--tables", required=True, help="comma-separated names")
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument(
        "--tabjoint", help="TabJoint checkpoint, as evaluate_joint.load takes"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=float("inf"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = None
    if args.tabjoint:
        from evaluate_joint import load

        model = load(Path(args.tabjoint))
    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    started = time.time()
    for name in args.tables.split(","):
        x, y = table(name, Path(args.cache))
        for split in range(SPLITS):
            key = f"{name}/{split}"
            if key in results:
                continue
            assert (time.time() - started) / 60 < args.minutes, "out of time"
            rng = np.random.default_rng([sum(map(ord, name)), split])
            order = rng.permutation(len(x))
            test = min(TEST, len(x) // 3)
            q, c = order[:test], order[test : test + CONTEXT]
            # the chain's last step sees every feature plus all but one target
            columns = rng.permutation(x.shape[1])[: FEATURES - y.shape[1] + 1]
            mean, std = y[c].mean(0), y[c].std(0, ddof=1)
            assert (std > 0).all(), f"{name}: a constant target in the context"
            xc, xq = x[np.ix_(c, columns)], x[np.ix_(q, columns)]
            yc, yq = (y[c] - mean) / std, (y[q] - mean) / std
            g = torch.Generator().manual_seed(int(rng.integers(2**31)))
            t0 = time.time()
            samples, bars = independent(xc, yc, xq, g)
            found = {"independent": scores(samples, yq)}
            drawn, dependence = copula(xc, yc, bars, g)
            found["copula"] = scores(drawn, yq)
            chains = []
            for k in range(ORDERS):
                chains.append(chain(xc, yc, xq, rng.permutation(yc.shape[1]), g))
                found[f"chain_{k}"] = scores(chains[-1], yq)
            share = SAMPLES // ORDERS
            pooled = np.concatenate(
                [s[:, k * share : (k + 1) * share] for k, s in enumerate(chains)], 1
            )
            found["mixture"] = scores(pooled, yq)
            if model is not None and yc.shape[1] <= TABJOINT_COLUMNS - 2:
                found["tabjoint"] = scores(tabjoint(model, xc, yc, xq, split), yq)
            results[key] = {
                "scores": found, "dependence": round(dependence, 4),
                "targets": yc.shape[1], "features": xc.shape[1], "context": len(c),
                "test": test, "minutes": round((time.time() - t0) / 60, 2),
            }  # fmt: skip
            out.write_text(json.dumps(results))
            mean_scores = {
                k: round(float(np.mean(v["diff"])), 4) for k, v in found.items()
            }
            print(key, "dependence", round(dependence, 3), "diff CRPS", mean_scores,
                  results[key]["minutes"], "min", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
