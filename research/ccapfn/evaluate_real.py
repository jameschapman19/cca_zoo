"""Evaluate joint-head checkpoints on real tables from OpenML-CTR23.

Real tables have no known density, but the difference between two models'
held-out log-likelihoods is the difference between their KL divergences from
the truth, so the models are scored against the cross-validated Gaussian
copula instead (positive lead = the model is better), on the same three queries
as the synthetic evaluation: whole rows, the second view given the first, and
one column given all the others.

Each table keeps its numeric columns that look continuous (at least 50 distinct
values, none taking over 5% of rows), less those OpenML marks as ignored or row
ids and any whose rank correlation with an earlier kept column exceeds 0.999
(an exact copy makes the true density singular), standardised. With
``--discrete`` it keeps every numeric column with at least 3 values, none over
half the rows: counts, ratings and rounded measurements too. Columns a task's
context shows tying on a lattice are then scored as probabilities of their
levels by every scorer, and the joint heads are compared with each other and
chained TabPFN, the copula having no exact form for levels. A task draws a
random subset of those columns, splits it into two views (2 to 4 columns each
for width 4, 5 to 8 for width 8, as in training), and draws random context and
held-out rows: 256 per task, or the first ``--held-out`` of them.

Run: python evaluate_real.py --model anchored=a/joint.pt --model ctrlK1=k/joint.pt
Add ``--baseline mixture --baseline tabpfn`` for density_baselines' scorers, and
``--shard 0/3`` to score every third table only, to split a run across machines.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import copula
import density_baselines
import numpy as np
import pandas as pd
import torch
from evaluate_joint import load, queries, scores
from joint import JointPFN, with_lattice
from masked import MaskedPFN
from tabjoint import TabJoint

SUITE = 353  # OpenML-CTR23
API = "https://www.openml.org/api/v1/json"
VIEWS, WIDTHS, ROWS, HELD_OUT = 2, (4, 8), (32, 64, 128, 256), 256
LOW = {4: 2, 8: 5}  # fewest columns per view at each width, as in training
DUPLICATE = 0.999  # rank correlation above which a column copies an earlier one


@dataclass
class Table:
    """A batch of two-view tasks cut from one real table, padded like prior.Tasks."""

    context: torch.Tensor  # (b, n, 2P)
    observed: torch.Tensor  # (b, n, 2P)
    queries: torch.Tensor  # (b, m, 2P)
    columns: torch.Tensor  # (b, 2P)

    def __getitem__(self, index: slice) -> Table:
        """The tasks ``index`` picks."""
        return Table(*(v[index] for v in vars(self).values()))

    def to(self, device: torch.device) -> Table:
        """The same tasks on ``device``."""
        return Table(*(v.to(device) for v in vars(self).values()))


def _get(url: str) -> dict:
    """A JSON document from OpenML's API."""
    return json.loads(subprocess.run(
        ["curl", "-sf", "-m", "60", url], capture_output=True, text=True, check=True
    ).stdout)  # fmt: skip


def fetch(cache: Path) -> dict[str, tuple[Path, set[str]]]:
    """Every suite table as parquet in ``cache``, by name, with its ignored columns.

    OpenML's ignored and row-id columns are identifiers or leak the target.
    """
    cache.mkdir(parents=True, exist_ok=True)
    found = {}
    for i in _get(f"{API}/study/{SUITE}")["study"]["data"]["data_id"]:
        path = cache / f"{i}.pq"
        meta = _get(f"{API}/data/{i}")["data_set_description"]
        if not path.exists():
            subprocess.run(
                ["curl", "-sf", "-m", "300", "-o", str(path), meta["parquet_url"]],
                check=True,
            )
        ignored = meta.get("ignore_attribute") or []
        ignored = [ignored] if isinstance(ignored, str) else ignored
        found[meta["name"]] = path, {*ignored, meta.get("row_id_attribute")}
    return found


def continuous(
    frame: pd.DataFrame, ignored: set[str], discrete: bool = False
) -> np.ndarray:
    """The table's numeric columns, complete rows, standardised.

    Continuous-looking ones only, unless ``discrete``.
    """
    numeric = frame.drop(columns=ignored & {*frame}).select_dtypes("number")
    numeric = numeric.loc[:, numeric.isna().mean() <= 0.1]
    fewest, most = (3, 0.5) if discrete else (50, 0.05)
    keep = [
        c
        for c in numeric
        if numeric[c].nunique() >= fewest
        and numeric[c].value_counts(normalize=True).iloc[0] <= most
    ]
    complete = numeric[keep].dropna()
    ranks = complete.rank().corr().abs().to_numpy()
    distinct = []
    for i in range(len(keep)):
        if all(ranks[i, j] <= DUPLICATE for j in distinct):
            distinct.append(i)
    data = complete.iloc[:, distinct].to_numpy(np.float64)
    data = (data - data.mean(0)) / data.std(0)
    assert np.isfinite(data).all()
    return data


def tasks(
    data: np.ndarray,
    width: int,
    rows: int,
    b: int,
    g: np.random.Generator,
    held: int = HELD_OUT,
) -> Table:
    """``b`` tasks of ``rows`` context rows and the first ``held`` held-out rows."""
    used = min(2 * width, data.shape[1])
    first = (used + 1) // 2
    context = np.zeros((b, rows, VIEWS * width))
    held_out = np.zeros((b, held, VIEWS * width))
    columns = np.zeros((b, VIEWS * width), bool)
    slots = np.r_[np.arange(first), width + np.arange(used - first)]
    for i in range(b):
        picked = g.permutation(data.shape[1])[:used]
        order = g.permutation(data.shape[0])[: rows + max(held, HELD_OUT)]
        x = data[np.ix_(order, picked)]
        context[i][:, slots] = x[:rows]
        held_out[i][:, slots] = x[rows : rows + held]
        columns[i, slots] = True
    columns_t = torch.from_numpy(columns)
    return Table(
        torch.from_numpy(context).float(),
        columns_t[:, None].expand(b, rows, -1).clone(),
        torch.from_numpy(held_out).float(),
        columns_t,
    )


@torch.no_grad()
def evaluate(
    models: dict[str, JointPFN | MaskedPFN | TabJoint],
    tables: dict[str, np.ndarray],
    b: int,
    chunk: int,
    held: int = HELD_OUT,
    baselines: dict[str, Callable] | None = None,
    device: torch.device = torch.device("cpu"),
    discrete: bool = False,
) -> dict:
    """Mean log-likelihood per cell for every scorer, query, table, width and size.

    ``se`` holds the standard error over tasks of each scorer's lead over the
    reference, the copula or with ``discrete`` the first scorer, and ``tasks``
    every task's score, so runs on the same tasks can be paired. ``baselines``
    maps labels to scorers like density_baselines.mixture.
    """
    baselines = baselines or {}
    reference = next(iter((*models, *baselines))) if discrete else "copula"
    assert not discrete or {*baselines} <= {"tabpfn"}, "only the chain scores levels"
    flag = {"discrete": True} if discrete else {}
    results = {}
    for (name, data), width, rows in (
        (t, w, r) for t in tables.items() for w in WIDTHS for r in ROWS
    ):
        if data.shape[1] < 2 * LOW[width]:
            continue
        seed = [sum(map(ord, name)), width, rows]
        t = tasks(data, width, rows, b, np.random.default_rng(seed), held)
        hidden = queries(t, width)
        found = {k: [] for k in ((), ("copula",))[not discrete] + (*models, *baselines)}
        for i in range(0, b, chunk):
            part = t[i : i + chunk]
            masks = {k: v[i : i + chunk] for k, v in hidden.items()}
            if not discrete:
                fitted = copula.fit(part.context, part.observed.any(2), part.columns)
                found["copula"].append(scores(fitted, part, masks))
            on = part.to(device)
            on_masks = {k: v.to(device) for k, v in masks.items()}
            for label, model in models.items():
                label_seed = [*seed, i, sum(map(ord, label))]
                torch.manual_seed(
                    int(np.random.default_rng(label_seed).integers(2**31))
                )
                joint = model(on.context, on.observed, on.columns, VIEWS)
                if discrete:
                    joint = with_lattice(joint, on.context, on.observed, on.columns)
                found[label].append(
                    {k: v.cpu() for k, v in scores(joint, on, on_masks).items()}
                )
            for label, scorer in baselines.items():
                g = np.random.default_rng([*seed, i, sum(map(ord, label))])
                found[label].append(scorer(part, width, g, **flag))
        merged = {
            k: {q: torch.cat([f[q] for f in parts]) for q in parts[0]}
            for k, parts in found.items()
        }
        cell = {
            "columns": int(min(2 * width, data.shape[1])),
            "loglik": {
                k: {q: float(v.mean()) for q, v in value.items()}
                for k, value in merged.items()
            },
            "se": {
                k: {
                    q: float((v - merged[reference][q]).std() / b**0.5)
                    for q, v in merged[k].items()
                }
                for k in (*models, *baselines)
                if k != reference
            },
            "tasks": {
                k: {q: [round(float(x), 5) for x in v] for q, v in value.items()}
                for k, value in merged.items()
            },
        }
        results[f"{name}/{width}/{rows}"] = cell
        print(f"{name}/{width}/{rows}", json.dumps(cell["loglik"]), flush=True)
    return results


def main() -> None:
    """Parse arguments, fetch the suite, evaluate and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", action="append", default=[], help="LABEL=path/joint.pt"
    )
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        choices=("mixture", "tabpfn", "tabpfn_copula", "tabpfn_kernel"),
    )
    parser.add_argument("--shard", default="0/1", help="i/n: every nth table from i")
    parser.add_argument("--tasks", type=int, default=32, help="tasks per cell")
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--cache", default="openml_cache")
    parser.add_argument("--out", default="eval_real")
    parser.add_argument("--device", default="cpu", help="where the models run")
    parser.add_argument(
        "--held-out", type=int, default=HELD_OUT, help="held-out rows per task"
    )
    parser.add_argument(
        "--discrete", action="store_true", help="keep and score discrete columns"
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    models = {
        label: load(Path(path)).to(device)
        for label, path in (m.split("=", 1) for m in args.model)
    }
    tables = {}
    shard, shards = map(int, args.shard.split("/"))
    found = sorted(fetch(Path(args.cache)).items())[shard::shards]
    for name, (path, ignored) in found:
        data = continuous(pd.read_parquet(path), ignored, args.discrete)
        if data.shape[1] >= 2 * LOW[WIDTHS[0]]:
            assert len(data) >= ROWS[-1] + HELD_OUT, name
            tables[name] = data
    print(f"{len(tables)} tables:", {k: v.shape for k, v in tables.items()}, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    baselines = {k: getattr(density_baselines, k) for k in args.baseline}
    result = evaluate(
        models, tables, args.tasks, args.chunk, args.held_out, baselines, device,
        args.discrete,
    )  # fmt: skip
    (out / "evaluation.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
