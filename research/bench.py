"""Run the benchmark, appending one JSON line per (cell, method, seed).

Finished jobs are skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from data import download, load
from joblib import Parallel, delayed

RESULTS = Path(__file__).parent / "results.jsonl"
SEEDS = range(10)
BASELINES = [
    "CCA", "RidgeCCA", "KCCA", "GAMCCA", "GPCCA", "XGBoostCCA", "DCCA-MLP", "DCCA-FT",
]  # fmt: skip
ALL = [*BASELINES, "ACE-RF", "ACE-TFM"]
ABLATIONS = ["in-sample", "no fold-centring", "random start", "ACE-TFM"]


def synthetic(kind: str, n: int, p: int = 10, rho: float = 0.6) -> dict:
    return {"kind": kind, "n": n, "p": p, "rho": rho}


def jobs() -> list[tuple[str, dict, str, int]]:
    out = []

    def add(experiment, cell, methods, seeds=SEEDS):
        out.extend((experiment, cell, m, s) for m in methods for s in seeds)

    for kind in ("linear", "additive", "interaction"):
        for n in (100, 300, 1000, 3000):
            add("regimes", synthetic(kind, n), ALL)
    for kind in ("linear", "additive"):
        for p in (5, 50, 500, 2500):
            drop = {"DCCA-FT"} if p >= 500 else set()
            drop |= {"GAMCCA"} if p >= 2500 else set()
            add("width", synthetic(kind, 300, p), [m for m in ALL if m not in drop])
    for n in (300, 1000):
        add("warped", {"kind": "warped", "n": n}, ALL)
    for n in (100, 300, 1000):
        add("null", synthetic("linear", n, rho=0.0), ALL)
        add("null", synthetic("linear", n, rho=0.0), ["ACE-TFM"], range(10, 20))
    for kind, sizes in (
        ("citeseq", (300, 1000, 3000)),
        ("breast", (150,)),
        ("mfeat", (300, 1000)),
    ):
        for n in sizes:
            add("real", {"kind": kind, "n": n}, ALL)
    for cell in (
        synthetic("linear", 200, rho=0.0),
        synthetic("linear", 200, rho=0.5),
        synthetic("interaction", 300),
        synthetic("additive", 300),
    ):
        add("ablation", cell, ABLATIONS)
    return out


def key(experiment: str, cell: dict, method: str, seed: int) -> str:
    return json.dumps([experiment, cell, method, seed], sort_keys=True)


def run(job: tuple[str, dict, str, int]) -> dict:
    from methods import evaluate

    experiment, cell, method, seed = job
    train, test = load(cell, seed)
    return {
        "key": key(*job),
        "experiment": experiment,
        **cell,
        "method": method,
        "seed": seed,
        **evaluate(method, train, test, seed),
    }


def cost(job: tuple[str, dict, str, int]) -> float:
    """Rough relative cost, so that cheap jobs finish first."""
    _, cell, method, _ = job
    weight = {"ACE-TFM": 100, "ACE-RF": 60, "DCCA-FT": 30, "KCCA": 8, "GPCCA": 6}
    return weight.get(method, 1) * cell["n"] * max(cell.get("p", 10), 10) ** 0.3


def main(experiments: list[str]) -> None:
    download()
    done = set()
    if RESULTS.exists():
        done = {json.loads(line)["key"] for line in RESULTS.open()}
    todo = [j for j in jobs() if key(*j) not in done and j[0] in experiments]
    todo.sort(key=cost)
    pool = Parallel(n_jobs=4, return_as="generator_unordered", batch_size=1)
    with RESULTS.open("a") as f:
        for i, result in enumerate(pool(delayed(run)(j) for j in todo)):
            f.write(json.dumps(result) + "\n")
            f.flush()
            if i % 20 == 0:
                sys.stdout.write(f"{i + 1}/{len(todo)}\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1:] or ["ablation", "null", "regimes", "warped", "real", "width"])
