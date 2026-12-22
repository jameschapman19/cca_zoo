"""Run the benchmark, appending one JSON line per (cell, method, seed).

Finished jobs are skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from data import download, load
from joblib import Parallel, delayed

RESULTS = Path(__file__).parent / "results.jsonl"
# To spread a run over machines: BENCH_METHODS is a comma-separated subset,
# BENCH_SHARD is "i/n", BENCH_OUT collects this process's results elsewhere and
# BENCH_JOBS sets the number of worker processes.
SEEDS = range(10)
BASELINES = [
    "CCA", "RidgeCCA", "KCCA", "GAMCCA", "GPCCA", "XGBoostCCA", "DCCA-MLP", "DCCA-FT",
]  # fmt: skip
ALL = [*BASELINES, "ACE-RF", "ACE-TFM"]
ABLATIONS = ["in-sample", "no fold-centring", "random start", "ACE-TFM"]


def synthetic(kind: str, n: int, p: int = 10, rho: float = 0.6) -> dict:
    """A cell of ``problems.signal``."""
    return {"kind": kind, "n": n, "p": p, "rho": rho}


Job = tuple[str, dict, str, int]


def _cross(
    experiment: str, cell: dict, methods: list[str], seeds: range = SEEDS
) -> list[Job]:
    return [(experiment, cell, m, s) for m in methods for s in seeds]


def _synthetic_jobs() -> list[Job]:
    out = []
    for kind in ("linear", "additive", "interaction"):
        for n in (100, 300, 1000, 3000):
            out += _cross("regimes", synthetic(kind, n), ALL)
    for kind in ("linear", "additive"):
        for p in (5, 50, 500, 2500):
            # Attention over 500 tokens is too slow here, and GAMCCA's spline
            # basis (10 columns a feature) exhausts memory.
            drop = {"DCCA-FT", "GAMCCA"} if p >= 500 else set()
            methods = [m for m in ALL if m not in drop]
            out += _cross("width", synthetic(kind, 300, p), methods)
    for n in (300, 1000):
        out += _cross("warped", {"kind": "warped", "n": n}, ALL)
    for n in (100, 300, 1000):
        out += _cross("null", synthetic("linear", n, rho=0.0), ALL)
        cell = synthetic("linear", n, rho=0.0)
        out += _cross("null", cell, ["ACE-TFM"], range(10, 20))
    return out


def jobs() -> list[Job]:
    """Every job of the benchmark."""
    out = _synthetic_jobs()
    real = {"citeseq": (300, 1000, 3000), "breast": (150,), "mfeat": (300, 1000)}
    for kind, sizes in real.items():
        for n in sizes:
            out += _cross("real", {"kind": kind, "n": n}, ALL)
    for cell in (
        synthetic("linear", 200, rho=0.0),
        synthetic("linear", 200, rho=0.5),
        synthetic("interaction", 300),
        synthetic("additive", 300),
    ):
        out += _cross("ablation", cell, ABLATIONS)
    return out


def key(experiment: str, cell: dict, method: str, seed: int) -> str:
    """Identifier of a job, to skip it once done."""
    return json.dumps([experiment, cell, method, seed], sort_keys=True)


def run(job: tuple[str, dict, str, int]) -> dict:
    """Run one job."""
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
    """Run the unfinished jobs of the named experiments."""
    download()
    out = Path(os.environ.get("BENCH_OUT", RESULTS))
    done = set()
    for path in (RESULTS, out):
        if path.exists():
            done |= {json.loads(line)["key"] for line in path.open()}
    methods = os.environ.get("BENCH_METHODS")
    todo = [j for j in jobs() if key(*j) not in done and j[0] in experiments]
    if methods:
        todo = [j for j in todo if j[2] in methods.split(",")]
    todo.sort(key=cost)
    shard, shards = map(int, os.environ.get("BENCH_SHARD", "0/1").split("/"))
    todo = todo[shard::shards]
    pool = Parallel(
        n_jobs=int(os.environ.get("BENCH_JOBS", "4")),
        return_as="generator_unordered",
        batch_size=1,
    )
    with out.open("a") as f:
        for i, result in enumerate(pool(delayed(run)(j) for j in todo)):
            f.write(json.dumps(result) + "\n")
            f.flush()
            if i % 20 == 0:
                sys.stdout.write(f"{i + 1}/{len(todo)}\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1:] or ["ablation", "null", "regimes", "warped", "real", "width"])
