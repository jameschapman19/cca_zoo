"""Why active trails direct: replace the model's beliefs with the truth.

Run from the project root, after the shards of both folders exist:

    python -m experiments.truth --title "..."

Merges two runs of ``experiments.exp2`` on the same confounded tasks, model and
seeds, at 32 rows per candidate: ``results/m6/eig_m32`` (active, random, direct)
and ``results/m6/truth`` (true_rows, true_gain, direct). The *direct* policy runs
in both and must agree. Writes ``truth.json`` and ``truth.png`` to
``results/m6/truth``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.exp2 import plot, summarise

RESULTS = Path(__file__).resolve().parents[1] / "results" / "m6"


def merged_shards() -> list[dict]:
    """Each shard's record with both runs' policies, checked to be paired."""
    shards = []
    for path in sorted((RESULTS / "eig_m32").glob("exp2_confounded_*.json")):
        model = json.loads(path.read_text())
        truth = json.loads((RESULTS / "truth" / path.name).read_text())
        for key in ("config", "panel", "shard", "shards", "checkpoint"):
            assert model[key] == truth[key], (path.name, key)
        a, b = (torch.tensor(s["result"]["direct"]["excess"]) for s in (model, truth))
        assert torch.allclose(a, b, atol=1e-4), f"{path.name}: direct differs"
        result = {p: model["result"][p] for p in ("active", "random")}
        shards.append({**truth, "result": result | truth["result"]})
    assert len(shards) == shards[0]["shards"], "a shard is missing"
    return shards


def main() -> None:
    """Merge, summarise and plot."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    shards = merged_shards()
    summary = summarise(shards)
    record = {"config": shards[0]["config"], "summary": summary}
    out = RESULTS / "truth"
    (out / "truth.json").write_text(json.dumps(record, indent=1))
    plot(summary, shards[0]["config"]["budget"], args.title, out / "truth.png")


if __name__ == "__main__":
    main()
