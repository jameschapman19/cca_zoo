# ruff: noqa: E501
"""The residual objective against the others: overlap test and product trap."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from overlap import kappa

HERE = Path(__file__).parent


def load(name: str) -> list[dict]:
    """The rows of one results file."""
    return [json.loads(line) for line in (HERE / name).read_text().splitlines()]


shifts = [0.0, 0.5, 1.0, 2.0]
x = np.array([kappa(a) for a in shifts])
overlap, sigreg, residual = map(
    load, ["overlap.jsonl", "sigreg.jsonl", "residual.jsonl"]
)
series = {
    "EY on residuals": ("#257de0", [
        [r["match"][1][1] for r in residual if r["case"] == f"{a:g}"] for a in shifts]),
    "LeJEPA, λ = 0.05": ("#f47230", [
        [r["match"][1][1]
            for r in sigreg
            if (r["case"], r["mode"]) == (f"{a:g}", "lejepa 0.05")]
        for a in shifts]),
    "κ inside EY": ("#8e6bbf", [
        [r["u2"] for r in overlap if r["a"] == a and r["mode"] == "free"] for a in shifts]),
    "plain EY": ("#666666", [
        [r["u2"] for r in overlap if r["a"] == a and r["mode"] == "0"] for a in shifts]),
}  # fmt: skip
fig, (left, right) = plt.subplots(1, 2, figsize=(12.3, 5.4), layout="constrained")
for label, (colour, values) in series.items():
    left.plot(x, np.median(values, 1), "o-", color=colour, label=label, ms=7)
    left.plot(np.repeat(x, 5), np.ravel(values), ".", color=colour, alpha=0.4)
left.set_title("two components: is the real second one found?", size=12)
left.set_xlabel("alignment κ of the two associations' gradients")
left.set_ylabel("|correlation| with it, held out")
left.legend(frameon=False, loc="center left")

rows = load("residual_k.jsonl")
for offset, linear, colour, label in [
    (-0.2, True, "#666666", "linear deflation"),
    (0.2, False, "#257de0", "EY on residuals"),
]:
    values = np.array([np.diag(r["match"]) for r in rows
                       if r["case"] == "trap" and r["linear"] == linear])  # fmt: skip
    right.bar(
        np.arange(3) + offset, np.median(values, 0), 0.38, color=colour, label=label
    )
    for k in range(3):
        right.plot(np.full(len(values), k + offset), values[:, k], "k.", alpha=0.5)
right.set_xticks(range(3), ["1st\nr = 0.9", "2nd\nr = 0.8", "3rd\nr = 0.5"])
right.set_title("three components with a product and square trap", size=12)
right.set_ylabel("|correlation| with the matching latent")
right.legend(frameon=False, loc="upper center", ncol=2)
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(-0.03, 1.05)
right.set_ylim(0, 1.18)
fig.savefig(HERE / "figures" / "residual.png", dpi=200)
