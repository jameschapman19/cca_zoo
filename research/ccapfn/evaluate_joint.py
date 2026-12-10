"""Evaluate joint-head checkpoints against exact densities and the Gaussian copula.

For each kind, view width (4, 8) and context size (32 to 256), fresh two-view
tasks are scored on 256 held-out rows by three queries:

* whole rows, log p(x), against the exact density: excess nats per cell;
* the second view given the first, against the exact conditional;
* one column given all the others, which is single-target regression. Its exact
  conditional has no closed form, so it is compared with the copula only.

Every model is also compared with a cross-validated Gaussian copula fitted to
the same context (positive lead = the model is better), and its consistency is
checked: integrating a column out numerically must match the closed-form
marginal.

Run: python evaluate_joint.py --model K1=run_k1/joint.pt --model K4=run_k4/joint.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import fields, replace
from pathlib import Path

import copula
import torch
from joint import EDGE, Joint, JointPFN
from prior import KINDS, Tasks, sample

VIEWS, WIDTHS, ROWS = 2, (4, 8), (32, 64, 128, 256)


def load(path: Path) -> JointPFN:
    """A trained JointPFN from its checkpoint, in evaluation mode."""
    state = torch.load(path, map_location="cpu")
    a = state["args"]
    model = JointPFN(
        a["d"], a["layers"], a["heads"], a["components"], a["rank"],
        head=a.get("head", "columns"), steps=a.get("em_steps", 2),
    )  # fmt: skip
    model.load_state_dict(state["model"])
    return model.eval()


def queries(t: Tasks, width: int) -> dict[str, torch.Tensor]:
    """Hidden-cell masks (b, 1, c): the second view, and its first column alone."""
    view = t.columns.clone()
    view[:, :width] = False
    single = torch.zeros_like(t.columns)
    single[:, width] = True
    return {"given": view[:, None], "single": single[:, None]}


def scores(
    scorer: Joint | copula.Copula, t: Tasks, hidden: dict
) -> dict[str, torch.Tensor]:
    """Mean log p per cell (b,) for whole rows and each hidden-cell query."""
    x = t.queries.double() if isinstance(scorer, copula.Copula) else t.queries
    out = {"joint": scorer.log_prob(x).double().mean(1) / t.columns.sum(1)}
    for name, mask in hidden.items():
        given = scorer.conditional(x, mask).double().mean(1)
        out[name] = given / mask[:, 0].sum(1)
    return out


def as_double(joint: Joint) -> Joint:
    """The same joint with its floating-point parameters in float64."""
    return Joint(
        *(
            v.double() if v.is_floating_point() else v
            for v in (getattr(joint, f.name) for f in fields(joint))
        )
    )


def consistency(joint: Joint, row: torch.Tensor, column: int) -> torch.Tensor:
    """|log of the numerical integral over one column - its closed form| (b,).

    The grid in that column covers warped values out to nine standard
    deviations beyond every component, densely inside the warp's bins.
    """
    joint, row = as_double(joint), row.double()
    edges = torch.tensor([-EDGE, EDGE], dtype=torch.float64)[None, :, None]
    z, _ = joint.warp(joint.mean[:, None] + joint.std[:, None] * edges)
    sd = ((joint.loading**2).sum(-1) + joint.noise).sqrt()
    reach = float((joint.mu.abs() + 9 * sd).amax())
    lo = -EDGE - (reach + z[:, 0, column]).clamp_min(0) / joint.slope[:, column, 0] - 1
    hi = EDGE + (reach - z[:, 1, column]).clamp_min(0) / joint.slope[:, column, 1] + 1
    u = torch.linspace(0, 1, 20000, dtype=torch.float64)
    s = torch.cat(
        [
            lo[:, None] + (-EDGE - lo[:, None]) * u,
            (-EDGE + 2 * EDGE * u).expand(lo.shape[0], -1),
            EDGE + (hi[:, None] - EDGE) * u,
        ],
        1,
    )
    x = row[:, None].repeat(1, s.shape[1], 1)
    x[..., column] = joint.mean[:, column, None] + joint.std[:, column, None] * s
    integral = torch.trapezoid(joint.log_prob(x).exp(), x[..., column], dim=1).log()
    shown = joint.columns[:, None].clone()
    shown[..., column] = False
    return (integral - joint.log_prob(row[:, None], shown)[:, 0]).abs()


@torch.no_grad()
def evaluate(
    models: dict[str, JointPFN], tasks: int, chunk: int, kinds: list[str]
) -> dict:
    """Per-cell means of every metric, and the worst consistency gap per model."""
    g = torch.Generator().manual_seed(2468)
    results, worst = {}, dict.fromkeys(models, 0.0)
    for kind, width, rows in itertools.product(kinds, WIDTHS, ROWS):
        t = sample(
            tasks, rows, width, VIEWS, 256, g, exact=True,
            kind=KINDS[kind], missing=False, density=True,
        )  # fmt: skip
        hidden = queries(t, width)
        truth = t.density.log_prob(t.queries)
        exact = {
            "joint": truth.mean(1) / t.columns.sum(1),
            "given": (truth - t.density.log_prob_view(t.queries, 0)).mean(1)
            / hidden["given"][:, 0].sum(1),
        }
        found = {name: [] for name in ("copula", *models)}
        bare = replace(t, density=None)
        for i in range(0, tasks, chunk):
            part = bare[i : i + chunk]
            masks = {k: v[i : i + chunk] for k, v in hidden.items()}
            fitted = copula.fit(part.context, part.observed.any(2), part.columns)
            found["copula"].append(scores(fitted, part, masks))
            for name, model in models.items():
                joint = model(part.context, part.observed, part.columns, VIEWS)
                found[name].append(scores(joint, part, masks))
                if i == 0 and width == 4 and rows == 64:
                    gap = consistency(joint[:4], part.queries[:4, 0], 1)
                    worst[name] = max(worst[name], float(gap.max()))
        merged = {
            name: {k: torch.cat([f[k] for f in parts]) for k in parts[0]}
            for name, parts in found.items()
        }
        cell = {}
        for name, value in merged.items():
            cell[name] = {
                f"{k}_excess": float((exact[k] - value[k]).mean()) for k in exact
            }
            if name != "copula":
                cell[name].update(
                    {
                        f"{k}_lead": float((value[k] - merged["copula"][k]).mean())
                        for k in value
                    }
                )
        results[f"{kind}/{width}/{rows}"] = cell
        print(f"{kind}/{width}/{rows}", json.dumps(cell), flush=True)
    return {"cells": results, "consistency_gap": worst}


def main() -> None:
    """Parse arguments, evaluate and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", action="append", required=True, help="LABEL=path/joint.pt"
    )
    parser.add_argument("--tasks", type=int, default=128, help="tasks per cell")
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument(
        "--kinds", default=",".join(KINDS), help="task kinds to evaluate"
    )
    parser.add_argument("--out", default="eval_joint")
    args = parser.parse_args()
    models = {
        label: load(Path(path)) for label, path in (m.split("=", 1) for m in args.model)
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = evaluate(models, args.tasks, args.chunk, args.kinds.split(","))
    (out / "evaluation.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["consistency_gap"]))


if __name__ == "__main__":
    main()
