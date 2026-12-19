"""Evaluate joint-head checkpoints against exact densities and the Gaussian copula.

For each kind, view width (4, 8) and context size (32 to 256), fresh two-view
tasks are scored on their first ``--held-out`` held-out rows (256 by default)
by three queries:

* whole rows, log p(x), against the exact density: excess nats per cell;
* the second view given the first, against the exact conditional;
* one column given all the others, which is single-target regression. Its exact
  conditional has no closed form, so it is compared with the copula only.

Every model is also compared with a cross-validated Gaussian copula fitted to
the same context (positive lead = the model is better), and its consistency is
checked. For a joint head, integrating a column out numerically must match the
closed-form marginal. The masked-head baseline (``masked.py``) answers by
chaining one pass per hidden cell, so it is also scored twice on whole rows, in
two cell orders: the mean gap per cell between the two is its inconsistency.

Run: python evaluate_joint.py --model K1=run_k1/joint.pt --model K4=run_k4/joint.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import copula
import torch
from joint import Averaged, Joint, JointPFN
from masked import Chained, MaskedPFN
from prior import JOINT_KINDS, Tasks, sample
from tabjoint import TabJoint

VIEWS, WIDTHS, ROWS = 2, (4, 8), (32, 64, 128, 256)


SELECT_STEPS = 80  # the bandwidth selector's Adam steps


def load(path: Path | str) -> JointPFN | MaskedPFN | TabJoint | Averaged:
    """A trained model from its checkpoint, in evaluation mode.

    ``path*E`` averages E joints: TabPFN-body members see the columns in their
    own orders, CCAPFN-body members draw their own column ids. ``path*Ep``
    also passes every other member's continuous columns through power maps.
    ``path+select`` chooses each column's kernel bandwidth at fit time from the
    context's leave-one-out likelihood (kernel head only); ``path+atomsN``
    draws N atoms (population head only).
    """
    path, _, members = str(path).partition("*")
    path, _, option = path.partition("+")
    powered = members.endswith("p")
    members = members.removesuffix("p")
    state = torch.load(path, map_location="cpu")
    model = build(state["args"])
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    assert not unexpected, unexpected
    assert all(".shape." in k for k in missing), missing  # added since: neutral
    if option.startswith("atoms"):
        model.head.atoms = int(option.removeprefix("atoms"))
    elif option:
        assert option == "select", option
        model.head.select_steps = SELECT_STEPS
    if not members:
        return model.eval()
    assert not isinstance(model, MaskedPFN), "the masked head has no joint to average"
    shuffle = state["args"].get("body") == "tabpfn"
    return Averaged(model, int(members), shuffle, powered).eval()


def build(a: dict) -> JointPFN | MaskedPFN | TabJoint:
    """An untrained model with a checkpoint's architecture arguments ``a``."""
    if a.get("body") == "tabpfn":
        return TabJoint(
            a["d"], a["adapter_layers"], a["heads"], a["components"], a["em_steps"],
            a.get("tune_tabpfn", False), a.get("head", "anchored"),
            a.get("cards", "columns"),
        )  # fmt: skip
    if a.get("head") == "masked":
        return MaskedPFN(a["d"], a["layers"], a["heads"])
    return JointPFN(
        a["d"], a["layers"], a["heads"], a["components"], a["rank"],
        head=a.get("head", "columns"), steps=a.get("em_steps", 2),
    )  # fmt: skip


def queries(t: Tasks, width: int) -> dict[str, torch.Tensor]:
    """Hidden-cell masks (b, 1, c): the second view, and its first column alone."""
    view = t.columns.clone()
    view[:, :width] = False
    single = torch.zeros_like(t.columns)
    single[:, width] = True
    return {"given": view[:, None], "single": single[:, None]}


def scores(
    scorer: Joint | Chained | copula.Copula, t: Tasks, hidden: dict
) -> dict[str, torch.Tensor]:
    """Mean log p per cell (b,) for whole rows and each hidden-cell query."""
    x = t.queries.double() if isinstance(scorer, copula.Copula) else t.queries
    out = {"joint": scorer.log_prob(x).double().mean(1) / t.columns.sum(1)}
    for name, mask in hidden.items():
        given = scorer.conditional(x, mask).double().mean(1)
        out[name] = given / mask[:, 0].sum(1)
    return out


def consistency(joint: Joint, row: torch.Tensor, column: int) -> torch.Tensor:
    """|log of the numerical integral over one column - its closed form| (b,).

    The grid in that column covers warped values out to nine standard
    deviations beyond every component, densely where the warp changes.
    """
    joint, row = joint.double(), row.double()
    s = joint.grid(column, joint.reach())
    x = row[:, None].repeat(1, s.shape[1], 1)
    x[..., column] = s
    integral = torch.trapezoid(joint.log_prob(x).exp(), x[..., column], dim=1).log()
    shown = joint.columns[:, None].clone()
    shown[..., column] = False
    return (integral - joint.log_prob(row[:, None], shown)[:, 0]).abs()


@torch.no_grad()
def evaluate(
    models: dict[str, JointPFN | MaskedPFN | TabJoint],
    tasks: int,
    chunk: int,
    kinds: list[str],
    device: torch.device,
    held_out: int = 256,
    sizes: tuple[int, ...] = ROWS,
) -> dict:
    """Per-cell means of every metric, and the worst consistency gap per model."""
    g = torch.Generator().manual_seed(2468)
    joints = [
        name for name, model in models.items() if not isinstance(model, MaskedPFN)
    ]
    results, worst = {}, dict.fromkeys(joints, 0.0)
    for kind, width, rows in itertools.product(kinds, WIDTHS, sizes):
        t = sample(
            tasks, rows, width, VIEWS, 256, g, exact=True,
            kind=JOINT_KINDS[kind], missing=False, density=True, ancestral=True,
        )  # fmt: skip
        t = replace(t, queries=t.queries[:, :held_out])
        hidden = queries(t, width)
        truth = t.density.log_prob(t.queries)
        exact = {
            "joint": truth.mean(1) / t.columns.sum(1),
            "given": (truth - t.density.log_prob_view(t.queries, 0)).mean(1)
            / hidden["given"][:, 0].sum(1),
        }
        found = {name: [] for name in ("copula", *models)}
        gaps = {name: [] for name in models if name not in joints}
        bare = replace(t, density=None)
        for i in range(0, tasks, chunk):
            part = bare[i : i + chunk]
            masks = {k: v[i : i + chunk] for k, v in hidden.items()}
            fitted = copula.fit(part.context, part.observed.any(2), part.columns)
            found["copula"].append(scores(fitted, part, masks))
            on = part.to(device)
            masks = {k: v.to(device) for k, v in masks.items()}
            for name, model in models.items():
                joint = model(on.context, on.observed, on.columns, VIEWS)
                found[name].append(
                    {k: v.cpu() for k, v in scores(joint, on, masks).items()}
                )
                if name in gaps:
                    a, b = joint.log_prob(on.queries, 0), joint.log_prob(on.queries, 1)
                    gaps[name].append(((a - b).abs().mean(1) / on.columns.sum(1)).cpu())
                elif i == 0 and width == 4 and rows == 64:
                    gap = consistency(joint[:4], on.queries[:4, 0], 1)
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
        for name, parts in gaps.items():
            cell[name]["order_gap"] = float(torch.cat(parts).mean())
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
        "--kinds", default=",".join(JOINT_KINDS), help="task kinds to evaluate"
    )
    parser.add_argument("--out", default="eval_joint")
    parser.add_argument("--device", default="cpu", help="where the models run")
    parser.add_argument(
        "--held-out", type=int, default=256, help="held-out rows scored per task"
    )
    parser.add_argument(
        "--rows", default=",".join(map(str, ROWS)), help="context sizes to score"
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    models = {
        label: load(Path(path)).to(device)
        for label, path in (m.split("=", 1) for m in args.model)
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = evaluate(
        models, args.tasks, args.chunk, args.kinds.split(","), device, args.held_out,
        tuple(map(int, args.rows.split(","))),
    )  # fmt: skip
    (out / "evaluation.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["consistency_gap"]))


if __name__ == "__main__":
    main()
