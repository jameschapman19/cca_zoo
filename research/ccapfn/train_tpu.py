"""Train the multiview CCAPFN on a TPU with PyTorch/XLA, one process per core.

XLA compiles a graph per tensor shape, so steps draw from a few fixed shape
buckets, with the batch size set by the bucket. Each core draws its own tasks
and gradients are averaged across cores, in bfloat16 autocast. Options are
those of ``train.py``, plus the bucket lists.

Run: python train_tpu.py --views 2,3,4 --rows 64,256 --widths 8,32 --out run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
from model import CCAPFN, ey_loss, spectrum_loss, warm_start, warmup_loss
from prior import sample
from train import (
    arguments,
    batch_size,
    pick,
    ridge_cca_heldout,
    set_rate,
    validate,
    validation_sets,
)


def _run(_index: int, args: argparse.Namespace) -> None:
    """One core's training loop; core 0 logs, validates and saves."""
    device, rank = torch_xla.device(), xr.global_ordinal()
    torch.manual_seed(args.seed * 100 + rank)
    model = CCAPFN(args.d, args.layers, args.heads)
    if args.warm_from:
        warm_start(model, Path(args.warm_from))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(args.seed * 100 + rank)
    # every core must run the same compiled program, so the bucket is shared
    shapes = torch.Generator().manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = validation_sets(torch.device("cpu"))
    baseline = {k: float(ridge_cca_heldout(v).mean()) for k, v in sets.items()}
    sets = {k: v.to(device) for k, v in sets.items()}
    log, start = [{"ridge CCA (0.1), held-out component 1": baseline}], time.time()
    buckets = tuple(
        [int(v) for v in option.split(",")]
        for option in (args.rows, args.widths, args.views)
    )
    for step in range(1, args.steps + 1):
        # one clock: the same rate on every core, and a joint stop
        minutes = xm.mesh_reduce("clock", (time.time() - start) / 60, max)
        set_rate(opt, args, step, minutes)
        rows, width, m = (c[i % len(c)] for c, i in zip(buckets, pick(shapes)))
        b = batch_size(rows, width, m, args.queries, args.cells)
        tasks = sample(b, rows, width, m, args.queries, g).to(device)
        with torch.autocast("xla", dtype=torch.bfloat16):
            scores, quantiles, logits, members = model(
                tasks.context, tasks.observed, tasks.queries, tasks.columns, m
            )
        score = (warmup_loss if step <= args.score_warmup else ey_loss)(scores)
        spectrum = spectrum_loss(
            quantiles, logits, members, tasks.strength, tasks.members
        )
        opt.zero_grad(set_to_none=True)
        (score + args.spectrum_weight * spectrum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        xm.optimizer_step(opt)
        xm.mark_step()
        last = step == args.steps or minutes > args.minutes
        if step % args.validate_every == 0 or last:  # on every core, as above
            held_out = validate(model, sets, True, "xla", torch.bfloat16)
        if rank == 0 and (step % args.log_every == 0 or last):
            log.append(
                {
                    "step": step,
                    "shape": [m, rows, width, b],
                    "score_loss": round(float(score.detach()), 4),
                    "spectrum_loss": round(float(spectrum.detach()), 4),
                    "minutes": round(minutes, 2),
                }
            )
            if step % args.validate_every == 0 or last:
                log[-1]["held-out component 1"] = held_out
            print(json.dumps(log[-1]), flush=True)
        if step % args.save_every == 0 or last:
            state = {"model": model.state_dict(), "args": vars(args), "step": step}
            xm.save(state, out / "ccapfn.pt")
            if rank == 0:
                (out / "train_log.json").write_text(json.dumps(log))
        if last:
            break


def main() -> None:
    """Parse arguments and train on every TPU core."""
    parser = arguments()
    parser.add_argument("--rows", default="64,256", help="context-row buckets")
    parser.add_argument("--widths", default="8,32", help="view-width buckets")
    torch_xla.launch(_run, args=(parser.parse_args(),))


if __name__ == "__main__":
    main()
