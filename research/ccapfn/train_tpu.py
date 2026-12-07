"""Train the multiview CCAPFN on a TPU with PyTorch/XLA, as one SPMD program.

One process drives every chip: each batch is split across the chips along the
task axis, the model is replicated, and XLA inserts the gradient reduction.
This needs no per-chip processes, which torch_xla can only count where the
TPU's PCI devices are visible, and Kaggle's container hides them.

XLA compiles a graph per tensor shape, so steps draw from a few fixed shape
buckets, with the batch size set by the bucket. Training runs in bfloat16
autocast. Options are those of ``train.py``, plus the bucket lists.

Run: python train_tpu.py --views 2,3,4 --rows 64,256 --widths 8,32 --out run
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch_xla
import torch_xla.distributed.spmd as xs
import torch_xla.runtime as xr
from model import CCAPFN, ey_loss, spectrum_loss, warm_start, warmup_loss
from prior import Tasks, sample
from train import (
    arguments,
    batch_size,
    pick,
    ridge_cca_heldout,
    set_rate,
    validate,
    validation_sets,
)


def shard(tasks: Tasks, mesh: xs.Mesh, device: torch.device) -> Tasks:
    """The batch on the chips, split along the task axis."""
    out = tasks.to(device)
    for tensor in vars(out).values():
        xs.mark_sharding(tensor, mesh, ("data",) + (None,) * (tensor.dim() - 1))
    return out


def main() -> None:
    """Parse arguments and train on every chip of the TPU."""
    parser = arguments()
    parser.add_argument("--rows", default="64,256", help="context-row buckets")
    parser.add_argument("--widths", default="8,32", help="view-width buckets")
    args = parser.parse_args()
    xr.use_spmd()
    chips = xr.global_runtime_device_count()
    mesh = xs.Mesh(np.arange(chips), (chips,), ("data",))
    device = torch_xla.device()
    print(json.dumps({"device": xr.device_type(), "chips": chips}), flush=True)
    torch.manual_seed(args.seed)
    model = CCAPFN(args.d, args.layers, args.heads)
    if args.warm_from:
        warm_start(model, Path(args.warm_from))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = validation_sets(torch.device("cpu"))
    baseline = {k: float(ridge_cca_heldout(v).mean()) for k, v in sets.items()}
    sets = {k: shard(v, mesh, device) for k, v in sets.items()}
    log, start = [{"ridge CCA (0.1), held-out component 1": baseline}], time.time()
    buckets = tuple(
        [int(v) for v in option.split(",")]
        for option in (args.rows, args.widths, args.views)
    )
    for step in range(1, args.steps + 1):
        minutes = (time.time() - start) / 60
        set_rate(opt, args, step, minutes)
        rows, width, m = (c[i % len(c)] for c, i in zip(buckets, pick(g)))
        b = chips * batch_size(rows, width, m, args.queries, args.cells)
        tasks = shard(sample(b, rows, width, m, args.queries, g), mesh, device)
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
        opt.step()
        torch_xla.sync()
        last = step == args.steps or minutes > args.minutes
        if step % args.log_every == 0 or last:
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
                log[-1]["held-out component 1"] = validate(
                    model, sets, True, "xla", torch.bfloat16
                )
            print(json.dumps(log[-1]), flush=True)
        if step % args.save_every == 0 or last:
            state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(
                {"model": state, "args": vars(args), "step": step}, out / "ccapfn.pt"
            )
            (out / "train_log.json").write_text(json.dumps(log))
        if last:
            break


if __name__ == "__main__":
    main()
