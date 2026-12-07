"""Train the multiview CCAPFN on freshly sampled tasks.

Every step draws a shape bucket (context rows, view width, number of views) and
fills a batch of that fixed shape, sized so each step holds about the same
number of cells. Runs on one device, or on several GPUs with
``torchrun --nproc_per_node=G train.py ...``, each process drawing its own
tasks. The learning rate warms up, then follows a cosine in whichever is
further along, steps or the time budget, so a time-limited run still anneals.

Run: python train.py --views 2 --minutes 60 --out run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from model import CCAPFN, ey_loss, spectrum_loss, warm_start, warmup_loss
from prior import FLOW, LINEAR, Tasks, sample

ROWS = (32, 64, 128, 256)
WIDTHS = (4, 8, 16, 32)


def build(options: dict, start: bool = True) -> torch.nn.Module:
    """The model a run's options describe.

    With ``start`` it is initialised for training: Kumo-Tabular's released
    weights, or the CCAPFN checkpoint named by ``warm_from``; otherwise the
    weights are left for a checkpoint to fill. Runs from before ``body``
    existed trained a CCAPFN, and those from before ``cell_path`` had none.
    """
    body = options.get("body", "ccapfn")
    if body == "ccapfn":
        model = CCAPFN(options["d"], options["layers"], options["heads"])
        if start and options["warm_from"]:
            warm_start(model, Path(options["warm_from"]))
        return model
    # Imported here so that the CCAPFN alone needs no structured-data-models.
    from kumo_cca import KumoCCA

    return KumoCCA(
        "small",
        pretrained=start and body == "kumo",
        cell_path=options.get("cell_path", False),
    )


def batch_size(rows: int, width: int, views: int, queries: int, cells: int) -> int:
    """Tasks per batch so that a batch holds about ``cells`` table cells."""
    per_task = (rows + queries + 1) * views * width
    return max(2, cells // per_task)


def correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Correlation of matching rows' entries, (t, m) -> (t,)."""
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)


def ridge_cca_heldout(tasks: Tasks, shrinkage: float = 0.1) -> torch.Tensor:
    """Held-out correlation of ridge CCA's first pair, for two-view tasks."""
    width = tasks.context.shape[2] // 2
    x, y = tasks.context[..., :width], tasks.context[..., width:]
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    n = x.shape[1] - 1

    def inv_sqrt(c: torch.Tensor) -> torch.Tensor:
        diag = torch.diag_embed(torch.diagonal(c, dim1=1, dim2=2))
        vals, vecs = torch.linalg.eigh((1 - shrinkage) * c + shrinkage * diag)
        return vecs @ torch.diag_embed(vals.clamp_min(1e-8) ** -0.5) @ vecs.mT

    wx = inv_sqrt((x - mx).mT @ (x - mx) / n)
    wy = inv_sqrt((y - my).mT @ (y - my) / n)
    left, _, right = torch.linalg.svd(wx @ ((x - mx).mT @ (y - my) / n) @ wy)
    u = (tasks.queries[..., :width] - mx) @ (wx @ left[..., :1])
    v = (tasks.queries[..., width:] - my) @ (wy @ right.mT[..., :1])
    return correlation(u[..., 0], v[..., 0])


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    sets: dict[str, Tasks],
    amp: bool,
    device_type: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> dict[str, float]:
    """Held-out correlation of component 1 on fixed two-view tasks."""
    model.eval()
    out = {}
    for name, tasks in sets.items():
        with torch.autocast(device_type, dtype=dtype, enabled=amp):
            scores = model(
                tasks.context, tasks.observed, tasks.queries, tasks.columns, 2
            )[0]
        out[name] = round(
            float(correlation(scores[:, 0, :, 0], scores[:, 1, :, 0]).mean()), 3
        )
    model.train()
    return out


def validation_sets(device: torch.device) -> dict[str, Tasks]:
    """Fixed two-view tasks, 8 + 8 features and 64 context rows, by kind."""
    g = torch.Generator().manual_seed(4242)
    return {
        name: sample(32, 64, 8, 2, 256, g, exact=True, kind=kind, missing=False).to(
            device
        )
        for name, kind in (("linear", LINEAR), ("flow", FLOW))
    }


def pick(g: torch.Generator) -> list[int]:
    """Three random integers, for choosing a shape bucket."""
    return torch.randint(0, 1 << 30, (3,), generator=g).tolist()


def _process(args: argparse.Namespace) -> tuple[int, torch.device, bool]:
    """This process's rank and device, joining the group under torchrun."""
    if "WORLD_SIZE" not in os.environ:
        return 0, torch.device(args.device), False
    dist.init_process_group("nccl")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    return dist.get_rank(), torch.device("cuda", local), True


def optimiser(model: torch.nn.Module, args: argparse.Namespace) -> torch.optim.AdamW:
    """AdamW, with the parameters a pretrained body lacks at ``head_lr`` if set."""
    fresh = model.fresh_parameters() if args.head_lr else []
    chosen = {id(p) for p in fresh}
    rest = [p for p in model.parameters() if id(p) not in chosen]
    groups = [{"params": rest, "peak": args.lr}]
    if fresh:
        groups.append({"params": fresh, "peak": args.head_lr})
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)


def set_rate(
    opt: torch.optim.Optimizer, args: argparse.Namespace, step: int, minutes: float
) -> None:
    """Linear warm-up, then a cosine in steps or time, whichever is further on."""
    progress = min(1.0, max(step / args.steps, minutes / args.minutes))
    for group in opt.param_groups:
        group["lr"] = (
            group["peak"]
            * min(1.0, step / args.warmup)
            * 0.5
            * (1 + math.cos(math.pi * progress))
        )


def _update(
    loss: torch.Tensor,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> None:
    """One optimiser step with gradient scaling and clipping."""
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()


def train(args: argparse.Namespace) -> None:
    """Fit the model, logging, validating and checkpointing from process 0."""
    rank, device, distributed = _process(args)
    torch.manual_seed(args.seed * 100 + rank)
    model = build(vars(args)).to(device)
    ddp = (
        torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
        if distributed
        else model
    )
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64  # a graph per shape bucket
        ddp = torch.compile(ddp, dynamic=False)
    opt = optimiser(model, args)
    amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    g = torch.Generator().manual_seed(args.seed * 100 + rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = validation_sets(device)
    baseline = {k: float(ridge_cca_heldout(v).mean()) for k, v in sets.items()}
    log, start = [{"ridge CCA (0.1), held-out component 1": baseline}], time.time()
    buckets = (
        [r for r in ROWS if r <= args.max_rows],
        [w for w in WIDTHS if w <= args.max_width],
        [int(v) for v in args.views.split(",")],
    )
    for step in range(1, args.steps + 1):
        clock = torch.tensor([(time.time() - start) / 60], device=device)
        if distributed:  # one clock: the same rate everywhere, and a joint stop
            dist.all_reduce(clock, op=dist.ReduceOp.MAX)
        set_rate(opt, args, step, float(clock))
        rows, width, m = (c[i % len(c)] for c, i in zip(buckets, pick(g)))
        b = batch_size(rows, width, m, args.queries, args.cells)
        tasks = sample(b, rows, width, m, args.queries, g).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            scores, quantiles, logits, members = ddp(
                tasks.context, tasks.observed, tasks.queries, tasks.columns, m
            )
        score = (warmup_loss if step <= args.score_warmup else ey_loss)(scores)
        spectrum = spectrum_loss(
            quantiles, logits, members, tasks.strength, tasks.members
        )
        _update(score + args.spectrum_weight * spectrum, model, opt, scaler)
        last = step == args.steps or float(clock) > args.minutes
        if rank == 0 and (step % args.log_every == 0 or last):
            log.append(
                {
                    "step": step,
                    "shape": [m, rows, width, b],
                    "score_loss": round(float(score.detach()), 4),
                    "spectrum_loss": round(float(spectrum.detach()), 4),
                    "minutes": round(float(clock), 2),
                }
            )
            if step % args.validate_every == 0 or last:
                log[-1]["held-out component 1"] = validate(model, sets, amp)
            print(json.dumps(log[-1]), flush=True)
        if rank == 0 and (step % args.save_every == 0 or last):
            state = {"model": model.state_dict(), "args": vars(args), "step": step}
            torch.save(state, out / "ccapfn.pt")
            (out / "train_log.json").write_text(json.dumps(log))
        if last:
            break
    if distributed:
        dist.destroy_process_group()


def arguments() -> argparse.ArgumentParser:
    """Command-line options, shared with the TPU trainer."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--views", default="2", help="comma-separated numbers of views to train on"
    )
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument(
        "--minutes", type=float, default=60, help="training time budget"
    )
    parser.add_argument(
        "--cells", type=int, default=200_000, help="table cells per batch"
    )
    parser.add_argument("--max-rows", type=int, default=ROWS[-1])
    parser.add_argument("--max-width", type=int, default=WIDTHS[-1])
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument(
        "--body",
        default="ccapfn",
        choices=("ccapfn", "kumo", "kumo-random"),
        help="our transformer, or Kumo-Tabular small with or without its weights",
    )
    parser.add_argument(
        "--cell-path",
        action="store_true",
        help="with a Kumo body, also score each held-out view from its cells",
    )
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--head-lr",
        type=float,
        help="peak learning rate for the parameters a pretrained body lacks",
    )
    parser.add_argument(
        "--warmup", type=int, default=500, help="steps of learning-rate warm-up"
    )
    parser.add_argument("--spectrum-weight", type=float, default=1.0)
    parser.add_argument(
        "--score-warmup",
        type=int,
        default=1000,
        help="steps on the scale-free warm-up loss before the EY loss",
    )
    parser.add_argument(
        "--warm-from", help="two-view toy checkpoint to initialise shared weights"
    )
    parser.add_argument(
        "--amp", action="store_true", help="half precision on CUDA devices"
    )
    parser.add_argument(
        "--compile", action="store_true", help="compile the model with torch.compile"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--out", default="run")
    return parser


def main() -> None:
    """Parse arguments and train."""
    train(arguments().parse_args())


if __name__ == "__main__":
    main()
