"""Train version 0 of the joint head: one density over a whole row, from the context.

A CCAPFN body encodes the context and its column tokens give the joint (see
``joint.py``). Each step draws a context size and view width with probability
in proportion to a task's cells, so every shape gets about the same number of
tasks, and fills a batch of about ``--cells`` body cells; held-out rows skip
the body. The loss is the joint negative log-likelihood of ``--queries``
held-out rows per task, per existing cell. With ``--head masked`` the model is
the masked-head baseline instead (see ``masked.py``): held-out rows go through
the body with random cells hidden, count towards the cells, and the loss is
the negative log-likelihood per hidden cell.

Validation scores fixed two-view tasks against their exact densities: the
excess nats per cell over the truth, of the model and of a cross-validated
Gaussian copula fitted to the same context, for whole rows and for the second
view given the first. The learning rate warms up, then follows a cosine in
steps or time, whichever is further on.

Runs on one device, or with ``--tpu`` on every TPU chip as one SPMD program in
bfloat16 autocast. Besides ``joint.pt``, each save writes ``resume.pt`` with the
optimiser, task stream and schedule; ``--resume`` continues from it, bit for bit
on one CPU or GPU, and ``--session-minutes`` ends a process early so a later
one can.

Run: python train_joint.py --warm-from ccapfn.pt --minutes 60 --out run
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import copula
import torch
from joint import JointPFN, warm_from_joint, with_lattice
from masked import MaskedPFN
from prior import JOINT_KINDS, KINDS, Tasks, _concatenate, sample
from realistic import draw
from tabjoint import TabJoint
from train import _update, optimiser, set_rate

VIEWS = 2
CHECK_WIDTHS, CHECK_ROWS = (4, 8), (32, 64, 128, 256)


@dataclass
class Check:
    """Fixed tasks of one kind, width and size, with the truth and copula scored."""

    tasks: Tasks  # without their densities, so they can go to any device
    hidden: torch.Tensor  # (b, 1, c) the second view's existing columns
    truth: torch.Tensor  # (b, 2) log p per cell: whole rows, second view given first
    copula: torch.Tensor  # (b, 2) the same for the copula


def per_cell(
    joint: torch.Tensor,
    given: torch.Tensor,
    columns: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """(b, 2) mean log p per cell of whole rows and of the hidden view."""
    cells, hidden_cells = columns.sum(1).double(), hidden[:, 0].sum(1).double()
    return torch.stack(
        [joint.double().mean(1) / cells, given.double().mean(1) / hidden_cells], 1
    )


def _copula(
    t: Tasks, hidden: torch.Tensor, chunk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The copula's log p (b, m) of whole held-out rows and of the hidden view."""
    joint, given = [], []
    for i in range(0, t.context.shape[0], chunk):
        part = slice(i, i + chunk)
        fitted = copula.fit(t.context[part], t.observed[part].any(2), t.columns[part])
        queries = t.queries[part].double()
        joint.append(fitted.log_prob(queries))
        given.append(fitted.conditional(queries, hidden[part]))
    return torch.cat(joint), torch.cat(given)


def checks(
    count: int = 32, chunk: int = 8, kinds: dict[str, int] = KINDS
) -> dict[str, Check]:
    """``count`` tasks per kind, width and context size, with 256 held-out rows."""
    g = torch.Generator().manual_seed(2025)
    out = {}
    for kind, width, rows in itertools.product(kinds, CHECK_WIDTHS, CHECK_ROWS):
        t = sample(
            count, rows, width, VIEWS, 256, g, exact=True,
            kind=kinds[kind], missing=False, density=True, ancestral=True,
        )  # fmt: skip
        hidden = t.columns.clone()
        hidden[:, :width] = False
        hidden = hidden[:, None]
        truth = t.density.log_prob(t.queries)
        given = truth - t.density.log_prob_view(t.queries, 0)
        out[f"{kind}/{width}/{rows}"] = Check(
            replace(t, density=None),
            hidden,
            per_cell(truth, given, t.columns, hidden),
            per_cell(*_copula(t, hidden, chunk), t.columns, hidden),
        )
    return out


def summarise(excess: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    """Mean excess nats per cell by kind and context size, for rows and views."""
    out = {}
    for j, name in enumerate(("joint", "given")):
        groups: dict[str, list[torch.Tensor]] = {}
        for key, value in excess.items():
            kind, _, rows = key.split("/")
            for group in (f"{kind}/{rows}", kind, "all"):
                groups.setdefault(group, []).append(value[:, j])
        out[name] = {k: round(float(torch.cat(v).mean()), 4) for k, v in groups.items()}
    return out


@torch.no_grad()
def validate(
    model: JointPFN | MaskedPFN | TabJoint, sets: dict[str, Check], rt: Runtime
) -> dict[str, dict[str, dict[str, float]]]:
    """The model's excess nats per cell over the truth, and its lead on the copula."""
    model.eval()
    excess, lead = {}, {}
    for key, check in sets.items():
        joint, given = [], []
        for i in range(0, check.tasks.context.shape[0], rt.chunk):
            t = rt.place(check.tasks[i : i + rt.chunk])
            hidden = check.hidden[i : i + rt.chunk].to(rt.device)
            with torch.autocast(rt.device.type, dtype=rt.dtype, enabled=rt.amp):
                fitted = model(t.context, t.observed, t.columns, VIEWS)
            joint.append(fitted.log_prob(t.queries).cpu())
            given.append(fitted.conditional(t.queries, hidden).cpu())
        scored = per_cell(
            torch.cat(joint), torch.cat(given), check.tasks.columns, check.hidden
        )
        excess[key] = check.truth - scored
        lead[key] = scored - check.copula
    model.train()
    return {"excess": summarise(excess), "beats_copula": summarise(lead)}


def arguments() -> argparse.ArgumentParser:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--tpu", action="store_true", help="every TPU chip, as one SPMD program"
    )
    parser.add_argument("--rows", default="32,64,128,256", help="context sizes")
    parser.add_argument("--widths", default="4,8", help="columns per view")
    parser.add_argument(
        "--queries", type=int, default=256, help="held-out rows per task"
    )
    parser.add_argument(
        "--cells", type=int, default=50_000, help="body cells per batch, per chip"
    )
    parser.add_argument(
        "--micro-cells",
        type=int,
        default=0,
        help="backpropagate each batch in slices of at most this many body cells "
        "(at least one task each), for the same update in less memory; 0: whole",
    )
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument(
        "--minutes", type=float, default=60, help="training time budget"
    )
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--components", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument(
        "--head",
        choices=(
            "columns",
            "anchored",
            "kernel",
            "simple",
            "tails",
            "population",
            "atoms",
            "census",
            "tilted",
            "tilted_t",
            "tilted_low",
            "masked",
        ),
        default="columns",
        help="column tokens write the mixture, it is anchored to context rows, "
        "every context row is a kernel, --components atoms of loading rank "
        "--rank by amortised EM, --components atoms the network writes, or the "
        "masked-head baseline",
    )
    parser.add_argument(
        "--em-steps", type=int, default=2, help="EM refinements in the anchored head"
    )
    parser.add_argument(
        "--body",
        choices=("ccapfn", "tabpfn"),
        default="ccapfn",
        help="our CCAPFN body, or TabPFN v2's frozen network with adapter layers "
        "(anchored or kernel head)",
    )
    parser.add_argument(
        "--cards",
        choices=("columns", "table"),
        default="columns",
        help="TabPFN body: a pass per column with it as the target, or one pass "
        "reading every column's feature embedding",
    )
    parser.add_argument(
        "--tune-tabpfn",
        action="store_true",
        help="train a copy of TabPFN for the cards, at --lr (TabPFN body only)",
    )
    parser.add_argument(
        "--adapter-layers", type=int, default=2, help="trainable layers on TabPFN"
    )
    parser.add_argument("--warm-from", help="CCAPFN checkpoint to initialise the body")
    parser.add_argument(
        "--only-head",
        action="store_true",
        help="train the head alone, every other weight frozen (with --warm-joint)",
    )
    parser.add_argument(
        "--warm-joint", help="joint checkpoint whose body and warp initialise the model"
    )
    parser.add_argument(
        "--kind", choices=tuple(JOINT_KINDS), help="train on this kind of task only"
    )
    parser.add_argument(
        "--causal",
        type=float,
        default=0.0,
        help="share of tasks from the structural causal model prior",
    )
    parser.add_argument(
        "--discrete",
        type=float,
        default=0.0,
        help="share of tasks with some columns on a lattice, scored as probabilities",
    )
    parser.add_argument(
        "--realistic",
        type=float,
        default=0.0,
        help="share of tasks cut from --bank, TabICL prior tables (realistic.py)",
    )
    parser.add_argument("--bank", help="table bank from realistic.py")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--head-lr", type=float, default=1e-3, help="peak rate for the head"
    )
    parser.add_argument(
        "--warmup", type=int, default=200, help="steps of learning-rate warm-up"
    )
    parser.add_argument(
        "--amp", action="store_true", help="half precision on CUDA devices"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument(
        "--keep",
        type=float,
        nargs="*",
        default=[],
        help="also save the model as joint_<M>min.pt once M minutes have passed",
    )
    parser.add_argument(
        "--checks", type=int, default=32, help="validation tasks per key"
    )
    parser.add_argument("--out", default="run")
    parser.add_argument(
        "--resume",
        help="a run's resume.pt: continue it, with every option but where the "
        "process runs and for how long taken from the run",
    )
    parser.add_argument(
        "--session-minutes",
        type=float,
        default=float("inf"),
        help="stop this process after this long, saving for --resume",
    )
    return parser


OWN = ("device", "tpu", "amp", "resume", "session_minutes")  # per process


def to_cpu(value: object) -> object:
    """``value`` with every tensor in it moved to the CPU."""
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(v) for v in value]
    return value


@dataclass
class Runtime:
    """Where the model runs and how batches get there."""

    device: torch.device
    chips: int  # the batch is split across this many devices
    place: Callable[[Tasks], Tasks]
    sync: Callable[[], None]  # marks the end of a step for lazy devices
    amp: bool
    dtype: torch.dtype  # for autocast
    chunk: int  # validation tasks per forward pass


def runtime(args: argparse.Namespace) -> Runtime:
    """Every TPU chip as one SPMD program with ``--tpu``, else ``--device``."""
    if not args.tpu:
        device = torch.device(args.device)
        amp = args.amp and device.type == "cuda"
        return Runtime(
            device, 1, lambda t: t.to(device), lambda: None, amp, torch.float16, 8
        )
    import numpy as np
    import torch_xla
    import torch_xla.distributed.spmd as xs
    import torch_xla.runtime as xr

    xr.use_spmd()
    chips = xr.global_runtime_device_count()
    mesh = xs.Mesh(np.arange(chips), (chips,), ("data",))
    device = torch_xla.device()

    def place(tasks: Tasks) -> Tasks:
        out = tasks.to(device)
        for tensor in vars(out).values():
            if isinstance(tensor, torch.Tensor):
                xs.mark_sharding(tensor, mesh, ("data",) + (None,) * (tensor.dim() - 1))
        return out

    return Runtime(device, chips, place, torch_xla.sync, True, torch.bfloat16, 32)


@dataclass
class Run:
    """What a run carries from step to step, and across ``--resume``."""

    model: JointPFN | MaskedPFN | TabJoint
    opt: torch.optim.AdamW
    scaler: torch.amp.GradScaler
    g: torch.Generator
    step: int  # the last one taken
    minutes: float  # of training so far
    log: list[dict]

    def snapshot(self, path: Path, args: argparse.Namespace) -> None:
        """The model alone, as ``joint.pt`` holds it."""
        state = {k: v.cpu() for k, v in self.model.state_dict().items()}
        torch.save({"model": state, "args": vars(args), "step": self.step}, path)

    def keep(self, out: Path, args: argparse.Namespace) -> None:
        """Snapshot the model once at each of ``args.keep`` minutes."""
        for mark in args.keep:
            kept = out / f"joint_{mark:g}min.pt"
            if self.minutes >= mark and not kept.exists():
                self.snapshot(kept, args)

    def save(self, out: Path, args: argparse.Namespace) -> None:
        """The model to ``joint.pt``, everything to ``resume.pt``, and the log."""
        self.snapshot(out / "joint.pt", args)
        state = {k: v.cpu() for k, v in self.model.state_dict().items()}
        cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        resume = {
            "model": state, "args": vars(args), "step": self.step,
            "minutes": self.minutes, "optimiser": to_cpu(self.opt.state_dict()),
            "scaler": self.scaler.state_dict(), "generator": self.g.get_state(),
            "log": self.log, "rng": torch.get_rng_state(),
            "cuda_rng": cuda,
        }  # fmt: skip
        torch.save(resume, out / "resume.pt")
        (out / "train_log.json").write_text(json.dumps(self.log))


def entry(
    step: int, shape: list[int], loss: torch.Tensor, minutes: float, rt: Runtime
) -> dict:
    """One training log line, with peak GPU memory since the last one on CUDA."""
    line = {
        "step": step,
        "shape": shape,
        "nll_per_cell": round(float(loss.detach()), 4),
        "minutes": round(minutes, 2),
    }
    if rt.device.type == "cuda":
        line["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        torch.cuda.reset_peak_memory_stats()
    return line


def start(args: argparse.Namespace, rt: Runtime, resumed: dict | None) -> Run:
    """A fresh or warm-started run, or the one ``resumed`` holds."""
    torch.manual_seed(args.seed)
    warm = Path(args.warm_from) if args.warm_from else None
    if args.body == "tabpfn":
        model = TabJoint(
            args.d, args.adapter_layers, args.heads, args.components, args.em_steps,
            args.tune_tabpfn, args.head, args.cards,
        )  # fmt: skip
    elif args.head == "masked":
        model = MaskedPFN(args.d, args.layers, args.heads, warm)
    else:
        model = JointPFN(
            args.d, args.layers, args.heads, args.components, args.rank, warm,
            args.head, args.em_steps,
        )  # fmt: skip
    if resumed:
        model.load_state_dict(resumed["model"])
    elif args.warm_joint and args.head == "masked":
        model.load_body(Path(args.warm_joint))
    elif args.warm_joint:
        warm_from_joint(model, Path(args.warm_joint))
    if args.only_head:
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    model = model.to(rt.device)
    opt = optimiser(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=rt.amp and rt.device.type == "cuda")
    g = torch.Generator().manual_seed(args.seed)
    if not resumed:
        return Run(model, opt, scaler, g, 0, 0.0, [])
    opt.load_state_dict(resumed["optimiser"])
    scaler.load_state_dict(resumed["scaler"])
    g.set_state(resumed["generator"])
    return Run(
        model, opt, scaler, g, resumed["step"], resumed["minutes"], resumed["log"]
    )


def slice_losses(
    model: JointPFN | MaskedPFN | TabJoint,
    tasks: Tasks,
    rt: Runtime,
    g: torch.Generator,
    discrete: bool,
    size: int,
) -> Iterator[torch.Tensor]:
    """The batch loss in slices of ``size`` tasks, each weighted by its share.

    They sum to the whole batch's loss and can be backpropagated one at a time.
    """
    b = len(tasks.context)
    for i in range(0, b, size):
        part = tasks[i : i + size]
        yield batch_loss(model, part, rt, g, discrete) * (len(part.context) / b)


def batch_loss(
    model: JointPFN | MaskedPFN | TabJoint,
    tasks: Tasks,
    rt: Runtime,
    g: torch.Generator,
    discrete: bool = False,
) -> torch.Tensor:
    """Joint negative log-likelihood per cell, or the masked head's per hidden cell.

    With ``discrete``, columns the context shows on a lattice are scored as
    probabilities of their levels rather than densities.
    """
    with torch.autocast(rt.device.type, dtype=rt.dtype, enabled=rt.amp):
        fitted = model(tasks.context, tasks.observed, tasks.columns, VIEWS)
        if isinstance(model, MaskedPFN):
            assert not discrete, "the masked head scores densities only"
            return fitted.loss(tasks.queries, g)
    if discrete:
        fitted = with_lattice(fitted, tasks.context, tasks.observed, tasks.columns)
    return -(fitted.log_prob(tasks.queries).mean(1) / tasks.columns.sum(1)).mean()


def draw_batch(
    args: argparse.Namespace,
    bank: dict | None,
    b: int,
    rows: int,
    width: int,
    g: torch.Generator,
) -> Tasks:
    """One step's tasks: a share --realistic cut from the bank, the rest sampled."""
    cut = int((torch.rand(b, generator=g) < args.realistic).sum())
    kind = JOINT_KINDS[args.kind] if args.kind else None
    parts = []
    if cut < b:
        shape = (b - cut, rows, width, VIEWS, args.queries, g)
        parts.append(
            sample(*shape, kind=kind, causal=args.causal, discrete=args.discrete)
        )
    if cut:
        parts.append(draw(bank, cut, rows, width, VIEWS, args.queries, g))
    return parts[0] if len(parts) == 1 else _concatenate(parts)


def main() -> None:
    """Parse arguments and train."""
    args = arguments().parse_args()
    resumed = torch.load(args.resume, map_location="cpu") if args.resume else None
    if resumed:
        args = argparse.Namespace(  # options newer than the run keep their defaults
            **{**vars(args), **resumed["args"], **{k: getattr(args, k) for k in OWN}}
        )
    rt = runtime(args)
    print(json.dumps({"device": str(rt.device), "chips": rt.chips}), flush=True)
    run = start(args, rt, resumed)
    model, opt = run.model, run.opt
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    causal = args.causal > 0 or args.kind == "causal"
    sets = checks(args.checks, kinds=JOINT_KINDS if causal else KINDS)
    if not run.log:
        run.log.append(
            {
                "copula_excess": summarise(
                    {k: c.truth - c.copula for k, c in sets.items()}
                ),
                "check_minutes": round((time.time() - started) / 60, 2),
            }
        )
        print(json.dumps(run.log[0]), flush=True)
    bank = torch.load(args.bank) if args.realistic > 0 else None
    shapes = list(
        itertools.product(
            map(int, args.rows.split(",")), map(int, args.widths.split(","))
        )
    )
    cells = torch.tensor([(r + 1) * VIEWS * w for r, w in shapes], dtype=torch.float)
    if resumed:  # the body draws column identities from the global generators
        torch.set_rng_state(resumed["rng"])
        if rt.device.type == "cuda":
            torch.cuda.set_rng_state(resumed["cuda_rng"])
    start_time, before = time.time(), run.minutes
    for step in range(run.step + 1, args.steps + 1):
        session = (time.time() - start_time) / 60
        minutes = before + session
        set_rate(opt, args, step, minutes)
        rows, width = shapes[int(torch.multinomial(cells, 1, generator=run.g))]
        held = args.queries if args.head == "masked" else 0  # these pass the body too
        b = rt.chips * max(2, args.cells // ((rows + 1 + held) * VIEWS * width))
        drawn = draw_batch(args, bank, b, rows, width, run.g)
        tasks = rt.place(drawn)
        size = args.micro_cells // ((rows + 1 + held) * VIEWS * width) or 1
        losses = slice_losses(
            model,
            tasks,
            rt,
            run.g,
            args.discrete + args.realistic > 0,
            size if args.micro_cells else b,
        )
        loss = _update(losses, model, opt, run.scaler)
        rt.sync()
        run.step, run.minutes = step, minutes
        last = step == args.steps or minutes > args.minutes
        pause = session > args.session_minutes
        if step % args.log_every == 0 or last or pause:
            run.log.append(entry(step, [rows, width, b], loss, minutes, rt))
            if step % args.validate_every == 0 or last:
                run.log[-1]["validation"] = validate(model, sets, rt)
            print(json.dumps(run.log[-1]), flush=True)
        if step % args.save_every == 0 or last or pause:
            run.save(out, args)
        run.keep(out, args)
        if last or pause:
            break


if __name__ == "__main__":
    main()
