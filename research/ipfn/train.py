"""Train the interventional PFN on fresh prior tasks, resuming from checkpoints.

Usage, from the project root:

    python train.py --out runs/m2 --d-model 256 --layers 6 --minutes 660

Every task is drawn fresh on the training device and never reused. A checkpoint
(model, optimiser, scaler, step, random state) is written every
``checkpoint_every`` steps and at the end; rerunning with the same ``--out``
resumes from it. ``--init CHECKPOINT`` starts a new run from another run's
weights (same model settings), with a fresh optimiser and schedule.
``config.json`` holds every setting and the git commit, and ``log.jsonl`` the
training loss and validation.

With ``--drift-weight LAMBDA`` (Exp 3) the loss adds LAMBDA times the
noise-corrected martingale drift of one plain query in each of the first
``drift_tasks`` tasks (``eval.drift_loss``), from ``drift_imagined`` imagined
rows of the kind ``drift_rows`` names. Imagined rows use their own random
stream, so every arm of a run sees the same training tasks.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from eval import drift, drift_loss, oracle_nll, predict
from model import InterventionalPFN, ModelConfig, build_model, prior_borders
from prior import CURVED, TEN, WIDENED, PriorConfig, Task, sample_tasks, take

PRIORS = {"brief": PriorConfig(), "widened": WIDENED, "curved": CURVED, "ten": TEN}
VALIDATION_ROWS = (32, 64, 128, 200)


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation and bookkeeping settings."""

    steps: int = 200_000
    batch: int = 64
    lr: float = 3e-4
    warmup: int = 1000
    weight_decay: float = 0.01
    clip: float = 1.0
    seed: int = 0
    prior: str = "brief"
    # share of queries that reveal some of their own row's other cells
    query_reveal: float = 0.0
    # checkpoint whose model weights start a new run ("" for a random start)
    init: str = ""
    # Exp 3: weight of the drift penalty, the imagined rows' kind ("target": the
    # do cell and the target, as in the brief; "full": every cell, as EIG
    # imagines them), how many tasks of each batch it uses and imagined rows each
    drift_weight: float = 0.0
    drift_rows: str = "target"
    drift_tasks: int = 8
    drift_imagined: int = 8
    log_every: int = 100
    validate_every: int = 2000
    checkpoint_every: int = 1000
    # wall-clock budget for this session; the run resumes in the next one
    minutes: float = math.inf


@dataclass
class Run:
    """Everything a checkpoint restores."""

    model: InterventionalPFN
    optimiser: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    generator: torch.Generator
    imagination: torch.Generator
    settings: dict
    step: int = 0

    def save(self, path: Path) -> None:
        """Write atomically, so an interrupted save leaves the last checkpoint."""
        state = {
            "model": self.model.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "scaler": self.scaler.state_dict(),
            "generator": self.generator.get_state(),
            "imagination": self.imagination.get_state(),
            "step": self.step,
            "settings": self.settings,
        }
        torch.save(state, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    def load(self, path: Path) -> None:
        """Restore a checkpoint made with the same model and prior settings."""
        device = next(self.model.parameters()).device
        state = torch.load(path, map_location=device, weights_only=False)
        for key, cls in (("model", ModelConfig), ("prior", PriorConfig)):
            saved = asdict(cls(**state["settings"][key]))  # fills newer settings
            assert saved == self.settings[key], f"checkpoint has other {key} settings"
        self.model.load_state_dict(state["model"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.scaler.load_state_dict(state["scaler"])
        self.generator.set_state(state["generator"].cpu())
        self.imagination.set_state(state["imagination"].cpu())
        self.step = state["step"]


def prior_of(config: TrainConfig) -> PriorConfig:
    """The run's prior: the named one, with the run's query reveals."""
    return replace(PRIORS[config.prior], query_reveal=config.query_reveal)


def validation_sets(prior: PriorConfig, device: torch.device) -> dict[str, Task]:
    """Fixed held-out tasks: context size x (observational, half interventional).

    When the prior reveals query cells, two more sets have every query reveal
    some of its row (scored against the conditional oracle).
    """
    config = replace(prior, queries=32, samples=4, query_reveal=0.0, oracle_draws=4096)
    generator = torch.Generator(device).manual_seed(10_000)
    sets = {}
    for rows in VALIDATION_ROWS:
        for name, share in (("observational", 0.0), ("mixed", 0.5)):
            k = min(int(rows * share), rows - prior.min_observational)
            count = torch.full((256,), k, device=device)
            task = sample_tasks(config, 256, generator, device, rows, count)
            sets[f"{name}/{rows}"] = task
    if prior.query_reveal > 0:
        revealing = replace(prior, queries=32, samples=1, query_reveal=1.0)
        for rows in (64, 200):
            count = torch.full((256,), rows // 2, device=device)
            task = sample_tasks(revealing, 256, generator, device, rows, count)
            sets[f"revealed/{rows}"] = task
    plain = replace(prior, queries=2, samples=1, query_reveal=0.0)
    for name, share in (("observational", 0.0), ("mixed", 0.5)):
        count = torch.full((128,), 32 * (share > 0), device=device)
        sets[f"drift/{name}/64"] = sample_tasks(
            plain, 128, generator, device, 64, count
        )
    return sets


@torch.no_grad()
def validate(model: InterventionalPFN, sets: dict[str, Task]) -> dict[str, dict]:
    """Mean NLL and its excess over the oracle, split by confounding; drift.

    Drift sets report the noise-corrected drift and the size of one update, for
    target and full imagined rows, from 16 imagined rows per query.
    """
    model.eval()
    report = {}
    for name, task in sets.items():
        if name.startswith("drift/"):
            report[name] = {}
            for rows in ("target", "full"):
                generator = torch.Generator(task.values.device).manual_seed(20_000)
                with _autocast(task.values.device):
                    stats = drift(model, task, 16, generator, rows)
                report[name][rows] = {
                    "drift": round(float((stats["kl"] - stats["noise"]).mean()), 6),
                    "update": round(float(stats["update"].mean()), 6),
                }
            continue
        with _autocast(task.values.device):
            logits = predict(model, task)[:, :, None]
        logits = logits.expand(*task.query_samples.shape, model.config.bins)
        nll = -model.bar.log_prob(logits, task.query_samples).mean((1, 2))
        if task.scm.curved and name.startswith("revealed/"):  # no exact answer
            report[name] = {"nll": round(float(nll.mean()), 4)}
            continue
        excess = nll - oracle_nll(task).mean(-1)
        confounded = task.scm.confounded
        report[name] = {
            "nll": round(float(nll.mean()), 4),
            "excess_unconfounded": round(float(excess[~confounded].mean()), 4),
            "excess_confounded": round(float(excess[confounded].mean()), 4),
        }
    model.train()
    return report


def _autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(device.type, torch.float16, enabled=device.type == "cuda")


def _learning_rate(config: TrainConfig, step: int) -> float:
    """Linear warmup, then cosine decay to a tenth."""
    if step < config.warmup:
        return config.lr * (step + 1) / config.warmup
    span = max(1, config.steps - config.warmup)
    progress = min(1.0, (step - config.warmup) / span)
    return config.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def _git_commit() -> str:
    here = Path(__file__).resolve().parent
    command = ["git", "-C", str(here), "rev-parse", "HEAD"]
    return subprocess.check_output(command, text=True).strip()


def build(model_config: ModelConfig, config: TrainConfig, device: torch.device) -> Run:
    """A fresh run: bin borders from prior samples, model, optimiser, random state."""
    prior = prior_of(config)
    assert model_config.max_vars == prior.max_vars, (model_config, prior.max_vars)
    border_generator = torch.Generator(device).manual_seed(config.seed + 1)
    border_tasks = replace(prior, queries=32, samples=1)
    sample = sample_tasks(border_tasks, 2048, border_generator, device, rows=16)
    borders = prior_borders(sample.query_samples.cpu(), model_config.bins)
    torch.manual_seed(config.seed)  # the model's initial weights
    model = build_model(model_config, borders).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    return Run(
        model=model,
        optimiser=optimiser,
        scaler=torch.amp.GradScaler(enabled=device.type == "cuda"),
        generator=torch.Generator(device).manual_seed(config.seed),
        imagination=torch.Generator(device).manual_seed(config.seed + 2),
        settings={
            "model": asdict(model_config),
            "train": asdict(config),
            "prior": asdict(prior),
            "commit": _git_commit(),
        },
    )


def _start(run: Run, checkpoint: Path, init: str) -> None:
    """Resume from ``checkpoint`` if it exists, else copy weights from ``init``."""
    if checkpoint.exists():
        run.load(checkpoint)
    elif init:
        device = next(run.model.parameters()).device
        state = torch.load(init, map_location=device, weights_only=False)
        saved = asdict(ModelConfig(**state["settings"]["model"]))
        assert saved == run.settings["model"], "--init has other model settings"
        run.model.load_state_dict(state["model"])


def _update(run: Run, loss: torch.Tensor, clip: float) -> None:
    """One optimiser step on a finite loss, with gradient clipping."""
    assert torch.isfinite(loss), f"loss {float(loss)} at step {run.step}"
    run.optimiser.zero_grad(set_to_none=True)
    run.scaler.scale(loss).backward()
    run.scaler.unscale_(run.optimiser)
    torch.nn.utils.clip_grad_norm_(run.model.parameters(), clip)
    run.scaler.step(run.optimiser)
    run.scaler.update()
    run.step += 1


def _losses(
    model: InterventionalPFN, task: Task, config: TrainConfig, run: Run
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The batch's NLL, and the drift penalty on its first tasks if the run has one."""
    nll = -model.log_prob(task).mean()
    if config.drift_weight == 0:
        return nll, None
    first = take(task, torch.arange(config.drift_tasks, device=task.values.device))
    imagined, rows = config.drift_imagined, config.drift_rows
    penalty = drift_loss(model, first, imagined, rows, run.imagination).mean()
    return nll, penalty


def train(
    model_config: ModelConfig, config: TrainConfig, out: Path, device: torch.device
) -> InterventionalPFN:
    """Train, or resume training, in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    run = build(model_config, config, device)
    checkpoint = out / "checkpoint.pt"
    _start(run, checkpoint, config.init)
    (out / "config.json").write_text(json.dumps(run.settings, indent=2))
    prior = prior_of(config)
    sets = validation_sets(prior, device)
    model, optimiser = run.model, run.optimiser
    params = sum(p.numel() for p in model.parameters())
    print(f"{params / 1e6:.2f}M parameters, starting at step {run.step}", flush=True)

    def log(record: dict) -> None:
        line = json.dumps(record)
        print(line, flush=True)
        with (out / "log.jsonl").open("a") as file:
            file.write(line + "\n")

    assert config.drift_rows in ("target", "full"), config.drift_rows
    assert config.drift_weight == 0 or config.drift_tasks <= config.batch, (
        config.drift_tasks,
        config.batch,
    )
    start, losses, drifts = time.time(), [], []
    model.train()
    while run.step < config.steps and (time.time() - start) / 60 < config.minutes:
        task = sample_tasks(prior, config.batch, run.generator, device)
        for group in optimiser.param_groups:
            group["lr"] = _learning_rate(config, run.step)
        with _autocast(device):
            nll, penalty = _losses(model, task, config, run)
        loss = nll if penalty is None else nll + config.drift_weight * penalty
        if penalty is not None:
            drifts.append(penalty.detach())
        _update(run, loss, config.clip)
        losses.append(nll.detach())
        minutes = round((time.time() - start) / 60, 2)
        if run.step % config.log_every == 0:
            record = {
                "step": run.step,
                "loss": round(float(torch.stack(losses).mean()), 4),
            }
            if drifts:
                record["drift"] = round(float(torch.stack(drifts).mean()), 6)
            log({**record, "minutes": minutes})
            losses, drifts = [], []
        if run.step % config.validate_every == 0:
            log(
                {
                    "step": run.step,
                    "minutes": minutes,
                    "validation": validate(model, sets),
                }
            )
        if run.step % config.checkpoint_every == 0:
            run.save(checkpoint)
    run.save(checkpoint)
    if run.step % config.validate_every:
        minutes = round((time.time() - start) / 60, 2)
        log({"step": run.step, "minutes": minutes, "validation": validate(model, sets)})
    return model


def _add_fields(parser: argparse.ArgumentParser, cls: type) -> None:
    for field in dataclasses.fields(cls):
        flag = "--" + field.name.replace("_", "-")
        parser.add_argument(flag, type=type(field.default), default=field.default)


def main() -> None:
    """Parse the command line and train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    default = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default)
    _add_fields(parser, ModelConfig)
    _add_fields(parser, TrainConfig)
    args = vars(parser.parse_args())

    def pick(cls: type) -> dict:
        names = {field.name for field in dataclasses.fields(cls)}
        return {k: v for k, v in args.items() if k in names}

    config = TrainConfig(**pick(TrainConfig))
    assert config.prior in PRIORS, f"--prior must be one of {sorted(PRIORS)}"
    model_config = ModelConfig(**pick(ModelConfig))
    train(model_config, config, args["out"], torch.device(args["device"]))


if __name__ == "__main__":
    main()
