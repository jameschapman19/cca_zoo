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
from eval import oracle_nll
from model import InterventionalPFN, ModelConfig, prior_borders
from prior import WIDENED, PriorConfig, Task, sample_tasks

PRIORS = {"brief": PriorConfig(), "widened": WIDENED}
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
    settings: dict
    step: int = 0

    def save(self, path: Path) -> None:
        """Write atomically, so an interrupted save leaves the last checkpoint."""
        state = {
            "model": self.model.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "scaler": self.scaler.state_dict(),
            "generator": self.generator.get_state(),
            "step": self.step,
            "settings": self.settings,
        }
        torch.save(state, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    def load(self, path: Path) -> None:
        """Restore a checkpoint made with the same model and prior settings."""
        device = next(self.model.parameters()).device
        state = torch.load(path, map_location=device, weights_only=False)
        for key in ("model", "prior"):
            saved = state["settings"][key]
            assert saved == self.settings[key], f"checkpoint has other {key} settings"
        self.model.load_state_dict(state["model"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.scaler.load_state_dict(state["scaler"])
        self.generator.set_state(state["generator"].cpu())
        self.step = state["step"]


def prior_of(config: TrainConfig) -> PriorConfig:
    """The run's prior: the named one, with the run's query reveals."""
    return replace(PRIORS[config.prior], query_reveal=config.query_reveal)


def validation_sets(prior: PriorConfig, device: torch.device) -> dict[str, Task]:
    """Fixed held-out tasks: context size x (observational, half interventional).

    When the prior reveals query cells, two more sets have every query reveal
    some of its row (scored against the conditional oracle).
    """
    config = replace(prior, queries=32, samples=4, query_reveal=0.0)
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
    return sets


@torch.no_grad()
def validate(model: InterventionalPFN, sets: dict[str, Task]) -> dict[str, dict]:
    """Mean NLL and its excess over the oracle, split by confounding."""
    model.eval()
    report = {}
    for name, task in sets.items():
        with _autocast(task.values.device):
            nll = -model.log_prob(task).mean((1, 2))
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
    border_generator = torch.Generator(device).manual_seed(config.seed + 1)
    border_tasks = replace(prior, queries=32, samples=1)
    sample = sample_tasks(border_tasks, 2048, border_generator, device, rows=16)
    borders = prior_borders(sample.query_samples.cpu(), model_config.bins)
    torch.manual_seed(config.seed)  # the model's initial weights
    model = InterventionalPFN(model_config, borders).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    return Run(
        model=model,
        optimiser=optimiser,
        scaler=torch.amp.GradScaler(enabled=device.type == "cuda"),
        generator=torch.Generator(device).manual_seed(config.seed),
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
        saved = state["settings"]["model"]
        assert saved == run.settings["model"], "--init has other model settings"
        run.model.load_state_dict(state["model"])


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
    model, optimiser, scaler = run.model, run.optimiser, run.scaler
    params = sum(p.numel() for p in model.parameters())
    print(f"{params / 1e6:.2f}M parameters, starting at step {run.step}", flush=True)

    def log(record: dict) -> None:
        line = json.dumps(record)
        print(line, flush=True)
        with (out / "log.jsonl").open("a") as file:
            file.write(line + "\n")

    start, losses = time.time(), []
    model.train()
    while run.step < config.steps and (time.time() - start) / 60 < config.minutes:
        task = sample_tasks(prior, config.batch, run.generator, device)
        for group in optimiser.param_groups:
            group["lr"] = _learning_rate(config, run.step)
        with _autocast(device):
            loss = -model.log_prob(task).mean()
        assert torch.isfinite(loss), f"loss {float(loss)} at step {run.step}"
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip)
        scaler.step(optimiser)
        scaler.update()
        run.step += 1
        losses.append(loss.detach())
        minutes = round((time.time() - start) / 60, 2)
        if run.step % config.log_every == 0:
            mean = round(float(torch.stack(losses).mean()), 4)
            log({"step": run.step, "loss": mean, "minutes": minutes})
            losses = []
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
