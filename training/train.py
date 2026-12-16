"""Train Immunity's three networks or evaluate an existing set of weights."""

import argparse
from dataclasses import asdict, dataclass
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from catanbot.immunity.forecasts import Forecast, Marginal, Race, load_race
from .audit import check_splits
from . import objectives as obj


@dataclass(frozen=True)
class Recipe:
    seed: int
    epochs: int
    lr: float
    decay: float
    lr_drop: float


RECIPES = {
    "race": Recipe(28045017, 10, .002, .05, .80),
    "hand": Recipe(8952947, 18, .006, .03, 0.),
    "forecast": Recipe(1349585, 14, .0025, .04, .85),
}


def read_rows(folder, shards, device):
    """Keep the original shard order so seeded permutations index the same rows."""
    batches = []
    for index in shards:
        with np.load(folder / f"games-{index:03d}.npz", allow_pickle=False) as data:
            batches.append(np.column_stack((data["x"], data["y"])))
    return torch.from_numpy(np.concatenate(batches)).to(device).float()


def build(name, weights, device):
    """Return the trainable model, frozen Race dependency, loss and metrics."""
    if name == "race":
        model = Race()
        nn.init.zeros_(model.out[-1].weight)
        nn.init.zeros_(model.out[-1].bias)
        return model.to(device), None, obj.race_loss, obj.race_metrics
    race = load_race(weights / "immunity_race.pt", device).requires_grad_(False)
    if name == "hand":
        return Marginal().to(device), race, obj.hand_loss, obj.hand_metrics
    if name == "forecast":
        model = Forecast()
        nn.init.zeros_(model.calibration[-1].weight)
        nn.init.zeros_(model.calibration[-1].bias)
        loss = partial(obj.forecast_loss, economy=race.symbolic)
        metrics = partial(obj.forecast_metrics, economy=race.symbolic)
        return model.to(device), race, loss, metrics
    raise ValueError(f"Unknown model {name}")


def fit(name, model, loss_fn, metrics, train, valid, path, epochs, log):
    recipe = RECIPES[name]
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.decay,
                                  fused=train.is_cuda)
    best, selected = math.inf, None
    for epoch in range(epochs):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = recipe.lr * (1 - recipe.lr_drop * epoch / epochs)
        for indices in torch.randperm(len(train), device=train.device).split(4096):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, train.index_select(0, indices))
            loss.backward()
            if name == "race":
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        results = metrics(model.eval(), valid)
        score = obj.selection_score(name, results)
        if not math.isfinite(score):
            raise ValueError(f"Undefined {name} validation score. Check the data or increase --batch.")
        if score < best:
            best, selected = score, epoch + 1
            # A raw state dict is the format consumed by the player.
            tmp = path.with_suffix(".tmp")
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp)
            tmp.replace(path)
        log(phase="validation", epoch=epoch + 1, score=score, **results)
    return selected


def run_one(name, data, weights, device, *, evaluate=False, epochs=None):
    recipe = RECIPES[name]
    torch.manual_seed(recipe.seed)
    model, race, loss, metrics = build(name, weights, device)
    path = weights / f"immunity_{name}.pt"
    folder = data / ("forecast" if name == "forecast" else "race")

    def rows(indices):
        raw = read_rows(folder, indices, device)
        return obj.hand_examples(race, raw) if name == "hand" else raw

    def log(**fields):
        line = json.dumps(dict(model=name, **fields), allow_nan=False)
        print(line, flush=True)
        if not evaluate:
            with (weights / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                print(line, file=stream)

    selected = None
    if not evaluate:
        train, valid = rows(range(1, 9)), rows([9])
        if name == "hand":
            # A count of zero leaves no uncertainty about the other hand.
            train = train[train[:, -3] > 0]
        if not len(train):
            raise ValueError(f"No usable {name} training examples")
        config = {**asdict(recipe), "epochs": epochs or recipe.epochs}
        log(phase="start", device=str(device), torch_version=torch.__version__,
            train=len(train), validation=len(valid), **config)
        selected = fit(name, model, loss, metrics, train, valid, path, config["epochs"], log)
        del train, valid

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    test = rows([0])
    results = metrics(model.eval(), test)
    log(phase="test", rows=len(test), selected_epoch=selected, **results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Output of training.selfplay")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="New directory for checkpoints and metrics")
    mode.add_argument("--evaluate", type=Path, help="Score this directory's weights without fitting")
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, help="Override all three epoch counts for a short run")
    args = parser.parse_args()
    if args.epochs is not None and (args.epochs < 1 or args.evaluate is not None):
        parser.error("--epochs requires a positive count and --out")
    if args.out is not None and args.out.exists():
        parser.error("Choose a new --out directory to keep existing weights intact")
    torch.set_num_threads(1)
    splits = check_splits(args.data)
    print(json.dumps(splits), flush=True)
    if args.out is not None:
        args.out.mkdir(parents=True)
        (args.out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    for name in RECIPES:
        run_one(name, args.data, args.out or args.evaluate, args.device,
                evaluate=args.evaluate is not None, epochs=args.epochs)


if __name__ == "__main__":
    main()
