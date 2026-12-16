"""Losses and checkpoint selection metrics used for the released weights."""

import torch
from torch.nn import functional as F

from catanbot.immunity.forecasts import public_value


def race_loss(model, rows):
    """Labels are the winner, two future award owners and hidden VP count."""
    x, y = rows[:, :-4], rows[:, -4:]
    delta, cards, awards, _ = model(x)
    base = 2 * torch.atanh(x[:, -1].clamp(-.9999, .9999))
    win = F.binary_cross_entropy_with_logits(base + delta, y[:, 0])
    hidden = F.cross_entropy(cards, y[:, 3].long())
    owner = F.cross_entropy(awards.flatten(0, 1), y[:, 1:3].long().flatten() + 1)
    return win + .18 * hidden + .19 * owner + .015 * delta.square().mean()


@torch.no_grad()
def race_metrics(model, rows):
    results = []
    for part in rows.split(8192):
        x, y = part[:, :-4], part[:, -4:]
        _, cards, awards, _ = model(x)
        vp = (cards.softmax(1) * model.symbolic.k).sum(1)
        # Checkpoint selection used a .45 correction and no income adjustment.
        revised = (model.revise(x, .45, 0.) + 1) * .5
        correct = awards.argmax(2) == y[:, 1:3] + 1
        results.append(torch.stack((revised - y[:, 0], vp - y[:, 3], x[:, 137] > .01,
                                    correct.float().sum(1), (x[:, -1] + 1) * .5 - y[:, 0]), 1))
    table = torch.cat(results)
    return dict(brier=float(table[:, 0].square().mean()),
                vp_mse=float(table[table[:, 2] > 0, 1].square().mean()),
                award_accuracy=float(table[:, 3].mean() * .5),
                clairo_brier=float(table[:, 4].square().mean()))


@torch.no_grad()
def hand_examples(race, rows):
    """Freeze Race and keep the recorded hand separate from its public inputs."""
    examples = []
    for part in rows.split(8192):
        x, y = part[:, :-4], part[:, -4:]
        logit, features, basis = public_value(race, x)
        # 23 features, 6 x 4 centered basis, public logit, card count, win, VP.
        examples.append(torch.cat((features, basis.flatten(1), logit[:, None],
                                   x[:, 137:138], y[:, [0, 3]]), 1))
    return torch.cat(examples)


def hand_delta(model, rows):
    return model(rows[:, :23], rows[:, 23:47].reshape(-1, 6, 4), rows[:, -1])


def hand_loss(model, rows):
    delta = hand_delta(model, rows)
    win = F.binary_cross_entropy_with_logits(rows[:, -4] + delta, rows[:, -2])
    return win + .01 * delta.square().mean()


@torch.no_grad()
def hand_metrics(model, rows):
    public, win = rows[:, -4], rows[:, -2]
    revised = public + hand_delta(model, rows).clamp(-1.6, 1.6)
    held = rows[:, -3] > 0
    return dict(held_loss=float(F.binary_cross_entropy_with_logits(revised[held], win[held])),
                public_brier=float((public.sigmoid() - win).square().mean()),
                brier=float((revised.sigmoid() - win).square().mean()))


def forecast_loss(model, rows, *, economy):
    """The final column (hidden VP) is for diagnostics only."""
    x, y = rows[:, :-5], rows[:, -5:]
    delta, gain, finish = model(x, economy)
    base = 2 * torch.atanh(x[:, -1].clamp(-.99999, .99999))
    win = F.binary_cross_entropy_with_logits(base + delta, y[:, 0])
    points = F.cross_entropy(gain.flatten(0, 1), y[:, 1:3].long().flatten())
    end = F.cross_entropy(finish, y[:, 3].long())
    return win + .15 * points + .18 * end + .018 * delta.square().mean()


@torch.no_grad()
def forecast_metrics(model, rows, *, economy):
    results = []
    for part in rows.split(8192):
        x, y = part[:, :-5], part[:, -5:]
        delta, gain, finish = model.predict(x, economy)
        base = 2 * torch.atanh(x[:, -1].clamp(-.99999, .99999))
        win = (base + delta.clamp(-.6, .6)).sigmoid()
        results.append(torch.cat(((win - y[:, 0]).square()[:, None],
                                  (gain - y[:, 1:3]).square(), y[:, 1:3],
                                  (gain[:, 0] > gain[:, 1])[:, None],
                                  (finish.argmax(1) == y[:, 3])[:, None],
                                  (y[:, 3] == 0)[:, None]), 1))
    table = torch.cat(results)
    different = table[:, 3] != table[:, 4]
    ahead = table[different, 3] > table[different, 4]
    quicker = (table[different, 5] > 0) == ahead
    return dict(brier=float(table[:, 0].mean()), points_rmse=float(table[:, 1:3].mean().sqrt()),
                quicker_accuracy=float(quicker.float().mean()), unequal=int(different.sum()),
                end_accuracy=float(table[:, 6].mean()), predict_no_end=float(table[:, 7].mean()))


def selection_score(name, metrics):
    """Lower is better. Test rows are only scored after selection."""
    if name == "race":
        return metrics["brier"] + .05 * metrics["vp_mse"] - .03 * metrics["award_accuracy"]
    if name == "hand":
        return metrics["held_loss"]
    if name == "forecast":
        return metrics["brier"] + .02 * metrics["points_rmse"] - .02 * metrics["quicker_accuracy"]
    raise ValueError(f"Unknown model {name}")
