"""Immunity's public forecasts and conditional evaluation of simulated leaves.

Each feature row starts with 309 observation values from the v4 encoder, followed
by Clairo's signed value. Seat zero always refers to the player whose observation
is being scored. Only SampledJudge reads a VP count from a simulated hand.
"""
from __future__ import annotations

import itertools

import torch
from torch import nn


def compress(nodes, edges, players, glob):
    """Retain public production, the best city upgrades and road opportunities."""
    owner = nodes[:, :, :4].reshape(len(nodes), 54, 2, 2)
    pips = nodes[:, :, 12:17]
    pieces = owner[:, :, :, 0] + 2 * owner[:, :, :, 1]
    income = torch.bmm(pieces.transpose(1, 2), pips)
    upgrades = owner[:, :, :, 0, None] * pips[:, :, None, :]
    growth = torch.cat((upgrades.amax(1), upgrades.sum(3).amax(1)[:, :, None]), 2)
    cuts = nodes[:, :, 23:25]
    rival_reach = nodes[:, :, 17:19].flip(2)
    vulnerable = (cuts * rival_reach).amax(1)
    extension = edges[:, :, 4:6].amax(1)
    return torch.cat((players.flatten(1), glob[:, :21], income.flatten(1),
                      growth.flatten(1), vulnerable, extension), 1)


class Economy(nn.Module):
    """Add bank-trade capacity, award threats and bounds on hidden VP."""

    def __init__(self):
        super().__init__()
        self.register_buffer("subset", torch.tensor(list(itertools.product([0., 1.], repeat=3))))
        # Sheep, wheat and ore needed for city + development, development, city.
        self.register_buffer("cost", torch.tensor([[1., 3., 4.], [1., 1., 1.], [0., 2., 3.]]))
        self.register_buffer("k", torch.arange(6).float())

    def capacity(self, q, ratio):
        # For a repeated purchase at rate z, each resource with surplus q-z*c
        # contributes min(q-z*c, (q-z*c)/ratio). Each choice of terms gives
        # one upper bound on z. Wood and brick are always fully exchangeable.
        r = ratio.reciprocal()
        w = self.subset + (1 - self.subset) * r[..., None, 2:]
        stock = (q[..., None, 2:] * w).sum(-1) + (q[..., :2] * r[..., :2]).sum(-1, keepdim=True)
        need = w @ self.cost.T
        return (stock[..., None] / need).amin(-2)

    def forward(self, x):
        p = x[:, :262].view(len(x), 2, 131)
        g = x[:, 262:283]
        q = x[:, 283:293].view(len(x), 2, 5) * 10.
        rates = (p[:, :, 40:45] * 4).round().clamp(2, 4)
        flow = self.capacity(q, rates)
        held = p[:, :, 27:29]
        vp = p[:, :, 22] * 15
        permanent = vp - 2 * held.sum(2)
        knights = (p[:, :, 17] * 5).round()
        roads = (p[:, :, 26] * 15).round()
        extended = (x[:, 307:309] * 15).round()
        army_gap = (knights.flip(1) + 1).clamp_min(3.) - knights
        road_gap = (roads.flip(1) + 1).clamp_min(5.) - extended
        gain = extended - roads
        take = torch.stack(((road_gap <= 0) & (held[:, :, 0] == 0),
                            (army_gap <= 1) & (held[:, :, 1] == 0)), 2).float()

        # Bound the rival's VP count by the unseen cards, hand size and
        # knowledge that a live opponent has fewer than 15 total points.
        pool = (g[:, 16:21] * 14).round()
        count = (p[:, 1, 6] * 5).round()
        unknown = pool.sum(1)
        lo = (count - unknown + pool[:, 4]).clamp_min(0)
        hi = torch.minimum(pool[:, 4], torch.minimum(count, 14 - vp[:, 1].round())).clamp_min(0)
        hi = torch.maximum(lo, hi)
        possible = (self.k[None] >= lo[:, None]) & (self.k[None] <= hi[:, None])
        avg = count * pool[:, 4] / unknown.clamp_min(1)
        estimate = torch.stack((vp[:, 0], vp[:, 1] + avg), 1)
        gap = estimate - estimate.flip(1)
        insecure = (gap > 0) & (gap <= 2 * (held - held.flip(1)).sum(2))
        surplus = ((p[:, :, :5] * 10).round() / rates).floor().sum(2)
        extra = torch.stack((permanent * .1, knights * .2, roads * .1, army_gap * .25, road_gap * .2,
                             gain.clamp_min(0.) * .33, insecure.float(), surplus * .33, q.sum(2) * .03,
                             gap * .2, (q[:, :, 3] == 0).float(), (q[:, :, 4] == 0).float()), 2)
        features = torch.cat((x, extra.flatten(1), take.flatten(1), flow.flatten(1) * .3), 1)
        return features, possible, flow


def _adjustments(x, delta, flow, mix, supply):
    base = 2 * torch.atanh(x[:, -1].clamp(-.99999, .99999))
    # Discount future production as either seat approaches victory.
    stage = 15 * torch.maximum(x[:, 22], x[:, 153])
    weight = ((14. - stage) / 6.).clamp(0., 1.)
    capacity = (flow[:, 0, 0] - flow[:, 1, 0]).clamp(-1.7, 1.7)
    return base, mix * delta.clamp(-.55, .55), supply * capacity * weight


class Race(nn.Module):
    """Predict the value correction, hidden VP and ownership of each award."""

    def __init__(self):
        super().__init__()
        self.symbolic = Economy()
        self.trunk = nn.Sequential(nn.Linear(344, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU())
        self.cards = nn.Linear(96, 6)
        self.awards = nn.Linear(96, 6)
        self.out = nn.Sequential(nn.Linear(108, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        features, possible, flow = self.symbolic(x)
        z = self.trunk(features)
        cards = self.cards(z).float().masked_fill(~possible, -1e4)
        awards = self.awards(z).float().reshape(-1, 2, 3)
        joint = torch.cat((z, cards.softmax(1), awards.softmax(2).flatten(1)), 1)
        return self.out(joint).float()[:, 0], cards, awards, flow

    def revise(self, x, mix, supply):
        delta, _, _, flow = self(x)
        base, correction, income = _adjustments(x, delta, flow, mix, supply)
        return torch.tanh(.5 * (base + (correction + income)))


class Judge(nn.Module):
    """Clairo's signed value with public race and production adjustments."""

    obs_version = 4
    oracle_dim = 0
    bf16_ok = True

    def __init__(self, base, model, mix=.45, supply=.09):
        super().__init__()
        self.base, self.model, self.mix, self.supply = base, model, mix, supply

    def value_only(self, tiles, nodes, edges, players, glob, oracle=None):
        if oracle is not None:
            raise ValueError("Only public observations are supported")
        value = self.base.value_only(tiles, nodes, edges, players, glob)
        with torch.autocast("cuda", enabled=False):
            x = compress(nodes, edges, players, glob)
            return self.model.revise(torch.cat((x, value[:, None].float()), 1), self.mix, self.supply)


def public_value(model, x, mix=.35, supply=.055):
    """Build a correction centered over the public distribution of VP cards."""
    delta, cards, owners, flow = model(x)
    base, correction, income = _adjustments(x, delta, flow, mix, supply)
    value = base + correction + income
    p = x[:, :262].reshape(-1, 2, 131)
    j = model.symbolic.k
    public = (p[:, 1, 21] * 15).round()
    count = (p[:, 1, 6] * 5).round()
    prob = cards.softmax(1)
    mu = prob @ j
    # Model the effect of using up every held card as VP, and crossing
    # either of the last two score thresholds before victory.
    basis = torch.stack((j.expand(len(x), -1), (j == count[:, None]).float(),
                         (public[:, None] + j >= 13).float(), (public[:, None] + j >= 14).float()), 2)
    centered = basis - (basis * prob[:, :, None]).sum(1, keepdim=True)
    resources = (p[:, :, :5] * 10).round().sum(2).clamp_max(15.) / 10
    knights = (p[:, :, 17] * 5).round()
    need = ((knights[:, 0] + 1).clamp_min(3) - knights[:, 1]).clamp(-2, 3)
    context = torch.stack((mu * .25, count * .25, need / 3, torch.tanh(value * .5),
                           x[:, 271], x[:, 277]), 1)
    features = torch.cat((p[:, :, 21].reshape(-1, 2), p[:, 0, 22:23], p[:, :, 27:29].reshape(-1, 4),
                          resources, flow[:, :, 0] * .25, context, owners.softmax(2).flatten(1)), 1)
    return value, features, centered


class Marginal(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(23, 32), nn.SiLU(), nn.Linear(32, 16),
                                   nn.SiLU(), nn.Linear(16, 4))

    def forward(self, features, centered, vp):
        # Fixed-size gathers work inside a captured CUDA graph.
        row = centered.gather(1, vp.long()[:, None, None].expand(-1, 1, 4)).squeeze(1)
        return (self.model(features) * row).sum(1)


class SampledJudge(nn.Module):
    """Evaluate a search leaf after the simulator has sampled an opponent hand."""

    obs_version = 4
    oracle_dim = 16
    bf16_ok = True

    def __init__(self, judge, head, scale):
        super().__init__()
        self.judge, self.head, self.scale = judge, head, scale

    def value_only(self, tiles, nodes, edges, players, glob, oracle=None):
        if oracle is None:
            raise ValueError("Only for simulated leaves")
        v = self.judge.base.value_only(tiles, nodes, edges, players, glob)
        with torch.autocast("cuda", enabled=False):
            x = torch.cat((compress(nodes, edges, players, glob), v[:, None].float()), 1)
            logit, features, basis = public_value(self.judge.model, x, self.judge.mix, self.judge.supply)
            vp = (oracle[:, 4] * 5).round().nan_to_num().clamp(0, 5)
            extra = self.head(features, basis, vp).clamp(-1.6, 1.6)
            return torch.tanh(.5 * (logit + self.scale * extra))


class Forecast(nn.Module):
    """Estimate each player's permanent point gains and the chance of an early finish."""

    def __init__(self):
        super().__init__()
        self.register_buffer("cost", torch.tensor([
            [1., 1., 1., 1., 0.], [0., 0., 0., 2., 3.], [0., 0., 1., 1., 1.],
            [2., 2., 1., 1., 0.], [1., 1., 1., 3., 3.], [0., 0., 1., 3., 4.],
            [0., 0., 0., 4., 6.], [0., 0., 2., 2., 2.],
        ]))
        self.register_buffer("bins", torch.arange(5, dtype=torch.float32))
        self.trunk = nn.Sequential(nn.Linear(376, 160), nn.SiLU(), nn.Linear(160, 96), nn.SiLU())
        self.points = nn.Linear(96, 10)
        self.finish = nn.Linear(96, 3)
        self.calibration = nn.Sequential(nn.Linear(109, 48), nn.SiLU(), nn.Linear(48, 1))

    def trades(self, p):
        # Count whole bank exchanges after reserving each target's ingredients.
        hand = (p[:, :, :5] * 10).round()
        ratio = (4 * p[:, :, 40:45]).round().clamp(2., 4.)
        delta = hand[:, :, None, :] - self.cost
        short = (-delta).clamp_min(0.).sum(-1)
        spare = (delta.clamp_min(0.) / ratio[:, :, None, :]).floor().sum(-1)
        left = spare - short
        return torch.cat((left.clamp(-4., 4.) * .25, (left >= 0).float()), -1)

    def forward(self, x, economy):
        aug, _, _ = economy(x)
        extra = self.trades(x[:, :262].reshape(-1, 2, 131))
        h = self.trunk(torch.cat((aug, extra.flatten(1)), 1))
        points = self.points(h).float().reshape(-1, 2, 5)
        finish = self.finish(h).float()
        z = torch.cat((h, points.softmax(-1).flatten(1), finish.softmax(1)), 1)
        return self.calibration(z).float()[:, 0], points, finish

    def predict(self, x, economy):
        delta, points, finish = self(x, economy)
        gain = (points.softmax(-1) * self.bins).sum(2)
        return delta, gain, finish.softmax(1)


def _load(model, path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def load_race(path, device):
    return _load(Race(), path, device)


def load_hand(path, device):
    return _load(Marginal(), path, device)


def load_forecast(path, device):
    return _load(Forecast(), path, device)
