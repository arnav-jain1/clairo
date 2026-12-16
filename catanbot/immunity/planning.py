"""Immunity's hidden-card model, threat forecasts and search constraints."""
from dataclasses import replace

import cppanatron as cpp
import numpy as np
import torch
from torch import nn

from ..deep_search import DeepSearcher


def searchers(bot, seed):
    """Keep the v53 plan and reply engine, increasing effort in close races."""
    normal = replace(
        bot.searcher.cfg, guess=True, guess_alpha=1., threads=6, pmin=.012,
        win_reach=4, win_depth=13, win_nodes=32000, opp_win_reach=2,
        rollout_win_reach=2, stratify_roll=True, rollout_from_reply=True,
        control_turns=2, turns=7, end_turns=8, prior_se=.022, anchor_se=.75,
        samples=64, gap=.25, close_gap=.014, close_samples=80,
    )
    urgent = replace(
        normal, topk=12, pmin=.003, reply_depth=6, reply_topk=5, reply_beam=14,
        ply2_depth=4, turns=12, end_reach=5, end_turns=16, opp_win_reach=3,
        control_turns=3, samples=80, close_samples=112, prior_se=.028, anchor_se=.90,
    )
    return tuple(DeepSearcher(bot.actor, bot.critic, bot.spaces, cfg, device=bot.device, seed=seed+i)
                 for i, cfg in enumerate((normal, urgent)))


def card_belief(players, glob, aux):
    """Estimate sampling weights over the unseen development cards.

    Condition the VP distribution on the hand size, deck and absence of a
    winner. The native search samples actual cards without replacement.
    """
    pool = (glob[:, 16:21] * 14).round()
    count = (players[:, 1, 6] * 5).round()
    public = (players[:, 1, 21] * 15).round()
    dist = aux[:, :6].softmax(1)
    kind = aux[:, 14:19] * 5
    k = torch.arange(6, device=dist.device)
    lo = (count - pool[:, :4].sum(1)).clamp_min(0)
    hi = torch.minimum(torch.minimum(count, pool[:, 4]), 14 - public)
    feasible = (k >= lo[:, None]) & (k <= hi[:, None])
    prob = (dist + .00001) * feasible
    prob = prob / prob.sum(1, keepdim=True).clamp_min(1.e-9)
    vp = (prob * k).sum(1)
    normal = pool[:, :4]
    base = normal / normal.sum(1, keepdim=True).clamp_min(1.)
    other = kind[:, :4].clamp_min(0.) * normal.gt(0) + .2 * base
    makeup = .45 * base + .55 * other / other.sum(1, keepdim=True).clamp_min(1.e-5)
    target = torch.cat((makeup * (count - vp)[:, None], vp[:, None]), 1)
    fraction = (target / pool.clamp_min(1.)).clamp(0., .985)
    weights = -torch.log1p(-fraction) * pool
    return weights * count[:, None] / weights.sum(1, keepdim=True).clamp_min(1.e-6), vp


def urgent_search(p, glob, ours, theirs, win, owners, flow, gain, finish):
    """Allocate longer search when permanent points or a short finish threaten a lead."""
    held = p[:, 0, 27:29]
    margin = ours - theirs - 2 * (held - p[:, 1, 27:29]).sum(1)
    projected = margin + gain[:, 0] - gain[:, 1]
    vulnerable = (held.sum(1) > 0) & (projected < .5)
    pressure = (flow[:, 1, 0] - flow[:, 0, 0] > .35) & (glob[:, 9] >= .30)
    fast_rival = (gain[:, 1] > gain[:, 0] + .45) & (glob[:, 9] >= .30)
    deadline = finish[:, 1:].sum(1) > .25
    transfer = ((owners.softmax(2)[:, :, 0] > .20) & (held > 0)).any(1)
    close = win.abs() < 3.
    urgent = close & (deadline | vulnerable | fast_rival | (transfer & pressure))
    return urgent | (theirs >= 12.5) | (ours >= 12.)


def _indices(kind):
    return np.asarray([i for i, move in enumerate(_SPACE.actions) if move.action_type == kind])


_SPACE = cpp.FlatActionSpace(2, cpp.MapType.BASE)
END = int(_indices(cpp.ActionType.END_TURN).item())
KNIGHT = int(_indices(cpp.ActionType.PLAY_KNIGHT_CARD).item())
CITY = _indices(cpp.ActionType.BUILD_CITY)
ROAD = _indices(cpp.ActionType.BUILD_ROAD)
SETTLE = _indices(cpp.ActionType.BUILD_SETTLEMENT)
BUY = int(_indices(cpp.ActionType.BUY_DEVELOPMENT_CARD).item())


class Options(nn.Module):
    """Keep an affordable development card inside the search beam in vulnerable positions."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("buy", torch.arange(len(_SPACE), device=next(base.parameters()).device) == BUY)

    def forward(self, tiles, nodes, edges, players, glob, mask):
        logits, value, raw, aux = self.base(tiles, nodes, edges, players, glob, mask)
        me, other = players.unbind(1)
        score = 15 * (me[:, 22] - other[:, 21]) - 2 * other[:, 87]
        exposed = (me[:, 27] + me[:, 28] > 0) & (score < 3)
        short = (me[:, 17] <= other[:, 17] + .2) & (me[:, 7] < .1)
        watch = ((glob[:, 9] >= .33) & (exposed | short) & (glob[:, 15] > 0))[:, None]
        floor = logits.amax(1, keepdim=True) - 3.2
        keep = watch & self.buy & mask
        logits = torch.where(keep, torch.maximum(logits + .35, floor), logits)
        return logits, value, raw, aux


def promote(logp, obs, perm):
    """Preserve immediate award claims and productive builds on the first policy call."""
    for i, row in enumerate(logp):
        legal = obs.mask[i]
        if not legal[END]:
            continue
        me, opp = obs.players[i]
        high = int(row.argmax())
        best = float(row[high])
        choices = []
        if (legal[KNIGHT] and me[28] < .5 and
                round(5 * me[17]) + 1 >= max(3, round(5 * opp[17]) + 1)):
            choices.append((KNIGHT, 1.))
        roads = ROAD[legal[ROAD].astype(bool)]
        if len(roads) and me[27] < .5:
            lengths = np.rint(obs.edges[i, perm[roads] - 108, 4] * 15)
            claims = roads[lengths >= max(5, round(opp[26] * 15) + 1)]
            if len(claims):
                choices.append((claims[row[claims].argmax()], 1.))
        if high == END:
            cities = CITY[legal[CITY].astype(bool)]
            if len(cities):
                choices.append((cities[row[cities].argmax()], 2.5))
            sites = SETTLE[legal[SETTLE].astype(bool)]
            if len(sites) and me[22] * 15 < 9:
                prod = obs.nodes[i, perm[sites] // 2, 12:17].sum(1)
                productive = sites[prod >= .79999]
                if len(productive):
                    choices.append((productive[row[productive].argmax()], 2.5))
        changed = False
        for move, margin in choices:
            if row[move] < best - margin:
                row[move] = best - margin
                changed = True
        if changed:
            row -= np.logaddexp.reduce(row)
    return logp


def _deduplicate(buffer, fields, n):
    """Compact identical observations in stable order, comparing every input byte."""
    columns = [getattr(buffer, name)[:n] for name in fields]
    seen = {}
    keep = []
    inverse = np.empty(n, np.int32)
    for i, row in enumerate(zip(*columns)):
        key = tuple(part.tobytes() for part in row)
        if key not in seen:
            seen[key] = len(keep)
            keep.append(i)
        inverse[i] = seen[key]
    if len(keep) == n:
        return n, None
    for column in columns:
        column[:len(keep)] = column[keep]
    return len(keep), inverse


def configure_search(search, perm):
    """Compact the native search's scratch buffers before inference, then expand scores."""
    original = search.choose_fast
    first = False

    def start(roots):
        nonlocal first
        first = True
        try:
            return original(roots)
        finally:
            first = False

    def wrap(evaluate, policy):
        buffer = search.p if policy else search.v
        fields = ("players", "glob", "tiles", "nodes", "edges", "mask" if policy else "oracle")

        def compute(n, **kwargs):
            nonlocal first
            size, inverse = n, None
            if n >= 32 and kwargs.get("_on_chunk") is None:
                size, inverse = _deduplicate(buffer, fields, n)
            scores = evaluate(size, **kwargs)
            if policy and first:
                first = False
                promote(scores, buffer, perm)
            return scores if inverse is None else scores[inverse]

        return compute

    search.choose_fast = start
    search._policy = wrap(search._policy, True)
    search._value = wrap(search._value, False)
