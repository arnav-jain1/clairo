"""Joint settlement and road planning for both seats in a 1v1 opening."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

import cppanatron as cpp

from ..opening import OpeningDeepConfig
from .runtime import Native, arrays, stock_bot


@dataclass(frozen=True)
class JointOpeningConfig:
    first: int = 24
    second: int = 16
    sites: int = 10
    finalists: int = 14
    samples: int = 128
    turns: int = 24
    static: float = 0.30
    threshold: float = 0.010


def _advance(root, *moves):
    g = root.copy()
    for move in moves:
        g.act_flat(int(move))
    return g


def _key(root) -> bytes:
    """Identify a public setup position independently of the simulation seed."""
    obs = arrays(1)
    cpp.encode_fast_batch([root], [root.current_player_index], *obs, threads=1, version=4)
    tiles, nodes, edges, _, _, mask = obs
    return sha256(
        tiles[0, :, :9].tobytes() + nodes[0, :, :4].tobytes() + edges[0, :, :2].tobytes()
        + mask[0].tobytes() + bytes([root.phase, root.current_player_index])
    ).digest()


def _shortlist(base, lines, values, limit):
    """Keep the original choice and at most two road variants per layout."""
    chosen = [base]
    seen = Counter([lines[base][::2]])
    for i in np.argsort(-np.asarray(values), kind="stable"):
        if len(chosen) >= limit:
            break
        sites = lines[i][::2]
        if i != base and seen[sites] < 2:
            chosen.append(int(i))
            seen[sites] += 1
    return chosen


def _rollouts(search, roots, seat, cfg, seed, progress):
    """Compare finished boards under common dice, card and theft streams."""
    deep = OpeningDeepConfig(samples=cfg.samples, turns=cfg.turns, control=False, stratify_roll=True)
    engine = cpp.FastRolloutJudge(deep.native(observation=4, threads=6), seed)
    engine.start(roots, [0] * len(roots), [seat] * len(roots))
    p, v = search.p, search.v
    dummy = np.zeros((1, search.spaces.size), np.float32)
    for _ in range(5000):
        n, m = engine.next()
        if not (n or m):
            break
        p.ensure(max(1, n))
        v.ensure(max(1, m))
        engine.encode(p.tiles, p.nodes, p.edges, p.players, p.glob, p.mask,
                      v.tiles, v.nodes, v.edges, v.players, v.glob, v.oracle)
        policy = search._policy(n) if n else dummy
        value = search._value(m) if m else dummy[0, :1]
        engine.feed(policy, value)
        if progress is not None:
            # The observation counts two setup transitions before play. Each
            # pending policy row represents one unfinished simulation.
            played = np.rint(p.glob[:n, 9] * 100) - 2
            remaining = np.clip(1 - played / cfg.turns, 0, 1).sum()
            progress(0.60 + 0.39 * (1 - float(remaining) / (len(roots) * cfg.samples)))
    else:
        raise ArithmeticError("Opening simulations did not finish")
    scores = np.asarray(engine.results()).reshape(len(roots), cfg.samples)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Non-finite opening estimate")
    return scores.mean(axis=1)


class OpeningMixin:
    """Search the joint setup once, then follow each matching public prefix."""

    def init_opening(self, seed, device, graphs):
        self.opening = JointOpeningConfig()
        self.plans = {}
        self.pair_stats = Counter()
        # Keep the response model and rollout callbacks independent of the
        # player's tactical adjustments to its own search.
        self.rival = Native(stock_bot(str(device), seed + 301), graphs=graphs)
        self.rng = np.random.default_rng(seed + 18571)

    def _opening_value(self, roots, seat):
        # The first player rolls immediately after the fourth road.
        obs = arrays(len(roots))
        cpp.encode_fast_batch(roots, [0] * len(roots), *obs, threads=4, version=4)
        x = [torch.as_tensor(a, device=self.device) for a in obs[:-1]]
        value = self.setup.value_only(*x)
        return (0.5 + (0.5 if seat == 0 else -0.5) * value).cpu().numpy()

    def _select_opening(self, seat, base, lines, ends, values, progress):
        cfg = self.opening
        selected = _shortlist(base, lines, values, cfg.finalists)
        if progress is not None:
            progress(0.60)
        futures = _rollouts(self.rival.bot.searcher, [ends[i] for i in selected], seat, cfg,
                            int(self.rng.integers(1, 2**31)), progress)
        scores = cfg.static * np.asarray(values)[selected] + (1.0 - cfg.static) * futures
        best = int(scores.argmax())
        # Require a margin over the inherited static plan, always at index zero.
        pick = best if scores[best] - scores[0] > cfg.threshold else 0
        self.pair_stats[f"seat{seat}_changed"] += int(pick != 0)
        return lines[selected[pick]]

    def _opening_replies(self, roots, progress):
        """Predict both opposing placements after each first-seat start."""
        replies = []
        for lo in range(0, len(roots), 3):
            states = roots[lo:lo + 3]
            paths = [()] * len(states)
            for _ in range(4):
                picks = self.rival.choose_fast(states)
                paths = [path + (int(move),) for path, move in zip(paths, picks, strict=True)]
                states = [_advance(g, m) for g, m in zip(states, picks, strict=True)]
            replies.extend(paths)
            if progress is not None:
                progress(0.20 + 0.34 * len(replies) / len(roots))
        return replies

    def _first_seat(self, root, progress):
        """Try each road from the leading sites and all legal final placements."""
        bot = self.bot
        moves, _, _, considered = bot.opener._static_search([root], bot.opening_net, self.setup)
        usual = int(moves[0])
        sites = [int(v[0]) for v in considered[0][:5]]
        if usual not in sites:
            sites.insert(0, usual)
        normal_road = int(self.native.choose_fast([_advance(root, usual)])[0])
        starts = [(x, int(y)) for x in sites for y in _advance(root, x).legal_flat()]
        if progress is not None:
            progress(0.20)
        replies = self._opening_replies([_advance(root, *start) for start in starts], progress)
        ends, lines = [], []
        base = None
        for start, reply in zip(starts, replies, strict=True):
            prefix = start + reply
            last = _advance(root, *prefix)
            if last.current_player_index != 0 or last.phase != 0:
                raise ValueError("Expected first seat's final settlement")
            if start == (usual, normal_road):
                pick = int(self.native.choose_fast([last])[0])
                road = int(self.native.choose_fast([_advance(last, pick)])[0])
                base = prefix + (pick, road)
            for site in last.legal_flat():
                h = _advance(last, site)
                for direction in h.legal_flat():
                    lines.append(prefix + (int(site), int(direction)))
                    ends.append(_advance(h, direction))
        if base is None:
            raise ValueError("Missing static opening plan")
        return self._select_opening(0, lines.index(base), lines, ends, self._opening_value(ends, 0), progress)

    def _rank_sites(self, roots, limit):
        opener = self.bot.opener
        b = opener.p
        n = len(roots)
        b.ensure(n)
        cpp.encode_fast_batch(roots, [g.current_player_index for g in roots], b.tiles, b.nodes,
                              b.edges, b.players, b.glob, b.mask, threads=4, version=4)
        scores = opener._policy(self.bot.opening_net, n)
        return [np.argsort(-np.where(b.mask[i], scores[i], -np.inf), kind="stable")
                [:min(limit, int(b.mask[i].sum()))].tolist() for i in range(n)]

    def _final_replies(self, root, paths):
        """Evaluate second-seat plans after the first player selects a final site."""
        after = [_advance(root, *path) for path in paths]
        if any(g.phase != 0 or g.current_player_index != 0 for g in after):
            raise ValueError("Invalid second-seat plan")
        bot = self.rival.bot
        moves, _, scores, _ = bot.opener._static_search(after, bot.opening_net, bot.critic)
        roads = [_advance(g, m) for g, m in zip(after, moves, strict=True)]
        picks = self.rival._plain(roads, bot.opening_net)
        ends = [_advance(g, m) for g, m in zip(roads, picks, strict=True)]
        if any(g.phase < 2 or g.current_player_index != 0 for g in ends):
            raise ValueError("Expected first player to roll after setup")
        values = 0.5 * (1 - scores) + 0.5 * self._opening_value(ends, 1)
        return {p: (g, float(v)) for p, g, v in zip(paths, ends, values, strict=True)}

    def _second_seat(self, root, progress):
        """Jointly search the two consecutive settlements and their roads."""
        cfg = self.opening
        base = ()
        g = root
        for _ in range(4):
            move = int(self.native.choose_fast([g])[0])
            base += (move,)
            g = _advance(g, move)
        if progress is not None:
            progress(0.12)

        first = self._rank_sites([root], cfg.first)[0]
        roads = [_advance(root, i) for i in first]
        r1 = self.native._plain(roads, self.bot.opening_net)
        mid = [_advance(h, j) for h, j in zip(roads, r1, strict=True)]
        choices = self._rank_sites(mid, cfg.second)
        prefixes = [(i, int(j), z) for i, j, sites in zip(first, r1, choices, strict=True) for z in sites]
        roads = [_advance(h, z) for h, sites in zip(mid, choices, strict=True) for z in sites]
        r2 = self.native._plain(roads, self.bot.opening_net)
        paths = list(dict.fromkeys([base] + [p + (int(r),) for p, r in zip(prefixes, r2, strict=True)]))
        if progress is not None:
            progress(0.18)
        options = self._final_replies(root, paths)
        if progress is not None:
            progress(0.48)

        # Expand all road directions for the strongest pairs of settlements.
        pairs = sorted(paths, key=lambda line: -options[line][1])[:cfg.sites]
        extra = {}
        for i, _, j, _ in dict.fromkeys([base] + pairs):
            h = _advance(root, i)
            for r in h.legal_flat():
                h2 = _advance(h, r)
                if j not in h2.legal_flat():
                    continue
                for s in _advance(h2, j).legal_flat():
                    line = (i, int(r), j, int(s))
                    if line not in options:
                        extra[line] = None
        if extra:
            options.update(self._final_replies(root, list(extra)))
        ends, values = zip(*options.values(), strict=True)
        return self._select_opening(1, 0, list(options), ends, values, progress)

    def _plan(self, root, seat, progress):
        path = self._first_seat(root, progress) if seat == 0 else self._second_seat(root, progress)
        g = root.copy()
        for action in path:
            if g.current_player_index == seat:
                self.plans[_key(g)] = int(action)
            g.act_flat(int(action))
        return int(path[0])

    @torch.no_grad()
    def place_many(self, roots, progress=None) -> list[int]:
        """Choose visible setup moves and batch the replies that depart from a plan."""
        moves = [-1] * len(roots)
        fallback = []
        # Report at phase boundaries rather than changing the stock opener's
        # inference chunk sizes, which could change close decisions.
        for i, root in enumerate(roots):
            if root.phase not in (0, 1):
                raise ValueError("Opening search requires an initial settlement or road")
            seat = root.current_player_index
            cached = self.plans.get(_key(root))
            if cached is not None:
                self.pair_stats[f"seat{seat}_followed"] += 1
                moves[i] = cached
            elif root.phase == 0 and root.public_points(seat) == 0:
                self.pair_stats[f"seat{seat}_searched"] += 1
                notify = None if progress is None else lambda frac, j=i: progress((j + frac) / len(roots))
                moves[i] = self._plan(root, seat, notify)
            else:
                self.pair_stats[f"seat{seat}_fallback"] += 1
                legal = root.legal_flat()
                if len(legal) == 1:
                    moves[i] = int(legal[0])
                else:
                    fallback.append(i)
        if fallback:
            picks = self.native.choose_fast([roots[i] for i in fallback])
            for i, move in zip(fallback, picks, strict=True):
                moves[i] = int(move)
        for root, move in zip(roots, moves, strict=True):
            if move not in root.legal_flat():
                raise ArithmeticError("Illegal opening continuation")
        if progress is not None:
            progress(1.0)
        return moves

    def place(self, root, progress=None) -> int:
        """Choose a settlement or road using only the visible opening."""
        return self.place_many([root], progress=progress)[0]
