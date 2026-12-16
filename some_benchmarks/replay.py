"""Replay the published Immunity games without loading any model.

Use python some_benchmarks/replay.py from the checkout. The flat actions use the
two-player BASE action table. Seat 0 moves first. Scores and winners use seat
order. Land and port lists use sorted cube coordinates. Event lists record
roll totals, development card IDs and stolen resource IDs in occurrence order.

The portable replay supplies actual outcomes because C++ standard libraries
can shuffle and sample differently. Pass --seeded to additionally check that
your build generates the original board and events from each seed.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import cppanatron as cpp
import numpy as np


ROOT = Path(__file__).resolve().parent
RULES = dict(map_type=cpp.MapType.BASE, vps_to_win=15, discard_limit=9,
             friendly_robber=True, balanced_dice=True, official_rules=True)
SPACE = cpp.FlatActionSpace(2, cpp.MapType.BASE)
TILES = cpp.Game(2).board.map.tiles
LAND = sorted(k for k, t in TILES.items() if t.kind == cpp.TileKind.LAND)
PORTS = sorted(k for k, t in TILES.items() if t.kind == cpp.TileKind.PORT)
AT = cpp.ActionType


def resource(value):
    return None if value is None else cpp.Resource(value)


def from_layout(row):
    land = {k: (resource(r), n) for k, (r, n) in zip(LAND, row["land"], strict=True)}
    ports = {k: resource(r) for k, r in zip(PORTS, row["ports"], strict=True)}
    return cpp.Game.from_layout(2, land, ports, **RULES)


def from_seed(row):
    return cpp.Game(2, seed=row["seed"], **RULES,
                    number_placement=cpp.NumberPlacement.SPIRAL_RANDOM_CORNER)


def pack(source, dataset):
    """Expand an original seeded action journal into a portable replay."""
    row = dict(dataset=dataset)
    for key in ("opponent", "seed", "seat", "winner", "vp", "turns", "actions"):
        row[key] = source[key]
    game = from_seed(row)
    tiles = game.board.map.tiles
    ids = {k: t.resource.value if t.resource is not None else None for k, t in tiles.items()}
    row["land"] = [[ids[k], tiles[k].number] for k in LAND]
    row["ports"] = [ids[k] for k in PORTS]
    rolls, cards, steals = [], [], []
    for move in row["actions"]:
        action = SPACE.decode(move, game)
        kind = action.action_type
        steal = kind == AT.MOVE_ROBBER and action.value[1] is not None
        if steal:
            before = game.player(action.color).resources
        if kind == AT.BUY_DEVELOPMENT_CARD:
            cards.append(game.development_deck[-1].value)
        game.execute(action)
        if kind == AT.ROLL:
            rolls.append(game.dice_deck["recent"][-1])
        if steal:
            after = game.player(action.color).resources
            steals.append(next(i for i in range(5) if after[i] > before[i]))
    row.update(rolls=rolls, cards=cards, steals=steals)
    return row


def needs_award(game, seat):
    """After 60 completed turns, does a lead vanish without both sides' awards?"""
    me, other = game.player(seat), game.player(1 - seat)
    gap = me.actual_victory_points - other.actual_victory_points
    awards = me.has_army + me.has_road - other.has_army - other.has_road
    return 0 < gap <= 2 * awards


def replay(row, seeded=False, observe=None):
    if row["seat"] not in (0, 1):
        raise ValueError("Invalid Immunity seat")
    game = from_layout(row)
    rolls, cards, steals = (iter(row[k]) for k in ("rolls", "cards", "steals"))
    reliant = False
    for step, move in enumerate(row["actions"]):
        if (game.winning_player_index is not None or game.num_turns >= 400
                or type(move) is not int or not 0 <= move < len(SPACE)):
            raise ValueError(f"Invalid action at step {step}")
        action = SPACE.decode(move, game)
        if observe is not None and game.current_player_index == row["seat"]:
            observe(game)
        params = {}
        if action.action_type == AT.ROLL:
            total = next(rolls)
            if not 2 <= total <= 12 or not game.roll_probabilities(game.current_player_index)[total - 2]:
                raise ValueError(f"Impossible roll at step {step}")
            first = min(6, total - 1)
            params["dice"] = first, total - first
        elif action.action_type == AT.BUY_DEVELOPMENT_CARD:
            params["development_card"] = cpp.DevelopmentCard(next(cards))
        elif action.action_type == AT.MOVE_ROBBER and action.value[1] is not None:
            params["stolen_resource"] = cpp.Resource(next(steals))
        prev = game.completed_turns
        game.execute(action, **params)  # Native legality and card accounting.
        if prev < 60 and game.completed_turns == 60 and game.winning_player_index is None:
            reliant = needs_award(game, row["seat"])
    if any(list(events) for events in (rolls, cards, steals)):
        raise ValueError("Unused chance events")
    winner = game.winning_player_index
    if winner is None and game.num_turns < 400:
        raise ValueError("Incomplete game")
    scores = [p.actual_victory_points for p in game.players]
    result = (-1 if winner is None else winner, scores, game.completed_turns)
    if result != (row["winner"], row["vp"], row["turns"]):
        raise ValueError("Winner, score or turn count differs from the replay")
    if seeded and pack(row, row["dataset"]) != row:
        raise ValueError("Seeded replay differs. Check your C++ standard library.")
    return reliant


def verify(rows, opponent, paired, seeded, player=None):
    seen, boards = set(), {}
    totals = Counter()
    for row in rows:
        key = row["seed"], row["seat"]
        if key in seen or row["opponent"] != opponent:
            raise ValueError(f"Duplicate game or wrong opponent at {key}")
        seen.add(key)
        layout = row["dataset"], row["land"], row["ports"]
        if boards.setdefault(row["seed"], layout) != layout:
            raise ValueError(f"Dataset or board differs across seats at {key}")
        positions = []

        def observe(game):
            from catanbot.immunity.runtime import public_root
            root = public_root(game, 37)
            if root.phase >= 2 and len(root.legal_flat()) > 1:
                positions.append(root)

        try:
            reliant = replay(row, seeded, observe if player is not None else None)
        except Exception as exc:
            raise ValueError(f"Replay failed for seed {key[0]}, seat {key[1]}: {exc}") from exc
        result = "win" if row["winner"] == row["seat"] else "loss"
        if row["winner"] == -1:
            result = "draw"
        totals[result] += 1
        totals[row["seat"], result] += 1
        if positions:
            _, extended = player.inspect(positions)
            totals["choices"] += len(extended)
            totals["extended"] += int(extended.sum())
        if reliant:
            totals["dependent"] += 1
            totals["converted"] += result == "win"
    if not rows or (paired and len(seen) != 2 * len(boards)):
        raise ValueError("Missing games or seat reversals")
    return totals


def paired_summary(rows):
    """Percentile bootstrap over boards, keeping the two seats together."""
    wins = Counter()
    for row in rows:
        wins[row["seed"]] += int(row["winner"] == row["seat"])
    n = len(wins)
    histogram = np.bincount(list(wins.values()), minlength=3)
    sample = np.random.default_rng(7119).multinomial(n, histogram / n, size=20_000)
    lo, hi = np.quantile((sample[:, 1] + 2 * sample[:, 2]) / (2 * n), [.025, .975])
    return (f"{n} boards, {histogram[2]} swept, {histogram[1]} split, "
            f"{histogram[0]} without a win. 95% board bootstrap {lo:.1%} to {hi:.1%}")


def report(name, t, pairs=None):
    count = t["win"] + t["loss"] + t["draw"]
    print(f"{name}  {count} games  Immunity {t['win']} W / {t['loss']} L / {t['draw']} D"
          f"  ({t['win'] / count:.1%})")
    print(f"  First {t[0, 'win']} W / {t[0, 'loss']} L, second {t[1, 'win']} W / {t[1, 'loss']} L")
    if pairs:
        print("  " + paired_summary(pairs))
    print(f"  Awards needed for a lead at turn 60 in {t['dependent']} games, {t['converted']} won")
    if t["choices"]:
        print(f"  Deeper search on {t['extended']:,} of {t['choices']:,} decisions"
              f" ({t['extended'] / t['choices']:.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeded", action="store_true")
    parser.add_argument("--budgets", action="store_true",
                        help="Use the bundled models on CPU to recheck search budgets")
    args = parser.parse_args()
    player = None
    if args.budgets:
        import sys
        import torch
        sys.path.insert(0, str(ROOT.parent))
        from catanbot.immunity import ImmunityPlayer
        torch.set_num_threads(min(4, torch.get_num_threads()))
        player = ImmunityPlayer(device="cpu")
    panels = [
        ("clairo-full", "clairo-full", {"initial": 24, "validation": 24}, True),
        ("clairo-partial", "clairo-full", {"partial": 17}, False),
        ("qatan-full", "qatan-full-v53", {"qatan-full": 20}, True),
    ]
    seen = set()
    clairo = Counter()
    for name, opponent, expected, paired in panels:
        path = ROOT / (name + ".jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if Counter(r["dataset"] for r in rows) != expected:
            raise ValueError(f"Unexpected game counts in {path.name}")
        seeds = {r["seed"] for r in rows}
        if seen.intersection(seeds):
            raise ValueError(f"Board seed reused across sets in {path.name}")
        seen.update(seeds)
        totals = verify(rows, opponent, paired, args.seeded, player)
        report(name, totals, rows if paired else None)
        if opponent == "clairo-full":
            clairo.update(totals)
    report("Clairo Full, all finished games", clairo)


if __name__ == "__main__":
    main()
