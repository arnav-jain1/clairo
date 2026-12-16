"""Check Race's hidden victory point predictions on the archived Qatan games.

The two predictions use identical weights and features. Only the final mask
changes. Each class represents a hidden VP count from zero to five.
"""
import json
from pathlib import Path
import sys

import cppanatron as cpp
import torch

ROOT = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(ROOT.parent))

from catanbot.immunity.forecasts import compress, load_race
from catanbot.immunity.runtime import _release, arrays, public_root
from catanbot.paths import WEIGHTS

if __package__:
    from .replay import replay
else:
    from some_benchmarks.replay import replay


def decisions(path):
    roots, labels = [], []
    seen = set()

    def observe(game):
        # Replay calls us only when Immunity is the player to move.
        root = public_root(game, 37)
        if root.phase >= 2 and len(root.legal_flat()) > 1:
            roots.append(root)
            opponent = game.player(1 - game.current_player_index)
            labels.append(opponent.development_cards[4])

    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["seed"], row["seat"]
        if row["opponent"] != "qatan-full-v53" or key in seen:
            raise ValueError(f"Unexpected opponent or duplicate game at {key}")
        seen.add(key)
        replay(row, observe=observe)
    if not seen or any((seed, 1 - seat) not in seen for seed, seat in seen):
        raise ValueError("Expected a pair of Qatan games on each board")
    return len(seen), roots, torch.tensor(labels)


def predict(roots, actor, race):
    """Use the same public features as ImmunityPlayer.inspect."""
    data = arrays(len(roots))
    seats = [root.current_player_index for root in roots]
    cpp.encode_fast_batch(roots, seats, *data, threads=1, version=4)
    tiles, nodes, edges, players, glob = map(torch.from_numpy, data[:5])
    win, _ = actor.win_and_aux(tiles, nodes, edges, players, glob)
    x = torch.cat((compress(nodes, edges, players, glob), torch.tanh(win[:, None] * .5)), 1)
    features, possible, _ = race.symbolic(x)
    raw = race.cards(race.trunk(features))
    masked = race(x)[1]
    # Ignore trivial predictions when the opponent holds no development cards.
    held = players[:, 1, 6] > 0
    return held, possible[held], raw[held].argmax(1), masked[held].argmax(1)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    games, roots, labels = decisions(ROOT / "qatan-full.jsonl")
    actor, _, _ = _release("cpu")
    race = load_race(WEIGHTS / "immunity_race.pt", "cpu")
    total = excluded = decisions_scored = before = after = 0
    for i in range(0, len(roots), 256):
        held, possible, raw, masked = predict(roots[i:i + 256], actor, race)
        actual = labels[i:i + 256][held]
        if not possible.gather(1, actual[:, None]).all():
            raise ValueError("The mask excluded a true VP count")
        total += possible.numel()
        excluded += int((~possible).sum())
        decisions_scored += len(actual)
        before += int((raw == actual).sum())
        after += int((masked == actual).sum())
    if not decisions_scored:
        raise ValueError("No decisions with hidden development cards")
    print(f"{games} Qatan games, {len(roots):,} nonforced decisions after setup")
    print(f"{decisions_scored:,} decisions with opposing development cards")
    print(f"Excluded {excluded:,}/{total:,} VP counts ({excluded/total:.1%}), no true counts excluded")
    for name, correct in [("Before", before), ("After", after)]:
        print(f"{name} masking  {correct:,}/{decisions_scored:,} correct ({correct/decisions_scored:.1%})")


if __name__ == "__main__":
    main()
