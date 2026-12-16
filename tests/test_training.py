"""CPU checks for data boundaries, checkpoint selection and loading."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from catanbot.immunity import ImmunityPlayer
from training import audit, objectives, selfplay, train


def test_labels_follow_the_original_mover_and_stop_at_game_end():
    # Two games in a single lane. The second one never finishes.
    seat = np.array([[0], [1], [1], [0]])
    ids = np.array([[11], [11], [11], [12]])
    winner = np.array([[-1], [-1], [0], [-1]])
    done = winner >= 0
    turn = np.array([[5], [15], [17], [1]])
    hidden = np.array([[1], [0], [0], [0]])
    awards = np.array([[[0, 0]], [[1, -1]], [[0, 1]], [[0, 0]]])
    race = selfplay.race_targets(seat, ids, hidden, done, winner, turn, awards)
    assert race[0, 0].tolist() == [1, -1, 1, 1]
    assert race[1, 0].tolist() == [0, 0, 1, 0]
    assert race[-1, 0, 0] == -1

    points = np.array([[[2, 2]], [[4, 6]], [[5, 8]], [[0, 0]]])
    forecast = selfplay.forecast_targets(seat, ids, hidden, turn, points, done, winner)
    # At exactly 12 turns the mover has gained 6 (capped to 4) and the
    # opponent 2. The finish class uses the strict less-than-12 cutoff.
    assert forecast[0, 0].tolist() == [1, 4, 2, 0, 1]
    assert forecast[1, 0].tolist() == [0, 1, 2, 1, 0]
    assert forecast[-1, 0, 0] == -1


def test_record_agrees_with_training_defaults():
    record = json.loads(audit.RECORD.read_bytes())
    for name, recipe in train.RECIPES.items():
        meta = record["weights"][f"immunity_{name}.pt"]
        assert (recipe.seed, recipe.epochs) == (meta["training_seed"], meta["epochs"])
    for family, (seed, _) in selfplay.STREAMS.items():
        assert seed == record["datasets"][family]["seed"]
    result = audit._inspect(record)
    assert (result["sample_games"], result["sample_boards"]) == (85, 46)
    assert result["scheduled_boards"] == 224


def make_data(root: Path):
    """Tiny synthetic streams with both player outcomes and unequal gains."""
    for family, (seed, _) in selfplay.STREAMS.items():
        folder = root / family
        folder.mkdir(parents=True)
        x = np.zeros((4, 310), np.float16)
        x[:, 137] = .2  # Opponent holds a development card.
        x[:, 278:283] = 1 / 14
        x[:, -1] = [.25, -.25, .5, -.5]
        if family == "race":
            y = np.array([[1, 0, 1, 0], [0, -1, 0, 1]] * 2, np.float16)
        else:
            y = np.array([[1, 2, 0, 2, 0], [0, 0, 1, 0, 1]] * 2, np.int16)
        for i in range(10):
            board = (seed + i) * audit.STREAM_SIZE + np.arange(len(x))
            np.savez(folder / f"games-{i:03d}.npz", x=x, y=y, board=board)


def test_audit_rejects_board_leakage(tmp_path):
    make_data(tmp_path)
    assert not audit.check_splits(tmp_path)["exact_match"]
    folder = tmp_path / "race"
    (folder / "games-009.npz").write_bytes((folder / "games-001.npz").read_bytes())
    with pytest.raises(ValueError, match="overlap"):
        audit.check_splits(tmp_path)


def test_training_exports_loadable_models(tmp_path):
    make_data(tmp_path)
    weights = tmp_path / "run"
    weights.mkdir()
    for name in train.RECIPES:
        result = train.run_one(name, tmp_path, weights, "cpu", epochs=1)
        reloaded = train.run_one(name, tmp_path, weights, "cpu", evaluate=True)
        assert result == pytest.approx(reloaded)
        assert np.isfinite(objectives.selection_score(name, result))
    player = ImmunityPlayer(weights_dir=weights, graphs=False)
    state = torch.load(weights / "immunity_race.pt", weights_only=True, map_location="cpu")
    torch.testing.assert_close(player.net.out[-1].weight, state["out.2.weight"])
