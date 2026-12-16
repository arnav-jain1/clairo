"""Exercise real web players on CPU without starting a server or a search."""
from contextlib import closing

import pytest

from catanbot.immunity import ImmunityPlayer
from catanbot.player import Bot
from catanbot.web.server import AppState, DEFAULT_SEARCH, PRESETS, checkpoint_rows


@pytest.fixture
def app():
    with closing(AppState(db_path=":memory:", default_device="cpu")) as state:
        yield state


def test_default_immunity_survives_restore_and_records_score(app):
    assert PRESETS[0]["search"] == DEFAULT_SEARCH == "immunity"
    user, _ = app.store.register("player", "test-password")
    game = app.new({"seed": 11543}, user=user)
    assert isinstance(game.bot, ImmunityPlayer)
    game.act(0)  # Place one settlement. The human still has to place a road.
    game.close()
    app.sessions.clear()

    restored = app.active_for_user(user)
    assert isinstance(restored.bot, ImmunityPlayer)
    assert restored.snapshot()["players"][1]["name"] == "Immunity"
    assert "Immunity wins" in restored.resign()["events"][-1]["text"]
    score, = app.store.user_stats(user["id"])["recentGames"]
    assert score["versionShort"] == "Immunity"
    assert (score["humanVp"], score["botVp"], score["humanWon"]) == (1, 0, False)


@pytest.mark.parametrize("version", ["v53", "v53_fast", "bare"])
def test_clairo_presets_keep_their_own_scores(app, version):
    preset = next(p for p in PRESETS if p["id"] == version)
    game = app.new({"search": preset["search"], "opening": preset["opening"]})
    assert isinstance(game.bot, Bot)
    assert game.snapshot()["players"][1]["name"] == "Clairo"
    game.resign()
    boards = app.store.leaderboard()["byVersion"]
    assert boards[version]["earlyResigns"][0]["versionShort"] == preset["short"]
    assert not boards["immunity"]["earlyResigns"]


def test_new_match_gets_fresh_immunity_search(app):
    first = app.new({"seed": 17})
    original = first.bot
    first.resign()
    second = app.new({"seed": 42, "reuseBotFrom": first.id})
    assert second.bot is not original
    assert second.bot.bot.actor is original.bot.actor
    assert second.bot.bot.seed == 42


def test_immunity_uses_only_bundled_weights(app):
    assert all(not row["name"].startswith("immunity_") for row in checkpoint_rows())
    with pytest.raises(ValueError, match="bundled weights"):
        app.new({"checkpoint": "weights/immunity_race.pt"})
