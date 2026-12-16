"""CPU checks for the public information boundary and search budget."""
import cppanatron as cpp
import pytest
import torch

from catanbot.immunity import ImmunityPlayer
from catanbot.immunity.planning import card_belief, urgent_search
from catanbot.immunity.runtime import public_root
from catanbot.spaces import COLONIST_1V1


def after_setup():
    game = cpp.Game(2, seed=87, **COLONIST_1V1)
    for _ in range(8):
        game.execute(game.playable_actions[0])
    return game


def test_hidden_card_identity_does_not_reach_search():
    game = after_setup()
    buyer = game.current_player_index
    game.execute(game.playable_actions[0], dice=(1, 2))  # Avoid a robber move.
    game.set_resources(buyer, (0, 0, 1, 1, 1))
    for kind in (cpp.ActionType.BUY_DEVELOPMENT_CARD, cpp.ActionType.END_TURN):
        game.execute(next(a for a in game.playable_actions if a.action_type == kind))
    assert game.current_player_index != buyer

    def project(cards):
        deal = game.copy()
        deal.determinize_development_cards(buyer, cards, 19)
        root = public_root(deal, 17)
        assert tuple(deal.player(buyer).development_cards) == cards
        assert sum(root.development_cards(buyer)) == 1
        return root

    knight = project((1, 0, 0, 0, 0))
    point = project((0, 0, 0, 0, 1))
    assert knight.raw() == point.raw()
    assert knight.development_deck == point.development_deck
    assert knight.legal_flat() == point.legal_flat()


def test_belief_masks_impossible_points_and_absent_card_types():
    players = torch.zeros(3, 2, 131)
    glob = torch.zeros(3, 75)
    aux = torch.zeros(3, 25)
    # Two cards in hand, one non-VP available, 13 public points. Exactly
    # one VP is possible even when the network favors five.
    players[:, 1, 6] = torch.tensor([2., 1., 0.]) / 5
    players[:, 1, 21] = torch.tensor([13., 14., 8.]) / 15
    glob[:, 16:21] = torch.tensor([1., 0., 0., 0., 5.]) / 14
    aux[:, 5] = 100.
    aux[:, 14:19] = 1.
    weights, vp = card_belief(players, glob, aux)
    torch.testing.assert_close(vp, torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(weights.sum(1), torch.tensor([2., 1., 0.]))
    assert not weights[:, 1:4].any()
    assert (weights >= 0).all()


@pytest.mark.parametrize("award", [27, 28], ids=["longest-road", "largest-army"])
def test_urgent_search_tracks_permanent_points_and_finish_risk(award):
    players = torch.zeros(6, 2, 131)
    players[:2, 0, award] = 1.
    ours = torch.tensor([10., 10., 10., 10., 12., 10.])
    theirs = torch.tensor([9., 9., 9., 9., 9., 12.5])
    gains = torch.zeros(6, 2)
    gains[1, 0] = 2.  # Expected permanent points protect the second lead.
    finish = torch.zeros(6, 3)
    finish[:, 0] = 1.
    finish[3] = torch.tensor([.7, .15, .15])
    owners = torch.zeros(6, 2, 3)
    flow = torch.zeros(6, 2, 3)
    urgent = urgent_search(players, torch.zeros(6, 75), ours, theirs, torch.zeros(6),
                           owners, flow, gains, finish)
    assert urgent.tolist() == [True, False, False, True, True, True]


def test_cpu_player_loads_weights_and_returns_legal_action():
    player = ImmunityPlayer(seed=15, device="cpu", graphs=False)
    game = after_setup()
    # Exercise the forecast heads without running a full search on CPU.
    weights, urgent = player.inspect([public_root(game, 37)])
    assert weights.shape == (1, 5) and not weights.any()
    assert urgent.shape == (1,)
    action, info = player.choose(game)
    assert info["how"] == "forced"
    assert 0 <= info["win"] <= 1
    game.execute(action)
