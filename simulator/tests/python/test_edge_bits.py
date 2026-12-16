"""Cover both halves of the 72-edge road bitboard on every compiler."""
import cppanatron as cpp
import numpy as np


def test_initial_road_bits():
    game = cpp.FastGame(13)
    seen = set()
    shapes = ((19, 28), (54, 30), (72, 6), (2, 131), (75,))
    obs = [np.empty(shape, dtype=np.float32) for shape in shapes]
    mask = np.empty(313, dtype=np.uint8)
    for settlement in game.legal():
        start = game.copy()
        start.act(settlement)
        for road in start.legal():
            assert start.fast_id(start.flat_index(road)) == road
            position = start.copy()
            position.act(road)
            position.encode(0, *obs, mask, version=4)
            edges, players = obs[2:4]
            assert edges[:, 0].sum() == 1
            assert round(players[0, 25] * 15) == 14  # roads remaining
            assert round(players[0, 26] * 15) == 1   # longest road
            seen.add(road - 54)
    assert seen == set(range(72))
