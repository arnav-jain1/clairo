"""Public observation boundary and batched calls to Clairo's native search."""
from collections import defaultdict
from functools import lru_cache

import cppanatron as cpp
import torch

from ..fast_search import _Buffers
from ..paths import WEIGHTS
from ..player import Bot
from ..presets import V53_SEARCH

FIELDS = ("tiles", "nodes", "edges", "players", "glob", "mask")


def arrays(size, pin=False):
    buf = _Buffers(313, 4, pin=pin)
    buf.ensure(size)
    return [getattr(buf, key)[:size] for key in FIELDS]


@lru_cache(maxsize=3)
def _release(device):
    def read(name):
        return torch.load(WEIGHTS / name, map_location="cpu", weights_only=True)

    bot = Bot(read("ema_12000.pt"), device=device, search="none", opening=None,
              opener=read("ema_opener_12000.pt"))
    return bot.actor, bot.critic, bot.opening_net


def stock_bot(device, seed):
    """Share only frozen networks. Each search has its own RNG and buffers."""
    actor, critic, opener = _release(str(device))
    bot = Bot(None, search=V53_SEARCH, opening=(30, 10, 10, 6), seed=seed,
              nets=(actor, critic), opener=False, device=device)
    bot.opening_net = opener
    return bot


def public_root(game, salt):
    """Replace private opposing cards with a canonical deal before search.

    The search reconstructs the combined unseen pool before sampling hands.
    Only the size of the opposing hand is public. FastGame stores the
    remaining deck as counts and starts a fresh random stream.
    """
    seat = game.current_player_index
    me, them = game.player(seat), game.player(1 - seat)
    left = sum(them.development_cards)
    if left:
        hand = []
        for i, total in enumerate((14, 2, 2, 2, 5)):
            available = (total - me.development_cards[i] - me.played_development_cards[i]
                         - them.played_development_cards[i])
            if available < 0:
                raise ValueError("Inconsistent development card counts")
            hand.append(min(left, available))
            left -= hand[-1]
        if left:
            raise ValueError("Insufficient unseen cards")
        game = game.copy()
        game.determinize_development_cards(1 - seat, hand, int(salt))
    return cpp.FastGame(game, int(salt))


class Native:
    """Batch roots at the same stage of the opening for the stock player."""

    def __init__(self, bot, graphs=True):
        self.bot = bot
        self.device = torch.device(bot.device)
        self.graphs = graphs and self.device.type == "cuda"
        if self.graphs:
            from .graphs import install
            install(bot)

    def _plain(self, roots, net):
        buf = arrays(len(roots))
        cpp.encode_fast_batch(roots, [r.current_player_index for r in roots], *buf, threads=1, version=4)
        inputs = [torch.as_tensor(a, device=self.device) for a in buf]
        mask = inputs[-1].bool()
        logits = net(*inputs[:-1], mask=mask)[0]
        return logits.masked_fill(~mask, -torch.inf).argmax(1).tolist()

    @torch.no_grad()
    def choose_fast(self, roots):
        picks = [None] * len(roots)
        groups = defaultdict(list)
        for i, root in enumerate(roots):
            legal = root.legal_flat()
            if not legal:
                raise ValueError("Expected a live decision")
            if len(legal) == 1:
                picks[i] = int(legal[0])
            elif root.phase == 0:
                groups["open", root.public_points(0) + root.public_points(1)].append(i)
            elif root.phase == 1:
                groups["road", 0].append(i)
            else:
                groups["search", 0].append(i)
        bot = self.bot
        for (kind, placed), ids in groups.items():
            batch = [roots[i] for i in ids]
            if kind == "search":
                moves = bot.searcher.choose_fast(batch)
            elif kind == "open":
                bot.opener._placed_hint = placed
                try:
                    moves = bot.opener.search(batch, bot.opening_net, bot.critic)[0]
                finally:
                    bot.opener._placed_hint = None
            else:
                moves = self._plain(batch, bot.opening_net)
            for i, move in zip(ids, moves, strict=True):
                picks[i] = int(move)
        return picks
