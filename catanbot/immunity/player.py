"""Clairo with joint placement search, card beliefs and adaptive endgame search."""
from __future__ import annotations

from pathlib import Path

import cppanatron as cpp
import numpy as np
import torch

from .forecasts import Judge, SampledJudge, compress, load_forecast, load_hand, load_race
from .opening import OpeningMixin
from .planning import Options, card_belief, configure_search, searchers, urgent_search
from .runtime import Native, WEIGHTS, arrays, public_root, stock_bot


class ImmunityPlayer(OpeningMixin):
    """One instance per game or batched match. Search buffers are shared serially."""

    name = "Immunity"

    def __init__(self, *, seed=6582417, device="cpu", graphs=True, weights_dir=None):
        """Use weights_dir for the three Immunity models, keeping Clairo frozen."""
        self.device = str(device)
        self._projection = np.random.default_rng(seed ^ 0x4FA71D)
        folder = WEIGHTS if weights_dir is None else Path(weights_dir)
        self.net = load_race(folder / "immunity_race.pt", device)
        self.forecast = load_forecast(folder / "immunity_forecast.pt", device)
        hand = load_hand(folder / "immunity_hand.pt", device)
        self.bot = bot = stock_bot(self.device, seed)
        self.spaces = bot.spaces
        self.main, self.deeper = searchers(bot, seed)
        bot.searcher = self.main
        self.native = Native(bot, graphs=graphs)
        self.setup = Judge(bot.critic, self.net, .35, .055)
        bot.critic = self.setup
        if self.native.graphs:
            # Both search budgets use the same networks. Reuse the same graph
            # and staging buffers while keeping the native trees independent.
            accel = self.main._graphs
            accel.actor = Options(accel.actor)
            accel.critic = SampledJudge(Judge(accel.critic, self.net, .35, .055), hand, .70)
            accel.oracle = True
            self.deeper.p, self.deeper.v = self.main.p, self.main.v
            self.deeper._policy, self.deeper._value = self.main._policy, self.main._value
        else:
            for search in (self.main, self.deeper):
                search.actor = Options(bot.actor)
                search.critic = SampledJudge(self.setup, hand, .70)
        for search in (self.main, self.deeper):
            search._guess = self._guess
            configure_search(search, self.spaces.perm)
        self.init_opening(seed, device, self.native.graphs)

    def _guess(self, roots):
        if len(roots) != len(self.guess):
            raise ValueError("Card estimates must align with native roots")
        return self.guess

    @torch.no_grad()
    def inspect(self, roots):
        data = arrays(len(roots))
        cpp.encode_fast_batch(roots, [r.current_player_index for r in roots], *data, threads=1, version=4)
        t, n, e, p, g = [torch.as_tensor(b, device=self.device) for b in data[:5]]
        win, aux = self.bot.actor.win_and_aux(t, n, e, p, g)
        guess, vp = card_belief(p, g, aux)
        x = torch.cat((compress(n, e, p, g), torch.tanh(win[:, None] * .5)), 1)
        _, _, owners, flow = self.net(x)
        _, gain, finish = self.forecast.predict(x, self.net.symbolic)
        urgent = urgent_search(p, g, 15 * p[:, 0, 22], 15 * p[:, 1, 21] + vp,
                               win, owners, flow, gain, finish)
        return guess.cpu().numpy(), urgent.cpu().numpy()

    @torch.no_grad()
    def choose_fast(self, roots, *, progress=None):
        """Return flat action indices. Inputs must already be public_root views."""
        result = [None] * len(roots)
        setup, main = [], []
        self.last_search = None
        for i, root in enumerate(roots):
            legal = root.legal_flat()
            if not legal:
                raise ValueError("Expected a decision with legal actions")
            if root.phase < 2:
                setup.append(i)
            elif len(legal) == 1:
                result[i] = int(legal[0])
            else:
                main.append(i)
        if setup:
            picks = self.place_many([roots[i] for i in setup], progress=progress)
            for i, move in zip(setup, picks, strict=True):
                result[i] = int(move)
        if main:
            guess, hot = self.inspect([roots[i] for i in main])
            for group, search in enumerate((self.main, self.deeper)):
                picked = np.flatnonzero(hot == group)
                if not len(picked):
                    continue
                ids = [main[j] for j in picked]
                self.guess = guess[picked]
                moves = search.choose_fast([roots[i] for i in ids])
                self.last_search = search
                for i, move in zip(ids, moves, strict=True):
                    result[i] = int(move)
        return result

    @torch.no_grad()
    def choose(self, game, *, progress=None):
        """Return (action, info) in the same form as catanbot.player.Bot.choose."""
        if game.winning_player_index is not None or game.num_turns >= 400:
            raise ValueError("Game over")
        salt = self._projection.integers(1, 2**63, dtype=np.uint64)
        root = public_root(game, salt)
        legal = root.legal_flat()
        if not legal:
            raise ValueError("No legal action")
        if progress is not None:
            progress(.01)
        plain, estimate = self.bot._network(root, self.bot.actor)
        if root.phase < 2:
            plain, _ = self.bot._network(root, self.bot.opening_net)
        self.main.progress_cb = self.deeper.progress_cb = progress
        try:
            flat = self.choose_fast([root], progress=progress)[0]
        finally:
            self.main.progress_cb = self.deeper.progress_cb = None
        if flat not in legal or not self.spaces.space.mask(game)[flat]:
            raise RuntimeError("Illegal move from Immunity")
        if self.last_search is not None:
            how = "extended search" if self.last_search is self.deeper else "search"
            estimate = float(self.last_search.root_values[0])
        else:
            how = "forced" if len(legal) == 1 else "opening search"
        if progress is not None:
            progress(1.)
        info = dict(how=how, win=estimate, network_agrees=flat == plain)
        return self.spaces.space.decode(flat, game), info
