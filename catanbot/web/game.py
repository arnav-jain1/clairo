"""A browser-playable 1v1 Catan game against a catanbot checkpoint.

The rules engine is ``cppanatron``. This module owns the game, the bot thread
and the JSON the web client draws. Nothing here talks to Colonist.io.
"""
from __future__ import annotations

import random
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cppanatron as cpp

RULES = dict(
    map_type=cpp.MapType.BASE,
    vps_to_win=15,
    discard_limit=9,
    friendly_robber=True,
    balanced_dice=True,
    official_rules=True,
    number_placement=cpp.NumberPlacement.SPIRAL_RANDOM_CORNER,
)

HUMAN_SEAT = 0
BOT_SEAT = 1
ROLL_TIMEOUT_SECONDS: float | None = 20.0
TURN_TIMEOUT_SECONDS = 60.0
SETUP_TIMEOUT_SECONDS = 120.0
AFK_MAX_TIMEOUTS = 3
AT = cpp.ActionType
AP = cpp.ActionPrompt
RESOURCES = ("wood", "brick", "sheep", "wheat", "ore")
RESOURCE_NAMES = {
    "WOOD": "Wood", "BRICK": "Brick", "SHEEP": "Sheep", "WHEAT": "Wheat", "ORE": "Ore",
}
DEV_NAMES = {
    "KNIGHT": "Knight",
    "YEAR_OF_PLENTY": "Year of Plenty",
    "MONOPOLY": "Monopoly",
    "ROAD_BUILDING": "Road Building",
    "VICTORY_POINT": "Victory Point",
}
PHASE_TEXT = {
    AP.BUILD_INITIAL_SETTLEMENT: "Place your first settlement",
    AP.BUILD_INITIAL_ROAD: "Place a road next to it",
    AP.PLAY_TURN: "Your turn",
    AP.DISCARD: "Discard cards",
    AP.MOVE_ROBBER: "Move the robber",
    AP.DECIDE_TRADE: "Trade",
    AP.DECIDE_ACCEPTEES: "Trade",
}


def name(value: Any) -> str:
    """The bare enum name (``"WOOD"``), or the value unchanged."""
    return getattr(value, "name", str(value).split(".")[-1])


def lower(value: Any) -> str:
    return name(value).lower()


def jsonable(value: Any) -> Any:
    """Tuples, enums, NumPy scalars and dicts from the bindings into plain JSON."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return lower(value)


def parse_opening(text: str | None) -> tuple[int, ...] | None:
    if not text or text.strip().lower() in ("none", "off", "0"):
        return None
    parts = [part.strip() for part in text.replace(" ", ",").split(",") if part.strip()]
    if len(parts) not in (4, 5):
        raise ValueError("opening search is four numbers: root and three reply widths (e.g. 30,10,10,6)")
    try:
        values = tuple(int(part) for part in parts)
    except ValueError as error:
        raise ValueError("opening search must be integers") from error
    if any(value < 1 for value in values):
        raise ValueError("opening search values must be positive")
    return values


def format_opening(opening: tuple[int, ...] | None) -> str | None:
    if not opening:
        return None
    return ",".join(str(v) for v in opening)


def parse_seed(text: str | int | None) -> int:
    if text in (None, ""):
        return random.SystemRandom().randrange(1, 1 << 31)
    if isinstance(text, int):
        return text
    try:
        return int(text)
    except ValueError as error:
        raise ValueError("seed must be an integer") from error


def _edge(value: Any) -> list[int]:
    a, b = (int(v) for v in value)
    return sorted((a, b))


def _robber(value: Any) -> tuple[list[int], str | None]:
    coordinate, victim = value
    return [int(v) for v in coordinate], None if victim is None else lower(victim)


def action_value(action: cpp.Action) -> Any:
    """Action value in a JSON shape the client can reason about."""
    kind = action.action_type
    value = action.value
    if kind in (AT.ROLL, AT.END_TURN, AT.BUY_DEVELOPMENT_CARD, AT.PLAY_KNIGHT_CARD,
                AT.PLAY_ROAD_BUILDING, AT.CANCEL_TRADE):
        return None
    if kind in (AT.BUILD_SETTLEMENT, AT.BUILD_CITY):
        return int(value)
    if kind == AT.BUILD_ROAD:
        return _edge(value)
    if kind in (AT.DISCARD_RESOURCE, AT.PLAY_MONOPOLY):
        return lower(value)
    if kind == AT.MOVE_ROBBER:
        coordinate, victim = _robber(value)
        return {"coordinate": coordinate, "victim": victim}
    if kind == AT.PLAY_YEAR_OF_PLENTY:
        return [lower(resource) for resource in value]
    if kind == AT.MARITIME_TRADE:
        return [None if card is None else lower(card) for card in value]
    if kind in (AT.OFFER_TRADE, AT.ACCEPT_TRADE, AT.REJECT_TRADE, AT.CONFIRM_TRADE):
        return jsonable(value)
    return jsonable(value)


def _diff_cards(before: list[int], after: list[int]) -> list[str]:
    out: list[str] = []
    for idx, res in enumerate(RESOURCES):
        delta = int(after[idx]) - int(before[idx])
        if delta > 0:
            out.extend([res] * delta)
    return out


def action_label(action: cpp.Action, game: cpp.Game) -> str:
    kind = action.action_type
    value = action.value
    if kind == AT.ROLL:
        return "Rolled dice"
    if kind == AT.END_TURN:
        return "Ended turn"
    if kind == AT.BUILD_SETTLEMENT:
        return "Placed settlement" if game.is_initial_build_phase else "Built settlement"
    if kind == AT.BUILD_CITY:
        return "Built city"
    if kind == AT.BUILD_ROAD:
        return "Placed road" if game.is_initial_build_phase else "Built road"
    if kind == AT.BUY_DEVELOPMENT_CARD:
        return "Bought development card"
    if kind == AT.PLAY_KNIGHT_CARD:
        return "Played Knight"
    if kind == AT.PLAY_YEAR_OF_PLENTY:
        return "Year of Plenty: " + " + ".join(RESOURCE_NAMES[name(r)] for r in value)
    if kind == AT.PLAY_MONOPOLY:
        return f"Monopoly: {RESOURCE_NAMES[name(value)]}"
    if kind == AT.PLAY_ROAD_BUILDING:
        return "Played Road Building"
    if kind == AT.MOVE_ROBBER:
        return "Moved robber"
    if kind == AT.DISCARD_RESOURCE:
        return f"Discarded {RESOURCE_NAMES[name(value)]}"
    if kind == AT.MARITIME_TRADE:
        given = [r for r in value[:4] if r is not None]
        asked = value[4] if len(value) > 4 else None
        count = len(given)
        if asked is None or not given:
            return "Bank trade"
        return f"Traded {count} {RESOURCE_NAMES[name(given[0])]} for {RESOURCE_NAMES[name(asked)]}"
    if kind == AT.OFFER_TRADE:
        return "Offered trade"
    if kind == AT.ACCEPT_TRADE:
        return "Accepted trade"
    if kind == AT.REJECT_TRADE:
        return "Declined trade"
    if kind == AT.CONFIRM_TRADE:
        return "Confirmed trade"
    return name(kind).replace("_", " ").title()


@dataclass
class BotConfig:
    checkpoint: str
    search: str
    opening: tuple[int, ...] | None
    device: str
    seed: int
    opener: str | None = None
    human_seat: int = 0
    paired: bool = True


class GameSession:
    """One human-vs-bot game, with the bot playing on a background thread."""

    def __init__(
        self,
        config: BotConfig,
        *,
        game_id: str | None = None,
        bot_factory=None,
        existing_bot=None,
        think_delay: float = 0.55,
        roll_timeout: float | None = ROLL_TIMEOUT_SECONDS,
        turn_timeout: float | None = TURN_TIMEOUT_SECONDS,
        setup_timeout: float | None = None,
        max_consecutive_timeouts: int = AFK_MAX_TIMEOUTS,
        match_id: str | None = None,
        leg: int = 1,
        user_id: int | None = None,
        on_finish: Callable[["GameSession", dict[str, Any]], None] | None = None,
        on_change: Callable[["GameSession", dict[str, Any]], None] | None = None,
        match_provider: Callable[[str], dict[str, Any] | None] | None = None,
        restore_actions: list[int] | None = None,
        restore_events: list[dict] | None = None,
        restore_resigned: bool = False,
    ) -> None:
        if config.human_seat not in (0, 1):
            raise ValueError("human_seat must be 0 or 1")
        self.id = game_id or uuid.uuid4().hex[:12]
        self.config = config
        self.bot_name = "Immunity" if config.search == "immunity" else "Clairo"
        self.seed = config.seed
        self.human_seat = int(config.human_seat)
        self.bot_seat = 1 - self.human_seat
        self.paired = bool(config.paired)
        self.match_id = match_id
        self.leg = int(leg)
        self.user_id = user_id
        self._on_finish = on_finish
        self._on_change = on_change
        self._match_provider = match_provider
        self.think_delay = think_delay
        self.roll_timeout = roll_timeout
        self.turn_timeout = turn_timeout
        self.setup_timeout = (
            setup_timeout
            if setup_timeout is not None
            else (SETUP_TIMEOUT_SECONDS if turn_timeout is not None else None)
        )
        self.max_consecutive_timeouts = int(max_consecutive_timeouts)
        self.consecutive_timeouts = 0
        self.afk_forfeited = False
        self.lock = threading.RLock()
        self.closed = False
        self.resigned = False
        self._recorded = False
        self.revision = 0
        self.game = cpp.Game(2, seed=self.seed, **RULES)
        self.action_indices: list[int] = []
        self.events: list[dict] = []
        self.error: str | None = None
        self.thinking = False
        self.bot_progress: float | None = None
        self.last_bot: dict | None = None
        self.free_roads = 0
        self._bot_thread: threading.Thread | None = None
        self.timer_kind: str | None = None
        self.timer_deadline: float | None = None
        self.timer_total: float | None = None
        self._timer_key: tuple | None = None
        self._timer_handle: threading.Timer | None = None
        self.bot = None

        if existing_bot is not None:
            self.bot = existing_bot
            self.load_seconds = 0.0
        else:
            started = time.time()
            if bot_factory is None and config.search == "immunity":
                from ..immunity import ImmunityPlayer
                self.bot = ImmunityPlayer(device=config.device, seed=config.seed)
            else:
                if bot_factory is None:
                    from ..player import Bot
                    bot_factory = Bot
                self.bot = bot_factory(
                    config.checkpoint,
                    search=config.search,
                    opening=config.opening,
                    device=config.device,
                    seed=config.seed,
                    opener=config.opener,
                )
            self.load_seconds = round(time.time() - started, 2)

        if restore_actions is not None:
            for idx in restore_actions:
                actions = list(self.game.playable_actions)
                if not 0 <= idx < len(actions):
                    raise ValueError("saved game could not be replayed cleanly")
                action = actions[idx]
                was_rb = self.game.is_road_building
                self.game.execute(action)
                if action.action_type == AT.PLAY_ROAD_BUILDING:
                    self.free_roads = 2
                elif action.action_type == AT.BUILD_ROAD and was_rb:
                    self.free_roads = max(0, self.free_roads - 1)
                if not self.game.is_road_building:
                    self.free_roads = 0
                self.action_indices.append(int(idx))
                self.revision += 1
            self.events = list(restore_events or [])
            self.resigned = bool(restore_resigned)
            self.afk_forfeited = bool(
                self.resigned
                and any(
                    str(ev.get("text", "")).startswith("Auto-forfeited")
                    for ev in self.events[-8:]
                )
            )
            self._recorded = self._engine_over()
            with self.lock:
                self._sync_timer_unlocked()
        else:
            color_label = "Red (1st)" if self.human_seat == 0 else "Blue (2nd)"
            if self.paired:
                if self.leg == 2:
                    self._event("game", f"Game 2 of 2 (same board, seats flipped) — you play {color_label}")
                else:
                    self._event("game", f"Game 1 of 2 — you play {color_label}")
            else:
                self._event("game", f"New game — you play {color_label}")
            with self.lock:
                self._sync_timer_unlocked()
                self._persist_unlocked()

    # ---------------------------------------------------------------- lifecycle

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._cancel_timer_unlocked()

    def wait_bot_idle(self, timeout: float = 2.0) -> bool:
        thread = self._bot_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        return not self.is_bot_running()

    def is_bot_running(self) -> bool:
        thread = self._bot_thread
        return thread is not None and thread.is_alive()

    # ---------------------------------------------------------------- turn timers

    def _cancel_timer_unlocked(self) -> None:
        if self._timer_handle is not None:
            self._timer_handle.cancel()
            self._timer_handle = None
        self.timer_kind = None
        self.timer_deadline = None
        self.timer_total = None
        self._timer_key = None

    def _compute_timer_spec_unlocked(self) -> tuple[tuple, str, float] | None:
        if self.closed or self._engine_over() or self.game.current_player_index != self.human_seat:
            return None
        actions = self.game.playable_actions
        if not actions:
            return None
        has_roll = any(a.action_type == AT.ROLL for a in actions)
        if has_roll and self.game.current_prompt == AP.PLAY_TURN and self.roll_timeout is not None:
            played_dev = sum(int(v) for v in self.game.player(self.human_seat).played_development_cards)
            return (("roll", int(self.game.completed_turns), played_dev), "roll", float(self.roll_timeout))
        if self.game.is_initial_build_phase:
            if self.setup_timeout is None:
                return None
            p = self.game.player(self.human_seat)
            key = ("setup", len(p.settlements), int(p.roads_available))
            return (key, "turn", float(self.setup_timeout))
        if self.turn_timeout is None:
            return None
        if self.game.is_discarding:
            key = ("discard", int(self.game.completed_turns), int(self.game.num_turns))
        elif self.game.current_prompt == AP.DECIDE_TRADE:
            key = ("trade", int(self.game.completed_turns), int(self.game.num_turns))
        else:
            key = ("turn", int(self.game.completed_turns))
        return (key, "turn", float(self.turn_timeout))

    def _sync_timer_unlocked(self) -> None:
        spec = self._compute_timer_spec_unlocked()
        if spec is None:
            self._cancel_timer_unlocked()
            return
        key, kind, duration = spec
        if key == self._timer_key and self.timer_deadline is not None and self.timer_deadline > time.time():
            return
        if self._timer_handle is not None:
            self._timer_handle.cancel()
        self._timer_key = key
        self.timer_kind = kind
        self.timer_total = duration
        self.timer_deadline = time.time() + duration
        handle = threading.Timer(duration, self._on_timeout, args=(key,))
        handle.daemon = True
        self._timer_handle = handle
        handle.start()

    def _expire_if_due_unlocked(self) -> bool:
        if (
            self.closed
            or self._engine_over()
            or self.game.current_player_index != self.human_seat
            or self.timer_deadline is None
            or time.time() < self.timer_deadline
        ):
            return False
        self._execute_timeout_unlocked(self.timer_kind)
        return True

    def _execute_timeout_unlocked(self, kind: str | None) -> None:
        self._cancel_timer_unlocked()
        actions = list(self.game.playable_actions)
        if not actions:
            return
        if kind == "roll":
            roll_action = next((a for a in actions if a.action_type == AT.ROLL), actions[0])
            self._apply(roll_action, actor="human")
            return

        self.consecutive_timeouts += 1
        if self.max_consecutive_timeouts > 0 and self.consecutive_timeouts >= self.max_consecutive_timeouts:
            self.resigned = True
            self.afk_forfeited = True
            self.thinking = False
            self.revision += 1
            self._event(
                "game",
                f"Auto-forfeited after {self.max_consecutive_timeouts} consecutive timeouts — {self.bot_name} wins",
            )
            self._record_finish_unlocked()
            self._persist_unlocked()
            return

        warn_suffix = (
            f" ({self.consecutive_timeouts}/{self.max_consecutive_timeouts})"
            if self.max_consecutive_timeouts > 0 else ""
        )

        if self.game.is_initial_build_phase:
            self._event("game", f"Time expired{warn_suffix} — placed automatically")
            self._apply(random.choice(actions), actor="human")
            return

        if self.game.current_prompt == AP.DECIDE_TRADE:
            chosen = next((a for a in actions if a.action_type == AT.REJECT_TRADE), random.choice(actions))
            self._event("game", f"Time expired{warn_suffix} — declined trade")
            self._apply(chosen, actor="human")
            return

        # Main turn / discard / robber / road-building: resolve mandatory prompts and end the turn.
        ended_turn = False
        discarded = False
        for _ in range(32):
            if self.closed or self._engine_over() or self.game.current_player_index != self.human_seat:
                break
            cur_actions = list(self.game.playable_actions)
            if not cur_actions:
                break
            if self.game.is_discarding:
                discards = [a for a in cur_actions if a.action_type == AT.DISCARD_RESOURCE]
                if not discards:
                    break
                discarded = True
                self._apply(random.choice(discards), actor="human")
                continue
            end_act = next((a for a in cur_actions if a.action_type == AT.END_TURN), None)
            if end_act is not None:
                ended_turn = True
                self._apply(end_act, actor="human")
                break
            reject_act = next((a for a in cur_actions if a.action_type == AT.REJECT_TRADE), None)
            if reject_act is not None:
                self._apply(reject_act, actor="human")
                break
            roll_act = next((a for a in cur_actions if a.action_type == AT.ROLL), None)
            if roll_act is not None:
                self._apply(roll_act, actor="human")
                continue
            # Mandatory mid-turn prompt (MOVE_ROBBER or Road Building free road) -> resolve and keep going to END_TURN.
            self._apply(random.choice(cur_actions), actor="human")

        if ended_turn:
            self._event("game", f"Time expired{warn_suffix} — turn ended")
        elif discarded:
            self._event("game", f"Time expired{warn_suffix} — discarded automatically")
        else:
            self._event("game", f"Time expired{warn_suffix} — moved automatically")

    def _on_timeout(self, expected_key: tuple) -> None:
        should_tick = False
        with self.lock:
            if (
                self.closed
                or self._engine_over()
                or self.game.current_player_index != self.human_seat
                or self._timer_key != expected_key
            ):
                return
            self._execute_timeout_unlocked(self.timer_kind)
            should_tick = True
        if should_tick:
            self.tick()

    def tick(self) -> None:
        """Start the bot thread if it is the bot's move and nothing is running."""
        with self.lock:
            self._expire_if_due_unlocked()
            self._sync_timer_unlocked()
            if self._bot_thread is not None and self._bot_thread.is_alive():
                return
            if self.closed or self.error or self._engine_over():
                return
            if self.game.current_player_index != self.bot_seat:
                return
            self.thinking = True
            self._bot_thread = threading.Thread(target=self._bot_loop, daemon=True,
                                                name=f"catanbot-{self.id}")
            self._bot_thread.start()

    def _engine_over(self) -> bool:
        return self.resigned or self.game.winning_color is not None

    def _winner_seat(self) -> int | None:
        if self.resigned:
            return self.bot_seat
        if self.game.winning_color is not None:
            return int(self.game.winning_player_index)
        return None

    def _record_finish_unlocked(self) -> None:
        if self._recorded or not self._engine_over():
            return
        self._recorded = True
        if self._on_finish is None:
            return
        winner_seat = self._winner_seat()
        payload = dict(
            game_id=self.id,
            match_id=self.match_id,
            leg=self.leg,
            user_id=self.user_id,
            seed=self.seed,
            human_seat=self.human_seat,
            human_won=(winner_seat == self.human_seat),
            resigned=self.resigned,
            human_vp=int(self.game.player(self.human_seat).actual_victory_points),
            bot_vp=int(self.game.player(self.bot_seat).actual_victory_points),
            turns=int(self.game.completed_turns) // 2 + 1,
            checkpoint=self.config.checkpoint,
            search=self.config.search,
            opening=format_opening(self.config.opening),
        )
        try:
            self._on_finish(self, payload)
        except Exception:
            traceback.print_exc()

    def _persist_unlocked(self) -> None:
        if self._on_change is None or self.user_id is None:
            return
        payload = dict(
            user_id=self.user_id,
            game_id=self.id,
            match_id=self.match_id,
            leg=self.leg,
            paired=self.paired,
            seed=self.seed,
            human_seat=self.human_seat,
            checkpoint=self.config.checkpoint,
            opener=self.config.opener,
            search=self.config.search,
            opening=format_opening(self.config.opening),
            device=self.config.device,
            action_indices=list(self.action_indices),
            events=list(self.events[-120:]),
            resigned=self.resigned,
            over=self._engine_over(),
        )
        try:
            self._on_change(self, payload)
        except Exception:
            traceback.print_exc()

    # ---------------------------------------------------------------- play

    def resign(self) -> dict:
        with self.lock:
            if not self._engine_over():
                self.resigned = True
                self.thinking = False
                self._cancel_timer_unlocked()
                self.revision += 1
                self._event("game", f"You resigned — {self.bot_name} wins")
                self._record_finish_unlocked()
                self._persist_unlocked()
        return self.snapshot()

    def act(
        self,
        index: int,
        *,
        revision: int | None = None,
        expected_type: str | None = None,
    ) -> dict:
        with self.lock:
            self._expire_if_due_unlocked()
            if revision is not None and int(revision) != self.revision:
                # Stale client click (e.g., tapping Roll right as the 3s auto-roll fired a 7):
                # refuse to execute index 0 on the new phase and cleanly resync the client.
                stale = True
            else:
                stale = False
                if self._engine_over():
                    raise ValueError("the game is over")
                if self.game.current_player_index != self.human_seat:
                    raise ValueError("it is not your turn")
                actions = list(self.game.playable_actions)
                if not 0 <= index < len(actions):
                    raise ValueError("that action is no longer available")
                action = actions[index]
                if expected_type is not None and name(action.action_type) != str(expected_type):
                    stale = True
                else:
                    self.consecutive_timeouts = 0
                    self._apply(action, actor="human", action_index=index)
        self.tick()
        return self.snapshot()

    def discard(self, resources: list[str], *, revision: int | None = None) -> dict:
        with self.lock:
            self._expire_if_due_unlocked()
            if revision is not None and int(revision) != self.revision:
                pass
            else:
                if self._engine_over():
                    raise ValueError("the game is over")
                if self.game.current_player_index != self.human_seat:
                    raise ValueError("it is not your turn")
                self.consecutive_timeouts = 0
                for resource in resources:
                    wanted = str(resource).upper()
                    actions = list(self.game.playable_actions)
                    matching = [(i, a) for i, a in enumerate(actions)
                                if a.action_type == AT.DISCARD_RESOURCE and name(a.value) == wanted]
                    if not matching:
                        raise ValueError(f"you cannot discard {resource} now")
                    idx, action = matching[0]
                    self._apply(action, actor="human", action_index=idx)
        self.tick()
        return self.snapshot()

    def _apply(self, action: cpp.Action, *, actor: str, action_index: int | None = None) -> None:
        if action_index is None:
            actions = list(self.game.playable_actions)
            try:
                action_index = actions.index(action)
            except ValueError:
                action_index = next(
                    (i for i, a in enumerate(actions)
                     if a.action_type == action.action_type and a.value == action.value),
                    -1,
                )
        before_recent = tuple(self.game.dice_deck["recent"])
        before_res = [[int(v) for v in self.game.player(s).resources] for s in (0, 1)]
        label = action_label(action, self.game)
        was_road_building = self.game.is_road_building
        self.game.execute(action)
        if action_index >= 0:
            self.action_indices.append(int(action_index))
        if action.action_type == AT.PLAY_ROAD_BUILDING:
            self.free_roads = 2
        elif action.action_type == AT.BUILD_ROAD and was_road_building:
            self.free_roads = max(0, self.free_roads - 1)
        if not self.game.is_road_building:
            self.free_roads = 0
        after_recent = tuple(self.game.dice_deck["recent"])
        after_res = [[int(v) for v in self.game.player(s).resources] for s in (0, 1)]
        dice = None
        if action.action_type == AT.ROLL and len(after_recent) > len(before_recent):
            dice = int(after_recent[-1])
        self.revision += 1
        self._log_action(action, actor=actor, label=label, dice=dice,
                         before_res=before_res, after_res=after_res)
        if self.game.winning_color is not None:
            winner = "You win!" if int(self.game.winning_player_index) == self.human_seat else f"{self.bot_name} wins"
            self._event("game", winner)
            self._record_finish_unlocked()
        self._sync_timer_unlocked()
        self._persist_unlocked()

    def _log_action(
        self,
        action: cpp.Action,
        *,
        actor: str,
        label: str,
        dice: int | None,
        before_res: list[list[int]],
        after_res: list[list[int]],
    ) -> None:
        kind = action.action_type
        actor_seat = self.human_seat if actor == "human" else self.bot_seat
        who = "You" if actor == "human" else self.bot_name
        other = self.bot_name if actor == "human" else "you"

        if kind == AT.ROLL:
            self._event(actor, f"{who} rolled {dice}" if dice is not None else f"{who} rolled", dice=dice)
            for seat in (self.human_seat, self.bot_seat):
                gained = _diff_cards(before_res[seat], after_res[seat])
                if gained:
                    ev_actor = "human" if seat == self.human_seat else "bot"
                    ev_who = "You" if seat == self.human_seat else self.bot_name
                    self._event(ev_actor, f"{ev_who} got", cards=gained)
            return

        if kind == AT.BUILD_SETTLEMENT:
            self._event(actor, f"{who} {label.lower()}")
            gained = _diff_cards(before_res[actor_seat], after_res[actor_seat])
            if gained:
                self._event(actor, f"{who} got", cards=gained)
            return

        if kind == AT.DISCARD_RESOURCE:
            res = lower(action.value)
            if self.events and self.events[-1].get("actor") == actor and self.events[-1].get("kind") == "discard":
                self.events[-1]["cards"].append(res)
            else:
                self._event(actor, f"{who} discarded", kind="discard", cards=[res])
            return

        if kind == AT.MOVE_ROBBER:
            stolen = _diff_cards(before_res[actor_seat], after_res[actor_seat])
            if stolen:
                self._event(actor, f"{who} stole from {other}", cards=stolen)
            else:
                self._event(actor, f"{who} moved robber")
            return

        if kind == AT.MARITIME_TRADE:
            given = [lower(r) for r in action.value[:4] if r is not None]
            asked = [lower(action.value[4])] if len(action.value) > 4 and action.value[4] is not None else []
            if given and asked:
                self._event(actor, f"{who} traded", give=given, get=asked)
            else:
                self._event(actor, f"{who} traded with bank")
            return

        if kind == AT.PLAY_YEAR_OF_PLENTY:
            taken = [lower(r) for r in action.value]
            self._event(actor, f"{who} took (Year of Plenty)", cards=taken)
            return

        if kind == AT.PLAY_MONOPOLY:
            taken = _diff_cards(before_res[actor_seat], after_res[actor_seat])
            if taken:
                self._event(actor, f"{who} monopolized", cards=taken)
            else:
                self._event(actor, f"{who} played Monopoly ({RESOURCE_NAMES[name(action.value)]}, 0 taken)")
            return

        self._event(actor, f"{who} {label[0].lower() + label[1:]}")

    def _event(self, actor: str, text: str, **extra: Any) -> None:
        self.events.append({"t": round(time.time(), 3), "actor": actor, "text": text, **extra})
        if len(self.events) > 240:
            self.events = self.events[-240:]

    # ---------------------------------------------------------------- bot thread

    def _bot_loop(self) -> None:
        while True:
            with self.lock:
                if self.closed or self._engine_over() or self.game.current_player_index != self.bot_seat:
                    self.thinking = False
                    self.bot_progress = None
                    return
                self.thinking = True
                self.bot_progress = 0.0
                probe = self.game.copy()
                revision = self.revision
            started = time.time()
            def _on_progress(frac: float) -> None:
                self.bot_progress = max(0.0, min(1.0, float(frac)))
            try:
                bot = self.bot
                if bot is None:
                    with self.lock:
                        self.thinking = False
                        self.bot_progress = None
                    return
                bot_lock = getattr(bot, "_web_choose_lock", None)
                if bot_lock is None:
                    bot_lock = threading.Lock()
                    try:
                        setattr(bot, "_web_choose_lock", bot_lock)
                    except Exception:
                        pass
                with bot_lock:
                    try:
                        action, info = bot.choose(probe, progress=_on_progress)
                    except TypeError:
                        action, info = bot.choose(probe)
            except Exception as error:       # surface the traceback in the UI instead of guessing
                with self.lock:
                    self.error = f"{type(error).__name__}: {error}"
                    self._event("error", self.error)
                    self.thinking = False
                    self.bot_progress = None
                traceback.print_exc()
                return
            elapsed = time.time() - started
            with self.lock:
                if self.closed or self._engine_over() or self.revision != revision or self.game.current_player_index != self.bot_seat:
                    self.thinking = False
                    self.bot_progress = None
                    return
                try:
                    self.last_bot = dict(
                        label=action_label(action, self.game),
                        how=info.get("how"),
                        win=float(info["win"]) if info.get("win") is not None else None,
                        seconds=round(elapsed, 2),
                    )
                    self._apply(action, actor="bot")
                except Exception as error:
                    self.error = f"{type(error).__name__}: {error}"
                    self._event("error", self.error)
                    self.thinking = False
                    self.bot_progress = None
                    traceback.print_exc()
                    return
                self.thinking = False
                self.bot_progress = None
            time.sleep(self.think_delay)

    # ---------------------------------------------------------------- serialisation

    def snapshot(self) -> dict:
        with self.lock:
            game = self.game
            over = self._engine_over()
            human_turn = game.current_player_index == self.human_seat and not over
            actions = []
            if human_turn:
                actions = [
                    dict(index=i, type=name(a.action_type), value=action_value(a),
                         label=action_label(a, game))
                    for i, a in enumerate(game.playable_actions)
                ]
            stored_match = (self._match_provider(self.match_id)
                            if (self._match_provider is not None and self.match_id) else None)
            match_info = dict(
                id=self.match_id,
                leg=self.leg,
                totalLegs=2 if self.paired else 1,
                paired=self.paired,
                seed=self.seed,
                humanSeat=self.human_seat,
                canNextLeg=bool(self.paired and self.leg == 1 and over),
                leg1=stored_match["leg1"] if stored_match else None,
                leg2=stored_match["leg2"] if stored_match else None,
                humanWins=stored_match["humanWins"] if stored_match else 0,
                botWins=stored_match["botWins"] if stored_match else 0,
                complete=stored_match["complete"] if stored_match else (over and not self.paired),
                outcome=stored_match["outcome"] if stored_match else None,
            )
            return dict(
                id=self.id,
                revision=self.revision,
                humanSeat=self.human_seat,
                botSeat=self.bot_seat,
                match=match_info,
                config=dict(
                    checkpoint=self.config.checkpoint,
                    search=self.config.search,
                    opening=self.config.opening,
                    opener=self.config.opener,
                    openerName=(Path(self.config.opener).name if self.config.opener else None),
                    device=self.config.device,
                    seed=self.seed,
                    humanSeat=self.human_seat,
                    paired=self.paired,
                    loadSeconds=self.load_seconds,
                ),
                board=self._board(game),
                players=[self._player(game, seat, reveal_all=over)
                         for seat in (self.human_seat, self.bot_seat)],
                turn=self._turn(game),
                actions=actions,
                targets=self._targets(game, actions),
                trades=self._trades(actions),
                events=list(self.events[-90:]),
                error=self.error,
                bot=dict(
                    thinking=self.thinking,
                    progress=(round(self.bot_progress, 3) if self.thinking and self.bot_progress is not None else None),
                    last=self.last_bot,
                ),
            )

    def _player(self, game: cpp.Game, seat: int, *, reveal_all: bool = False) -> dict:
        state = game.player(seat)
        mine = seat == self.human_seat
        resources = [int(v) for v in state.resources]
        dev = [int(v) for v in state.development_cards]
        played = [int(v) for v in state.played_development_cards]
        return dict(
            seat=seat,
            seatOrder="1st" if seat == 0 else "2nd",
            color=lower(game.colors[seat]),
            name="You" if mine else self.bot_name,
            isBot=not mine,
            vp=int(state.actual_victory_points if (mine or reveal_all) else state.victory_points),
            publicVp=int(state.victory_points),
            actualVp=int(state.actual_victory_points),
            resourceCount=sum(resources),
            resources=resources if mine else None,
            devCount=sum(dev),
            devCards=dev if mine else None,
            playedCards=played,
            roads=int(state.roads_available),
            settlements=int(state.settlements_available),
            cities=int(state.cities_available),
            builtRoads=15 - int(state.roads_available),
            builtSettlements=5 - int(state.settlements_available),
            builtCities=4 - int(state.cities_available),
            hasRoad=bool(state.has_road),
            hasArmy=bool(state.has_army),
            longestRoad=int(state.longest_road_length),
            hasRolled=bool(state.has_rolled),
        )

    def _turn(self, game: cpp.Game) -> dict:
        over = self._engine_over()
        winner_seat = self._winner_seat()
        human_won = (winner_seat == self.human_seat) if over else None
        current = int(game.current_player_index)
        prompt = name(game.current_prompt)
        human_turn = current == self.human_seat and not over
        remaining = int(game.remaining_discards(self.human_seat))
        if over:
            if self.afk_forfeited:
                text = "Forfeited (AFK)"
            elif self.resigned:
                text = "You resigned"
            else:
                text = "You win!" if human_won else f"{self.bot_name} wins"
        elif game.is_discarding:
            text = f"Discard {remaining} card{'s' if remaining != 1 else ''}" if human_turn else f"{self.bot_name} is discarding"
        elif game.is_moving_robber:
            text = "Move the robber" if human_turn else f"{self.bot_name} is moving the robber"
        elif game.current_prompt == AP.DECIDE_TRADE:
            text = "Respond to the trade offer" if human_turn else f"{self.bot_name} is considering a trade"
        elif game.is_initial_build_phase:
            text = PHASE_TEXT.get(game.current_prompt, "Set up")
            if game.current_prompt == AP.BUILD_INITIAL_SETTLEMENT and human_turn:
                placed = len(game.player(self.human_seat).settlements)
                text = f"Place your {'second' if placed else 'first'} settlement"
            if not human_turn:
                text = f"{self.bot_name} is placing"
        elif human_turn and game.playable_actions and any(a.action_type == AT.ROLL for a in game.playable_actions):
            text = "Roll the dice"
        elif human_turn:
            text = "Your turn"
        else:
            text = f"{self.bot_name} is thinking" if self.thinking else f"{self.bot_name}'s turn"
        timer = None
        if human_turn and self.timer_deadline is not None and self.timer_total is not None:
            timer = dict(
                kind=self.timer_kind,
                remaining=round(max(0.0, self.timer_deadline - time.time()), 3),
                total=self.timer_total,
            )
        return dict(
            number=int(game.completed_turns) // 2 + 1,
            rawTurns=int(game.num_turns),
            currentSeat=current,
            currentColor=lower(game.current_color),
            humanTurn=human_turn,
            phase=prompt,
            initial=bool(game.is_initial_build_phase),
            discarding=bool(game.is_discarding),
            movingRobber=bool(game.is_moving_robber),
            roadBuilding=bool(game.is_road_building),
            freeRoads=int(self.free_roads),
            remainingDiscards=remaining,
            hasRolled=bool(game.player(self.human_seat).has_rolled),
            over=over,
            resigned=self.resigned,
            afkForfeited=self.afk_forfeited,
            consecutiveTimeouts=self.consecutive_timeouts,
            winnerSeat=winner_seat,
            humanWon=human_won,
            text=text,
            timer=timer,
            dice=(int(game.dice_deck["recent"][-1]) if game.dice_deck["recent"] else None),
        )

    def _board(self, game: cpp.Game) -> dict:
        tiles = []
        for coordinate, tile in game.board.map.tiles.items():
            tiles.append(dict(
                coord=[int(v) for v in coordinate],
                kind=lower(tile.kind),
                resource=None if tile.resource is None else lower(tile.resource),
                number=None if tile.number is None else int(tile.number),
                portDirection=None if tile.port_direction is None else lower(tile.port_direction),
                nodes=[int(v) for v in tile.nodes],
                edges=[_edge(edge) for edge in tile.edges],
            ))
        edges = sorted({tuple(_edge(edge)) for edge in game.board.map.land_edges})
        buildings = {
            str(int(node)): dict(color=lower(color), kind=lower(building))
            for node, (color, building) in game.board.buildings.items()
        }
        roads = {f"{min(a, b)}-{max(a, b)}": lower(color) for (a, b), color in game.board.roads.items()}
        return dict(
            tiles=tiles,
            edges=[list(edge) for edge in edges],
            nodes=sorted(int(node) for node in game.board.map.land_nodes),
            buildings=buildings,
            roads=roads,
            robber=[int(v) for v in game.board.robber_coordinate],
            ports=self._ports(game),
        )

    def _ports(self, game: cpp.Game) -> list[dict]:
        out = []
        for coordinate, tile in game.board.map.tiles.items():
            if tile.kind != cpp.TileKind.PORT or tile.port_direction is None:
                continue
            index = {
                "east": 0, "southeast": 1, "southwest": 2,
                "west": 3, "northwest": 4, "northeast": 5,
            }[lower(tile.port_direction)]
            out.append(dict(
                coord=[int(v) for v in coordinate],
                resource=None if tile.resource is None else lower(tile.resource),
                rate=3 if tile.resource is None else 2,
                edge=_edge(tile.edges[index]),
            ))
        return out

    def _targets(self, game: cpp.Game, actions: list[dict]) -> dict:
        settlements, cities, roads, robber = [], [], [], {}
        for action in actions:
            kind, value = action["type"], action["value"]
            if kind == "BUILD_SETTLEMENT":
                settlements.append(value)
            elif kind == "BUILD_CITY":
                cities.append(value)
            elif kind == "BUILD_ROAD":
                roads.append(value)
            elif kind == "MOVE_ROBBER":
                key = ",".join(str(v) for v in value["coordinate"])
                robber.setdefault(key, dict(coordinate=value["coordinate"], victimIndex=None,
                                            noVictimIndex=None))
                if value["victim"] is None:
                    robber[key]["noVictimIndex"] = action["index"]
                else:
                    robber[key]["victimIndex"] = action["index"]
        return dict(
            settlements=settlements,
            cities=cities,
            roads=roads,
            robber=list(robber.values()),
        )

    def _trades(self, actions: list[dict]) -> list[dict]:
        grouped: dict[tuple, dict] = {}
        for action in actions:
            if action["type"] != "MARITIME_TRADE":
                continue
            cards = action["value"]
            given = [card for card in cards[:4] if card is not None]
            asked = cards[4] if len(cards) > 4 else None
            if asked is None or not given or len(set(given)) != 1:
                continue
            key = (given[0], len(given))
            entry = grouped.setdefault(key, dict(give=given[0], count=len(given), get={}))
            entry["get"][asked] = action["index"]
        return [dict(give=give, count=count, get=[dict(resource=r, index=i)
                                                  for r, i in sorted(row["get"].items())])
                for (give, count), row in sorted(grouped.items())]
