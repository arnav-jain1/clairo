"""Play 1v1 matches against Immunity or Clairo in your browser.

    python -m catanbot.web.server --open
    # opens http://127.0.0.1:8778/
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
import time
import traceback
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..paths import DATA, ROOT
from ..presets import V53_FAST_SEARCH, V53_SEARCH
from .game import BotConfig, GameSession, format_opening, parse_opening, parse_seed
from .store import SESSION_TTL_SECONDS, WebStore

_REAL_GAME_SESSION = GameSession
STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_DB = DATA / "clairo_history.sqlite3"
SESSION_COOKIE = "clairo_session"

DEFAULT_CHECKPOINT = "weights/ema_12000.pt"

DEFAULT_SEARCH = "immunity"
DEFAULT_OPENING = "30,10,10,6"

PRESETS = [
    dict(
        id="immunity",
        name="Immunity",
        short="Immunity",
        search=DEFAULT_SEARCH,
        opening="",
        note="Adaptive planning with joint opening search and late-game forecasts",
    ),
    dict(
        id="v53",
        name="Clairo (Full Plan + Reply)",
        short="Clairo Full",
        search=V53_SEARCH,
        opening=DEFAULT_OPENING,
        note="Full strength: opening search + 3-ply plan-and-reply + gated 5-turn playouts",
    ),
    dict(
        id="v53_fast",
        name="Clairo Fast (Plan + Reply)",
        short="Clairo Fast",
        search=V53_FAST_SEARCH,
        opening=DEFAULT_OPENING,
        note="Faster search for laptops / Apple Silicon (32 gated playouts)",
    ),
    dict(
        id="bare",
        name="Clairo Instant (No Search)",
        short="Clairo Instant",
        search="none",
        opening="",
        note="Pure neural network policy with zero search (instant on any CPU)",
    ),
]


def resolve_checkpoint(value: str | None) -> str:
    text = (value or DEFAULT_CHECKPOINT).strip()
    path = Path(os.path.expanduser(text))
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.exists():
        raise ValueError(f"checkpoint not found: {text}")
    if not path.is_file():
        raise ValueError(f"checkpoint is not a file: {text}")
    if path.suffix != ".pt":
        raise ValueError("checkpoint must be a .pt file")
    return str(path)


def sibling_opener(checkpoint: str) -> str | None:
    """The opener saved beside an ema_/model_ checkpoint, if the run trained one."""
    path = Path(checkpoint)
    for marker, opener in (("ema_", "ema_opener"), ("model_", "opener")):
        match = re.match(rf"^(.*?){marker}(\d+)$", path.stem)
        if not match:
            continue
        candidate = path.with_name(f"{match.group(1)}{opener}_{match.group(2)}.pt")
        if candidate.exists():
            return str(candidate.resolve())
    return None


def resolve_opener(value: str | None, checkpoint: str) -> str | None:
    text = (value or "").strip()
    if text.lower() in ("none", "off", "-"):
        return None
    if text:
        return resolve_checkpoint(text)
    return sibling_opener(checkpoint)


def resolve_checkpoint_or_default(value: str | None) -> str:
    try:
        return resolve_checkpoint(value)
    except ValueError:
        return resolve_checkpoint(DEFAULT_CHECKPOINT)


def resolve_opener_or_sibling(value: str | None, checkpoint: str) -> str | None:
    try:
        return resolve_opener(value, checkpoint)
    except ValueError:
        return sibling_opener(checkpoint)


def checkpoint_rows() -> list[dict]:
    rows = []
    roots = [("weights", ROOT / "weights")]
    for label, base in roots:
        if not base.exists():
            continue
        for path in base.rglob("*.pt"):
            if path.name.startswith(("opener_", "ema_opener_", "immunity_")):
                continue   # Auxiliary weights are loaded by their player.
            try:
                stat = path.stat()
            except OSError:
                continue
            rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
            run = path.parent.relative_to(base).as_posix()
            rows.append(dict(
                path=rel,
                name=path.name,
                run=run if label == "runs" else f"{label}/{run}".rstrip("/."),
                bytes=stat.st_size,
                modified=stat.st_mtime,
            ))
    rows.sort(key=lambda row: (row["path"] != DEFAULT_CHECKPOINT, -row["modified"], row["path"]))
    return rows[:300]


def _bot_key(cfg: BotConfig) -> tuple:
    return (cfg.checkpoint, cfg.opener, cfg.search, cfg.opening, cfg.device)


def detect_default_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class AppState:
    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        bot_factory=None,
        think_delay: float = 0.55,
        default_device: str | None = None,
        admin_key: str | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.sessions: dict[str, GameSession] = {}
        self.started = time.time()
        self.store = WebStore(db_path or DEFAULT_DB)
        self.bot_factory = bot_factory
        self.think_delay = think_delay
        self.default_device = default_device or detect_default_device()
        self.admin_key = (admin_key or "").strip() or None

    def _make_session(self, cfg: BotConfig, **kwargs) -> GameSession:
        if GameSession is _REAL_GAME_SESSION:
            return GameSession(cfg, **kwargs)
        return GameSession(cfg)

    def get(self, game_id: str, *, user: dict | None = None) -> GameSession:
        with self.lock:
            session = self.sessions.get(game_id)
        if session is not None:
            return session
        if user is not None and game_id:
            restored = self.active_for_user(user)
            if restored is not None and restored.id == game_id:
                return restored
        raise KeyError("that game has gone away; start a new one")

    def _on_game_finish(self, _session: GameSession, payload: dict) -> None:
        self.store.record_game_result(**payload)

    def _on_game_change(self, _session: GameSession, payload: dict) -> None:
        self.store.save_active_game(**payload)

    def _register_session(self, session: GameSession) -> None:
        with self.lock:
            self.sessions[session.id] = session
            while len(self.sessions) > 32:
                oldest_id = next(iter(self.sessions))
                old = self.sessions.pop(oldest_id)
                old.close()

    def _close_user_sessions(self, user_id: int | None, *, keep_id: str | None = None) -> None:
        if user_id is None:
            return
        with self.lock:
            for sid, sess in list(self.sessions.items()):
                if sid != keep_id and sess.user_id == user_id and not sess.closed:
                    sess.close()

    def _has_unplayed_leg2(self, match_id: str | None) -> bool:
        if not match_id:
            return True
        match = self.store.get_match(match_id)
        return match is None or match["leg2"] is None

    def active_for_user(self, user: dict | None) -> GameSession | None:
        if not user:
            return None
        user_id = int(user["id"])
        # 1. Fast path: reconnect to the live in-memory session (preserves exact running timer).
        with self.lock:
            for sess in reversed(list(self.sessions.values())):
                if sess.user_id == user_id and not sess.closed:
                    if not sess._engine_over():
                        return sess
                    if sess.paired and sess.leg == 1 and self._has_unplayed_leg2(sess.match_id):
                        return sess
        # 2. Durable fallback: replay saved moves from SQLite (survives server restarts).
        saved = self.store.get_active_game(user_id)
        if not saved:
            return None
        if saved["over"]:
            if not (saved["paired"] and saved["leg"] == 1):
                return None
            if not self._has_unplayed_leg2(saved["matchId"]):
                return None
        try:
            checkpoint = resolve_checkpoint_or_default(saved["checkpoint"])
            opener = resolve_opener_or_sibling(saved["opener"], checkpoint)
            opening = parse_opening(saved["opening"]) if saved["opening"] else None
            cfg = BotConfig(
                checkpoint=checkpoint,
                search=saved["search"],
                opening=opening,
                device=saved["device"] or self.default_device,
                seed=int(saved["seed"]),
                opener=opener,
                human_seat=int(saved["humanSeat"]),
                paired=bool(saved["paired"]),
            )
            reused_bot = self._maybe_reuse_bot(None, cfg)
            session = self._make_session(
                cfg,
                game_id=saved["gameId"],
                bot_factory=self.bot_factory,
                existing_bot=reused_bot,
                think_delay=self.think_delay,
                match_id=saved["matchId"],
                leg=int(saved["leg"]),
                user_id=user_id,
                on_finish=self._on_game_finish,
                on_change=self._on_game_change,
                match_provider=self.store.get_match,
                restore_actions=saved["actionIndices"],
                restore_events=saved["events"],
                restore_resigned=saved["resigned"],
            )
            self._register_session(session)
            return session
        except Exception:
            traceback.print_exc()
            return None

    def _maybe_reuse_bot(self, game_id: str | None, cfg: BotConfig):
        candidates: list[GameSession] = []
        with self.lock:
            if game_id and game_id in self.sessions:
                candidates.append(self.sessions[game_id])
            for sid, sess in reversed(list(self.sessions.items())):
                if sid != game_id:
                    candidates.append(sess)
        for prev in candidates:
            if not (prev.closed or prev._engine_over()):
                continue
            if _bot_key(prev.config) != _bot_key(cfg):
                continue
            prev.close()
            if not prev.wait_bot_idle(timeout=0.4):
                continue  # old thread still finishing choose(); never share a Bot concurrently
            if prev.bot is not None:
                bot = prev.bot
                prev.bot = None  # hand off exclusively so no two live sessions share one Bot
                # Immunity caches opening lines and seeded search trees per match.
                # A new match shares only the frozen networks. Paired legs use next_leg.
                if cfg.search == "immunity":
                    return None
                return bot
        return None

    def new(self, body: dict, *, user: dict | None = None) -> GameSession:
        checkpoint = resolve_checkpoint(body.get("checkpoint"))
        opener = resolve_opener(body.get("opener"), checkpoint)
        search = str(body.get("search") or DEFAULT_SEARCH).strip()
        if not search:
            raise ValueError("search cannot be empty")
        if search == "immunity":
            if checkpoint != resolve_checkpoint(DEFAULT_CHECKPOINT) or opener != sibling_opener(checkpoint):
                raise ValueError("Immunity requires its bundled weights")
            opening = None  # The player manages its own opening search.
        else:
            opening_raw = body.get("opening")
            if opening_raw is None:
                opening_raw = DEFAULT_OPENING
            opening = parse_opening(opening_raw if body.get("openingEnabled", True) else None)
        device = str(body.get("device") or self.default_device)
        if device not in ("cpu", "mps", "cuda", "cuda:0"):
            raise ValueError("device must be cpu, mps or cuda")
        seed = parse_seed(body.get("seed"))
        paired = bool(body.get("paired", True))
        human_seat = int(body.get("humanSeat", 0))
        if human_seat not in (0, 1):
            raise ValueError("humanSeat must be 0 or 1")

        user_id = int(user["id"]) if user else None
        match_id = self.store.create_match(
            user_id=user_id,
            seed=seed,
            checkpoint=checkpoint,
            search=search,
            opening=format_opening(opening),
            paired=paired,
        )
        cfg = BotConfig(
            checkpoint=checkpoint,
            search=search,
            opening=opening,
            device=device,
            seed=seed,
            opener=opener,
            human_seat=human_seat,
            paired=paired,
        )
        self._close_user_sessions(user_id)
        reused_bot = self._maybe_reuse_bot(body.get("reuseBotFrom"), cfg)
        session = self._make_session(
            cfg,
            bot_factory=self.bot_factory,
            existing_bot=reused_bot,
            think_delay=self.think_delay,
            match_id=match_id,
            leg=1,
            user_id=user_id,
            on_finish=self._on_game_finish,
            on_change=self._on_game_change,
            match_provider=self.store.get_match,
        )
        self._register_session(session)
        return session

    def next_leg(self, body: dict, *, user: dict | None = None) -> GameSession:
        """Start Leg 2 of a paired match on the exact same board seed with flipped seats."""
        prev_game_id = str(body.get("game") or "").strip()
        match_id = str(body.get("matchId") or "").strip()
        device = str(body.get("device") or self.default_device)
        if device not in ("cpu", "mps", "cuda", "cuda:0"):
            raise ValueError("device must be cpu, mps or cuda")

        prev_session: GameSession | None = None
        if prev_game_id:
            with self.lock:
                prev_session = self.sessions.get(prev_game_id)

        if prev_session is not None:
            if not prev_session.paired:
                raise ValueError("this game is not a paired 2-game match")
            if prev_session.leg != 1:
                raise ValueError("both legs of this match have already been played")
            if not prev_session._engine_over():
                raise ValueError("finish or resign Game 1 before starting Game 2")
            prev_session.close()
            handed_bot = None
            if prev_session.wait_bot_idle(timeout=1.0) and prev_session.bot is not None:
                handed_bot = prev_session.bot
                prev_session.bot = None
            cfg = BotConfig(
                checkpoint=prev_session.config.checkpoint,
                search=prev_session.config.search,
                opening=prev_session.config.opening,
                device=prev_session.config.device,
                seed=prev_session.seed,
                opener=prev_session.config.opener,
                human_seat=1 - prev_session.human_seat,
                paired=True,
            )
            user_id = int(user["id"]) if user else prev_session.user_id
            session = self._make_session(
                cfg,
                bot_factory=self.bot_factory,
                existing_bot=handed_bot,
                think_delay=self.think_delay,
                match_id=prev_session.match_id,
                leg=2,
                user_id=user_id,
                on_finish=self._on_game_finish,
                on_change=self._on_game_change,
                match_provider=self.store.get_match,
            )
            self._register_session(session)
            return session

        # Fallback: resume Leg 2 from a saved match record (e.g., after a page refresh or scale-to-zero restart).
        if not match_id and prev_game_id:
            match_id = self.store.get_match_id_for_game(prev_game_id) or ""
        if not match_id and user:
            pending = self.store.get_pending_paired_match(int(user["id"]))
            if pending is not None:
                match_id = str(pending["id"])
        if not match_id:
            raise KeyError("match not found; start a new paired match")
        match = self.store.get_match(match_id)
        if match is None:
            raise KeyError("match not found; start a new paired match")
        if user and match.get("userId") is not None and int(match["userId"]) != int(user["id"]):
            raise ValueError("this match belongs to another account")
        if not match["paired"]:
            raise ValueError("this match is not a paired 2-game match")
        if match["leg2"] is not None:
            raise ValueError("Game 2 of this match has already been played")
        if match["leg1"] is None:
            raise ValueError("Game 1 must finish before starting Game 2")

        checkpoint = resolve_checkpoint_or_default(match["checkpoint"])
        opener = resolve_opener_or_sibling(body.get("opener"), checkpoint)
        opening = parse_opening(match["opening"]) if match["opening"] else None
        leg1_seat = int(match["leg1"].get("humanSeat", 0))
        cfg = BotConfig(
            checkpoint=checkpoint,
            search=match["search"],
            opening=opening,
            device=device,
            seed=int(match["seed"]),
            opener=opener,
            human_seat=1 - leg1_seat,
            paired=True,
        )
        user_id = int(user["id"]) if user else match.get("userId")
        self._close_user_sessions(user_id)
        reused_bot = self._maybe_reuse_bot(None, cfg)
        session = self._make_session(
            cfg,
            bot_factory=self.bot_factory,
            existing_bot=reused_bot,
            think_delay=self.think_delay,
            match_id=match["id"],
            leg=2,
            user_id=user_id,
            on_finish=self._on_game_finish,
            on_change=self._on_game_change,
            match_provider=self.store.get_match,
        )
        self._register_session(session)
        return session

    def close(self) -> None:
        with self.lock:
            for session in self.sessions.values():
                session.close()
            self.sessions.clear()
        self.store.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "clairo-web/2.0"

    @property
    def app(self) -> AppState:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):  # keep the console for real errors
        pass

    # ------------------------------------------------------------------ auth cookies

    def _session_token(self) -> str | None:
        raw = self.headers.get("Cookie")
        if not raw:
            return None
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:
            return None
        morsel = jar.get(SESSION_COOKIE)
        return morsel.value if morsel else None

    def _current_user(self) -> dict | None:
        return self.app.store.user_for_token(self._session_token())

    def _cookie_header(self, token: str | None) -> str:
        if token is None:
            return f"{SESSION_COOKIE}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"
        return f"{SESSION_COOKIE}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={SESSION_TTL_SECONDS}"

    # ------------------------------------------------------------------ output

    def _send(self, body: bytes, kind: str, status: int = 200, *, set_cookie: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if set_cookie is not None:
            self.send_header("Set-Cookie", set_cookie)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, status: int = 200, *, set_cookie: str | None = None) -> None:
        self._send(
            json.dumps(value, separators=(",", ":")).encode(),
            "application/json",
            status,
            set_cookie=set_cookie,
        )

    def _error(self, text: str, status: int = 400) -> None:
        self._json(dict(error=text), status)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length > 1_000_000:
            raise ValueError("request too large")
        raw = self.rfile.read(length) if length else b"{}"
        value = json.loads(raw or b"{}")
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value

    # ------------------------------------------------------------------ routes

    def _is_admin(self) -> bool:
        expected = self.app.admin_key
        if not expected:
            return False
        import hmac as _hmac
        provided = parse_qs(urlparse(self.path).query).get("key", [""])[0]
        if not provided:
            provided = self.headers.get("X-Admin-Key") or ""
        return bool(provided) and _hmac.compare_digest(provided, expected)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/health":
                return self._json(dict(ok=True, sessions=len(self.app.sessions)))
            if path == "/api/me":
                user = self._current_user()
                stats = self.app.store.user_stats(user["id"]) if user else None
                return self._json(dict(user=user, stats=stats))
            if path == "/api/active":
                user = self._current_user()
                if not user:
                    return self._json(dict(game=None, pendingMatch=None))
                pending_match = self.app.store.get_pending_paired_match(user["id"])
                session = self.app.active_for_user(user)
                if session is None:
                    return self._json(dict(game=None, pendingMatch=pending_match))
                session.tick()
                return self._json(dict(game=session.snapshot(), pendingMatch=pending_match))
            if path == "/api/stats":
                user = self._current_user()
                if not user:
                    return self._error("sign in to view your stats", 401)
                return self._json(dict(user=user, stats=self.app.store.user_stats(user["id"])))
            if path == "/api/leaderboard":
                if not self._is_admin():
                    return self._error("not found", 404)
                ver = parse_qs(urlparse(self.path).query).get("version", [""])[0] or None
                return self._json(self.app.store.leaderboard(version=ver))
            if path == "/api/config":
                return self._json(dict(
                    defaultCheckpoint=DEFAULT_CHECKPOINT,
                    defaultSearch=DEFAULT_SEARCH,
                    defaultOpening=PRESETS[0]["opening"],
                    defaultPaired=True,
                    presets=PRESETS,
                    root=str(ROOT),
                ))
            if path == "/api/checkpoints":
                return self._json(dict(checkpoints=checkpoint_rows(), default=DEFAULT_CHECKPOINT))
            if path == "/api/state":
                game_id = parse_qs(urlparse(self.path).query).get("game", [""])[0]
                session = self.app.get(game_id, user=self._current_user())
                session.tick()
                return self._json(session.snapshot())
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if path in ("/scores", "/scores.html", "/leaderboard"):
                if not self._is_admin():
                    return self._error("not found", 404)
                return self._file(STATIC / "scores.html")
            if path == "/favicon.ico":
                return self._file(STATIC / "favicon.svg")
            if path.startswith("/static/"):
                target = (STATIC / path[len("/static/"):]).resolve()
                if target != STATIC.resolve() and STATIC.resolve() not in target.parents:
                    return self._error("not found", 404)
                return self._file(target)
            return self._error("not found", 404)
        except KeyError as error:
            return self._error(error.args[0], 404)
        except (ValueError, OSError, RuntimeError) as error:
            return self._error(str(error), 400)
        except Exception:
            traceback.print_exc()
            return self._error("internal server error", 500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/api/register":
                user, token = self.app.store.register(
                    str(body.get("username") or ""),
                    str(body.get("password") or ""),
                )
                stats = self.app.store.user_stats(user["id"])
                return self._json(dict(user=user, stats=stats), set_cookie=self._cookie_header(token))
            if path == "/api/login":
                user, token = self.app.store.login(
                    str(body.get("username") or ""),
                    str(body.get("password") or ""),
                )
                stats = self.app.store.user_stats(user["id"])
                return self._json(dict(user=user, stats=stats), set_cookie=self._cookie_header(token))
            if path == "/api/logout":
                self.app.store.logout(self._session_token())
                return self._json(dict(ok=True), set_cookie=self._cookie_header(None))
            if path == "/api/new":
                user = self._current_user()
                session = self.app.new(body, user=user)
                session.tick()
                return self._json(session.snapshot())
            if path == "/api/next-leg":
                user = self._current_user()
                session = self.app.next_leg(body, user=user)
                session.tick()
                return self._json(session.snapshot())
            if path == "/api/resign":
                session = self.app.get(str(body.get("game", "")), user=self._current_user())
                return self._json(session.resign())
            if path == "/api/action":
                session = self.app.get(str(body.get("game", "")), user=self._current_user())
                rev = body.get("revision")
                exp_type = body.get("expectedType")
                return self._json(session.act(
                    int(body["index"]),
                    revision=(int(rev) if rev is not None else None),
                    expected_type=(str(exp_type) if exp_type is not None else None),
                ))
            if path == "/api/discard":
                session = self.app.get(str(body.get("game", "")), user=self._current_user())
                resources = body.get("resources") or []
                if not isinstance(resources, list) or not all(isinstance(r, str) for r in resources):
                    raise ValueError("resources must be a list of resource names")
                rev = body.get("revision")
                return self._json(session.discard(
                    resources,
                    revision=(int(rev) if rev is not None else None),
                ))
            if path == "/api/close":
                try:
                    session = self.app.get(str(body.get("game", "")))
                    session.close()
                except KeyError:
                    pass
                return self._json(dict(ok=True))
            return self._error("not found", 404)
        except KeyError as error:
            return self._error(error.args[0], 404)
        except (ValueError, OSError, RuntimeError) as error:
            return self._error(str(error), 400)
        except Exception as error:
            traceback.print_exc()
            return self._error(f"{type(error).__name__}: {error}", 500)

    def _file(self, path: Path) -> None:
        if not path.is_file():
            return self._error("not found", 404)
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix in (".js", ".css"):
            kind += "; charset=utf-8"
        return self._send(path.read_bytes(), kind)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, app: AppState):
        super().__init__(address, Handler)
        self.app = app


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8778)
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite file for accounts and match history")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"), help="inference device for the bot")
    parser.add_argument("--admin-key", default=os.environ.get("CLAIRO_ADMIN_KEY", ""), help="secret key for private /scores dashboard")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args(argv)

    default_device = detect_default_device() if args.device == "auto" else args.device
    app = AppState(db_path=args.db, default_device=default_device, admin_key=args.admin_key)
    server = Server((args.host, args.port), app)
    url = f"http://{args.host}:{args.port}/"
    print(f"catanbot web at {url}", flush=True)
    print(f"default player: {PRESETS[0]['name']}", flush=True)
    print(f"default device: {default_device}", flush=True)
    print(f"history db: {args.db}", flush=True)
    if args.open:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        app.close()
        server.server_close()


if __name__ == "__main__":
    main()
