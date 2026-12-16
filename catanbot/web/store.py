"""SQLite persistence for local user accounts, paired matches, and W-L history."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{2,32}$")
SESSION_TTL_SECONDS = 30 * 24 * 3600
EARLY_RESIGN_MAX_TURNS = 8
EARLY_RESIGN_MAX_VP = 7
DEFAULT_CHECKPOINT_STEM = "ema_12000"

# Active playable versions shown in order even before games are recorded on them.
DEFAULT_VERSIONS: tuple[tuple[str, str, str], ...] = (
    ("immunity", "Immunity", "Immunity"),
    ("v53", "Clairo (Full Plan + Reply)", "Clairo Full"),
    ("v53_fast", "Clairo Fast (Plan + Reply)", "Clairo Fast"),
    ("bare", "Clairo Instant (No Search)", "Clairo Instant"),
)


def classify_bot_version(
    search: str | None,
    opening: str | None = None,
    checkpoint: str | None = None,
) -> tuple[str, str, str]:
    """Map a game's (search, opening, checkpoint) to a stable (version_id, name, short_label)."""
    raw = (search or "").strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    head = parts[0].lower() if parts and "=" not in parts[0] else ""
    kv: dict[str, str] = {}
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k.strip().lower()] = v.strip()

    if raw == "immunity":
        return "immunity", "Immunity", "Immunity"
    if head in ("none", "bare", "off", "instant"):
        vid, name, short = "bare", "Clairo Instant (No Search)", "Clairo Instant"
    elif head == "v53" or (head == "pig" and kv.get("ply2_keep_all") == "1" and int(kv.get("samples") or 64) >= 64):
        vid, name, short = "v53", "Clairo (Full Plan + Reply)", "Clairo Full"
    elif head == "v53_fast" or (head == "pig" and kv.get("ply2_keep_all") == "1"):
        vid, name, short = "v53_fast", "Clairo Fast (Plan + Reply)", "Clairo Fast"
    else:
        slug = re.sub(r"[^a-z0-9_]+", "_", (head or raw or "custom").lower()).strip("_")[:32] or "custom"
        label = head or (raw[:28] if raw else "Custom")
        vid, name, short = slug, label, label

    ckpt_stem = Path(checkpoint).stem if checkpoint else ""
    if ckpt_stem and ckpt_stem not in (DEFAULT_CHECKPOINT_STEM, "unused"):
        safe_ckpt = re.sub(r"[^a-z0-9_]+", "_", ckpt_stem.lower()).strip("_")[:24]
        vid = f"{vid}__{safe_ckpt}"
        name = f"{name} · {ckpt_stem}"
        short = f"{short} · {ckpt_stem}"
    return vid, name, short


def is_early_resign(resigned: bool | int, turns: int, human_vp: int, bot_vp: int) -> bool:
    """True when a player resigned/abandoned very early before the game was really underway."""
    return (
        bool(resigned)
        and int(turns) <= EARLY_RESIGN_MAX_TURNS
        and int(human_vp) <= EARLY_RESIGN_MAX_VP
        and int(bot_vp) <= EARLY_RESIGN_MAX_VP
    )
PBKDF2_ITERATIONS = 200_000


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return salt.hex(), digest.hex()


def _verify_password(password: str, salt_hex: str, expected_hex: str) -> bool:
    _, digest_hex = _hash_password(password, salt_hex)
    return hmac.compare_digest(digest_hex, expected_hex)


def _validate_credentials(username: str, password: str, *, require_policy: bool = True) -> tuple[str, str]:
    clean_user = (username or "").strip()
    clean_pass = password or ""
    if not clean_user:
        raise ValueError("Username is required")
    if require_policy and not USERNAME_RE.match(clean_user):
        raise ValueError("Username must be 2–32 characters (letters, numbers, _, ., -)")
    if not clean_pass:
        raise ValueError("Password is required")
    if require_policy and len(clean_pass) < 4:
        raise ValueError("Password must be at least 4 characters")
    if len(clean_pass) > 256:
        raise ValueError("Password is too long")
    return clean_user, clean_pass


class WebStore:
    """Thread-safe SQLite store for users, sessions, paired matches, and games."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                pw_salt TEXT NOT NULL,
                pw_hash TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS matches (
                id TEXT PRIMARY KEY,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                seed INTEGER NOT NULL,
                checkpoint TEXT NOT NULL,
                search TEXT NOT NULL,
                opening TEXT,
                paired INTEGER NOT NULL DEFAULT 1,
                leg1_game_id TEXT,
                leg1_human_won INTEGER,
                leg1_human_vp INTEGER,
                leg1_bot_vp INTEGER,
                leg2_game_id TEXT,
                leg2_human_won INTEGER,
                leg2_human_vp INTEGER,
                leg2_bot_vp INTEGER,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS games (
                id TEXT PRIMARY KEY,
                match_id TEXT REFERENCES matches(id) ON DELETE SET NULL,
                leg INTEGER NOT NULL DEFAULT 1,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                seed INTEGER NOT NULL,
                human_seat INTEGER NOT NULL,
                human_won INTEGER NOT NULL,
                resigned INTEGER NOT NULL DEFAULT 0,
                human_vp INTEGER NOT NULL,
                bot_vp INTEGER NOT NULL,
                turns INTEGER NOT NULL,
                checkpoint TEXT NOT NULL,
                search TEXT NOT NULL,
                opening TEXT,
                finished_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_games_user_time ON games(user_id, finished_at DESC);
            CREATE INDEX IF NOT EXISTS idx_matches_user_time ON matches(user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS active_games (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                game_id TEXT NOT NULL,
                match_id TEXT,
                leg INTEGER NOT NULL DEFAULT 1,
                paired INTEGER NOT NULL DEFAULT 1,
                seed INTEGER NOT NULL,
                human_seat INTEGER NOT NULL DEFAULT 0,
                checkpoint TEXT NOT NULL,
                opener TEXT,
                search TEXT NOT NULL,
                opening TEXT,
                device TEXT NOT NULL DEFAULT 'cpu',
                action_indices TEXT NOT NULL DEFAULT '[]',
                events TEXT NOT NULL DEFAULT '[]',
                resigned INTEGER NOT NULL DEFAULT 0,
                over INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------ auth

    def register(self, username: str, password: str) -> tuple[dict[str, Any], str]:
        clean_user, clean_pass = _validate_credentials(username, password, require_policy=True)
        salt_hex, hash_hex = _hash_password(clean_pass)
        now = time.time()
        with self._lock:
            try:
                cur = self._conn.execute(
                    "INSERT INTO users (username, pw_salt, pw_hash, created_at) VALUES (?, ?, ?, ?)",
                    (clean_user, salt_hex, hash_hex, now),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError("That username is already taken") from error
            user_id = int(cur.lastrowid)
            token = self._create_session_unlocked(user_id, now)
            self._conn.commit()
            return {"id": user_id, "username": clean_user, "createdAt": now}, token

    def login(self, username: str, password: str) -> tuple[dict[str, Any], str]:
        clean_user, clean_pass = _validate_credentials(username, password, require_policy=False)
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT id, username, pw_salt, pw_hash, created_at FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None or not _verify_password(clean_pass, row["pw_salt"], row["pw_hash"]):
                raise ValueError("Invalid username or password")
            token = self._create_session_unlocked(int(row["id"]), now)
            self._conn.commit()
            return {
                "id": int(row["id"]),
                "username": str(row["username"]),
                "createdAt": float(row["created_at"]),
            }, token

    def _create_session_unlocked(self, user_id: int, now: float) -> str:
        self._conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        token = secrets.token_urlsafe(32)
        self._conn.execute(
            "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token, user_id, now, now + SESSION_TTL_SECONDS),
        )
        return token

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            self._conn.commit()

    def user_for_token(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT u.id, u.username, u.created_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) < now:
                self._conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                self._conn.commit()
                return None
            return {
                "id": int(row["id"]),
                "username": str(row["username"]),
                "createdAt": float(row["created_at"]),
            }

    # ------------------------------------------------------------------ matches / games

    def create_match(
        self,
        *,
        user_id: int | None,
        seed: int,
        checkpoint: str,
        search: str,
        opening: str | None,
        paired: bool,
    ) -> str:
        match_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO matches (id, user_id, seed, checkpoint, search, opening, paired, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (match_id, user_id, int(seed), checkpoint, search, opening, 1 if paired else 0, now, now),
            )
            self._conn.commit()
        return match_id

    def get_match(self, match_id: str | None) -> dict[str, Any] | None:
        if not match_id:
            return None
        with self._lock:
            row = self._conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
            if row is None:
                return None
            leg1_row = None
            if row["leg1_game_id"]:
                leg1_row = self._conn.execute(
                    "SELECT human_seat, resigned FROM games WHERE id = ?",
                    (row["leg1_game_id"],),
                ).fetchone()
            return self._format_match(row, leg1_row=leg1_row)

    def get_match_id_for_game(self, game_id: str | None) -> str | None:
        if not game_id:
            return None
        with self._lock:
            row = self._conn.execute("SELECT match_id FROM games WHERE id = ?", (game_id,)).fetchone()
            if row is not None and row["match_id"]:
                return str(row["match_id"])
            row = self._conn.execute("SELECT match_id FROM active_games WHERE game_id = ?", (game_id,)).fetchone()
            if row is not None and row["match_id"]:
                return str(row["match_id"])
        return None

    def get_pending_paired_match(self, user_id: int | None) -> dict[str, Any] | None:
        """Most recent paired match for user where Game 1 finished and Game 2 is still waiting."""
        if user_id is None:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM matches
                WHERE user_id = ? AND paired = 1
                  AND leg1_human_won IS NOT NULL
                  AND leg2_human_won IS NULL
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (int(user_id),),
            ).fetchone()
            if row is None:
                return None
            leg1_row = None
            if row["leg1_game_id"]:
                leg1_row = self._conn.execute(
                    "SELECT human_seat, resigned FROM games WHERE id = ?",
                    (row["leg1_game_id"],),
                ).fetchone()
            return self._format_match(row, leg1_row=leg1_row)

    def record_game_result(
        self,
        *,
        game_id: str,
        match_id: str | None,
        leg: int,
        user_id: int | None,
        seed: int,
        human_seat: int,
        human_won: bool,
        resigned: bool,
        human_vp: int,
        bot_vp: int,
        turns: int,
        checkpoint: str,
        search: str,
        opening: str | None,
    ) -> dict[str, Any] | None:
        now = time.time()
        won_int = 1 if human_won else 0
        resigned_int = 1 if resigned else 0
        with self._lock:
            existing = self._conn.execute("SELECT id FROM games WHERE id = ?", (game_id,)).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO games (
                        id, match_id, leg, user_id, seed, human_seat, human_won, resigned,
                        human_vp, bot_vp, turns, checkpoint, search, opening, finished_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        game_id,
                        match_id,
                        int(leg),
                        user_id,
                        int(seed),
                        int(human_seat),
                        won_int,
                        resigned_int,
                        int(human_vp),
                        int(bot_vp),
                        int(turns),
                        checkpoint,
                        search,
                        opening,
                        now,
                    ),
                )
                if match_id:
                    if leg == 1:
                        self._conn.execute(
                            """
                            UPDATE matches
                            SET leg1_game_id = ?, leg1_human_won = ?, leg1_human_vp = ?, leg1_bot_vp = ?,
                                user_id = COALESCE(user_id, ?), updated_at = ?
                            WHERE id = ?
                            """,
                            (game_id, won_int, int(human_vp), int(bot_vp), user_id, now, match_id),
                        )
                    elif leg == 2:
                        self._conn.execute(
                            """
                            UPDATE matches
                            SET leg2_game_id = ?, leg2_human_won = ?, leg2_human_vp = ?, leg2_bot_vp = ?,
                                user_id = COALESCE(user_id, ?), updated_at = ?
                            WHERE id = ?
                            """,
                            (game_id, won_int, int(human_vp), int(bot_vp), user_id, now, match_id),
                        )
                self._conn.commit()
            if not match_id:
                return None
            row = self._conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
            return self._format_match(row) if row is not None else None

    # ------------------------------------------------------------------ active game snapshots

    def save_active_game(
        self,
        *,
        user_id: int | None,
        game_id: str,
        match_id: str | None,
        leg: int,
        paired: bool,
        seed: int,
        human_seat: int,
        checkpoint: str,
        opener: str | None,
        search: str,
        opening: str | None,
        device: str,
        action_indices: list[int],
        events: list[dict[str, Any]],
        resigned: bool,
        over: bool,
    ) -> None:
        if user_id is None:
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO active_games (
                    user_id, game_id, match_id, leg, paired, seed, human_seat,
                    checkpoint, opener, search, opening, device,
                    action_indices, events, resigned, over, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    game_id = excluded.game_id,
                    match_id = excluded.match_id,
                    leg = excluded.leg,
                    paired = excluded.paired,
                    seed = excluded.seed,
                    human_seat = excluded.human_seat,
                    checkpoint = excluded.checkpoint,
                    opener = excluded.opener,
                    search = excluded.search,
                    opening = excluded.opening,
                    device = excluded.device,
                    action_indices = excluded.action_indices,
                    events = excluded.events,
                    resigned = excluded.resigned,
                    over = excluded.over,
                    updated_at = excluded.updated_at
                """,
                (
                    int(user_id),
                    game_id,
                    match_id,
                    int(leg),
                    1 if paired else 0,
                    int(seed),
                    int(human_seat),
                    checkpoint,
                    opener,
                    search,
                    opening,
                    device,
                    json.dumps(action_indices, separators=(",", ":")),
                    json.dumps(events[-120:], separators=(",", ":")),
                    1 if resigned else 0,
                    1 if over else 0,
                    now,
                ),
            )
            self._conn.commit()

    def get_active_game(self, user_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM active_games WHERE user_id = ?",
                (int(user_id),),
            ).fetchone()
        if row is None:
            return None
        return {
            "userId": int(row["user_id"]),
            "gameId": str(row["game_id"]),
            "matchId": row["match_id"],
            "leg": int(row["leg"]),
            "paired": bool(row["paired"]),
            "seed": int(row["seed"]),
            "humanSeat": int(row["human_seat"]),
            "checkpoint": str(row["checkpoint"]),
            "opener": row["opener"],
            "search": str(row["search"]),
            "opening": row["opening"],
            "device": str(row["device"]),
            "actionIndices": json.loads(row["action_indices"] or "[]"),
            "events": json.loads(row["events"] or "[]"),
            "resigned": bool(row["resigned"]),
            "over": bool(row["over"]),
            "updatedAt": float(row["updated_at"]),
        }

    def clear_active_game(self, user_id: int | None) -> None:
        if user_id is None:
            return
        with self._lock:
            self._conn.execute("DELETE FROM active_games WHERE user_id = ?", (int(user_id),))
            self._conn.commit()

    def _format_match(self, row: sqlite3.Row, *, leg1_row: sqlite3.Row | None = None) -> dict[str, Any]:
        paired = bool(row["paired"])
        l1 = None if row["leg1_human_won"] is None else bool(row["leg1_human_won"])
        l2 = None if row["leg2_human_won"] is None else bool(row["leg2_human_won"])
        leg1_seat = int(leg1_row["human_seat"]) if leg1_row is not None else 0
        leg1_resigned = bool(leg1_row["resigned"]) if leg1_row is not None else False
        human_wins = (1 if l1 is True else 0) + (1 if l2 is True else 0)
        bot_wins = (1 if l1 is False else 0) + (1 if l2 is False else 0)
        complete = (l1 is not None and l2 is not None) if paired else (l1 is not None)
        outcome = None
        if complete:
            if human_wins > bot_wins:
                outcome = "win"
            elif human_wins < bot_wins:
                outcome = "loss"
            else:
                outcome = "tie"
        return {
            "id": str(row["id"]),
            "userId": None if row["user_id"] is None else int(row["user_id"]),
            "seed": int(row["seed"]),
            "checkpoint": str(row["checkpoint"]),
            "checkpointName": Path(str(row["checkpoint"])).name,
            "search": str(row["search"]),
            "opening": row["opening"],
            "paired": paired,
            "totalLegs": 2 if paired else 1,
            "leg1": None if l1 is None else {
                "gameId": row["leg1_game_id"],
                "humanSeat": leg1_seat,
                "humanWon": l1,
                "resigned": leg1_resigned,
                "humanVp": int(row["leg1_human_vp"]),
                "botVp": int(row["leg1_bot_vp"]),
            },
            "leg2": None if l2 is None else {
                "gameId": row["leg2_game_id"],
                "humanSeat": 1 - leg1_seat,
                "humanWon": l2,
                "humanVp": int(row["leg2_human_vp"]),
                "botVp": int(row["leg2_bot_vp"]),
            },
            "humanWins": human_wins,
            "botWins": bot_wins,
            "complete": complete,
            "outcome": outcome,
            "createdAt": float(row["created_at"]),
            "updatedAt": float(row["updated_at"]),
        }

    # ------------------------------------------------------------------ stats

    def user_stats(self, user_id: int) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(CASE WHEN human_won = 1 THEN 1 ELSE 0 END), 0) AS wins,
                    COALESCE(SUM(CASE WHEN human_won = 0 THEN 1 ELSE 0 END), 0) AS losses,
                    COALESCE(SUM(CASE WHEN human_seat = 0 AND human_won = 1 THEN 1 ELSE 0 END), 0) AS s0_wins,
                    COALESCE(SUM(CASE WHEN human_seat = 0 AND human_won = 0 THEN 1 ELSE 0 END), 0) AS s0_losses,
                    COALESCE(SUM(CASE WHEN human_seat = 1 AND human_won = 1 THEN 1 ELSE 0 END), 0) AS s1_wins,
                    COALESCE(SUM(CASE WHEN human_seat = 1 AND human_won = 0 THEN 1 ELSE 0 END), 0) AS s1_losses
                FROM games
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

            match_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(CASE WHEN leg1_human_won = 1 AND leg2_human_won = 1 THEN 1 ELSE 0 END), 0) AS wins,
                    COALESCE(SUM(CASE WHEN leg1_human_won != leg2_human_won THEN 1 ELSE 0 END), 0) AS ties,
                    COALESCE(SUM(CASE WHEN leg1_human_won = 0 AND leg2_human_won = 0 THEN 1 ELSE 0 END), 0) AS losses
                FROM matches
                WHERE user_id = ? AND paired = 1 AND leg1_human_won IS NOT NULL AND leg2_human_won IS NOT NULL
                """,
                (user_id,),
            ).fetchone()

            recent_match_rows = self._conn.execute(
                """
                SELECT * FROM matches
                WHERE user_id = ? AND (leg1_human_won IS NOT NULL OR leg2_human_won IS NOT NULL)
                ORDER BY updated_at DESC
                LIMIT 20
                """,
                (user_id,),
            ).fetchall()

            recent_game_rows = self._conn.execute(
                """
                SELECT * FROM games
                WHERE user_id = ?
                ORDER BY finished_at DESC
                LIMIT 25
                """,
                (user_id,),
            ).fetchall()

        total = int(row["total"])
        wins = int(row["wins"])
        losses = int(row["losses"])
        s0_w, s0_l = int(row["s0_wins"]), int(row["s0_losses"])
        s1_w, s1_l = int(row["s1_wins"]), int(row["s1_losses"])
        pending_match = self.get_pending_paired_match(user_id)
        return {
            "games": {
                "wins": wins,
                "losses": losses,
                "total": total,
                "winRate": round(wins / total, 4) if total else None,
            },
            "seat0": {"wins": s0_w, "losses": s0_l, "total": s0_w + s0_l},
            "seat1": {"wins": s1_w, "losses": s1_l, "total": s1_w + s1_l},
            "matches": {
                "wins": int(match_row["wins"]),
                "ties": int(match_row["ties"]),
                "losses": int(match_row["losses"]),
                "total": int(match_row["total"]),
            },
            "pendingMatch": pending_match,
            "recentMatches": [self._format_match(r) for r in recent_match_rows],
            "recentGames": [
                {
                    "id": str(r["id"]),
                    "matchId": r["match_id"],
                    "leg": int(r["leg"]),
                    "seed": int(r["seed"]),
                    "humanSeat": int(r["human_seat"]),
                    "humanWon": bool(r["human_won"]),
                    "resigned": bool(r["resigned"]),
                    "humanVp": int(r["human_vp"]),
                    "botVp": int(r["bot_vp"]),
                    "turns": int(r["turns"]),
                    "checkpointName": Path(str(r["checkpoint"])).name,
                    "versionShort": classify_bot_version(r["search"], r["opening"], r["checkpoint"])[2],
                    "finishedAt": float(r["finished_at"]),
                }
                for r in recent_game_rows
            ],
        }

    def leaderboard(self, *, version: str | None = None, recent_limit: int = 50) -> dict[str, Any]:
        """Aggregate bots vs all players (signed-in accounts + guests), keeping a separate
        leaderboard per bot version while excluding early resigns from rankings."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    g.id, g.user_id, g.seed, g.human_seat, g.human_won, g.resigned,
                    g.human_vp, g.bot_vp, g.turns, g.checkpoint, g.search, g.opening,
                    g.finished_at,
                    COALESCE(u.username, 'Guest') AS username
                FROM games g
                LEFT JOIN users u ON u.id = g.user_id
                ORDER BY g.finished_at DESC
                """
            ).fetchall()
            registered_count = int(self._conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

        version_meta: dict[str, tuple[str, str]] = {
            vid: (name, short) for vid, name, short in DEFAULT_VERSIONS
        }
        version_order: list[str] = [vid for vid, _, _ in DEFAULT_VERSIONS]
        grouped_rows: dict[str, list[tuple[sqlite3.Row, str, str, str]]] = {
            vid: [] for vid in version_order
        }
        all_tagged: list[tuple[sqlite3.Row, str, str, str]] = []

        for r in rows:
            vid, vname, vshort = classify_bot_version(r["search"], r["opening"], r["checkpoint"])
            if vid not in version_meta:
                version_meta[vid] = (vname, vshort)
                version_order.append(vid)
                grouped_rows[vid] = []
            item = (r, vid, vname, vshort)
            grouped_rows[vid].append(item)
            all_tagged.append(item)

        early_rule = {
            "maxTurns": EARLY_RESIGN_MAX_TURNS,
            "maxVp": EARLY_RESIGN_MAX_VP,
        }

        def _build_board(items: list[tuple[sqlite3.Row, str, str, str]]) -> dict[str, Any]:
            total = 0
            h_wins = 0
            b_wins = 0
            early_total = 0
            by_player: dict[int, dict[str, Any]] = {}
            recent_games: list[dict[str, Any]] = []
            early_games: list[dict[str, Any]] = []

            for r, vid, _vname, vshort in items:
                early = is_early_resign(r["resigned"], r["turns"], r["human_vp"], r["bot_vp"])
                uid = int(r["user_id"]) if r["user_id"] is not None else -1
                st = by_player.get(uid)
                if st is None:
                    st = {
                        "username": str(r["username"]),
                        "isGuest": r["user_id"] is None,
                        "games": 0,
                        "humanWins": 0,
                        "botWins": 0,
                        "humanVpSum": 0,
                        "botVpSum": 0,
                        "earlyResigns": 0,
                        "lastPlayed": 0.0,
                    }
                    by_player[uid] = st

                g_obj = {
                    "id": str(r["id"]),
                    "username": str(r["username"]),
                    "seed": int(r["seed"]),
                    "humanSeat": int(r["human_seat"]),
                    "humanWon": bool(r["human_won"]),
                    "resigned": bool(r["resigned"]),
                    "humanVp": int(r["human_vp"]),
                    "botVp": int(r["bot_vp"]),
                    "turns": int(r["turns"]),
                    "versionId": vid,
                    "versionShort": vshort,
                    "finishedAt": float(r["finished_at"]),
                }

                if early:
                    early_total += 1
                    st["earlyResigns"] += 1
                    if len(early_games) < recent_limit:
                        early_games.append(g_obj)
                else:
                    total += 1
                    won = bool(r["human_won"])
                    if won:
                        h_wins += 1
                        st["humanWins"] += 1
                    else:
                        b_wins += 1
                        st["botWins"] += 1
                    st["games"] += 1
                    st["humanVpSum"] += int(r["human_vp"])
                    st["botVpSum"] += int(r["bot_vp"])
                    ts = float(r["finished_at"])
                    if ts > st["lastPlayed"]:
                        st["lastPlayed"] = ts
                    if len(recent_games) < recent_limit:
                        recent_games.append(g_obj)

            players = []
            for st in by_player.values():
                g_cnt = st["games"]
                if g_cnt <= 0:
                    continue
                hw = st["humanWins"]
                bw = st["botWins"]
                players.append({
                    "username": st["username"],
                    "isGuest": st["isGuest"],
                    "games": g_cnt,
                    "humanWins": hw,
                    "botWins": bw,
                    "humanWinRate": round(hw / g_cnt, 4),
                    "avgHumanVp": round(st["humanVpSum"] / g_cnt, 1),
                    "avgBotVp": round(st["botVpSum"] / g_cnt, 1),
                    "earlyResigns": st["earlyResigns"],
                    "lastPlayed": st["lastPlayed"],
                })
            players.sort(key=lambda p: (-p["games"], -p["humanWins"], -p["lastPlayed"]))

            return {
                "overall": {
                    "games": total,
                    "humanWins": h_wins,
                    "botWins": b_wins,
                    "botWinRate": round(b_wins / total, 4) if total else None,
                    "registeredUsers": registered_count,
                    "earlyResigns": early_total,
                    "earlyResignRule": early_rule,
                },
                "players": players,
                "recentGames": recent_games,
                "earlyResigns": early_games,
            }

        all_board = _build_board(all_tagged)
        by_version: dict[str, dict[str, Any]] = {}
        versions_summary: list[dict[str, Any]] = []
        for vid in version_order:
            board = _build_board(grouped_rows[vid])
            vname, vshort = version_meta[vid]
            ov = board["overall"]
            by_version[vid] = {
                "id": vid,
                "name": vname,
                "short": vshort,
                **board,
            }
            versions_summary.append({
                "id": vid,
                "name": vname,
                "short": vshort,
                "games": ov["games"],
                "humanWins": ov["humanWins"],
                "botWins": ov["botWins"],
                "botWinRate": ov["botWinRate"],
                "earlyResigns": ov["earlyResigns"],
            })

        selected_version = (version or "").strip() or "all"
        if selected_version != "all" and selected_version in by_version:
            active_board = by_version[selected_version]
        else:
            selected_version = "all"
            active_board = all_board

        return {
            "version": selected_version,
            "overall": active_board["overall"],
            "players": active_board["players"],
            "recentGames": active_board["recentGames"],
            "earlyResigns": active_board["earlyResigns"],
            "versions": versions_summary,
            "byVersion": {
                "all": {
                    "id": "all",
                    "name": "All Versions",
                    "short": "All Versions",
                    **all_board,
                },
                **by_version,
            },
        }
