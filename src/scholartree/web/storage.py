"""SQLite persistence for the local web application."""

import json
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import scrypt
from hmac import compare_digest
from pathlib import Path
from typing import Any


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _derive(password: str, salt: bytes) -> bytes:
    return scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)


def _password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}:{_derive(password, salt).hex()}"


@dataclass(frozen=True)
class APIConfig:
    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    disable_thinking: bool = True


@dataclass(frozen=True, kw_only=True)
class ModelProfile(APIConfig):
    profile_id: str
    name: str
    is_active: bool


class Storage:
    """Open a separate connection per transaction so request threads can share the store."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL, password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS api_settings (
                    owner_key TEXT PRIMARY KEY, provider TEXT NOT NULL, api_key TEXT NOT NULL,
                    base_url TEXT NOT NULL, model TEXT NOT NULL, updated_at TEXT NOT NULL,
                    disable_thinking INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS model_profiles (
                    profile_id TEXT PRIMARY KEY, owner_key TEXT NOT NULL, name TEXT NOT NULL,
                    provider TEXT NOT NULL, api_key TEXT NOT NULL, base_url TEXT NOT NULL,
                    model TEXT NOT NULL, disable_thinking INTEGER NOT NULL DEFAULT 1,
                    is_active INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS profiles_owner ON model_profiles (owner_key);
                CREATE UNIQUE INDEX IF NOT EXISTS profiles_active_owner
                    ON model_profiles (owner_key) WHERE is_active = 1;
                CREATE TABLE IF NOT EXISTS research_runs (
                    run_id TEXT PRIMARY KEY, owner_key TEXT NOT NULL, topic TEXT NOT NULL,
                    language TEXT NOT NULL, mode TEXT NOT NULL, compare_flat INTEGER NOT NULL,
                    payload_json TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS runs_owner_date
                    ON research_runs (owner_key, created_at DESC);
                """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(api_settings)")}
            if "disable_thinking" not in columns:
                db.execute(
                    "ALTER TABLE api_settings ADD COLUMN disable_thinking "
                    "INTEGER NOT NULL DEFAULT 1"
                )
            db.execute("""
                INSERT INTO model_profiles
                    (profile_id, owner_key, name, provider, api_key, base_url, model,
                     disable_thinking, is_active, updated_at)
                SELECT lower(hex(randomblob(16))), owner_key, model, provider, api_key,
                       base_url, model, disable_thinking, 1, updated_at
                FROM api_settings AS legacy
                WHERE NOT EXISTS (
                    SELECT 1 FROM model_profiles WHERE owner_key = legacy.owner_key
                )
                """)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("PRAGMA foreign_keys = ON")
                yield db
        finally:
            db.close()

    def register(
        self, username: str, password: str, display_name: str
    ) -> tuple[dict[str, Any], str] | None:
        password_hash = _password_hash(password)
        with self._connection() as db:
            user = db.execute(
                """INSERT INTO users (username, display_name, password_hash, created_at)
                   VALUES (?, ?, ?, ?) ON CONFLICT(username) DO NOTHING
                   RETURNING id, username, display_name""",
                (username, display_name, password_hash, timestamp()),
            ).fetchone()
            if user is None:
                return None
            return dict(user), self._new_session(db, user["id"])

    def login(self, username: str, password: str) -> tuple[dict[str, Any], str] | None:
        with self._connection() as db:
            row = db.execute(
                "SELECT id, username, display_name, password_hash FROM users WHERE username = ?",
                (username,),
            ).fetchone()
            salt, digest = row["password_hash"].split(":") if row else ("00" * 16, "00" * 32)
            matched = compare_digest(_derive(password, bytes.fromhex(salt)), bytes.fromhex(digest))
            if row is None or not matched:
                return None
            user = dict(row)
            del user["password_hash"]
            return user, self._new_session(db, row["id"])

    @staticmethod
    def _new_session(db: sqlite3.Connection, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        db.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user_id, timestamp()),
        )
        return token

    def session_user(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        with self._connection() as db:
            row = db.execute(
                """SELECT users.id, users.username, users.display_name
                   FROM users JOIN sessions ON sessions.user_id = users.id
                   WHERE sessions.token = ?""",
                (token,),
            ).fetchone()
            return dict(row) if row else None

    def logout(self, token: str) -> None:
        with self._connection() as db:
            db.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def get_api_settings(self, owner: str) -> APIConfig | None:
        with self._connection() as db:
            row = db.execute(
                """SELECT provider, base_url, model, api_key, disable_thinking
                   FROM api_settings WHERE owner_key = ?""",
                (owner,),
            ).fetchone()
            return (
                APIConfig(**{**row, "disable_thinking": bool(row["disable_thinking"])})
                if row
                else None
            )

    api_settings = get_api_settings

    @staticmethod
    def _profile(row: sqlite3.Row) -> ModelProfile:
        values = dict(row)
        del values["owner_key"], values["updated_at"]
        values["is_active"] = bool(values["is_active"])
        values["disable_thinking"] = bool(values["disable_thinking"])
        return ModelProfile(**values)

    def list_profiles(self, owner: str) -> list[ModelProfile]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT * FROM model_profiles WHERE owner_key = ?
                   ORDER BY is_active DESC, name COLLATE NOCASE, profile_id""",
                (owner,),
            )
            return [self._profile(row) for row in rows]

    def get_profile(self, owner: str, profile_id: str) -> ModelProfile | None:
        with self._connection() as db:
            row = self._profile_row(db, owner, profile_id)
            return self._profile(row) if row else None

    @staticmethod
    def _profile_row(db: sqlite3.Connection, owner: str, profile_id: str) -> sqlite3.Row | None:
        return db.execute(
            "SELECT * FROM model_profiles WHERE owner_key = ? AND profile_id = ?",
            (owner, profile_id),
        ).fetchone()

    @staticmethod
    def _active_row(db: sqlite3.Connection, owner: str) -> sqlite3.Row | None:
        return db.execute(
            "SELECT * FROM model_profiles WHERE owner_key = ? AND is_active = 1", (owner,)
        ).fetchone()

    @staticmethod
    def _activate(db: sqlite3.Connection, owner: str, profile_id: str) -> None:
        db.execute("UPDATE model_profiles SET is_active = 0 WHERE owner_key = ?", (owner,))
        db.execute(
            "UPDATE model_profiles SET is_active = 1 WHERE owner_key = ? AND profile_id = ?",
            (owner, profile_id),
        )
        db.execute(
            """INSERT INTO api_settings
                   (owner_key, provider, api_key, base_url, model, updated_at, disable_thinking)
               SELECT owner_key, provider, api_key, base_url, model, updated_at, disable_thinking
               FROM model_profiles WHERE owner_key = ? AND profile_id = ?
               ON CONFLICT(owner_key) DO UPDATE SET provider = excluded.provider,
                   api_key = excluded.api_key, base_url = excluded.base_url,
                   model = excluded.model, updated_at = excluded.updated_at,
                   disable_thinking = excluded.disable_thinking""",
            (owner, profile_id),
        )

    def _save_profile(
        self,
        db: sqlite3.Connection,
        owner: str,
        name: str,
        config: APIConfig,
        replacement: str | None,
        existing: sqlite3.Row | None,
        activate: bool,
    ) -> ModelProfile:
        profile_id = existing["profile_id"] if existing else secrets.token_hex(16)
        # NULL preserves the original key and an empty string explicitly clears it.
        api_key = (
            replacement if replacement is not None else existing["api_key"] if existing else ""
        )
        db.execute(
            """INSERT INTO model_profiles
                   (profile_id, owner_key, name, provider, api_key, base_url, model,
                    disable_thinking, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(profile_id) DO UPDATE SET name = excluded.name,
                   provider = excluded.provider, api_key = excluded.api_key,
                   base_url = excluded.base_url, model = excluded.model,
                   disable_thinking = excluded.disable_thinking,
                   updated_at = excluded.updated_at""",
            (
                profile_id,
                owner,
                name,
                config.provider,
                api_key,
                config.base_url,
                config.model,
                config.disable_thinking,
                timestamp(),
            ),
        )
        if activate or (existing and existing["is_active"]) or not self._active_row(db, owner):
            self._activate(db, owner, profile_id)
        row = self._profile_row(db, owner, profile_id)
        assert row is not None
        return self._profile(row)

    def save_profile(
        self,
        owner: str,
        name: str,
        config: APIConfig,
        replacement: str | None,
        *,
        profile_id: str | None = None,
        activate: bool = False,
    ) -> ModelProfile | None:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = self._profile_row(db, owner, profile_id) if profile_id else None
            if profile_id and existing is None:
                return None
            return self._save_profile(db, owner, name, config, replacement, existing, activate)

    def activate_profile(self, owner: str, profile_id: str) -> ModelProfile | None:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._profile_row(db, owner, profile_id)
            if row is None:
                return None
            self._activate(db, owner, profile_id)
            active = self._profile_row(db, owner, profile_id)
            assert active is not None
            return self._profile(active)

    def delete_profile(self, owner: str, profile_id: str) -> bool:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._profile_row(db, owner, profile_id)
            if row is None:
                return False
            db.execute(
                "DELETE FROM model_profiles WHERE owner_key = ? AND profile_id = ?",
                (owner, profile_id),
            )
            if row["is_active"]:
                successor = db.execute(
                    """SELECT profile_id FROM model_profiles WHERE owner_key = ?
                       ORDER BY updated_at DESC, rowid DESC LIMIT 1""",
                    (owner,),
                ).fetchone()
                if successor is None:
                    db.execute("DELETE FROM api_settings WHERE owner_key = ?", (owner,))
                else:
                    self._activate(db, owner, successor["profile_id"])
            return True

    def save_api_settings(
        self,
        owner: str,
        provider: str,
        base_url: str,
        model: str,
        replacement: str | None,
        disable_thinking: bool = True,
    ) -> APIConfig:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            active = self._active_row(db, owner)
            name = active["name"] if active and active["name"] != active["model"] else model
            config = APIConfig(provider, base_url, model, "", disable_thinking)
            profile = self._save_profile(db, owner, name, config, replacement, active, True)
            return APIConfig(provider, base_url, model, profile.api_key, disable_thinking)

    def save_run(self, owner: str, payload: dict[str, Any]) -> None:
        with self._connection() as db:
            db.execute(
                """INSERT OR REPLACE INTO research_runs
                   (run_id, owner_key, topic, language, mode, compare_flat,
                    payload_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    payload["run_id"],
                    owner,
                    payload["topic"],
                    payload["language"],
                    payload["mode"],
                    payload["flat"] is not None,
                    json.dumps(payload, ensure_ascii=False),
                    payload["created_at"],
                ),
            )

    def runs(self, owner: str) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT run_id, topic, language, mode, created_at,
                       json_extract(payload_json, '$.het.metrics.total_tokens') AS het_tokens,
                       json_extract(payload_json, '$.flat.metrics.total_tokens') AS flat_tokens,
                       (SELECT count(*) FROM json_each(payload_json, '$.het.tree.nodes'))
                           AS node_count,
                       json_array_length(payload_json, '$.het.citations') AS citation_count,
                       json_extract(payload_json, '$.token_reduction_pct') AS token_reduction_pct
                   FROM research_runs WHERE owner_key = ? ORDER BY created_at DESC, rowid DESC""",
                (owner,),
            )
            return [dict(row) for row in rows]

    def run(self, owner: str, run_id: str) -> dict[str, Any] | None:
        with self._connection() as db:
            row = db.execute(
                "SELECT payload_json FROM research_runs WHERE owner_key = ? AND run_id = ?",
                (owner, run_id),
            ).fetchone()
            return json.loads(row["payload_json"]) if row else None

    def delete_run(self, owner: str, run_id: str) -> bool:
        with self._connection() as db:
            result = db.execute(
                "DELETE FROM research_runs WHERE owner_key = ? AND run_id = ?", (owner, run_id)
            )
            return result.rowcount == 1
