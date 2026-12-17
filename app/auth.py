"""Logins, teams and private models. Off by default (AUTH=on in .env turns it on).

Every run and document has an owner, a team and a visibility:
  org      everyone in the organization sees it (default)
  team     only the owner's team
  private  only the owner
Visibility is enforced in one place: the ledger only returns what the current user may see, so every
feature (check, ask, graph, learned, experts) respects it automatically. In Hindsight, each memory is
tagged with its visibility and recall/reflect are filtered by the user's allowed tags.
"""
from __future__ import annotations

import contextvars
import hashlib
import hmac
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from . import config

_current: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar("runmemory_user", default=None)
SESSION_DAYS = 14
VISIBILITIES = ("org", "team", "private")


def enabled() -> bool:
    return config.get("AUTH").lower() in ("1", "on", "true", "yes")


def default_visibility() -> str:
    v = config.get("DEFAULT_VISIBILITY", "org").lower()
    return v if v in VISIBILITIES else "org"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(config.db_path()))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, team TEXT, role TEXT, salt TEXT, pw TEXT, created_at TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, username TEXT, kind TEXT, expires_at TEXT)")
    return conn


def _hash_pw(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------------------------------- users
def register(username: str, password: str, team: str) -> Dict[str, Any]:
    username, team = username.strip(), (team or "").strip() or "default"
    if not username or len(password) < 8:
        raise ValueError("Pick a user name and a password of at least 8 characters")
    with _conn() as conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise ValueError("That user name is taken")
        first = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        salt = secrets.token_hex(16)
        conn.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)",
                     (username, team, "admin" if first else "member", salt, _hash_pw(password, salt), _now().isoformat()))
    return {"username": username, "team": team, "role": "admin" if first else "member"}


def check_password(username: str, password: str) -> Optional[Dict[str, Any]]:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if not row or not hmac.compare_digest(row["pw"], _hash_pw(password, row["salt"])):
        return None
    return {"username": row["username"], "team": row["team"], "role": row["role"]}


def new_session(username: str, kind: str = "session", days: int = SESSION_DAYS) -> str:
    token = ("rmk_" if kind == "api" else "") + secrets.token_urlsafe(32)
    with _conn() as conn:
        conn.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                     (_token_hash(token), username, kind, (_now() + timedelta(days=days)).isoformat()))
    return token


def user_for_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    with _conn() as conn:
        row = conn.execute("SELECT s.expires_at, u.username, u.team, u.role FROM sessions s JOIN users u ON u.username = s.username "
                           "WHERE s.token_hash = ?", (_token_hash(token),)).fetchone()
    if not row or datetime.fromisoformat(row["expires_at"]) < _now():
        return None
    return {"username": row["username"], "team": row["team"], "role": row["role"]}


def end_session(token: str) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def list_users() -> List[Dict[str, Any]]:
    with _conn() as conn:
        return [dict(username=r["username"], team=r["team"], role=r["role"])
                for r in conn.execute("SELECT username, team, role FROM users ORDER BY username")]


# ------------------------------------------------------------------------------------------- current user
def set_current(user: Optional[Dict[str, Any]]) -> contextvars.Token:
    return _current.set(user)


def reset_current(tok: contextvars.Token) -> None:
    _current.reset(tok)


def current() -> Optional[Dict[str, Any]]:
    return _current.get()


def can_see(item: Dict[str, Any], user: Optional[Dict[str, Any]] = None) -> bool:
    """The single visibility rule. With auth off everything is visible."""
    if not enabled():
        return True
    user = user if user is not None else current()
    if user is None:
        return True  # internal jobs (seeding, background work) run without a user
    vis = item.get("visibility") or "org"
    if vis == "org" or user.get("role") == "admin":
        return True
    if vis == "team":
        return (item.get("team") or "") == user.get("team")
    return (item.get("owner") or "") == user.get("username")


def stamp(item: Dict[str, Any]) -> Dict[str, Any]:
    """Fill owner/team/visibility on a new item from the current user."""
    user = current()
    if user:
        item.setdefault("owner", user["username"])
        item.setdefault("team", user["team"])
    if item.get("visibility") not in VISIBILITIES:
        item["visibility"] = default_visibility()
    return item


def memory_tags(item: Dict[str, Any]) -> List[str]:
    vis = item.get("visibility") or "org"
    if vis == "team":
        return [f"team:{item.get('team') or 'default'}"]
    if vis == "private":
        return [f"owner:{item.get('owner') or 'unknown'}"]
    return ["vis:org"]


def allowed_tags() -> Optional[List[str]]:
    """Tags the current user may read in Hindsight, or None for no filtering."""
    user = current()
    if not enabled() or user is None or user.get("role") == "admin":
        return None
    return ["vis:org", f"team:{user['team']}", f"owner:{user['username']}"]
