# modules/agent_tokens.py
"""
Access tokens for local coding agents (Antigravity, Gemini CLI, Claude Code, ...).

A signed-in user creates a token, pastes it into the agent's config, and the
agent calls /api/agent/v1/* with "Authorization: Bearer aiva_...". Only a
SHA-256 hash is stored (agent_tokens.json, git-ignored); the token itself is
shown once at creation. Scopes: "read" (list + search) or "write" (also add notes).
"""

import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path

logger = logging.getLogger(__name__)

_FILE = Path(__file__).parent.parent / "agent_tokens.json"
_lock = threading.Lock()
PREFIX = "aiva_"
SCOPES = ("read", "write")
MAX_PER_USER = 10
RATE_PER_MINUTE = 60

_hits: dict = {}   # token id -> deque of request times
_hits_lock = threading.Lock()


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _load() -> dict:
    if not _FILE.exists():
        return {}
    try:
        return json.loads(_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        logger.error("Failed to read agent_tokens.json: %s", e)
        return {}


def _save(data: dict) -> None:
    tmp = _FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, _FILE)


def create(user_id: str, name: str, scope: str, email: str = ""):
    """Returns (token, None) or (None, error). The token is never retrievable again."""
    name = (name or "").strip()[:60] or "My agent"
    if scope not in SCOPES:
        return None, "Scope must be read or write."
    with _lock:
        data = _load()
        if sum(1 for r in data.values() if r["user_id"] == user_id) >= MAX_PER_USER:
            return None, f"You can have at most {MAX_PER_USER} tokens. Revoke one first."
        token = PREFIX + secrets.token_urlsafe(32)
        data[_hash(token)] = {
            "id": secrets.token_hex(4),
            "user_id": user_id,
            "email": email,
            "name": name,
            "scope": scope,
            "hint": token[-4:],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "last_used": "",
        }
        _save(data)
    return token, None


def list_for(user_id: str) -> list:
    return [
        {k: r[k] for k in ("id", "name", "scope", "hint", "created_at", "last_used")}
        for r in _load().values() if r["user_id"] == user_id
    ]


def revoke(user_id: str, token_id: str) -> bool:
    with _lock:
        data = _load()
        for h, r in list(data.items()):
            if r["id"] == token_id and r["user_id"] == user_id:
                del data[h]
                _save(data)
                return True
    return False


def verify(token: str):
    """Return the token record (with user_id and scope) or None."""
    if not token or not token.startswith(PREFIX) or len(token) > 200:
        return None
    h = _hash(token)
    with _lock:
        data = _load()
        r = data.get(h)
        if not r:
            return None
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        if r["last_used"][:16] != now[:16]:   # write at most once a minute
            r["last_used"] = now
            _save(data)
    return dict(r)


def rate_ok(token_id: str) -> bool:
    now = time.time()
    with _hits_lock:
        q = _hits.setdefault(token_id, deque())
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_PER_MINUTE:
            return False
        q.append(now)
        return True
