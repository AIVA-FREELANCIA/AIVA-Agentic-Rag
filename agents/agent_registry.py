"""
agents/agent_registry.py

Persistent registry for AIVA agents.
Agents are stored in agents/agents_db.json — no code changes needed to add/remove agents.
Each agent has:
  - id           : unique slug  (e.g. "italian_recipes")
  - name         : display name (e.g. "Italian Recipes")
  - description  : what this agent knows about
  - keywords     : list of trigger words/phrases for query routing
  - sources      : list of {type, value} dicts
                     type = "file"  → value = absolute path
                     type = "url"   → value = URL string
  - enabled      : bool — admin can toggle without deleting
  - refresh_hours: how often URL sources are re-indexed (0 = never)
  - created_at   : ISO timestamp
  - last_indexed : ISO timestamp or null
"""

import functools
import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

AGENTS_DIR = Path(__file__).parent
AGENTS_DB  = AGENTS_DIR / "agents_db.json"


def _now() -> str:
    return datetime.utcnow().isoformat()


def _load() -> List[Dict]:
    if not AGENTS_DB.exists():
        return []
    try:
        with open(AGENTS_DB, "r", encoding="utf-8") as f:
            agents = json.load(f)
        for a in agents:   # older uploads could list the same file twice
            seen = []
            for s in a.get("sources", []):
                if s not in seen:
                    seen.append(s)
            a["sources"] = seen
        return agents
    except Exception:
        return []


def _save(agents: List[Dict]) -> None:
    AGENTS_DB.parent.mkdir(parents=True, exist_ok=True)
    tmp = AGENTS_DB.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(agents, f, indent=2, ensure_ascii=False)
    os.replace(tmp, AGENTS_DB)   # readers never see a half-written file


_lock = threading.RLock()


def _locked(fn):
    """Uploads and index threads write at the same time; without this one loses its change."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _lock:
            return fn(*args, **kwargs)
    return wrapper


# ── Public API ────────────────────────────────────────────────────────────────

def list_agents(include_disabled: bool = True, owner_id: Optional[str] = None) -> List[Dict]:
    """
    List agents. When owner_id is given, only that user's agents are returned —
    agents with no owner_id (created before per-user isolation) are hidden.
    """
    agents = _load()
    if not include_disabled:
        agents = [a for a in agents if a.get("enabled", True)]
    if owner_id is not None:
        agents = [a for a in agents if a.get("owner_id") == owner_id]
    return agents


def get_agent(agent_id: str) -> Optional[Dict]:
    for a in _load():
        if a["id"] == agent_id:
            return a
    return None


def get_agent_for_owner(agent_id: str, owner_id: str) -> Optional[Dict]:
    """Fetch an agent only if it belongs to owner_id. Returns None otherwise."""
    agent = get_agent(agent_id)
    if agent is None or agent.get("owner_id") != owner_id:
        return None
    return agent


@_locked
def create_agent(
    name: str,
    description: str,
    keywords: List[str],
    sources: List[Dict],          # [{"type": "file"|"url", "value": "..."}]
    refresh_hours: int = 24,
    enabled: bool = True,
    owner_id: Optional[str] = None,
) -> Dict:
    """Create a new agent and persist it."""
    agents = _load()

    # Build a slug id from name
    slug = name.lower().replace(" ", "_").replace("-", "_")
    slug = "".join(c for c in slug if c.isalnum() or c == "_")
    # Ensure uniqueness
    existing_ids = {a["id"] for a in agents}
    candidate = slug
    counter = 2
    # A deleted notebook leaves its index and uploads on disk; reusing its id
    # would show them to the new owner.
    while (candidate in existing_ids
           or (AGENTS_DIR / "indexes" / candidate).exists()
           or (AGENTS_DIR.parent / "agent_uploads" / candidate).exists()):
        candidate = f"{slug}_{counter}"
        counter += 1

    agent = {
        "id": candidate,
        "owner_id": owner_id,
        "name": name,
        "description": description,
        "keywords": [k.lower().strip() for k in keywords],
        "sources": sources,
        "enabled": enabled,
        "refresh_hours": refresh_hours,
        "created_at": _now(),
        "last_indexed": None,
    }
    agents.append(agent)
    _save(agents)
    return agent


@_locked
def update_agent(agent_id: str, updates: Dict) -> Optional[Dict]:
    """Update any fields of an agent."""
    agents = _load()
    for i, a in enumerate(agents):
        if a["id"] == agent_id:
            # Protect id, ownership and created_at
            updates.pop("id", None)
            updates.pop("owner_id", None)
            updates.pop("created_at", None)
            if "keywords" in updates:
                updates["keywords"] = [k.lower().strip() for k in updates["keywords"]]
            agents[i] = {**a, **updates}
            _save(agents)
            return agents[i]
    return None


@_locked
def add_source(agent_id: str, stype: str, value: str) -> Optional[Dict]:
    """Add a file or url to an agent's sources, once."""
    agent = get_agent(agent_id)
    if agent is None:
        return None
    sources = agent.get("sources", [])
    src = {"type": stype, "value": value}
    if src not in sources:
        sources = sources + [src]
    return update_agent(agent_id, {"sources": sources})


def add_file_source(agent_id: str, path: str) -> Optional[Dict]:
    return add_source(agent_id, "file", path)


@_locked
def remove_source(agent_id: str, value: str) -> Optional[Dict]:
    agent = get_agent(agent_id)
    if agent is None:
        return None
    return update_agent(agent_id, {"sources": [s for s in agent.get("sources", []) if s.get("value") != value]})


@_locked
def delete_agent(agent_id: str) -> bool:
    agents = _load()
    new = [a for a in agents if a["id"] != agent_id]
    if len(new) == len(agents):
        return False
    _save(new)
    return True


def set_enabled(agent_id: str, enabled: bool) -> Optional[Dict]:
    return update_agent(agent_id, {"enabled": enabled})


def mark_indexed(agent_id: str) -> None:
    update_agent(agent_id, {"last_indexed": _now()})


def needs_refresh(agent: Dict) -> bool:
    """Return True if agent's URL sources are due for re-indexing."""
    hours = agent.get("refresh_hours", 0)
    if hours <= 0:
        return False
    last = agent.get("last_indexed")
    if last is None:
        return True
    delta = (datetime.utcnow() - datetime.fromisoformat(last)).total_seconds() / 3600
    return delta >= hours
