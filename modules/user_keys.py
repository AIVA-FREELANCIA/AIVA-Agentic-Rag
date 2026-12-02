# modules/user_keys.py
"""
User-owned LLM API keys (bring your own key).

Each signed-in user can save keys for several providers and pick one as
active; their chat then runs on that key, so their usage is billed to them.
Keys are encrypted at rest (Fernet) in user_keys.json (git-ignored). The
encryption secret comes from the AIVA_KEYS_SECRET env var; without it the
feature is off and nothing is stored.

Every provider here is called through its OpenAI-compatible endpoint, so one
client class covers all of them. "custom" accepts any https OpenAI-compatible
base URL.
"""

import base64
import hashlib
import ipaddress
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger(__name__)

_FILE = Path(__file__).parent.parent / "user_keys.json"
_lock = threading.Lock()

# provider id -> label, OpenAI-compatible base URL, default chat model.
# Models are only defaults; the user can type any model id their key can use.
PROVIDERS = {
    "openai":      {"label": "OpenAI",       "base_url": "https://api.openai.com/v1",              "model": "gpt-4o-mini"},
    "anthropic":   {"label": "Anthropic",    "base_url": "https://api.anthropic.com/v1/",          "model": "claude-haiku-5-5"},
    "groq":        {"label": "Groq",         "base_url": "https://api.groq.com/openai/v1",         "model": "openai/gpt-oss-20b"},
    "nvidia":      {"label": "NVIDIA",       "base_url": "https://integrate.api.nvidia.com/v1",    "model": "meta/llama-3.1-70b-instruct"},
    "huggingface": {"label": "Hugging Face", "base_url": "https://router.huggingface.co/v1",       "model": "openai/gpt-oss-20b"},
    "kimi":        {"label": "Kimi",         "base_url": "https://api.moonshot.ai/v1",             "model": "kimi-k2-0905-preview"},
    "custom":      {"label": "Custom (OpenAI-compatible)", "base_url": "", "model": ""},
}


# ── encryption ───────────────────────────────────────────────────────────────

def enabled() -> bool:
    return bool(os.environ.get("AIVA_KEYS_SECRET", "").strip())


def _fernet() -> Fernet:
    secret = os.environ.get("AIVA_KEYS_SECRET", "").strip()
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest()))


def _load() -> dict:
    if not _FILE.exists():
        return {}
    try:
        return json.loads(_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        logger.error("Failed to read user_keys.json: %s", e)
        return {}


def _save(data: dict) -> None:
    tmp = _FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, _FILE)


# ── URL safety (custom base URLs) ────────────────────────────────────────────

def _check_base_url(url: str):
    """Return an error string, or None. https only, and never a private address."""
    p = urlparse(url or "")
    if p.scheme != "https" or not p.hostname:
        return "Base URL must start with https://"
    try:
        for info in socket.getaddrinfo(p.hostname, p.port or 443, proto=socket.IPPROTO_TCP):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return "Base URL must point to a public host."
    except socket.gaierror:
        return "Base URL host could not be resolved."
    return None


# ── public API ───────────────────────────────────────────────────────────────

def save_key(user_id: str, provider: str, api_key: str, model: str = "", base_url: str = ""):
    """Store (or replace) a key and make it the active one. Returns an error string or None."""
    if not enabled():
        return "Saving keys is not enabled on this server."
    if provider not in PROVIDERS:
        return "Unknown provider."
    api_key = (api_key or "").strip()
    if not (8 <= len(api_key) <= 400) or any(c.isspace() for c in api_key):
        return "That does not look like an API key."
    model = (model or "").strip()[:120]
    if provider == "custom":
        base_url = (base_url or "").strip()
        err = _check_base_url(base_url)
        if err:
            return err
        if not model:
            return "Custom providers need a model name."
    else:
        base_url = PROVIDERS[provider]["base_url"]
        model = model or PROVIDERS[provider]["model"]
    record = {
        "key": _fernet().encrypt(api_key.encode()).decode(),
        "last4": api_key[-4:],
        "model": model,
        "base_url": base_url,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with _lock:
        data = _load()
        u = data.setdefault(user_id, {"active": "", "keys": {}})
        u["keys"][provider] = record
        u["active"] = provider
        _save(data)
    return None


def delete_key(user_id: str, provider: str) -> None:
    with _lock:
        data = _load()
        u = data.get(user_id)
        if not u or provider not in u["keys"]:
            return
        del u["keys"][provider]
        if u["active"] == provider:
            u["active"] = next(iter(u["keys"]), "")
        if not u["keys"]:
            del data[user_id]
        _save(data)


def set_active(user_id: str, provider: str):
    """Pick the key chat uses; provider "" means use the server's default. Returns error or None."""
    with _lock:
        data = _load()
        u = data.get(user_id)
        if provider and (not u or provider not in u["keys"]):
            return "No saved key for that provider."
        if u:
            u["active"] = provider
            _save(data)
    return None


def list_keys(user_id: str) -> dict:
    """Masked view for the UI. Never contains the key itself."""
    u = _load().get(user_id) or {"active": "", "keys": {}}
    return {
        "enabled": enabled(),
        "active": u["active"],
        "providers": [
            {"id": pid, "label": p["label"], "default_model": p["model"], "default_base_url": p["base_url"]}
            for pid, p in PROVIDERS.items()
        ],
        "saved": {
            pid: {"last4": r["last4"], "model": r["model"], "base_url": r["base_url"]}
            for pid, r in u["keys"].items()
        },
    }


def get_active(user_id: str):
    """Return (provider, api_key, model, base_url) for the user's active key, or None."""
    if not enabled():
        return None
    u = _load().get(user_id)
    if not u or not u["active"]:
        return None
    r = u["keys"].get(u["active"])
    if not r:
        return None
    try:
        return u["active"], _fernet().decrypt(r["key"].encode()).decode(), r["model"], r["base_url"]
    except InvalidToken:
        logger.error("Stored key could not be decrypted (AIVA_KEYS_SECRET changed?)")
        return None


def check_key(user_id: str, provider: str):
    """Ask the provider to list models with the saved key. Returns (ok, message)."""
    u = _load().get(user_id)
    r = (u or {}).get("keys", {}).get(provider)
    if not r:
        return False, "No saved key for that provider."
    try:
        key = _fernet().decrypt(r["key"].encode()).decode()
    except InvalidToken:
        return False, "Stored key could not be decrypted."
    err = _check_base_url(r["base_url"])
    if err:
        return False, err
    try:
        resp = requests.get(r["base_url"].rstrip("/") + "/models",
                            headers={"Authorization": f"Bearer {key}"}, timeout=10)
    except Exception:
        return False, "Could not reach the provider."
    if resp.status_code in (401, 403):
        return False, "The provider rejected this key."
    if resp.status_code == 200:
        return True, "Key works."
    return False, f"Could not verify (provider answered HTTP {resp.status_code}). The key is saved; try a chat."


def build_llm(user_id: str, max_tokens: int = 2048):
    """A ChatOpenAI client on the user's own key, or None when they have no active key."""
    active = get_active(user_id)
    if not active:
        return None
    provider, key, model, base_url = active
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, temperature=0.1, base_url=base_url, api_key=key,
                      max_tokens=max_tokens, timeout=60, max_retries=1)
