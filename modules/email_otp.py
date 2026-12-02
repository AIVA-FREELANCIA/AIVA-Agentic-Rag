# modules/email_otp.py
"""
One-time codes for confirming an email address at sign-up.

A 6-digit code is stored hashed (with a salt) in signup_otps.json (git-ignored)
with an expiry, an attempt counter and a resend cooldown, so it works across
server workers and restarts.
"""

import hashlib
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

_FILE = Path(__file__).parent.parent / "signup_otps.json"
_lock = threading.Lock()

TTL_SECONDS = 10 * 60
MAX_ATTEMPTS = 5
RESEND_COOLDOWN = 30
MAX_SENDS_PER_HOUR = 5

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}$")


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def valid_email(email: str) -> bool:
    return len(email) <= 254 and bool(_EMAIL_RE.match(email))


def _hash(salt: str, code: str) -> str:
    return hashlib.sha256((salt + code).encode()).hexdigest()


def _load() -> dict:
    if not _FILE.exists():
        return {}
    try:
        return json.loads(_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(data: dict) -> None:
    now = time.time()
    data = {k: v for k, v in data.items() if v["expires"] > now or any(now - t < 3600 for t in v["sends"])}
    tmp = _FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, _FILE)


def issue(email: str):
    """Make a new code for this email. Returns (code, None) or (None, error)."""
    now = time.time()
    with _lock:
        data = _load()
        rec = data.get(email, {"sends": []})
        sends = [t for t in rec["sends"] if now - t < 3600]
        if sends and now - sends[-1] < RESEND_COOLDOWN:
            wait = int(RESEND_COOLDOWN - (now - sends[-1])) + 1
            return None, f"Please wait {wait} seconds before asking for another code."
        if len(sends) >= MAX_SENDS_PER_HOUR:
            return None, "Too many codes requested for this email. Try again in an hour."
        code = f"{secrets.randbelow(10**6):06d}"
        salt = secrets.token_hex(8)
        data[email] = {"salt": salt, "hash": _hash(salt, code), "expires": now + TTL_SECONDS,
                       "attempts": 0, "sends": sends + [now]}
        _save(data)
    return code, None


def forget(email: str) -> None:
    """Drop an unsent code (e.g. the email could not be delivered)."""
    with _lock:
        data = _load()
        rec = data.get(email)
        if rec:
            rec["expires"] = 0
            if rec["sends"]:
                rec["sends"].pop()
            _save(data)


def check(email: str, code: str):
    """Returns (True, None) when the code is right, else (False, error). A right code is single-use."""
    code = re.sub(r"\s", "", code or "")
    now = time.time()
    with _lock:
        data = _load()
        rec = data.get(email)
        if not rec or rec["expires"] <= now:
            return False, "That code has expired. Ask for a new one."
        if rec["attempts"] >= MAX_ATTEMPTS:
            return False, "Too many wrong attempts. Ask for a new code."
        if not secrets.compare_digest(_hash(rec["salt"], code), rec["hash"]):
            rec["attempts"] += 1
            _save(data)
            left = MAX_ATTEMPTS - rec["attempts"]
            return False, "That code is not right." + (f" {left} tries left." if left else " Ask for a new code.")
        rec["expires"] = 0
        _save(data)
    return True, None
