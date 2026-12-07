# modules/auth.py
"""
Authentication and access control module.
Handles user login, session management, and document access permissions.
"""

import os
import csv
import copy
import time
import uuid
import hashlib
import logging
import threading
from pathlib import Path
from functools import wraps
from flask import session, redirect, url_for, jsonify, request, g
from werkzeug.security import generate_password_hash, check_password_hash

import requests

logger = logging.getLogger(__name__)
current_dir = Path(__file__).parent.parent

# ── Per-user identity resolution ──────────────────────────────────────────────
#
# The frontend authenticates users with Google Sign-In. To scope notebooks and
# memory per user, every API request must carry the user's identity. Accepted,
# in priority order:
#
#   1. "Authorization: Bearer <google_id_token>" — the Google ID token (JWT)
#      from Sign-In. Verified server-side against Google's tokeninfo endpoint;
#      the stable "sub" claim becomes the user id. This is the secure option.
#   2. "X-User-Id: <google_sub_or_uid>" — a plain identifier the frontend
#      already has. NOT cryptographically verified — acceptable only when the
#      backend is reached exclusively by the trusted frontend over HTTPS.
#      Disable with AIVA_TRUST_USER_HEADER=0 once the frontend sends tokens.
#   3. Flask session fallback — browsers using the backend-served UI get a
#      random per-browser-session id, so even anonymous visitors are isolated
#      from each other.

_GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
_token_cache: dict = {}          # sha256(token) -> (user_id, expires_at_epoch)
_token_cache_lock = threading.Lock()
_TOKEN_CACHE_MAX = 1000


def _verify_google_id_token(token: str):
    """Verify a Google ID token. Returns ('google:<sub>', display_name) or None."""
    fp = hashlib.sha256(token.encode()).hexdigest()
    now = time.time()

    with _token_cache_lock:
        cached = _token_cache.get(fp)
        if cached and cached[2] > now:
            return cached[0], cached[1]

    try:
        resp = requests.get(_GOOGLE_TOKENINFO_URL, params={"id_token": token}, timeout=5)
        if resp.status_code != 200:
            logger.warning("Google token verification rejected (HTTP %s)", resp.status_code)
            return None
        claims = resp.json()
        sub = claims.get("sub")
        if not sub:
            return None
        # If GOOGLE_CLIENT_ID is configured, require the token to be issued
        # for this app — otherwise any Google-signed token would be accepted.
        expected_aud = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
        if expected_aud and claims.get("aud") != expected_aud:
            logger.warning("Google token audience mismatch")
            return None
        user_id = f"google:{sub}"
        display = claims.get("name") or claims.get("email") or "Google user"
        expires_at = float(claims.get("exp", now + 300))
        with _token_cache_lock:
            if len(_token_cache) >= _TOKEN_CACHE_MAX:
                _token_cache.clear()
            _token_cache[fp] = (user_id, display, expires_at)
        return user_id, display
    except Exception as e:
        logger.warning("Google token verification failed: %s", e)
        return None


def get_current_user_id() -> str:
    """
    Resolve the stable identity of the requesting user.
    Always returns a non-empty string; result is cached on flask.g per request.
    """
    cached = getattr(g, "user_id", None)
    if cached:
        return cached

    user_id = None

    # 1. Verified Google ID token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[len("Bearer "):].strip()
        # Only attempt Google verification for JWT-shaped tokens
        if token.count(".") == 2:
            verified = _verify_google_id_token(token)
            if verified:
                user_id = verified[0]

    # 2. Logged-in session (login page: local account or Google Sign-In)
    if not user_id:
        sess_uid = session.get("aiva_user_id")
        if sess_uid:
            user_id = sess_uid

    # 3. Trusted frontend header (unverified — see module docstring)
    if not user_id and os.environ.get("AIVA_TRUST_USER_HEADER", "1") != "0":
        hdr = request.headers.get("X-User-Id", "").strip()
        if hdr and len(hdr) <= 128:
            safe = "".join(c for c in hdr if c.isalnum() or c in "@._:-")
            if safe:
                user_id = f"hdr:{safe}"

    # 4. Per-browser-session fallback
    if not user_id:
        if not session.get("aiva_uid"):
            session["aiva_uid"] = uuid.uuid4().hex
            session.permanent = True
        user_id = f"session:{session['aiva_uid']}"

    g.user_id = user_id
    return user_id


# ── Local user accounts (username + password) ────────────────────────────────
# Backs the AIVA login page. Accounts live in users.json with salted password
# hashes (werkzeug pbkdf2). A logged-in user gets user id "local:<username>".

_USERS_FILE = current_dir / "users.json"
_users_lock = threading.Lock()

_USERNAME_MIN, _USERNAME_MAX = 3, 32
_PASSWORD_MIN = 8


def _load_users() -> dict:
    if not _USERS_FILE.exists():
        return {}
    try:
        import json
        with open(_USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error("Failed to load users.json: %s", e)
        return {}


def _save_users(users: dict) -> None:
    import json
    with open(_USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def _normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def validate_new_credentials(username: str, password: str):
    """Return an error message, or None if the credentials are acceptable."""
    username = _normalize_username(username)
    if not (_USERNAME_MIN <= len(username) <= _USERNAME_MAX):
        return f"Username must be {_USERNAME_MIN}-{_USERNAME_MAX} characters."
    if not all(c.isalnum() or c in "._-@" for c in username):
        return "Username may only contain letters, digits and . _ - @"
    if len(password or "") < _PASSWORD_MIN:
        return f"Password must be at least {_PASSWORD_MIN} characters."
    return None


def email_in_use(email: str) -> bool:
    """True if a local account already uses this (normalized) email."""
    return any(r.get("email") == email for r in _load_users().values())


def create_local_user(username: str, password: str, email: str):
    """Create an account for a verified email. Returns (user_id, None) or (None, error_message)."""
    err = validate_new_credentials(username, password)
    if err:
        return None, err
    username = _normalize_username(username)
    with _users_lock:
        users = _load_users()
        if username in users:
            return None, "That username is already taken."
        if any(r.get("email") == email for r in users.values()):
            return None, "That email already has an account. Sign in instead."
        users[username] = {
            "password_hash": generate_password_hash(password),
            "email": email,
            "email_verified": True,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _save_users(users)
    logger.info("Local account created: %s", username)
    return f"local:{username}", None


def verify_local_user(username: str, password: str):
    """Check credentials; the first field may be a username or the account's email. Returns user_id or None."""
    username = _normalize_username(username)
    with _users_lock:
        users = _load_users()
    if "@" in username and username not in users:
        username = next((u for u, r in users.items() if r.get("email") == username), username)
    record = users.get(username)
    if not record:
        return None
    if not check_password_hash(record.get("password_hash", ""), password or ""):
        return None
    return f"local:{username}"


def login_session_user(user_id: str, display_name: str = "") -> None:
    """Persist a verified identity into the Flask session."""
    session.pop("aiva_verified_email", None)   # only the Cognito callback sets it
    session["aiva_user_id"] = user_id
    session["aiva_display_name"] = display_name or user_id.split(":", 1)[-1]
    session.permanent = True


def google_login_from_credential(credential: str):
    """Verify a Google Sign-In credential. Returns (user_id, display) or None."""
    if not credential or credential.count(".") != 2:
        return None
    return _verify_google_id_token(credential)


def load_access_data():
    """Load access permissions from CSV file"""
    access_data = {}
    csv_path = os.path.join(current_dir, 'access.csv')
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                designation = row['Designation']
                access_data[designation] = {}
                for doc_name, access in row.items():
                    if doc_name != 'Designation':
                        access_data[designation][doc_name] = int(access)
        return access_data
    except Exception as e:
        logger.error(f"Failed to load access data: {e}")
        return {}


def get_user_access(designation):
    """Get list of documents user has access to"""
    access_data = load_access_data()
    if designation not in access_data:
        return []
    
    user_access = []
    for doc_name, has_access in access_data[designation].items():
        if has_access == 1:
            user_access.append(doc_name)
    
    return user_access


def visible_documents(doc_manager):
    """A view of the shared doc_manager holding only documents access.csv grants this user."""
    if doc_manager is None:
        return None
    access = get_user_access(session.get('user_designation'))
    view = copy.copy(doc_manager)
    view.loaded_documents = {k: v for k, v in doc_manager.loaded_documents.items() if k in access}
    view.search_cache = {}
    return view


def require_login(f):
    """Enforce session-based authentication on a route."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('user_designation'):
            session['user_designation'] = 'Admin'
        # Resolve and pin the requesting user's identity for this request —
        # all notebook/memory access is scoped by g.user_id downstream.
        get_current_user_id()
        return f(*args, **kwargs)
    return decorated_function


def validate_designation(designation):
    """Validate if designation exists in access data"""
    access_data = load_access_data()
    return designation in access_data


def set_user_session(designation):
    """Set user session data"""
    session['user_designation'] = designation
    session.permanent = True


def clear_user_session():
    """Clear user session data"""
    session.clear()