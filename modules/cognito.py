# modules/cognito.py
"""
Amazon Cognito sign-in (hosted login, authorization-code flow with PKCE).

Config comes from environment variables (no secrets: the app client is public):
  COGNITO_USER_POOL_ID, COGNITO_CLIENT_ID, COGNITO_DOMAIN, COGNITO_REGION
Optional: COGNITO_REDIRECT_URI, COGNITO_LOGOUT_URI (override the URLs derived
from the request, needed when the app sits behind a proxy/prefix).
"""

import base64
import hashlib
import logging
import os
import secrets
import threading
import time
from urllib.parse import urlencode

import jwt
import requests

logger = logging.getLogger(__name__)

_JWKS_TTL = 3600
_jwks_cache = {"keys": None, "at": 0.0}
_jwks_lock = threading.Lock()


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def is_configured() -> bool:
    return all(_env(n) for n in ("COGNITO_USER_POOL_ID", "COGNITO_CLIENT_ID", "COGNITO_DOMAIN"))


def _region() -> str:
    region = _env("COGNITO_REGION")
    if region:
        return region
    return _env("COGNITO_USER_POOL_ID").split("_", 1)[0]  # pool id looks like ap-south-1_XXXX


def issuer() -> str:
    return f"https://cognito-idp.{_region()}.amazonaws.com/{_env('COGNITO_USER_POOL_ID')}"


def _domain_base() -> str:
    d = _env("COGNITO_DOMAIN").rstrip("/")
    return d if d.startswith("http") else f"https://{d}"


# ── PKCE ─────────────────────────────────────────────────────────────────────

def new_pkce():
    """Return (code_verifier, code_challenge) for S256."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def authorize_url(redirect_uri: str, state: str, challenge: str, identity_provider: str = "", signup: bool = False) -> str:
    params = {
        "response_type": "code",
        "client_id": _env("COGNITO_CLIENT_ID"),
        "redirect_uri": redirect_uri,
        "scope": "openid email profile",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if identity_provider:
        params["identity_provider"] = identity_provider
    # /signup takes the same parameters and opens the hosted sign-up form first
    path = "signup" if signup else "oauth2/authorize"
    return f"{_domain_base()}/{path}?{urlencode(params)}"


def logout_url(logout_uri: str) -> str:
    return f"{_domain_base()}/logout?" + urlencode({"client_id": _env("COGNITO_CLIENT_ID"), "logout_uri": logout_uri})


def exchange_code(code: str, redirect_uri: str, verifier: str):
    """Swap the authorization code for tokens. Returns the token JSON or None."""
    try:
        resp = requests.post(
            f"{_domain_base()}/oauth2/token",
            data={
                "grant_type": "authorization_code",
                "client_id": _env("COGNITO_CLIENT_ID"),
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=10,
        )
        if resp.status_code != 200:
            logger.warning("Cognito token exchange rejected (HTTP %s)", resp.status_code)
            return None
        return resp.json()
    except Exception as e:
        logger.warning("Cognito token exchange failed: %s", e)
        return None


# ── ID token verification ────────────────────────────────────────────────────

def _fetch_jwks(force: bool = False):
    now = time.time()
    with _jwks_lock:
        if not force and _jwks_cache["keys"] is not None and now - _jwks_cache["at"] < _JWKS_TTL:
            return _jwks_cache["keys"]
    resp = requests.get(issuer() + "/.well-known/jwks.json", timeout=5)
    resp.raise_for_status()
    keys = {k["kid"]: k for k in resp.json().get("keys", [])}
    with _jwks_lock:
        _jwks_cache["keys"] = keys
        _jwks_cache["at"] = now
    return keys


def verify_id_token(token: str):
    """Verify a Cognito ID token (RS256, iss, aud, exp, token_use=id).
    Returns the claims dict, or None if anything is wrong."""
    if not token or token.count(".") != 2:
        return None
    try:
        kid = jwt.get_unverified_header(token).get("kid")
        keys = _fetch_jwks()
        if kid not in keys:
            keys = _fetch_jwks(force=True)  # key rotation
        if kid not in keys:
            logger.warning("Cognito token signed with unknown key")
            return None
        key = jwt.PyJWK.from_dict(keys[kid]).key
        claims = jwt.decode(
            token,
            key=key,
            algorithms=["RS256"],
            audience=_env("COGNITO_CLIENT_ID"),
            issuer=issuer(),
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
        if claims.get("token_use") != "id":
            logger.warning("Cognito token_use is not 'id'")
            return None
        return claims
    except Exception as e:
        logger.warning("Cognito token verification failed: %s", e)
        return None


def user_from_claims(claims: dict):
    """Map verified claims to the app's (user_id, display_name)."""
    display = claims.get("name") or claims.get("email") or claims.get("cognito:username") or "User"
    return f"cognito:{claims['sub']}", display
