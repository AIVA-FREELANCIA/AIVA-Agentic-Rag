# modules/access.py
"""
Who may use the site and the agent API.

  AIVA_ALLOWED_EMAILS  comma-separated emails, or * for every verified email. Unset or empty denies everyone.
  AIVA_OPEN_ACCESS=1   no email limit, and password sign-in is on. Local use only.

Only an email that Cognito marks as verified counts. It is kept in the session
(and in each agent token) and checked against the list on every request.
"""

import os


def is_open() -> bool:
    return os.environ.get("AIVA_OPEN_ACCESS", "").strip() == "1"


def email_allowed(email) -> bool:
    if is_open():
        return True
    allowed = {e.strip().lower() for e in os.environ.get("AIVA_ALLOWED_EMAILS", "").split(",")}
    email = str(email or "").strip().lower()
    return bool(email) and ("*" in allowed or email in allowed)


def verified_email(claims: dict) -> str:
    """The email in verified Cognito ID-token claims, or "" if it is not verified."""
    if str(claims.get("email_verified", "")).lower() != "true":
        return ""
    return str(claims.get("email") or "").strip().lower()
