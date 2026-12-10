# routes/profile_routes.py
"""
The user's AIVA Account profile: the one shared by every AIVA product
(aivafreelancia.in/profile, AIVA AI, HQ). HQ is the only store (nothing is kept here).

  GET   /profile       the page
  GET   /api/profile   read from HQ
  PATCH /api/profile   save changed fields to HQ

Needs HQ_PROFILE_SECRET. HQ is told the Cognito sub from the verified sign-in in
the session, so agent tokens cannot reach this, and each user reaches only their own.
"""

import logging
import os

import requests
from flask import Blueprint, jsonify, render_template, request, session

logger = logging.getLogger(__name__)

profile_bp = Blueprint("profile", __name__)

HQ_URL = "https://hq.aivafreelancia.in/api/wm/aiva-account-profile"
UNAVAILABLE = "Profile is unavailable"
TEXT = {   # form field -> max length (HQ checks the rules again)
    "handle": 31, "displayName": 60, "bio": 280, "city": 60, "country": 60, "phone": 60, "dob": 10,
}


def _sub():
    uid = str(session.get("aiva_user_id") or "")
    return uid.split(":", 1)[1] if uid.startswith("cognito:") else ""


def _details(profile):
    p = profile or {}
    out = {f: str(p.get(f) or "") for f in TEXT}
    out["skills"] = ", ".join(p.get("skills") or [])
    return out


def _hq(method, changes=None):
    secret = os.environ.get("HQ_PROFILE_SECRET", "").strip()
    sub = _sub()
    if not secret or not sub:
        return jsonify({"error": UNAVAILABLE}), 503
    try:
        r = requests.request(
            method, HQ_URL, json=changes, timeout=5, allow_redirects=False,
            headers={"Authorization": "Bearer " + secret, "X-Aiva-User-Sub": sub},
        )
        body = r.json()
        if r.status_code == 200:
            return jsonify({"details": _details(body.get("profile")), "exists": body.get("profile") is not None})
        if r.status_code in (400, 409) and changes is not None:
            return jsonify({"error": str(body.get("error") or "Could not save.")[:200]}), 400
        logger.warning("HQ profile answered HTTP %s", r.status_code)
    except Exception as e:   # type only: the message could hold header values
        logger.warning("HQ profile request failed: %s", type(e).__name__)
    return jsonify({"error": UNAVAILABLE}), 503


@profile_bp.after_request
def _no_store(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@profile_bp.route("/profile")
def profile_page():
    return render_template("profile.html", email=session.get("aiva_verified_email", ""))


@profile_bp.route("/api/profile", methods=["GET"])
def get_profile():
    return _hq("GET")


@profile_bp.route("/api/profile", methods=["PATCH"])
def save_profile():
    # Browsers set this header themselves; another site cannot fake it.
    if request.headers.get("Sec-Fetch-Site") != "same-origin":
        return jsonify({"error": "Forbidden"}), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({"error": "Nothing to save."}), 400
    changes = {}
    for field, value in data.items():
        if not isinstance(value, str) or (field not in TEXT and field != "skills"):
            return jsonify({"error": "One of the fields is not valid."}), 400
        value = value.strip()
        if field == "skills":
            changes["skills"] = [s.strip() for s in value.split(",") if s.strip()]
        elif len(value) > TEXT[field]:
            return jsonify({"error": "One of the fields is too long."}), 400
        else:
            changes[field] = value.lstrip("@").lower() if field == "handle" else value
    return _hq("PATCH", changes)
