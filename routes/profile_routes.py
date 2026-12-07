# routes/profile_routes.py
"""
The user's AIVA profile. HQ is the only store (nothing is kept here).

  GET   /profile       the page
  GET   /api/profile   read from HQ
  PATCH /api/profile   save changed fields to HQ

Needs HQ_PROFILE_SECRET. HQ is told the verified sign-in email from the session,
so agent tokens cannot reach this.
"""

import datetime
import logging
import os

import requests
from flask import Blueprint, jsonify, render_template, request, session

logger = logging.getLogger(__name__)

profile_bp = Blueprint("profile", __name__)

HQ_URL = "https://hq.aivafreelancia.in/api/wm/aiva-profile"
UNAVAILABLE = "Profile is unavailable"
FIELDS = {   # name -> max length
    "p_name": 120, "p_phone": 40, "p_city": 80, "p_dob": 10,
    "p_linkedin": 300, "p_github": 300, "p_portfolio": 300,
}


def _hq(method, changes=None):
    secret = os.environ.get("HQ_PROFILE_SECRET", "").strip()
    email = session.get("aiva_verified_email", "")
    if not secret or not email:
        return jsonify({"error": UNAVAILABLE}), 503
    try:
        r = requests.request(
            method, HQ_URL, json=changes, timeout=5, allow_redirects=False,
            headers={"Authorization": "Bearer " + secret, "X-Aiva-User-Email": email},
        )
        body = r.json()
        if r.status_code == 200:
            details = body["details"]
            return jsonify({"details": {f: str(details.get(f) or "") for f in FIELDS}})
        if r.status_code == 400 and changes is not None:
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
        if field not in FIELDS or not isinstance(value, str) or len(value.strip()) > FIELDS[field]:
            return jsonify({"error": "One of the fields is not valid."}), 400
        changes[field] = value.strip()
    if changes.get("p_dob"):
        try:
            datetime.datetime.strptime(changes["p_dob"], "%Y-%m-%d")
        except ValueError:
            return jsonify({"error": "Enter a valid date of birth."}), 400
    return _hq("PATCH", changes)
