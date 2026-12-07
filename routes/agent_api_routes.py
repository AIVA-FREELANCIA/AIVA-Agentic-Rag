# routes/agent_api_routes.py
"""
Access for local coding agents.

  /api/user/agent-tokens...   (browser session)  create / list / revoke tokens
  /api/agent/v1/...           (Bearer aiva_...)  list notebooks, search, read sources, add a note,
                                                 upload a file, add a link, create a notebook, remove a source

Search is retrieval only: the agent gets passages back and does the reasoning
itself, so no LLM call (and no key) is needed on our side.
"""

import base64
import hashlib
import json
import logging
import time
from pathlib import Path

from flask import Blueprint, g, jsonify, request, session
from itsdangerous import BadData
from werkzeug.utils import secure_filename

from agents.agent_indexer import (
    INDEXES_DIR, _read_file, _scrape_url, agent_is_indexed, is_notebook_file, read_index_status,
    search_agent_index,
)
from agents.agent_registry import (
    add_file_source, add_source, create_agent, get_agent_for_owner, list_agents, remove_source,
)
from app_state import get_agent_manager
from modules import access, agent_tokens, s3_store, source_view
from routes.agent_routes import save_upload

logger = logging.getLogger(__name__)

UPLOADS_DIR = Path(__file__).parent.parent / "agent_uploads"
MAX_NOTE_BYTES = 200 * 1024
MAX_READ_CHARS = 50_000

# ── token management (signed-in browser) ─────────────────────────────────────

token_bp = Blueprint("agent_tokens", __name__, url_prefix="/api/user/agent-tokens")


@token_bp.before_request
def _need_sign_in():
    if not session.get("aiva_user_id"):
        return jsonify({"error": "Sign in first."}), 401


@token_bp.route("", methods=["GET"])
def list_tokens():
    return jsonify({"tokens": agent_tokens.list_for(session["aiva_user_id"])})


@token_bp.route("", methods=["POST"])
def create_token():
    data = request.get_json(silent=True) or {}
    token, err = agent_tokens.create(session["aiva_user_id"], data.get("name", ""), data.get("scope", "read"),
                                     session.get("aiva_verified_email", ""))
    if err:
        return jsonify({"error": err}), 400
    # The only time the token is ever returned.
    return jsonify({"token": token, "tokens": agent_tokens.list_for(session["aiva_user_id"])}), 201


@token_bp.route("/<token_id>", methods=["DELETE"])
def revoke_token(token_id):
    agent_tokens.revoke(session["aiva_user_id"], token_id)
    return jsonify({"tokens": agent_tokens.list_for(session["aiva_user_id"])})


# ── agent API (Bearer token) ─────────────────────────────────────────────────

agent_api_bp = Blueprint("agent_api", __name__, url_prefix="/api/agent/v1")


@agent_api_bp.before_request
def _bearer_auth():
    if request.endpoint == "agent_api.upload_by_ticket":   # the signed link is the proof
        return
    header = request.headers.get("Authorization", "")
    rec = agent_tokens.verify(header[7:].strip()) if header.startswith("Bearer ") else None
    if not rec:
        return jsonify({"error": "Missing or invalid token."}), 401
    if not access.email_allowed(rec.get("email")):   # tokens without an email are denied
        return jsonify({"error": "This account is not allowed."}), 403
    if not agent_tokens.rate_ok(rec["id"]):
        return jsonify({"error": "Too many requests. Slow down."}), 429
    g.agent_user = rec["user_id"]
    g.agent_scope = rec["scope"]
    g.agent_email = rec.get("email", "")


def _notebook(notebook_id):
    return get_agent_for_owner(notebook_id, g.agent_user)


@agent_api_bp.route("/notebooks", methods=["GET"])
def notebooks():
    out = []
    for a in list_agents(include_disabled=True, owner_id=g.agent_user):
        out.append({
            "id": a["id"],
            "name": a["name"],
            "description": a.get("description", ""),
            "sources": len(a.get("sources", [])),
            "indexed": agent_is_indexed(a["id"]),
        })
    return jsonify({"notebooks": out})


@agent_api_bp.route("/notebooks/<notebook_id>/search", methods=["POST"])
def search(notebook_id):
    nb = _notebook(notebook_id)
    if not nb:
        return jsonify({"error": "Notebook not found."}), 404
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()[:1000]
    if not query:
        return jsonify({"error": "query is required."}), 400
    try:
        k = max(1, min(int(data.get("k", 6)), 20))
    except (TypeError, ValueError):
        k = 6
    if not nb.get("sources"):
        return jsonify({"notebook": nb["name"], "results": []})
    mgr = get_agent_manager()
    if mgr is None:
        return jsonify({"error": "Server is still starting. Try again shortly."}), 503
    if read_index_status(notebook_id)["status"] == "no_text":
        return jsonify({"notebook": nb["name"], "results": [],
                        "note": "The sources have no readable text, usually because they are scans. Use aiva_view_page."})
    if not agent_is_indexed(notebook_id):
        mgr.ensure_indexed(notebook_id)
        return jsonify({"error": "Notebook is still being indexed. Try again shortly."}), 409
    try:
        chunks = search_agent_index(notebook_id, query, mgr.embedding_model, k=k, raise_errors=True)
    except Exception as e:
        logger.warning("Agent search failed: %s", e)
        return jsonify({"error": "Search failed on the server."}), 502
    return jsonify({
        "notebook": nb["name"],
        "results": [
            {"source": c["source"], "text": c["text"], "score": round(1 - c.get("score", 0), 3)}
            for c in chunks
        ],
    })


def _sources(nb):
    """Yield (id, name, source). The id is a hash of the value, so callers never send or see paths."""
    for s in nb.get("sources", []):
        value = str(s.get("value", ""))
        name = Path(value).name if s.get("type") == "file" else value
        yield hashlib.sha256(value.encode()).hexdigest()[:12], name, s


@agent_api_bp.route("/notebooks/<notebook_id>/sources", methods=["GET"])
def list_sources(notebook_id):
    nb = _notebook(notebook_id)
    if not nb:
        return jsonify({"error": "Notebook not found."}), 404
    return jsonify({"sources": [
        {"id": sid, "name": name, "type": s.get("type", "")} for sid, name, s in _sources(nb)
    ]})


@agent_api_bp.route("/notebooks/<notebook_id>/sources/<source_id>", methods=["GET"])
def read_source(notebook_id, source_id):
    nb = _notebook(notebook_id)
    if not nb:
        return jsonify({"error": "Notebook not found."}), 404
    match = next(((name, s) for sid, name, s in _sources(nb) if sid == source_id), None)
    if not match:
        return jsonify({"error": "Source not found."}), 404
    name, src = match
    value = str(src.get("value", ""))
    if src.get("type") == "url":
        text = _scrape_url(value)
    elif src.get("type") == "file" and is_notebook_file(notebook_id, value) and Path(value).is_file():
        if Path(value).suffix.lower() in (".md", ".markdown"):   # keep the formatting
            text = Path(value).read_text(encoding="utf-8", errors="ignore")
        else:
            text = _read_file(value)
    else:
        return jsonify({"error": "Source not found."}), 404
    offset = max(0, request.args.get("offset", 0, type=int))
    limit = max(1, min(request.args.get("limit", 20_000, type=int), MAX_READ_CHARS))
    end = offset + limit
    return jsonify({
        "name": name,
        "text": text[offset:end],
        "total_chars": len(text),
        "next_offset": end if end < len(text) else None,
    })


@agent_api_bp.route("/notebooks/<notebook_id>/sources/<source_id>/pages/<int:number>", methods=["GET"])
def view_page(notebook_id, source_id, number):
    nb = _notebook(notebook_id)
    if not nb:
        return jsonify({"error": "Notebook not found."}), 404
    match = next(((name, s) for sid, name, s in _sources(nb) if sid == source_id), None)
    value = str(match[1].get("value", "")) if match else ""
    if not match or match[1].get("type") != "file" or not is_notebook_file(notebook_id, value) or not Path(value).is_file():
        return jsonify({"error": "Source not found."}), 404
    try:
        jpeg, total = source_view.page_jpeg(value, number)
    except source_view.ViewError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"name": match[0], "page": number, "total_pages": total,
                    "image_base64": base64.b64encode(jpeg).decode()})


@agent_api_bp.route("/uploads/<ticket>", methods=["POST"])
def upload_by_ticket(ticket):
    from routes.mcp_routes import upload_tickets
    try:
        t = upload_tickets().loads(ticket, max_age=600)
    except BadData:
        return jsonify({"error": "This upload link has expired. Ask for a new one."}), 401
    live = any(x["id"] == t["token"] and x["scope"] == "write" for x in agent_tokens.list_for(t["user"]))
    if not live or not access.email_allowed(t["email"]) or not agent_tokens.rate_ok(t["token"]):
        return jsonify({"error": "This upload link no longer works."}), 403
    if not get_agent_for_owner(t["nb"], t["user"]):
        return jsonify({"error": "Notebook not found."}), 404
    path, err = save_upload(t["nb"], t["email"], replace=False)
    if err:
        return err
    return jsonify({"message": "File uploaded. Indexing started.", "file": path.name}), 201


@agent_api_bp.route("/notebooks/<notebook_id>/notes", methods=["POST"])
def add_note(notebook_id):
    if g.agent_scope != "write":
        return jsonify({"error": "This token is read-only."}), 403
    nb = _notebook(notebook_id)
    if not nb:
        return jsonify({"error": "Notebook not found."}), 404
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))
    if not text.strip():
        return jsonify({"error": "text is required."}), 400
    if len(text.encode("utf-8")) > MAX_NOTE_BYTES:
        return jsonify({"error": "Note is larger than 200 KB."}), 413
    title = secure_filename(str(data.get("title", "")).strip()) or "agent-note"
    filename = f"{Path(title).stem[:60]}-{time.strftime('%Y%m%d-%H%M%S')}.md"

    try:
        s3_store.put(g.agent_email, notebook_id, filename, text.encode("utf-8"))
    except s3_store.S3Error:
        return jsonify({"error": "The note could not be stored. Try again."}), 502

    save_dir = UPLOADS_DIR / notebook_id
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / filename
    path.write_text(text, encoding="utf-8")

    add_file_source(notebook_id, str(path))
    mgr = get_agent_manager()
    if mgr:
        mgr.ensure_indexed(notebook_id, force=True)
    return jsonify({"message": "Note added. Indexing started.", "file": filename}), 201


@agent_api_bp.route("/notebooks/<notebook_id>/files", methods=["POST"])
def upload_file(notebook_id):
    if g.agent_scope != "write":
        return jsonify({"error": "This token is read-only."}), 403
    if not _notebook(notebook_id):
        return jsonify({"error": "Notebook not found."}), 404
    path, err = save_upload(notebook_id, g.agent_email, replace=False)
    if err:
        return err
    return jsonify({"message": "File uploaded. Indexing started.", "file": path.name}), 201


def _need_write(notebook_id):
    """Returns (notebook, None) or (None, error response)."""
    if g.agent_scope != "write":
        return None, (jsonify({"error": "This token is read-only."}), 403)
    nb = _notebook(notebook_id)
    return (nb, None) if nb else (None, (jsonify({"error": "Notebook not found."}), 404))


@agent_api_bp.route("/notebooks", methods=["POST"])
def create_notebook():
    if g.agent_scope != "write":
        return jsonify({"error": "This token is read-only."}), 403
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()[:80]
    if not any(c.isalnum() for c in name):
        return jsonify({"error": "name is required."}), 400
    for a in list_agents(owner_id=g.agent_user):
        if a["name"].strip().lower() == name.lower():
            return jsonify({"error": f"You already have a notebook with this name (id {a['id']})."}), 409
    keywords = [w for w in name.lower().split() if len(w) > 2] or [name.lower()]
    nb = create_agent(name, str(data.get("description", "")).strip()[:500], keywords, [], owner_id=g.agent_user)
    return jsonify({"id": nb["id"], "name": nb["name"]}), 201


@agent_api_bp.route("/notebooks/<notebook_id>/status", methods=["GET"])
def index_status(notebook_id):
    nb = _notebook(notebook_id)
    if not nb:
        return jsonify({"error": "Notebook not found."}), 404
    mgr = get_agent_manager()
    if mgr is None:
        return jsonify({"error": "Server is still starting. Try again shortly."}), 503
    d = INDEXES_DIR / notebook_id
    busy = mgr.is_indexing(notebook_id)

    def load(name, default):
        try:
            return json.loads((d / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default

    if not busy and nb.get("sources") and load("_status.json", {}).get("status") in ("indexing", None):
        mgr.ensure_indexed(notebook_id, force=True)   # a server restart cut it off
        busy = True
    found = {c["meta"].get("source") for c in load("chunks.json", [])}
    out = []
    for sid, name, _ in _sources(nb):
        state = "searchable" if name in found else "indexing" if busy else "no text found"
        out.append({"id": sid, "name": name, "state": state})
    return jsonify({
        "indexing": busy,
        "searchable": sum(s["state"] == "searchable" for s in out),
        "total": len(out),
        "sources": out,
    })


@agent_api_bp.route("/notebooks/<notebook_id>/links", methods=["POST"])
def add_link(notebook_id):
    nb, err = _need_write(notebook_id)
    if err:
        return err
    url = str((request.get_json(silent=True) or {}).get("url", "")).strip()
    if not url.lower().startswith(("http://", "https://")) or len(url) > 2000:
        return jsonify({"error": "url must be a web address."}), 400
    if any(s.get("value") == url for s in nb.get("sources", [])):
        return jsonify({"error": "This link is already in the notebook."}), 409
    if not _scrape_url(url).strip():
        return jsonify({"error": "No readable text was found at this address."}), 422
    add_source(notebook_id, "url", url)
    mgr = get_agent_manager()
    if mgr:
        mgr.ensure_indexed(notebook_id, force=True)
    return jsonify({"message": "Link added. Indexing started.", "url": url}), 201


@agent_api_bp.route("/notebooks/<notebook_id>/sources/<source_id>", methods=["DELETE"])
def delete_source(notebook_id, source_id):
    nb, err = _need_write(notebook_id)
    if err:
        return err
    match = next(((name, s) for sid, name, s in _sources(nb) if sid == source_id), None)
    if not match:
        return jsonify({"error": "Source not found."}), 404
    name, src = match
    value = str(src.get("value", ""))
    own_file = src.get("type") == "file" and is_notebook_file(notebook_id, value)
    if own_file:
        try:
            s3_store.delete(g.agent_email, notebook_id, name)
        except s3_store.S3Error:
            return jsonify({"error": "Could not delete the stored copy. Try again."}), 502
    remove_source(notebook_id, value)
    if own_file:
        Path(value).unlink(missing_ok=True)
    mgr = get_agent_manager()
    if mgr:
        mgr.ensure_indexed(notebook_id, force=True)
    return jsonify({"message": "Removed. Search updates shortly.", "name": name})
