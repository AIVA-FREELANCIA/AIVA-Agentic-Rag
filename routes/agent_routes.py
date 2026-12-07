"""
routes/agent_routes.py

Admin-only REST API for managing AIVA agents.

Endpoints:
  GET    /api/agents                    — list all agents + index status
  POST   /api/agents                    — create agent
  GET    /api/agents/<id>               — get single agent
  PUT    /api/agents/<id>               — update agent
  DELETE /api/agents/<id>               — delete agent
  POST   /api/agents/<id>/enable        — enable agent
  POST   /api/agents/<id>/disable       — disable agent
  POST   /api/agents/<id>/index         — (re)index agent now (sync)
  GET    /api/agents/<id>/status        — index + source status
  POST   /api/agents/debug/route        — show routing scores for a query
  POST   /api/agents/<id>/upload-source — upload a file as a new source
"""

import os
import logging
from pathlib import Path
from flask import Blueprint, Response, jsonify, request, session

from modules.auth import require_login, get_current_user_id
from agents.agent_registry import (
    list_agents, get_agent, get_agent_for_owner, create_agent, update_agent,
    delete_agent, set_enabled, add_file_source
)
from agents.agent_indexer import agent_is_indexed, is_notebook_file, read_index_status
from modules import s3_store, source_view
from app_state import get_agent_manager

logger = logging.getLogger(__name__)

agent_bp = Blueprint("agents", __name__, url_prefix="/api/agents")

UPLOADS_DIR = Path(__file__).parent.parent / "agent_uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def _mgr():
    mgr = get_agent_manager()
    if mgr is None:
        return None, jsonify({"error": "Agent manager not ready"}), 503
    return mgr, None, None


def _owned_agent(agent_id):
    """Fetch an agent only if it belongs to the requesting user.

    Returns None for both nonexistent and foreign agents so responses don't
    reveal whether another user's notebook id exists.
    """
    return get_agent_for_owner(agent_id, get_current_user_id())


def _email():
    return session.get("aiva_verified_email", "")


def _file_names(agent_id, sources):
    """Names of the uploaded files among these sources."""
    return {Path(s["value"]).name for s in sources or []
            if s.get("type") == "file" and is_notebook_file(agent_id, s["value"])}


# ── List / Create ─────────────────────────────────────────────────────────────

@agent_bp.route("", methods=["GET"])
@require_login
def list_all_agents():
    agents = list_agents(include_disabled=True, owner_id=get_current_user_id())
    result = []
    for a in agents:
        idx = read_index_status(a["id"])
        result.append({
            **a,
            "is_indexed":   agent_is_indexed(a["id"]),
            "index_status": idx["status"],
            "index_error":  idx.get("error", ""),
        })
    return jsonify({"agents": result, "total": len(result)})


@agent_bp.route("", methods=["POST"])
@require_login
def create_new_agent():
    data = request.get_json(silent=True) or {}

    name        = data.get("name", "").strip()
    description = data.get("description", "").strip()
    keywords    = data.get("keywords", [])
    sources     = data.get("sources", [])          # [{type, value}]
    refresh_h   = int(data.get("refresh_hours", 24))
    enabled     = bool(data.get("enabled", True))

    if not name:
        return jsonify({"error": "Agent name is required"}), 400
    # Auto-generate keywords from name if none provided
    if not keywords:
        keywords = [w for w in name.lower().split() if len(w) > 2] or [name.lower()]

    agent = create_agent(
        name=name,
        description=description,
        keywords=keywords,
        sources=sources,
        refresh_hours=refresh_h,
        enabled=enabled,
        owner_id=get_current_user_id(),
    )

    # Kick off async indexing if sources provided
    if sources:
        mgr = get_agent_manager()
        if mgr:
            mgr.ensure_indexed(agent["id"], force=True)

    return jsonify({"agent": agent, "message": "Agent created. Indexing started in background."}), 201


# ── Single agent ──────────────────────────────────────────────────────────────

@agent_bp.route("/<agent_id>", methods=["GET"])
@require_login
def get_one_agent(agent_id):
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404
    return jsonify({"agent": {**agent, "is_indexed": agent_is_indexed(agent_id)}})


@agent_bp.route("/<agent_id>", methods=["PUT"])
@require_login
def update_one_agent(agent_id):
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404
    data = request.get_json(silent=True) or {}
    if "sources" in data:
        try:
            for name in _file_names(agent_id, agent.get("sources")) - _file_names(agent_id, data["sources"]):
                s3_store.delete(_email(), agent_id, name)
        except s3_store.S3Error:
            return jsonify({"error": "Could not delete the stored copy. Try again."}), 502
    updated = update_agent(agent_id, data)
    if not updated:
        return jsonify({"error": "Agent not found"}), 404

    # If sources changed, re-index
    if "sources" in data:
        mgr = get_agent_manager()
        if mgr:
            mgr.ensure_indexed(agent_id, force=True)

    return jsonify({"agent": updated, "message": "Agent updated."})


@agent_bp.route("/<agent_id>", methods=["DELETE"])
@require_login
def delete_one_agent(agent_id):
    if not _owned_agent(agent_id):
        return jsonify({"error": "Agent not found"}), 404
    try:
        s3_store.delete_notebook(_email(), agent_id)
    except s3_store.S3Error:
        return jsonify({"error": "Could not delete the stored files. Try again."}), 502
    ok = delete_agent(agent_id)
    if not ok:
        return jsonify({"error": "Agent not found"}), 404
    return jsonify({"message": f"Agent '{agent_id}' deleted."})


# ── Enable / Disable ─────────────────────────────────────────────────────────

@agent_bp.route("/<agent_id>/enable", methods=["POST"])
@require_login
def enable_agent(agent_id):
    if not _owned_agent(agent_id):
        return jsonify({"error": "Agent not found"}), 404
    updated = set_enabled(agent_id, True)
    if not updated:
        return jsonify({"error": "Agent not found"}), 404
    return jsonify({"message": f"Agent '{agent_id}' enabled.", "agent": updated})


@agent_bp.route("/<agent_id>/disable", methods=["POST"])
@require_login
def disable_agent(agent_id):
    if not _owned_agent(agent_id):
        return jsonify({"error": "Agent not found"}), 404
    updated = set_enabled(agent_id, False)
    if not updated:
        return jsonify({"error": "Agent not found"}), 404
    return jsonify({"message": f"Agent '{agent_id}' disabled.", "agent": updated})


# ── Indexing ──────────────────────────────────────────────────────────────────

@agent_bp.route("/<agent_id>/index", methods=["POST"])
@require_login
def reindex_agent(agent_id):
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404

    mgr = get_agent_manager()
    if not mgr:
        return jsonify({"error": "Agent manager not ready"}), 503

    ok = mgr.index_agent_sync(agent_id)
    if ok:
        return jsonify({"message": f"Agent '{agent_id}' indexed successfully."})
    else:
        return jsonify({"error": "Indexing failed. Check server logs."}), 500


@agent_bp.route("/<agent_id>/status", methods=["GET"])
@require_login
def agent_status(agent_id):
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404
    idx_status = read_index_status(agent_id)
    return jsonify({
        "agent_id":     agent_id,
        "name":         agent["name"],
        "enabled":      agent["enabled"],
        "is_indexed":   agent_is_indexed(agent_id),
        "index_status": idx_status["status"],   # pending|indexing|indexed|failed
        "index_error":  idx_status.get("error", ""),
        "last_indexed": agent.get("last_indexed"),
        "sources":      agent.get("sources", []),
    })


@agent_bp.route("/<agent_id>/index-status", methods=["GET"])
@require_login
def index_status_fast(agent_id):
    """Lightweight endpoint polled by the UI to check indexing progress."""
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404
    idx = read_index_status(agent_id)
    return jsonify({
        "agent_id":     agent_id,
        "index_status": idx["status"],
        "index_error":  idx.get("error", ""),
        "is_indexed":   agent_is_indexed(agent_id),
    })


# ── File upload as source ─────────────────────────────────────────────────────

def save_upload(notebook_id, email, replace=True):
    """Store the request's file in a notebook and index it. Returns (path, None) or (None, error response).

    The caller checks who owns the notebook.
    """
    if "file" not in request.files:
        return None, (jsonify({"error": "No file provided"}), 400)

    f = request.files["file"]
    if not f.filename:
        return None, (jsonify({"error": "Empty filename"}), 400)

    return store_file(notebook_id, email, f.filename, f.read(MAX_UPLOAD_BYTES + 1), replace)


MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def store_file(notebook_id, email, raw_name, data, replace, copy_to_s3=True):
    from werkzeug.utils import secure_filename
    from pathlib import Path as _Path

    _ALLOWED_EXTENSIONS = {'.pdf', '.txt', '.csv', '.md', '.docx', '.xlsx', '.pptx'}
    # Magic-byte prefixes for allowed binary types
    _MAGIC = {
        b'%PDF': '.pdf',
        b'PK\x03\x04': None,  # ZIP-based: docx/xlsx/pptx — validated by extension
    }

    filename = secure_filename(raw_name)
    if not filename:
        return None, (jsonify({"error": "Invalid filename"}), 400)
    ext = _Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        return None, (jsonify({"error": f"File type not allowed. Permitted: {', '.join(_ALLOWED_EXTENSIONS)}"}), 400)

    if not replace and any(_Path(str(x.get("value", ""))).name.lower() == filename.lower() for x in (get_agent(notebook_id) or {}).get("sources", [])):
        return None, (jsonify({"error": f"'{filename}' is already in this notebook."}), 409)

    if len(data) > MAX_UPLOAD_BYTES:
        return None, (jsonify({"error": "File exceeds 50 MB limit"}), 413)

    # Magic-byte check for binary types
    if ext == '.pdf' and not data.startswith(b'%PDF'):
        return None, (jsonify({"error": "File content does not match declared type"}), 400)
    if ext in {'.docx', '.xlsx', '.pptx'} and not data.startswith(b'PK\x03\x04'):
        return None, (jsonify({"error": "File content does not match declared type"}), 400)

    try:
        if copy_to_s3:
            s3_store.put(email, notebook_id, filename, data)
    except s3_store.S3Error:
        return None, (jsonify({"error": "The file could not be stored. Try again."}), 502)

    save_dir = UPLOADS_DIR / notebook_id
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / filename
    save_path.write_bytes(data)

    add_file_source(notebook_id, str(save_path))

    # Trigger re-index
    mgr = get_agent_manager()
    if mgr:
        mgr.ensure_indexed(notebook_id, force=True)

    return save_path, None


@agent_bp.route("/<agent_id>/upload-source", methods=["POST"])
@require_login
def upload_source_file(agent_id):
    """
    Upload a file (PDF, TXT, CSV, MD) and add it as a source for this agent.
    The file is saved to agent_uploads/<agent_id>/ and the source entry is added.
    """
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404

    save_path, err = save_upload(agent_id, _email())
    if err:
        return err

    return jsonify({
        "message": f"File '{save_path.name}' uploaded and indexing started.",
        "file_path": str(save_path),
    })


# ── Source file read / save ───────────────────────────────────────────────────

@agent_bp.route("/<agent_id>/sources/<int:src_idx>/read", methods=["GET"])
@require_login
def read_source_file(agent_id, src_idx):
    """Read the content of an agent source file for in-place editing."""
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404
    sources = agent.get("sources", [])
    if src_idx < 0 or src_idx >= len(sources):
        return jsonify({"error": "Source index out of range"}), 400
    src = sources[src_idx]
    if src.get("type") != "file":
        return jsonify({"error": "Source is not a file"}), 400

    from pathlib import Path as _Path
    import agents.file_editing_agent as fa

    abs_path = _Path(src["value"]).resolve()
    allowed  = fa._get_allowed_root()
    if not is_notebook_file(agent_id, str(abs_path)):
        return jsonify({"error": "Source not found"}), 404

    rel_path = str(abs_path.relative_to(allowed))
    result   = fa.read_file_content(rel_path)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


def _source_path(agent_id, src_idx):
    """The real path of an uploaded source in the user's own notebook, or None."""
    agent = _owned_agent(agent_id)
    sources = agent.get("sources", []) if agent else []
    if src_idx >= len(sources) or sources[src_idx].get("type") != "file":
        return None
    path = Path(sources[src_idx]["value"])
    return path if is_notebook_file(agent_id, str(path)) and path.is_file() else None


@agent_bp.route("/<agent_id>/sources/<int:src_idx>/markdown", methods=["GET"])
@require_login
def source_markdown(agent_id, src_idx):
    path = _source_path(agent_id, src_idx)
    if not path:
        return jsonify({"error": "Source not found"}), 404
    try:
        return jsonify({"name": path.name, "markdown": source_view.to_markdown(path),
                        "pages": source_view.page_count(path)})
    except source_view.ViewError as e:
        return jsonify({"error": str(e)}), 400


@agent_bp.route("/<agent_id>/sources/<int:src_idx>/pages/<int:number>", methods=["GET"])
@require_login
def source_page(agent_id, src_idx, number):
    path = _source_path(agent_id, src_idx)
    if not path:
        return jsonify({"error": "Source not found"}), 404
    try:
        jpeg, _ = source_view.page_jpeg(path, number)
    except source_view.ViewError as e:
        return jsonify({"error": str(e)}), 400
    return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


# ── Files added in HQ ─────────────────────────────────────────────────────────

@agent_bp.route("/<agent_id>/hq-files", methods=["GET"])
@require_login
def list_hq_files(agent_id):
    """Files the user added in HQ, which are in no notebook yet."""
    from werkzeug.utils import secure_filename
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404
    try:
        files = s3_store.list_hq_files(_email()) or []
    except s3_store.S3Error:
        return jsonify({"error": "Could not reach the file storage. Try again."}), 502
    have = {Path(str(s.get("value", ""))).name.lower() for s in agent.get("sources", [])}
    for f in files:
        f["added"] = secure_filename(f["name"]).lower() in have
    return jsonify({"files": files})


@agent_bp.route("/<agent_id>/hq-files", methods=["POST"])
@require_login
def add_hq_file(agent_id):
    if not _owned_agent(agent_id):
        return jsonify({"error": "Agent not found"}), 404
    name = str((request.get_json(silent=True) or {}).get("name", ""))
    try:
        if name not in {f["name"] for f in s3_store.list_hq_files(_email()) or []}:
            return jsonify({"error": "File not found"}), 404
        data = s3_store.get_hq_file(_email(), name, MAX_UPLOAD_BYTES)
    except s3_store.S3Error:
        return jsonify({"error": "Could not reach the file storage. Try again."}), 502
    if data is None:
        return jsonify({"error": "File exceeds 50 MB limit"}), 413
    # It is already in S3, so a second copy would show twice in HQ.
    path, err = store_file(agent_id, _email(), name, data, replace=False, copy_to_s3=False)
    if err:
        return err
    return jsonify({"message": "Added. Indexing started.", "file": path.name}), 201


@agent_bp.route("/<agent_id>/sources/<int:src_idx>/save", methods=["POST"])
@require_login
def save_source_file(agent_id, src_idx):
    """Save edited content back to an agent source file and re-index."""
    agent = _owned_agent(agent_id)
    if not agent:
        return jsonify({"error": "Agent not found"}), 404
    sources = agent.get("sources", [])
    if src_idx < 0 or src_idx >= len(sources):
        return jsonify({"error": "Source index out of range"}), 400
    src = sources[src_idx]
    if src.get("type") != "file":
        return jsonify({"error": "Source is not a file"}), 400

    from pathlib import Path as _Path
    import agents.file_editing_agent as fa

    abs_path = _Path(src["value"]).resolve()
    allowed  = fa._get_allowed_root()
    if not is_notebook_file(agent_id, str(abs_path)):
        return jsonify({"error": "Source not found"}), 404

    rel_path = str(abs_path.relative_to(allowed))
    data     = request.get_json() or {}
    suffix   = abs_path.suffix.lower()

    if suffix == ".docx":
        result = fa.save_docx_file(rel_path, data.get("paragraphs", []), confirmed=True)
    elif suffix in {".txt", ".md"}:
        result = fa.save_text_file(rel_path, data.get("content", ""), confirmed=True)
    elif suffix == ".csv":
        result = fa.save_csv_file(rel_path, data.get("rows", []), confirmed=True)
    else:
        return jsonify({"error": f"Editing not supported for {suffix}"}), 400

    if not result.get("success"):
        return jsonify(result), 400

    # Re-index this agent after saving
    mgr = get_agent_manager()
    if mgr:
        mgr.ensure_indexed(agent_id, force=True)

    if is_notebook_file(agent_id, str(abs_path)):
        try:
            s3_store.put(_email(), agent_id, abs_path.name, abs_path.read_bytes())
        except s3_store.S3Error:
            return jsonify({"error": "Saved here, but the stored copy was not updated. Save again."}), 502

    return jsonify({"success": True, "message": "Saved and re-indexing started."})


# ── Debug routing ─────────────────────────────────────────────────────────────

@agent_bp.route("/debug/route", methods=["POST"])
@require_login
def debug_routing():
    """Show which agents would be selected for a given query and why."""
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "query field required"}), 400

    mgr = get_agent_manager()
    if not mgr:
        return jsonify({"error": "Agent manager not ready"}), 503

    explanation = mgr.get_routing_debug(query, owner_id=get_current_user_id())
    return jsonify({"query": query, "routing": explanation})
