# routes/mcp_routes.py
"""
The RAG as a remote MCP server (streamable HTTP, stateless): POST /mcp with
"Authorization: Bearer aiva_...". Same tools as agent_access/aiva_mcp.py; each
call goes through /api/agent/v1, so the same checks apply.

Files on the agent's computer cannot be read from here, so aiva_upload_file
returns a 10-minute link the agent sends the file to.
"""

from flask import Blueprint, current_app, jsonify, request
from itsdangerous import URLSafeTimedSerializer

from agent_access import aiva_mcp
from modules import access, agent_tokens

mcp_bp = Blueprint("agent_mcp", __name__)

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
UPLOAD_TOOL = {
    "name": "aiva_upload_file",
    "description": "Upload a file from this computer into an AIVA notebook (pdf, docx, pptx, xlsx, csv, txt, md; up to 50 MB). "
                   "Returns a command to run in a terminal on this computer; the link in it works for 10 minutes. Needs a write token.",
    "inputSchema": {
        "type": "object",
        "properties": {"notebook_id": {"type": "string"}},
        "required": ["notebook_id"],
    },
}
TOOLS = [UPLOAD_TOOL if t["name"] == "aiva_upload_file" else t for t in aiva_mcp.TOOLS]


def upload_tickets():
    return URLSafeTimedSerializer(current_app.secret_key, salt="aiva-upload")


def _call_api(method, path, body=None):
    r = current_app.test_client().open(
        "/api/agent/v1" + path, method=method, json=body,
        headers={"Authorization": request.headers["Authorization"]},
    )
    data = r.get_json(silent=True) or {}
    if r.status_code >= 400:
        raise RuntimeError(f"AIVA answered HTTP {r.status_code}: {data.get('error', '')}")
    return data


def _upload_command(rec, notebook_id):
    if rec["scope"] != "write":
        raise RuntimeError("This token is read-only.")
    _call_api("GET", "/notebooks/" + aiva_mcp.quote(notebook_id) + "/sources")   # checks the owner
    ticket = upload_tickets().dumps({"user": rec["user_id"], "email": rec.get("email", ""),
                                     "token": rec["id"], "nb": notebook_id})
    local = request.host.split(":")[0] in ("localhost", "127.0.0.1")
    url = f"{'http' if local else 'https'}://{request.host}/api/agent/v1/uploads/{ticket}"
    return {"run": f'curl -sS -F "file=@FULL_PATH_OF_THE_FILE" "{url}"',
            "note": "Replace FULL_PATH_OF_THE_FILE. On Windows use curl.exe. Run once per file."}


def _handle(msg, rec):
    """The JSON-RPC reply to one message, or None for a notification."""
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
    if "id" not in msg:
        return None
    method, params = msg.get("method"), msg.get("params")
    params = params if isinstance(params, dict) else {}
    reply = {"jsonrpc": "2.0", "id": msg["id"]}
    if method == "initialize":
        wanted = params.get("protocolVersion")
        reply["result"] = {
            "protocolVersion": wanted if wanted in VERSIONS else VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "aiva-rag", "version": aiva_mcp.VERSION},
        }
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name", ""), params.get("arguments") or {}
        try:
            if name == "aiva_upload_file":
                out = _upload_command(rec, args["notebook_id"])
            else:
                out = aiva_mcp.run_tool(name, args, _call_api)
            reply["result"] = {"content": aiva_mcp.content(out)}
        except KeyError as e:
            reply["result"] = {"content": [{"type": "text", "text": f"Missing input: {e}"}], "isError": True}
        except Exception as e:
            reply["result"] = {"content": [{"type": "text", "text": str(e)}], "isError": True}
    else:
        reply["error"] = {"code": -32601, "message": "Method not found"}
    return reply


@mcp_bp.route("/mcp", methods=["POST"])
def mcp():
    header = request.headers.get("Authorization", "")
    rec = agent_tokens.verify(header[7:].strip()) if header.startswith("Bearer ") else None
    if not rec:
        return jsonify({"error": "Missing or invalid token."}), 401, {"WWW-Authenticate": "Bearer"}
    if not access.email_allowed(rec.get("email")):
        return jsonify({"error": "This account is not allowed."}), 403
    msg = request.get_json(silent=True)
    if isinstance(msg, list) and 0 < len(msg) <= 20:
        out = [r for r in (_handle(m, rec) for m in msg) if r is not None]
    else:
        out = _handle(msg, rec)
    return jsonify(out) if out else ("", 202)
