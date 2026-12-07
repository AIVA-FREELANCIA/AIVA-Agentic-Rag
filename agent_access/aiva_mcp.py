#!/usr/bin/env python3
"""
AIVA RAG as an MCP server for local coding agents (stdio, no dependencies).

Environment:
  AIVA_URL    base URL of the RAG, e.g. https://rag.aivafreelancia.in
  AIVA_TOKEN  an access token made in the AIVA app (Settings > API keys > Agent access)

Tools: aiva_list_notebooks, aiva_search, aiva_list_sources, aiva_read_source,
aiva_view_page, aiva_add_note, aiva_upload_file, aiva_create_notebook,
aiva_index_status, aiva_add_link, aiva_remove_source. Search returns passages;
the agent does the reasoning, so no LLM key is needed.
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid

VERSION = "1.3"
BASE = os.environ.get("AIVA_URL", "").strip().rstrip("/")
for _page in ("/aiva", "/mcp"):   # easy to paste by mistake
    if BASE.endswith(_page):
        BASE = BASE[:-len(_page)]
TOKEN = os.environ.get("AIVA_TOKEN", "").strip()

TOOLS = [
    {
        "name": "aiva_list_notebooks",
        "description": "List the user's AIVA notebooks (id, name, description, source count).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "aiva_search",
        "description": "Search one AIVA notebook and return the matching passages with their source and score.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
                "query": {"type": "string"},
                "k": {"type": "integer", "description": "Passages to return, 1-20 (default 6)"},
            },
            "required": ["notebook_id", "query"],
        },
    },
    {
        "name": "aiva_list_sources",
        "description": "List the sources (files, URLs, notes) in one AIVA notebook, with their ids.",
        "inputSchema": {
            "type": "object",
            "properties": {"notebook_id": {"type": "string"}},
            "required": ["notebook_id"],
        },
    },
    {
        "name": "aiva_read_source",
        "description": "Read the text of one source. Long sources come in parts: if next_offset is not null, call again with it as offset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
                "source_id": {"type": "string", "description": "From aiva_list_sources"},
                "offset": {"type": "integer", "description": "Character to start at (default 0)"},
                "limit": {"type": "integer", "description": "Characters to return, up to 50000 (default 20000)"},
            },
            "required": ["notebook_id", "source_id"],
        },
    },
    {
        "name": "aiva_view_page",
        "description": "See one page of a PDF source as a picture. Use it for images, diagrams, tables and scanned pages, then save what you read with aiva_add_note so it becomes searchable.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
                "source_id": {"type": "string", "description": "From aiva_list_sources"},
                "page": {"type": "integer", "description": "Page number, from 1 (default 1)"},
            },
            "required": ["notebook_id", "source_id"],
        },
    },
    {
        "name": "aiva_add_note",
        "description": "Save text (findings, decisions, code context) into an AIVA notebook. Needs a write token.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
                "title": {"type": "string"},
                "text": {"type": "string"},
            },
            "required": ["notebook_id", "text"],
        },
    },
    {
        "name": "aiva_upload_file",
        "description": "Upload one file from this computer into an AIVA notebook (pdf, docx, pptx, xlsx, csv, txt, md; up to 50 MB). Call once per file. A file name already in the notebook is refused. Needs a write token.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
                "path": {"type": "string", "description": "Full path of the file on this computer"},
            },
            "required": ["notebook_id", "path"],
        },
    },
    {
        "name": "aiva_create_notebook",
        "description": "Create a new, empty AIVA notebook. Needs a write token.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "aiva_index_status",
        "description": "Show which of a notebook's sources are searchable, still indexing, or have no readable text (usually a scanned file).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
            },
            "required": ["notebook_id"],
        },
    },
    {
        "name": "aiva_add_link",
        "description": "Add a web page to an AIVA notebook by its address. Needs a write token.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
                "url": {"type": "string"},
            },
            "required": ["notebook_id", "url"],
        },
    },
    {
        "name": "aiva_remove_source",
        "description": "Permanently delete one file, note or link from an AIVA notebook, including its stored copy. Ask the user to confirm first. Needs a write token.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "notebook_id": {"type": "string"},
                "source_id": {"type": "string", "description": "From aiva_list_sources"},
            },
            "required": ["notebook_id", "source_id"],
        },
    },
]


FILE_TYPES = (".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md")
MAX_FILE_BYTES = 50 * 1024 * 1024


def call_api(method, path, body=None, raw=None, content_type="application/json", timeout=60):
    req = urllib.request.Request(
        BASE + "/api/agent/v1" + path,
        data=raw if raw is not None else json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Authorization": "Bearer " + TOKEN, "Content-Type": content_type, "User-Agent": "aiva-mcp/1.1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode()).get("error", "")
        except Exception:
            msg = ""
        raise RuntimeError(f"AIVA answered HTTP {e.code}: {msg}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach AIVA: {e.reason}")


def upload_file(notebook_id, path):
    path = os.path.expanduser(path)
    name = os.path.basename(path)
    if not os.path.isfile(path):
        raise RuntimeError("File not found: " + path)
    if not name.lower().endswith(FILE_TYPES):
        raise RuntimeError("File type not allowed. Use: " + ", ".join(FILE_TYPES))
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise RuntimeError("File is larger than 50 MB.")
    with open(path, "rb") as f:
        data = f.read()
    b = uuid.uuid4().hex
    head = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n")
    return call_api("POST", f"/notebooks/{notebook_id}/files",
                    raw=head.encode() + data + f"\r\n--{b}--\r\n".encode(),
                    content_type="multipart/form-data; boundary=" + b, timeout=300)


def quote(value):
    return urllib.parse.quote(str(value), safe="")


def content(out):
    """MCP content for a tool's result; a page picture is sent as an image."""
    out = dict(out)
    image = out.pop("image_base64", None)
    parts = [{"type": "text", "text": json.dumps(out, indent=2)}]
    if image:
        parts.insert(0, {"type": "image", "data": image, "mimeType": "image/jpeg"})
    return parts


def run_tool(name, args, call_api=call_api):
    if call_api is globals()["call_api"] and not (BASE and TOKEN):
        raise RuntimeError("Set AIVA_URL and AIVA_TOKEN in the MCP server's environment.")
    args = {k: quote(v) if k in ("notebook_id", "source_id") else v for k, v in args.items()}
    if name == "aiva_list_notebooks":
        return call_api("GET", "/notebooks")
    if name == "aiva_search":
        return call_api("POST", f"/notebooks/{args['notebook_id']}/search",
                        {"query": args["query"], "k": args.get("k", 6)})
    if name == "aiva_list_sources":
        return call_api("GET", f"/notebooks/{args['notebook_id']}/sources")
    if name == "aiva_read_source":
        qs = urllib.parse.urlencode({p: args[p] for p in ("offset", "limit") if p in args})
        return call_api("GET", f"/notebooks/{args['notebook_id']}/sources/{args['source_id']}?{qs}")
    if name == "aiva_view_page":
        return call_api("GET", f"/notebooks/{args['notebook_id']}/sources/{args['source_id']}/pages/{int(args.get('page', 1))}")
    if name == "aiva_add_note":
        return call_api("POST", f"/notebooks/{args['notebook_id']}/notes",
                        {"title": args.get("title", ""), "text": args["text"]})
    if name == "aiva_upload_file":
        return upload_file(args["notebook_id"], args["path"])
    if name == "aiva_create_notebook":
        return call_api("POST", "/notebooks", {"name": args["name"], "description": args.get("description", "")})
    if name == "aiva_index_status":
        return call_api("GET", f"/notebooks/{args['notebook_id']}/status")
    if name == "aiva_add_link":
        return call_api("POST", f"/notebooks/{args['notebook_id']}/links", {"url": args["url"]})
    if name == "aiva_remove_source":
        return call_api("DELETE", f"/notebooks/{args['notebook_id']}/sources/{args['source_id']}")
    raise RuntimeError("Unknown tool: " + name)


def reply(msg_id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")   # Windows defaults to another encoding
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:          # notifications need no reply
            continue
        if method == "initialize":
            reply(msg_id, {
                "protocolVersion": msg.get("params", {}).get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "aiva-rag", "version": VERSION},
            })
        elif method == "tools/list":
            reply(msg_id, {"tools": TOOLS})
        elif method == "tools/call":
            p = msg.get("params", {})
            try:
                out = run_tool(p.get("name", ""), p.get("arguments") or {})
                reply(msg_id, {"content": content(out)})
            except Exception as e:
                reply(msg_id, {"content": [{"type": "text", "text": str(e)}], "isError": True})
        elif method == "ping":
            reply(msg_id, {})
        else:
            reply(msg_id, error={"code": -32601, "message": "Method not found"})


if __name__ == "__main__":
    main()
