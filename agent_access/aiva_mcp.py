#!/usr/bin/env python3
"""
AIVA RAG as an MCP server for local coding agents (stdio, no dependencies).

Environment:
  AIVA_URL    base URL of the RAG, e.g. https://rag.aivafreelancia.in
  AIVA_TOKEN  an access token made in the AIVA app (Settings > API keys > Agent access)

Tools: aiva_list_notebooks, aiva_search, aiva_list_sources, aiva_read_source,
aiva_add_note. Search returns passages;
the agent does the reasoning, so no LLM key is needed.
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE = os.environ.get("AIVA_URL", "").rstrip("/")
TOKEN = os.environ.get("AIVA_TOKEN", "")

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
]


def call_api(method, path, body=None):
    req = urllib.request.Request(
        BASE + "/api/agent/v1" + path,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode()).get("error", "")
        except Exception:
            msg = ""
        raise RuntimeError(f"AIVA answered HTTP {e.code}: {msg}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach AIVA: {e.reason}")


def run_tool(name, args):
    if not BASE or not TOKEN:
        raise RuntimeError("Set AIVA_URL and AIVA_TOKEN in the MCP server's environment.")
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
    if name == "aiva_add_note":
        return call_api("POST", f"/notebooks/{args['notebook_id']}/notes",
                        {"title": args.get("title", ""), "text": args["text"]})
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
                "serverInfo": {"name": "aiva-rag", "version": "1.0"},
            })
        elif method == "tools/list":
            reply(msg_id, {"tools": TOOLS})
        elif method == "tools/call":
            p = msg.get("params", {})
            try:
                out = run_tool(p.get("name", ""), p.get("arguments") or {})
                reply(msg_id, {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]})
            except Exception as e:
                reply(msg_id, {"content": [{"type": "text", "text": str(e)}], "isError": True})
        elif method == "ping":
            reply(msg_id, {})
        else:
            reply(msg_id, error={"code": -32601, "message": "Method not found"})


if __name__ == "__main__":
    main()
