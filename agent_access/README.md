# Connect a local coding agent to AIVA RAG

The agent searches your AIVA notebooks and does the reasoning itself, so no LLM API key is needed.

1. Sign in to AIVA, open **API keys**, scroll to **Agent access**, create a token (read-only, or read and write to let the agent save notes). Copy it; it is shown once.
2. Add AIVA to the agent as an MCP server (stdio). The config shape is the same for most agents (Claude Code, Gemini CLI, Antigravity, Cursor); put it where that agent keeps its MCP settings:

```json
{
  "mcpServers": {
    "aiva": {
      "command": "python",
      "args": ["/full/path/to/agent_access/aiva_mcp.py"],
      "env": {
        "AIVA_URL": "https://rag.aivafreelancia.in",
        "AIVA_TOKEN": "aiva_..."
      }
    }
  }
}
```

Tools the agent gets: `aiva_list_notebooks`, `aiva_search`, `aiva_list_sources`, `aiva_read_source`, `aiva_add_note`, `aiva_upload_file`, `aiva_create_notebook`, `aiva_index_status`, `aiva_add_link`, `aiva_remove_source`.

Needs Python 3 only (no packages). Revoke a token any time from the same page.

Without MCP, call the REST API directly with `Authorization: Bearer <token>`:
`GET /api/agent/v1/notebooks`, `POST /api/agent/v1/notebooks/<id>/search` with `{"query": "...", "k": 6}`, `POST /api/agent/v1/notebooks/<id>/notes` with `{"title": "...", "text": "..."}`.
Limit: 60 requests a minute per token.
