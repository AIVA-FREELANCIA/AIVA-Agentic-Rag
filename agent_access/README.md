# Connect a local coding agent to AIVA RAG

The agent searches your AIVA notebooks and does the reasoning itself, so no LLM API key is needed.

1. Sign in to AIVA, open **API keys**, scroll to **Agent access**, create a token (read-only, or read and write to let the agent save notes). Copy it; it is shown once.
2. Add the remote MCP server `https://rag.aivafreelancia.in/mcp` with the header `Authorization: Bearer aiva_...`. Nothing to install. (`/aiva` is the web page, not an MCP address.)

   - Claude Code: `claude mcp add --transport http aiva https://rag.aivafreelancia.in/mcp --header "Authorization: Bearer aiva_..."`
   - Antigravity (`mcp_config.json`): `{"mcpServers": {"aiva": {"serverUrl": "https://rag.aivafreelancia.in/mcp", "headers": {"Authorization": "Bearer aiva_..."}}}}`
   - Codex (`config.toml`): `[mcp_servers.aiva]`, `url = "https://rag.aivafreelancia.in/mcp"`, `bearer_token_env_var = "AIVA_TOKEN"`

Or run the script on your computer instead. Add AIVA to the agent as an MCP server (stdio). The config shape is the same for most agents (Claude Code, Gemini CLI, Antigravity, Cursor); put it where that agent keeps its MCP settings:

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

Tools the agent gets: `aiva_list_notebooks`, `aiva_search`, `aiva_list_sources`, `aiva_read_source`, `aiva_view_page`, `aiva_add_note`, `aiva_upload_file`, `aiva_create_notebook`, `aiva_index_status`, `aiva_add_link`, `aiva_remove_source`.

The script needs Python 3 only (no packages). Revoke a token any time from the same page.

Without MCP, call the REST API directly with `Authorization: Bearer <token>`:
`GET /api/agent/v1/notebooks`, `POST /api/agent/v1/notebooks/<id>/search` with `{"query": "...", "k": 6}`, `POST /api/agent/v1/notebooks/<id>/notes` with `{"title": "...", "text": "..."}`.
Limit: 60 requests a minute per token.
