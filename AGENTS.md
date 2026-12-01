<!-- vault-sync:start (generated from Obsidian; edit the vault note, not this block) -->
# Agent Brief - AIVA Agentic RAG

Rules every coding agent follows in this repo. Shared rules live in Rules (vault note) and are not repeated here.

## Before you start
- Read Handoff - AIVA Agentic RAG (vault note) and Lessons (vault note).
- `git fetch` first; stop if `origin/main` moved under you.

## Build and test
- Python 3.11.9. `python -m venv .venv`, `.venv\Scripts\pip install -r requirements.txt`, run `python app.py` (or `start-kb-bot.ps1`).
- Not verified: there is no test suite in the repo. Check `/api/health` and one real question after changes.

## Must never
- Never commit secrets (`HF_API_KEY`, `GROQ_API_KEY`, `FLASK_SECRET_KEY`, `.env`, uploaded client documents, `embedding/` indexes).
- Never push to `main` without Jothik's go-ahead: production on Render follows it (not verified whether auto-deploy is on).
- Keep `render.yaml` working on the free plan (1 worker, CPU-only; no CUDA packages).

## Conventions
- Agent logic in `agents/`, shared services in `modules/`, HTTP in `routes/`.
- Production LLM is Groq; keep LM Studio/Ollama paths as local options only.

## Ship / release
- Push `main` (after go-ahead) → Render service `aiva-rag`. Verify https://aiva-agentic-rag.onrender.com/api/health shows the new commit as `version`.

## Before you stop
- Update Handoff - AIVA Agentic RAG (vault note).
<!-- vault-sync:end -->
