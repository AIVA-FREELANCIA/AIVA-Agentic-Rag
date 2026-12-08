import json
import time
import os
import re
import hashlib
import traceback
import logging
from pathlib import Path
from urllib.parse import urljoin  # ✅ needed for _embed_url

from flask import Blueprint, jsonify, request, Response, stream_with_context

from modules.conversation import detect_casual_conversation
from modules.search import intelligent_document_search, analyze_query_for_page_number
from modules.response_generator import (
    generate_prompt_based_on_mode,
    build_context_from_results,
    format_sources_for_response,
    detect_follow_up_query
)
from modules.utils import (
    find_mentioned_document,
    format_loaded_documents_response,
    is_query_about_documents,
)
from modules.auth import require_login, get_current_user_id, visible_documents
from modules import user_keys
from app_state import get_system_state, get_active_llm, get_user_context_manager
from config import PAGE_SPECIFIC_TEMPLATE, config as app_config

# Agentic RAG components (imported lazily so missing deps don't crash the app)
try:
    from agents.context_evaluator import evaluate_context_quality
    from agents.query_rewriter import rewrite_query
    _AGENTIC_AVAILABLE = True
except Exception as _e:
    _AGENTIC_AVAILABLE = False
    logging.getLogger(__name__).warning(
        "Agentic RAG components unavailable (%s) — falling back to single-pass.", _e
    )

chat_bp = Blueprint('chat', __name__, url_prefix='/')
logger = logging.getLogger(__name__)

# ==================================
# Global threshold for "strong" hits
# ==================================
DOC_RELEVANCE_THRESHOLD = 0.7


def get_managers_and_llm():
    import time as _t
    state_data = get_system_state()
    system_initialized, initialization_error, doc_manager, context_manager, _, _, _ = state_data
    if not system_initialized and not initialization_error:
        # Give the background init thread a brief chance to finish, but never
        # hold the request thread for long — with 1 worker × 2 threads, a long
        # wait here blocks half the server's capacity (including health checks).
        deadline = _t.time() + 2
        while _t.time() < deadline:
            _t.sleep(0.5)
            state_data = get_system_state()
            system_initialized, initialization_error, doc_manager, context_manager, _, _, _ = state_data
            if system_initialized or initialization_error:
                break
    if not system_initialized:
        msg = initialization_error or "System is still starting — please refresh and try again"
        logger.warning("Chat request while system not initialized: %s", msg)
        return None, None, None, msg
    # The user's own key wins; otherwise the server default.
    active_llm = user_keys.build_llm(get_current_user_id(), getattr(app_config, "LM_STUDIO_MAX_TOKENS", 2048))
    if active_llm is None:
        active_llm, _ = get_active_llm()
    # Per-user conversation memory: never hand out the shared global context.
    context_manager = get_user_context_manager(get_current_user_id())
    return visible_documents(doc_manager), context_manager, active_llm, None


def _llm_invoke(prompt):
    """Invoke LLM: the user's own key if they set one (no fallback to ours), else LM Studio → Groq."""
    own = user_keys.build_llm(get_current_user_id(), app_config.LM_STUDIO_MAX_TOKENS)
    if own is not None:
        return own.invoke(prompt), "user_key"
    active_llm, backend = get_active_llm()
    if active_llm is None:
        raise RuntimeError("No LLM available (LM Studio offline and Groq not configured).")
    try:
        return active_llm.invoke(prompt), backend
    except Exception as primary_err:
        # Connection error → try Groq immediately
        if "connect" in str(primary_err).lower() or "timeout" in str(primary_err).lower():
            from app_state import _groq_llm
            import app_state as _as
            if app_config.GROQ_API_KEY and app_config.GROQ_API_KEY != "your_groq_api_key_here":
                if _as._groq_llm is None:
                    from langchain_openai import ChatOpenAI as _CO
                    _as._groq_llm = _CO(
                        model=app_config.GROQ_MODEL,
                        temperature=0.1,
                        base_url=app_config.GROQ_BASE_URL,
                        api_key=app_config.GROQ_API_KEY,
                        max_tokens=app_config.LM_STUDIO_MAX_TOKENS,
                    )
                return _as._groq_llm.invoke(prompt), "groq"
        raise


def _chunk_to_text(chunk) -> str:
    """Extract plain text from a streamed LLM chunk (AIMessageChunk or str)."""
    content = getattr(chunk, 'content', None)
    if content is None:
        return str(chunk)
    if isinstance(content, list):  # some providers stream content blocks
        return "".join(
            part.get('text', '') if isinstance(part, dict) else str(part)
            for part in content
        )
    return content


def _llm_stream(prompt):
    """Stream LLM: the user's own key if they set one (no fallback to ours), else LM Studio → Groq."""
    own = user_keys.build_llm(get_current_user_id(), app_config.LM_STUDIO_MAX_TOKENS)
    if own is not None:
        for chunk in own.stream(prompt):
            yield _chunk_to_text(chunk), "user_key"
        return
    active_llm, backend = get_active_llm()
    if active_llm is None:
        raise RuntimeError("No LLM available (LM Studio offline and Groq not configured).")
    try:
        for chunk in active_llm.stream(prompt):
            yield _chunk_to_text(chunk), backend
    except Exception as primary_err:
        if "connect" in str(primary_err).lower() or "timeout" in str(primary_err).lower():
            import app_state as _as
            if app_config.GROQ_API_KEY and app_config.GROQ_API_KEY != "your_groq_api_key_here":
                if _as._groq_llm is None:
                    from langchain_openai import ChatOpenAI as _CO
                    _as._groq_llm = _CO(
                        model=app_config.GROQ_MODEL,
                        temperature=0.1,
                        base_url=app_config.GROQ_BASE_URL,
                        api_key=app_config.GROQ_API_KEY,
                        max_tokens=app_config.LM_STUDIO_MAX_TOKENS,
                    )
                for chunk in _as._groq_llm.stream(prompt):
                    yield _chunk_to_text(chunk), "groq"
                return
        raise


def _friendly_llm_error(exc: Exception) -> str:
    """Turn LM Studio/LangChain errors into actionable messages for the UI."""
    msg = str(exc)
    lower = msg.lower()
    if user_keys.get_active(get_current_user_id()):
        if "401" in lower or "403" in lower or "invalid" in lower and "key" in lower:
            return "Your API key was rejected by the provider. Check it in Settings > API keys."
        return f"Your provider returned an error: {msg[:300]}"
    if "system memory" in lower or "requires more" in lower and "memory" in lower:
        return (
            "LM Studio ran out of RAM while generating a reply. "
            "Close other apps, restart LM Studio, "
            "or load a smaller model and update LLM_MODEL in your .env."
        )
    if "connection" in lower or "refused" in lower:
        return (
            "Cannot reach LM Studio. Open LM Studio, load the model "
            f"`{app_config.LLM_MODEL}`, and start the local server on port 1234."
        )
    return msg


def _split_by_relevance(results, threshold: float = DOC_RELEVANCE_THRESHOLD):
    """
    Split results into:
    - high_relevance: relevance_score >= threshold
    - low_relevance:  relevance_score <  threshold
    """
    high, low = [], []
    for d in results:
        score = d.metadata.get("relevance_score", 0.0)
        if score >= threshold:
            high.append(d)
        else:
            low.append(d)
    return high, low


# =========================
# Image URL + scoring utils
# =========================

def _embed_url(doc_name: str, rel_path: str) -> str:
    """
    Build a fully-qualified URL for an embedding asset using the current request host.
    Example: http://127.0.0.1:9072/embedding/<doc_name>/<rel_path>
    """
    # Normalize the relative path
    rel_path = rel_path.lstrip('/\\')
    if not rel_path.lower().startswith(('images/', 'tables/')):
        rel_path = f"images/{rel_path}"

    # Build a path relative to the API root, then join with request.host_url to add scheme+host+port
    rel = f"embedding/{doc_name}/{rel_path}"
    return urljoin(request.host_url, rel)


def _normalize_tokens(text: str) -> set:
    text = (text or "").lower()
    text = re.sub(r'[^a-z0-9\u0c00-\u0c7f\s]', ' ', text)
    toks = [t for t in text.split() if len(t) > 1]
    return set(toks)


def _clean_caption_text(text: str | None) -> str:
    """
    Remove markdown image tags and image-ish/kbase URLs from captions.
    Falls back to trimmed plain text.
    """
    if not text:
        return ""
    return _strip_external_image_links(text)


def _text_fields_from_image_meta(m: dict) -> str:
    fields = []
    for k in (
        "caption", "title", "alt", "ocr_text", "context_text", "text", "description",
        "filename", "relative_path", "image_relative_path", "source_url"
    ):
        v = m.get(k)
        if isinstance(v, str) and v.strip():
            fields.append(v)
    return " ".join(fields)


def _image_type_hint_score(query_tokens: set, meta_text: str) -> float:
    score = 0.0
    mt = (meta_text or "").lower()
    if any(x in query_tokens for x in {"table", "tabular", "excel"}):
        if "table" in mt:
            score += 1.0
    if any(x in query_tokens for x in {"screenshot", "login", "ui", "screen"}):
        if any(w in mt for w in ["screenshot", "screen", "ui", "login"]):
            score += 0.8
    return score


def _score_image_meta(m: dict, query_tokens: set) -> float:
    """
    Relative scoring *within* the already context-filtered images.
    Docs and pages are filtered earlier, so here we just rank by semantic match.
    """
    score = 0.0
    meta_text = _text_fields_from_image_meta(m)
    meta_tokens = _normalize_tokens(meta_text)
    if meta_tokens:
        overlap = query_tokens.intersection(meta_tokens)
        score += min(len(overlap), 6) * 1.0
    score += _image_type_hint_score(query_tokens, meta_text)
    return score


# Full metadata cache from images_metadata.json, invalidated when the file's
# mtime changes (e.g. after a document is re-embedded).
_IMAGES_FULLMETA_CACHE: dict[str, tuple[float, list[dict]]] = {}  # {doc_name: (mtime, [meta dicts])}


def _load_images_fullmeta_for_doc(doc_name: str) -> list[dict]:
    """
    Load and cache the full list of image metadata dicts for a document
    from images_metadata.json.

    Each item typically has:
      - filename
      - relative_path
      - display_page / page
      - caption / context_text / ocr_text
      - etc.
    """
    manifest_file = Path(app_config.EMBEDDINGS_DIR) / doc_name / "images" / "images_metadata.json"
    try:
        mtime = manifest_file.stat().st_mtime
    except OSError:
        mtime = 0.0

    cached = _IMAGES_FULLMETA_CACHE.get(doc_name)
    if cached and cached[0] == mtime:
        return cached[1]

    meta_list: list[dict] = []
    try:
        if manifest_file.exists():
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                meta_list = [m for m in data if isinstance(m, dict)]
    except Exception as e:
        logger.warning(f"Failed to load full image metadata for {doc_name}: {e}")

    _IMAGES_FULLMETA_CACHE[doc_name] = (mtime, meta_list)
    return meta_list

def _select_ordered_images(
    user_message: str,
    all_results,
    limit: int = 6,
    context_results=None
):
    """
    Select images based on the FINAL text context:

    1. Determine which docs + pages are in `context_results`.
    2. Load ALL images for those docs from images_metadata.json.
    3. Prefer images on the same pages as the context.
    4. If none found for those pages, fall back to any page in those docs.
    5. Rank by semantic match against the user query, then return up to `limit`.

    NOTE: We deliberately do NOT rely only on image chunks appearing
    in `all_results` because that would cap us to a single image even
    when a page actually has multiple images.
    """
    if not context_results:
        return []

    # 1) Determine which documents & pages belong to the final context
    context_docs: set[str] = set()
    context_pages: set[int] = set()

    for d in context_results:
        meta = d.metadata or {}
        doc_name = (
            meta.get('source_document')
            or meta.get('document')
            or meta.get('document_name')
            or meta.get('doc_name')
        )
        if doc_name:
            context_docs.add(doc_name)

        page_val = None
        for k in ("display_page", "page", "page_number", "page_num", "display_page_num"):
            v = meta.get(k)
            if isinstance(v, int):
                page_val = v
                break
            if isinstance(v, str) and v.isdigit():
                page_val = int(v)
                break
        if page_val is not None:
            context_pages.add(page_val)

    if not context_docs:
        return []

    # 2) Collect candidate images from images_metadata.json
    def _collect_from_docs(allowed_pages: set[int] | None):
        cand_local = []
        for doc_name in context_docs:
            fullmeta = _load_images_fullmeta_for_doc(doc_name)
            if not fullmeta:
                continue

            for m in fullmeta:
                # figure out which page this image belongs to
                page_val = None
                for k in ("display_page", "page", "page_number", "page_num", "display_page_num"):
                    v = m.get(k)
                    if isinstance(v, int):
                        page_val = v
                        break
                    if isinstance(v, str) and v.isdigit():
                        page_val = int(v)
                        break

                # page filter if provided
                if allowed_pages and page_val is not None and page_val not in allowed_pages:
                    continue

                rel = m.get("relative_path") or m.get("image_relative_path")
                filename = m.get("filename")
                if not rel and filename:
                    # best-effort fallback
                    rel = f"images/{filename}"
                if not rel:
                    continue

                url = _embed_url(doc_name, rel)

                cand_local.append({
                    "doc_name": doc_name,
                    "relative_path": rel,
                    "display_page": page_val if page_val is not None else 1,
                    "md_index": m.get("md_index"),
                    "alt": m.get("alt") or "",
                    "context_text": _clean_caption_text(
                        m.get("context_text") or m.get("caption") or m.get("description")
                    ),
                    "ocr_text": m.get("ocr_text") or "",
                    "source_url": m.get("source_url"),
                    "filename": filename or os.path.basename(rel),
                    "__meta": m,
                    "url": url,
                })
        return cand_local

    # First pass: same docs + same pages as context (if we know the pages)
    candidates = []
    if context_pages:
        candidates = _collect_from_docs(context_pages)

    # Fallback: if that yields nothing, relax page restriction to any page in those docs
    if not candidates:
        candidates = _collect_from_docs(None)

    if not candidates:
        return []

    # 3) Rank by semantic similarity against the query
    qtokens = _normalize_tokens(user_message)
    scored = []
    for c in candidates:
        score = _score_image_meta(c["__meta"], qtokens)
        scored.append((score, c))

    def _key(item):
        score, c = item
        mdi = c["md_index"]
        mdi_key = 10**9 if mdi is None else mdi
        return (-score, c["doc_name"], c["display_page"], mdi_key)

    scored.sort(key=_key)

    # 4) Trim to `limit` and strip internal __meta
    out = []
    for _, c in scored[:limit]:
        out.append({
            "url": c["url"],
            "doc_name": c["doc_name"],
            "relative_path": c["relative_path"],
            "display_page": c["display_page"],
            "md_index": c["md_index"],
            "alt": c["alt"] or "",
            "context_text": c["context_text"] or "",
            "filename": c["filename"],
        })
    return out




def _build_blocks(response_text: str, images: list[dict]):
    paras = [p.strip() for p in re.split(r'\n\s*\n+', response_text or "") if p.strip()]
    blocks = []
    img_idx = 0
    for p in paras:
        blocks.append({"type": "text", "content": p})
        if img_idx < len(images):
            blocks.append({"type": "image", **images[img_idx]})
            img_idx += 1
    while img_idx < len(images):
        blocks.append({"type": "image", **images[img_idx]})
        img_idx += 1
    return blocks


# =======================
# Streaming sanitization
# =======================

_MD_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]+\)')
_MD_LINK_KBASE_RE = re.compile(
    r'\[[^\]]*\]\((?P<url>https?://[^\s)]+(?:download/attachments|/attachments/)[^\s)]*)\)',
    re.IGNORECASE
)
_ANY_IMGISH_URL_RE = re.compile(
    r'(https?://[^\s)]+(?:\.(?:png|jpe?g|gif|webp|bmp|svg)(?:\?[^\s)]*)?|\?api=v2|download/attachments/[^\s)]*))',
    re.IGNORECASE
)


def _strip_external_image_links(text: str) -> str:
    if not text:
        return text
    text = _MD_IMG_RE.sub('', text)
    text = _MD_LINK_KBASE_RE.sub('', text)
    text = _ANY_IMGISH_URL_RE.sub('', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _incremental_sanitizer():
    raw_so_far = ""
    clean_so_far = ""

    IMG_START_RE = re.compile(r'!\[[^\]]*?\]\([^\)]*?$')
    LINK_START_RE = re.compile(r'\[[^\]]*?\]\([^\)]*?$')

    def feed(chunk: str) -> str:
        nonlocal raw_so_far, clean_so_far
        if not chunk:
            return ""
        raw_so_far += str(chunk)

        sanitized_full = _strip_external_image_links(raw_so_far)
        tentative_delta = sanitized_full[len(clean_so_far):]

        tail = sanitized_full
        holdback_from = None

        m1 = IMG_START_RE.search(raw_so_far)
        m2 = LINK_START_RE.search(raw_so_far)
        for m in (m1, m2):
            if m:
                start_idx_in_raw = m.start()
                emitted_len_est = len(clean_so_far)
                if start_idx_in_raw >= emitted_len_est:
                    holdback_from = emitted_len_est
                    break

        if holdback_from is not None:
            tentative_delta = ""

        if tentative_delta:
            clean_so_far += tentative_delta
            return tentative_delta
        return ""

    return feed


# ==============
# Agentic RAG helpers
# ==============

def _fingerprint(doc) -> str:
    """Stable content fingerprint for deduplication across iterations."""
    text = getattr(doc, 'page_content', '') or ''
    return hashlib.md5(text[:200].encode('utf-8', errors='ignore')).hexdigest()


def _merge_deduplicate(existing: list, new_docs: list) -> list:
    """Merge two result lists, keeping first occurrence of each unique chunk."""
    seen = {_fingerprint(d) for d in existing}
    merged = list(existing)
    for d in new_docs:
        fp = _fingerprint(d)
        if fp not in seen:
            seen.add(fp)
            merged.append(d)
    return merged


def _agentic_retrieve(
    user_message: str,
    doc_manager,
    context_manager,
    search_docs_list: list,
    is_fast: bool,
) -> tuple:
    """
    Agentic retrieval loop: retrieve → evaluate → (rewrite → retrieve again) × N.

    Returns:
        (accumulated_results, agentic_trace)

        accumulated_results — merged, deduplicated list of LangChain Documents.
        agentic_trace       — list of per-iteration dicts for the debug panel.
    """
    max_iterations  = getattr(app_config, 'MAX_AGENTIC_ITERATIONS', 3)
    min_confidence  = getattr(app_config, 'MIN_CONTEXT_CONFIDENCE', 0.65)
    debug           = getattr(app_config, 'DEBUG_AGENTIC_TRACE', True)

    accumulated: list = []
    agentic_trace: list = []
    current_query = user_message

    for iteration in range(max_iterations):
        # ── Retrieve ──────────────────────────────────────────────────────────
        iter_results, _ = intelligent_document_search(
            current_query,
            doc_manager,
            k=15,
            fast=is_fast,
            selected_documents=search_docs_list,
            context_manager=context_manager,
        )

        # ── Merge & deduplicate ───────────────────────────────────────────────
        accumulated = _merge_deduplicate(accumulated, iter_results)

        # ── Evaluate ──────────────────────────────────────────────────────────
        if _AGENTIC_AVAILABLE:
            evaluation = evaluate_context_quality(
                user_message,
                accumulated,
                iteration=iteration,
                min_confidence=min_confidence,
            )
        else:
            # Fallback: assume sufficient if we got enough chunks
            sufficient = len(accumulated) >= 3
            evaluation = {
                "sufficient":   sufficient,
                "confidence":   0.7 if sufficient else 0.3,
                "reason":       "Agentic evaluator not available; using chunk-count heuristic.",
                "missing_information":      [],
                "recommended_next_queries": [],
                "should_retry": not sufficient,
                "chunk_count":  len(accumulated),
                "coverage_score": 0.5,
                "duplicate_ratio": 0.0,
            }

        trace_entry = {
            "iteration":        iteration + 1,
            "query_used":       current_query,
            "chunks_retrieved": len(iter_results),
            "total_chunks":     len(accumulated),
            "evaluation":       evaluation,
        }
        agentic_trace.append(trace_entry)

        if debug:
            logger.info(
                "[Agentic] iter=%d  query=%r  chunks=%d  confident=%s  conf=%.2f  reason=%s",
                iteration + 1, current_query, len(accumulated),
                evaluation["sufficient"], evaluation["confidence"],
                evaluation["reason"]
            )

        # ── Decision ──────────────────────────────────────────────────────────
        if evaluation["sufficient"]:
            break

        if not evaluation.get("should_retry", False) or iteration == max_iterations - 1:
            break

        # ── Rewrite ───────────────────────────────────────────────────────────
        if _AGENTIC_AVAILABLE:
            rewritten = rewrite_query(
                user_message,
                context_manager=context_manager,
                evaluation=evaluation,
                iteration=iteration,
            )
            current_query = rewritten["rewritten_query"]
            trace_entry["rewritten_to"] = current_query
            trace_entry["rewrite_strategy"] = rewritten.get("search_strategy", "semantic")

            if debug:
                logger.info(
                    "[Agentic] Rewriting query → %r  strategy=%s  reason=%s",
                    current_query, rewritten.get("search_strategy"), rewritten.get("reasoning")
                )
        else:
            # Can't rewrite — no point in another identical retrieval
            break

    return accumulated, agentic_trace


# ==============
# ReAct Agent Chat (LLM-controlled retrieval loop)
# ==============

def _react_agent_chat(user_message: str, doc_manager, context_manager, data: dict):
    """
    Agentic RAG mode where the LLM drives retrieval itself via tools
    (search_knowledge_base / get_document_pages / list_available_documents),
    reflecting on observations and reformulating queries until it can give a
    grounded, cited answer. Enabled per-request with {"agent_mode": "react"}.
    """
    from agents.react_agent import agent_query_loop

    t0 = time.time()

    # Short conversation history for the agent's context
    history_lines = []
    for ex in getattr(context_manager, 'conversation_history', [])[-4:]:
        history_lines.append(f"User: {ex.question}\nAssistant: {ex.answer[:300]}")
    history_str = "\n".join(history_lines)

    def _invoke(messages):
        result, _backend = _llm_invoke(messages)
        return result

    max_iters = int(getattr(app_config, 'MAX_REACT_ITERATIONS', 5))
    try:
        answer, trace, sources = agent_query_loop(
            user_message, history_str, doc_manager, context_manager,
            llm_invoke=_invoke, max_iterations=max_iters,
        )
    except Exception as e:
        logger.error(f"ReAct agent failed: {e}\n{traceback.format_exc()}")
        msg = f"Agent error: {e}"
        return jsonify({
            'response': msg, 'query_type': 'react_agent_error', 'sources': [],
            'processing_time': round(time.time() - t0, 2), 'images': [],
            'blocks': [{"type": "text", "content": msg}],
            'agentic_trace': [], 'retrieval_mode': 'react-agent',
        }), 200

    context_manager.add_exchange(question=user_message, answer=answer,
                                 sources=[], context_used='', query_type='react_agent')
    return jsonify({
        'response': answer,
        'query_type': 'react_agent',
        'sources': sources,
        'processing_time': round(time.time() - t0, 2),
        'images': [],
        'blocks': [{"type": "text", "content": answer}],
        'agentic_trace': trace,
        'retrieval_mode': 'react-agent',
    })


# ==============
# Notebook Chat
# ==============

_NOTEBOOK_PROMPT = """\
You are AIVA, an intelligent assistant. The user is chatting with their notebook \
named "{notebook_name}", which contains these source files: {files}. \
If the user refers to the notebook by a similar name, they mean this notebook. \
Answer the question below using ONLY the context retrieved from the notebook. \
If the user asks what the notebook contains or what is inside it, describe the \
files and the topics covered in the context. \
If the answer is not found in the context, say so clearly — do not guess.

{context}

Question: {question}

Answer:"""

# Short greetings / pleasantries — answered directly, no retrieval needed
_NB_GREETING_RE = re.compile(
    r"^(hi+|hii+|hello+|hey+|yo|hola|good\s+(morning|afternoon|evening)|"
    r"how\s+are\s+you|thanks?(\s+you)?|thank\s+you|ok(ay)?|bye|good\s*night)[\s!.?]*$",
    re.IGNORECASE,
)

# Questions about the notebook itself ("what is inside test 1", "list the files")
_NB_META_RE = re.compile(
    r"(what(?:'s|\s+is)?\s+(?:there\s+)?(?:inside|in)\b"
    r"|contents?\s+of"
    r"|what\s+.*\bcontain"
    r"|list\s+(?:the\s+)?(files|sources|documents)"
    r"|what\s+do(?:es)?\s+(?:this|the|it|you)\b.*\b(have|know|contain)"
    r"|summar(?:y|ise|ize))",
    re.IGNORECASE,
)


def _notebook_chat(notebook_id: str, user_message: str, context_manager, llm, data: dict):
    """Handle a chat request scoped to a specific notebook (agent)."""
    from app_state import get_agent_manager
    from agents.agent_registry import get_agent_for_owner
    from modules.auth import get_current_user_id

    # Ownership check: a user can only chat with their own notebooks.
    # Foreign and nonexistent notebooks both return 404 so notebook ids
    # belonging to other users cannot be probed.
    user_id = get_current_user_id()
    agent = get_agent_for_owner(notebook_id, user_id)
    if agent is None:
        return jsonify({'error': 'Notebook not found'}), 404

    if not agent.get('enabled', True):
        return jsonify({'error': 'This notebook is not available'}), 403

    mgr = get_agent_manager()
    if mgr is None:
        return jsonify({'error': 'Agent manager not ready'}), 503

    stream_requested = data.get('stream', False)
    if isinstance(stream_requested, str):
        stream_requested = stream_requested.lower() in ['true', '1', 'yes']

    # Human-readable list of this notebook's source files
    from pathlib import Path as _P
    nb_files = []
    for s in agent.get('sources', []):
        v = str(s.get('value', ''))
        nb_files.append(_P(v).name if s.get('type') == 'file' else v)
    files_str = ', '.join(nb_files) if nb_files else '(no files yet)'

    def _direct_reply(msg, qtype='notebook_info'):
        """Answer without retrieval/LLM — used for greetings and meta questions."""
        if stream_requested:
            def _s():
                yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'sources': [], 'processing_time': 0.0, 'images': [], 'blocks': [{'type':'text','content':msg}]})}\n\n"
            return Response(stream_with_context(_s()), headers={
                'Cache-Control': 'no-cache', 'Content-Type': 'text/event-stream', 'X-Accel-Buffering': 'no'
            })
        return jsonify({'response': msg, 'query_type': qtype, 'sources': [],
                        'processing_time': 0.0, 'images': [],
                        'blocks': [{'type': 'text', 'content': msg}]})

    # Greetings should never hit vector search — previously they retrieved
    # irrelevant chunks and the LLM replied "not found in the provided context".
    if _NB_GREETING_RE.match(user_message.strip()):
        n = len(nb_files)
        greeting = (
            f'Hello! 👋 You are chatting with the notebook **{agent["name"]}** '
            f'({n} source file{"s" if n != 1 else ""}: {files_str}). '
            'Ask me anything about its content!'
        )
        return _direct_reply(greeting, qtype='notebook_greeting')

    # Questions about the notebook itself ("what is inside test 1?") retrieve
    # poorly with the literal query — search for an overview instead, and the
    # prompt (which knows the notebook name + files) answers from that.
    search_query = user_message
    if _NB_META_RE.search(user_message) or agent['name'].lower() in user_message.lower():
        search_query = 'overview of the main topics, sections and key points of the document'

    selected_files = data.get('selected_files', None)
    try:
        context_str, meta_list = mgr.search_notebook(notebook_id, search_query, k=10, filter_files=selected_files, owner_id=user_id)
    except Exception as search_err:
        # Distinguish a broken search (e.g. embedding API failure) from an
        # empty notebook — otherwise the user sees a misleading "no indexed
        # content" message while the real error only lives in server logs.
        logger.error(f"Notebook search failed for '{notebook_id}': {search_err}\n{traceback.format_exc()}")
        err_msg = f"Notebook search failed: {search_err}"
        if stream_requested:
            def _err_stream():
                yield f"data: {json.dumps({'type': 'error', 'message': err_msg})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'sources': [], 'processing_time': 0.0, 'images': [], 'blocks': []})}\n\n"
            return Response(stream_with_context(_err_stream()), headers={
                'Cache-Control': 'no-cache', 'Content-Type': 'text/event-stream', 'X-Accel-Buffering': 'no'
            })
        return jsonify({'error': err_msg, 'message': err_msg}), 502

    if not context_str:
        no_ctx = (
            f'The notebook "{agent["name"]}" has no indexed content yet. '
            'Please add sources and wait for indexing to complete.'
        )
        if stream_requested:
            def _empty():
                yield f"data: {json.dumps({'type': 'token', 'content': no_ctx})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'sources': [], 'processing_time': 0.0, 'images': [], 'blocks': [{'type':'text','content':no_ctx}]})}\n\n"
            return Response(stream_with_context(_empty()), headers={
                'Cache-Control': 'no-cache', 'Content-Type': 'text/event-stream', 'X-Accel-Buffering': 'no'
            })
        return jsonify({
            'response': no_ctx,
            'query_type': 'notebook_empty',
            'sources': [], 'processing_time': 0.0, 'images': [], 'blocks': [{'type':'text','content':no_ctx}]
        })

    safe_notebook_name = re.sub(r'[^\w\s\-]', '', agent.get('name', ''))[:100]
    prompt = _NOTEBOOK_PROMPT.format(
        notebook_name=safe_notebook_name,
        files=files_str[:500],
        context=context_str,
        question=user_message,
    )
    formatted_sources = [
        {'source_document': m['source'], 'document_title': m['agent_name'], 'relevance_score': m['score']}
        for m in meta_list
    ]

    if llm is None:
        msg = 'LLM not available. Context found:\n\n' + context_str[:800]
        return jsonify({'response': msg, 'query_type': 'notebook', 'sources': formatted_sources,
                        'processing_time': 0.0, 'images': [], 'blocks': [{'type':'text','content':msg}]})

    import time as _time
    start = _time.time()

    if stream_requested:
        def _stream():
            try:
                yield ": ping\n\n"
                agent_name = agent.get('name', 'Unknown')
                yield f"data: {json.dumps({'type': 'status', 'message': 'searching notebook: ' + agent_name})}\n\n"
                sanitizer = _incremental_sanitizer()
                full_text = ""
                for chunk, _ in _llm_stream(prompt):
                    delta = sanitizer(chunk)
                    if delta:
                        full_text += delta
                        yield f"data: {json.dumps({'type': 'token', 'content': delta})}\n\n"
                context_manager.add_exchange(
                    question=user_message, answer=full_text,
                    sources=[], context_used='', query_type='notebook'
                )
                blocks = [{'type': 'text', 'content': p.strip()}
                          for p in full_text.split('\n\n') if p.strip()]
                yield f"data: {json.dumps({'type': 'done', 'sources': formatted_sources, 'processing_time': round(_time.time()-start,2), 'images': [], 'blocks': blocks})}\n\n"
            except Exception as e:
                logger.error(f"Notebook stream error: {e}\n{traceback.format_exc()}")
                yield f"data: {json.dumps({'type': 'error', 'message': _friendly_llm_error(e)})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'sources': [], 'processing_time': 0.0, 'images': [], 'blocks': []})}\n\n"
        return Response(stream_with_context(_stream()), headers={
            'Cache-Control': 'no-cache, no-transform', 'Connection': 'keep-alive',
            'Content-Type': 'text/event-stream', 'X-Accel-Buffering': 'no'
        })

    # Non-streaming
    try:
        response, _ = _llm_invoke(prompt)
        text = _strip_external_image_links(response.content if hasattr(response, 'content') else (response if isinstance(response, str) else str(response)))
    except Exception as e:
        err_msg = _friendly_llm_error(e)
        return jsonify({'error': err_msg, 'message': err_msg}), 502
    context_manager.add_exchange(question=user_message, answer=text,
                                  sources=[], context_used='', query_type='notebook')
    blocks = [{'type': 'text', 'content': p.strip()} for p in text.split('\n\n') if p.strip()]
    return jsonify({
        'response': text,
        'query_type': 'notebook',
        'sources': formatted_sources,
        'processing_time': round(_time.time() - start, 2),
        'images': [],
        'blocks': blocks,
    })


# ==============
# Chat API
# ==============

@chat_bp.route('/api/chat/model-info', methods=['GET'])
@require_login
def api_model_info():
    act = user_keys.get_active(get_current_user_id())
    if act:
        provider, _key, model, _url = act
        label = user_keys.PROVIDERS.get(provider, {}).get("label", provider)
        return jsonify({"label": f"{label} · {model}" if model else label, "source": "your key"})
    name = app_config.GROQ_MODEL if app_config.GROQ_API_KEY else app_config.LLM_MODEL
    return jsonify({"label": name or "Server model", "source": "server"})


@chat_bp.route('/api/chat', methods=['POST'])
@require_login
def api_chat():
    doc_manager, context_manager, llm, error = get_managers_and_llm()
    if error:
        msg = f"⚠️ {error}"
        return jsonify({
            'response': msg,
            'query_type': "error",
            'sources': [],
            'processing_time': 0.0,
            'images': [],
            'blocks': [{"type": "text", "content": msg}],
            'agentic_trace': [],
            'retrieval_mode': 'single-pass',
        }), 200

    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'error': 'No message provided'}), 400

        user_message = data['message'].strip()
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400

        selected_documents = data.get('loaded_documents', [])
        search_mode = data.get('search_mode', 'documents_only')
        notebook_id = data.get('notebook_id', '').strip()
        lower_msg = user_message.lower()

        # ── Notebook mode: search only the selected notebook's index ──────────
        if notebook_id:
            return _notebook_chat(notebook_id, user_message, context_manager, llm, data)

        # ── ReAct agent mode: the LLM drives retrieval itself via tools ───────
        if data.get('agent_mode') == 'react':
            return _react_agent_chat(user_message, doc_manager, context_manager, data)

        # 1) casual
        conversation_response = detect_casual_conversation(user_message, selected_documents)
        if conversation_response:
            return jsonify({
                'response': conversation_response,
                'query_type': 'casual_conversation',
                'sources': [],
                'processing_time': 0.0,
                'images': [],
                'blocks': [{"type": "text", "content": conversation_response}]
            })

        # 2) commands
        if lower_msg in ['clear', 'reset']:
            context_manager.clear_history()
            if hasattr(doc_manager, 'search_cache'):
                doc_manager.search_cache.clear()
            msg = 'Conversation history cleared.'
            return jsonify({
                'response': msg,
                'query_type': 'command',
                'sources': [],
                'processing_time': 0.0,
                'images': [],
                'blocks': [{"type": "text", "content": msg}]
            })

        # 3) memory set
        if lower_msg.startswith('remember '):
            content = user_message[len('remember '):].strip()
            remembered = False
            if ' is ' in content:
                parts = content.split(' is ', 1)
                key = parts[0].replace('that ', '').strip(' :.-').strip()
                value = parts[1].strip(' .').strip()
                if key and value:
                    context_manager.add_fact(key, value)
                    remembered = True
            elif '=' in content:
                parts = content.split('=', 1)
                key = parts[0].replace('that ', '').strip(' :.-').strip()
                value = parts[1].strip(' .').strip()
                if key and value:
                    context_manager.add_fact(key, value)
                    remembered = True
            else:
                if 'notes' not in context_manager.user_memory:
                    context_manager.user_memory['notes'] = []
                context_manager.user_memory['notes'].append(content)
                remembered = True
            msg = 'Got it, I will remember that.' if remembered else 'Sorry, I could not understand what to remember.'
            return jsonify({
                'response': msg,
                'query_type': 'memory_update',
                'sources': [],
                'processing_time': 0.0,
                'images': [],
                'blocks': [{"type": "text", "content": msg}]
            })

        # 4) quick fact lookup
        if (lower_msg.startswith('what is ') or lower_msg.startswith('who is ') or lower_msg.startswith('tell me ')) and len(lower_msg.split()) <= 8:
            key = user_message
            for prefix in ['what is ', 'who is ', 'tell me about ', 'tell me the ', 'tell me ']:
                if lower_msg.startswith(prefix):
                    key = user_message[len(prefix):].strip(' ?!.')
                    break
            fact = context_manager.get_fact(key)
            if fact:
                ans = f"{key.capitalize()}: {fact}"
                return jsonify({
                    'response': ans,
                    'query_type': 'memory_lookup',
                    'sources': [],
                    'processing_time': 0.0,
                    'images': [],
                    'blocks': [{"type": "text", "content": ans}]
                })

        # 5) check facts before search
        stored_fact = context_manager.check_facts_before_search(user_message)
        if stored_fact:
            return jsonify({
                'response': stored_fact,
                'query_type': 'fact_lookup',
                'sources': [],
                'processing_time': 0.0,
                'images': [],
                'blocks': [{"type": "text", "content": stored_fact}]
            })

        # 6) doc listing/count
        count_triggers = ['how many docs', 'how many documents', 'number of docs', 'docs count',
                          'how many files', 'files count', 'number of files']
        if is_query_about_documents(user_message):
            if any(t in lower_msg for t in count_triggers):
                names = sorted(list(doc_manager.loaded_documents.keys())) if doc_manager and doc_manager.loaded_documents else []
                count = len(names)
                summary = f"Loaded documents: {count}" + (f" ({', '.join(names)})" if count > 0 else "")
            else:
                summary = format_loaded_documents_response(doc_manager, selected_documents)
            return jsonify({
                'response': summary,
                'query_type': 'system_info',
                'sources': [],
                'processing_time': 0.0,
                'images': [],
                'blocks': [{"type": "text", "content": summary}]
            })

        # 7) require docs
        if not doc_manager.loaded_documents:
            return jsonify({'error': 'No documents loaded', 'message': 'Please load at least one document before asking questions.'}), 400

        # 8) streaming?
        stream_requested = data.get('stream', False)
        if isinstance(stream_requested, str):
            stream_requested = stream_requested.lower() in ['true', '1', 'yes']

        if stream_requested:
            def generate_stream():
                start_time = time.time()
                try:
                    search_docs_list = list(doc_manager.loaded_documents.keys())
                    if selected_documents:
                        search_docs_list = [d for d in search_docs_list if d in selected_documents]

                    mentioned = find_mentioned_document(user_message, search_docs_list)
                    if mentioned:
                        search_docs_list = [mentioned]

                    if not search_docs_list:
                        yield f"data: {json.dumps({'type': 'token', 'content': 'Please select at least one document to search.'})}\n\n"
                        yield f"data: {json.dumps({'type': 'done', 'sources': [], 'processing_time': 0.0, 'images': [], 'blocks': []})}\n\n"
                        return

                    yield ": ping\n\n"
                    yield f"data: {json.dumps({'type': 'status', 'message': 'searching across documents'})}\n\n"

                    followup_force_context = detect_follow_up_query(user_message)
                    conversation_context = context_manager.get_enhanced_context_for_query(
                        user_message,
                        force=followup_force_context
                    )

                    is_fast = len(user_message.split()) <= 6

                    # ── Agentic or single-pass retrieval ──────────────────────
                    agentic_enabled = (
                        _AGENTIC_AVAILABLE
                        and getattr(app_config, 'AGENTIC_RAG_ENABLED', True)
                    )
                    if agentic_enabled:
                        yield f"data: {json.dumps({'type': 'status', 'message': 'agentic retrieval started'})}\n\n"
                        search_results, agentic_trace = _agentic_retrieve(
                            user_message, doc_manager, context_manager,
                            search_docs_list, is_fast
                        )
                        # Notify UI of iteration count
                        n_iters = len(agentic_trace)
                        if n_iters > 1:
                            yield f"data: {json.dumps({'type': 'status', 'message': f'agentic: {n_iters} retrieval iterations'})}\n\n"
                    else:
                        search_results, _ = intelligent_document_search(
                            user_message, doc_manager, k=15, fast=is_fast,
                            selected_documents=search_docs_list,
                            context_manager=context_manager
                        )
                        agentic_trace = []

                    if not search_results:
                        msg = "No relevant information found in the loaded documents."
                        yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"
                        done_empty = {
                            'type': 'done', 'sources': [], 'processing_time': 0.0,
                            'images': [], 'blocks': [],
                            'agentic_trace': agentic_trace,
                        }
                        yield f"data: {json.dumps(done_empty)}\n\n"
                        return

                    # 🔹 Use only high-relevance results as the "primary" context
                    primary_results, secondary_results = _split_by_relevance(search_results)
                    if not primary_results:
                        primary_results = search_results

                    # Page hint
                    query_analysis = analyze_query_for_page_number(user_message)
                    if query_analysis["is_page_specific"]:
                        page_num = query_analysis['page_number']
                        filtered = [
                            d for d in primary_results
                            if d.metadata.get('display_page') == page_num
                        ]
                        if filtered:
                            primary_results = filtered

                    # Build context from primary results only
                    combined_context = build_context_from_results(primary_results, 8, is_fast)
                    bot_name = context_manager.get_memory('bot_name', 'Catapult')

                    if query_analysis["is_page_specific"]:
                        prompt = PAGE_SPECIFIC_TEMPLATE.format(
                            conversation_context=conversation_context,
                            context=combined_context,
                            question=user_message
                        )
                    else:
                        prompt = generate_prompt_based_on_mode(
                            search_mode,
                            bot_name,
                            user_message,
                            combined_context,
                            conversation_context,
                            followup_force_context
                        )

                    # 🔹 Images: only from docs & pages present in primary_results
                    images = _select_ordered_images(
                        user_message=user_message,
                        all_results=search_results,
                        limit=6,
                        context_results=primary_results
                    )

                    # Send images meta first
                    yield f"data: {json.dumps({'type': 'images', 'images': images})}\n\n"

                    # Stream + sanitize (auto-falls back to Groq if LM Studio drops)
                    sanitizer = _incremental_sanitizer()
                    full_response_text = ""
                    active_backend = "lm_studio"
                    for chunk, active_backend in _llm_stream(prompt):
                        safe_delta = sanitizer(chunk)
                        if not safe_delta:
                            continue
                        full_response_text += safe_delta
                        yield f"data: {json.dumps({'type': 'token', 'content': safe_delta})}\n\n"

                    formatted_sources = format_sources_for_response(primary_results, 8)

                    context_manager.add_exchange(
                        question=user_message,
                        answer=full_response_text,
                        sources=primary_results[:8],
                        context_used=conversation_context,
                        query_type="document_query"
                    )

                    blocks = _build_blocks(full_response_text, images)
                    total_time = round(time.time() - start_time, 2)
                    debug_trace = getattr(app_config, 'DEBUG_AGENTIC_TRACE', True)
                    done_message = {
                        'type': 'done',
                        'sources': formatted_sources,
                        'processing_time': total_time,
                        'images': images,
                        'blocks': blocks,
                        'agentic_trace': agentic_trace if debug_trace else [],
                        'retrieval_mode': 'agentic' if agentic_trace else 'single-pass',
                        'llm_backend': active_backend,
                    }
                    yield f"data: {json.dumps(done_message)}\n\n"

                except Exception as e:
                    logger.error(f"Streaming error: {e}\n{traceback.format_exc()}")
                    yield f"data: {json.dumps({'type': 'error', 'message': _friendly_llm_error(e)})}\n\n"
                    yield f"data: {json.dumps({'type': 'done', 'sources': [], 'processing_time': 0.0, 'images': [], 'blocks': [], 'agentic_trace': []})}\n\n"

            headers = {
                'Cache-Control': 'no-cache, no-transform',
                'Connection': 'keep-alive',
                'Content-Type': 'text/event-stream',
                'X-Accel-Buffering': 'no'
            }
            return Response(stream_with_context(generate_stream()), headers=headers)

        # ---------- Non-streaming ----------
        start_time = time.time()

        search_docs_list = list(doc_manager.loaded_documents.keys())
        if selected_documents:
            search_docs_list = [d for d in search_docs_list if d in selected_documents]

        mentioned = find_mentioned_document(user_message, search_docs_list)
        if mentioned:
            search_docs_list = [mentioned]

        if not search_docs_list:
            msg = "Please select at least one document to search."
            return jsonify({
                'response': msg,
                'query_type': 'error',
                'sources': [],
                'processing_time': 0.0,
                'images': [],
                'blocks': [{"type": "text", "content": msg}]
            })

        followup_force_context = detect_follow_up_query(user_message)
        conversation_context = context_manager.get_enhanced_context_for_query(
            user_message,
            force=followup_force_context
        )

        is_fast = len(user_message.split()) <= 6

        # ── Agentic or single-pass retrieval ──────────────────────────────────
        agentic_enabled = (
            _AGENTIC_AVAILABLE
            and getattr(app_config, 'AGENTIC_RAG_ENABLED', True)
        )
        if agentic_enabled:
            search_results, agentic_trace = _agentic_retrieve(
                user_message, doc_manager, context_manager,
                search_docs_list, is_fast
            )
        else:
            search_results, _ = intelligent_document_search(
                user_message, doc_manager, k=15, fast=is_fast,
                selected_documents=search_docs_list,
                context_manager=context_manager
            )
            agentic_trace = []

        if not search_results:
            msg = "No relevant information found in the loaded documents."
            return jsonify({
                'response': msg,
                'query_type': 'general',
                'sources': [],
                'processing_time': 0.0,
                'images': [],
                'blocks': [{"type": "text", "content": msg}],
                'agentic_trace': agentic_trace,
            })

        # 🔹 High-relevance subset for non-stream too
        primary_results, secondary_results = _split_by_relevance(search_results)
        if not primary_results:
            primary_results = search_results

        # Page-specific filtering
        query_analysis = analyze_query_for_page_number(user_message)
        if query_analysis["is_page_specific"]:
            page_num = query_analysis['page_number']
            filtered = [
                d for d in primary_results
                if d.metadata.get('display_page') == page_num
            ]
            if filtered:
                primary_results = filtered

        combined_context = build_context_from_results(primary_results, 8, is_fast)
        bot_name = context_manager.get_memory('bot_name', 'Catapult')
        prompt = generate_prompt_based_on_mode(
            search_mode,
            bot_name,
            user_message,
            combined_context,
            conversation_context,
            followup_force_context
        )
        response, _backend = _llm_invoke(prompt)
        full_response_text = response.content if hasattr(response, 'content') else (response if isinstance(response, str) else str(response))

        # Final sanitize for non-stream
        full_response_text = _strip_external_image_links(full_response_text)

        # 🔹 Context-aware images
        images = _select_ordered_images(
            user_message=user_message,
            all_results=search_results,
            limit=6,
            context_results=primary_results
        )

        sources = primary_results[:8]
        formatted_sources = format_sources_for_response(sources, 8)
        processing_time = time.time() - start_time

        context_manager.add_exchange(
            question=user_message,
            answer=full_response_text,
            sources=sources,
            context_used=conversation_context,
            query_type="document_query"
        )

        blocks = _build_blocks(full_response_text, images)
        debug_trace = getattr(app_config, 'DEBUG_AGENTIC_TRACE', True)

        return jsonify({
            'response': full_response_text,
            'query_type': "document_query",
            'sources': formatted_sources,
            'processing_time': round(processing_time, 2),
            'images': images,
            'blocks': blocks,
            'agentic_trace': agentic_trace if debug_trace else [],
            'retrieval_mode': 'agentic' if agentic_trace else 'single-pass',
        })

    except Exception as e:
        logger.error(f"Chat API error: {e}\n{traceback.format_exc()}")
        friendly = _friendly_llm_error(e)
        return jsonify({'error': friendly, 'message': friendly}), 502
