"""FastAPI entry point for granville-rag-scorer.

Exposes 5 endpoints:
  POST /index        — ingest chunks into the in-memory index
  POST /score        — score a prompt against the corpus
  GET  /score/explain/{chunk_id} — full per-chunk scoring breakdown
  GET  /corpus/stats — aggregate corpus statistics
  GET  /health       — liveness/readiness check

Pydantic validation errors (HTTP 422) are reshaped to 400 so callers
receive a consistent error format for all invalid-input cases.
"""
from __future__ import annotations

import math
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.engine import INDEX, TRUST, explain_query, score_query
from app import storage
from app.config import DEFAULT_WEIGHTS
from app.schemas import (
    ContextFieldCoverage,
    CorpusStats,
    Error,
    ExplainResponse,
    IndexRequest,
    ScoreRequest,
    ScoreResponse,
    ScoreResult,
    TopMultitoken,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load from disk and mutate INDEX in-place
    loaded = storage.load_index()
    if loaded is not None:
        INDEX.chunks = loaded.chunks
        INDEX.multitoken_to_chunks = loaded.multitoken_to_chunks
        INDEX.chunk_multitokens = loaded.chunk_multitokens
        INDEX.multitoken_frequency = loaded.multitoken_frequency
        INDEX.total_chunks = loaded.total_chunks
        INDEX.sorted_ngrams = loaded.sorted_ngrams
        INDEX._chunks_since_snapshot = 0
    yield
    # Shutdown: persist final state
    storage.save_index(INDEX)


app = FastAPI(
    title="granville-rag-scorer",
    description=(
        "Deterministic RAG scoring microservice (xLLM-inspired). "
        "No LLM, no embeddings, no vector DB."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def _validation_handler(req: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content=Error(
            error="invalid_input",
            message="Request validation failed",
            details={"errors": exc.errors()},
        ).model_dump(),
    )


def _resolve_now(x_now_override: str | None) -> datetime:
    """Parse X-Now-Override (ISO 8601 UTC) header; silent fallback to now() on any error.

    The X-Now-Override header lets callers control what "now" means for recency
    scoring — useful in tests to verify time-decay behaviour without mocks.
    On parse failure the header is silently ignored (no 400); real traffic that
    omits the header simply uses the current UTC time.
    """
    if x_now_override:
        try:
            parsed = datetime.fromisoformat(x_now_override.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except ValueError:
            pass  # bad header value: fall through silently, do NOT raise or 400
    return datetime.now(timezone.utc)


@app.post("/index", status_code=200)
async def post_index(req: IndexRequest) -> JSONResponse:
    # FastAPI auto-validates `req` against IndexRequest before this handler runs.
    # Invalid bodies -> RequestValidationError -> 400 before we get here.
    # Atomicity: the entire IndexRequest is validated by Pydantic first;
    # add_chunk() is only called after full validation succeeds — no partial state possible.
    for chunk in req.chunks:
        INDEX.add_chunk(chunk)
        if INDEX._chunks_since_snapshot >= 100:
            storage.save_index(INDEX)
            INDEX._chunks_since_snapshot = 0

    # Persist any remainder that didn't reach the 100-chunk threshold
    if INDEX._chunks_since_snapshot > 0:
        storage.save_index(INDEX)
        INDEX._chunks_since_snapshot = 0

    s = INDEX.stats()
    return JSONResponse(
        status_code=200,
        content={
            "indexed": len(req.chunks),
            "total_chunks": s["total_chunks"],
            "unique_multitokens": s["unique_multitokens"],
        },
    )


@app.post("/score", status_code=200)
async def post_score(
    req: ScoreRequest,
    x_now_override: str | None = Header(None, alias="X-Now-Override"),
) -> JSONResponse:
    # Guard: reject scoring requests before the corpus has any chunks (422 = unprocessable)
    if INDEX.total_chunks == 0:
        return JSONResponse(
            status_code=422,
            content=Error(
                error="empty_corpus",
                message="No chunks indexed",
                details=None,
            ).model_dump(),
        )

    # Resolve weights: use per-request weights if provided, otherwise fall back to defaults
    weights: dict[str, float] = (
        req.weights.model_dump() if req.weights is not None else DEFAULT_WEIGHTS
    )

    # Compute relevancy scores — only overlapping chunks are returned; non-matching chunks are omitted
    chunk_ids = list(req.chunk_ids) if req.chunk_ids is not None else None
    scores: dict[str, float] = score_query(req.prompt, INDEX, weights, chunk_ids)

    # Guard: corpus is non-empty but no chunk matched the prompt -> 400
    # (not 404 — the corpus exists, the query just didn't match anything)
    if not scores:
        return JSONResponse(
            status_code=400,
            content=Error(
                error="no_matches",
                message="No chunks matched the prompt",
                details=None,
            ).model_dump(),
        )

    # Build ScoreResult list: trust = 0.5×completeness + 0.5×recency,
    # combined_score = sqrt(relevancy × trust) — geometric mean penalizes imbalance.
    # All three score fields are clamped to [0, 1].
    now = _resolve_now(x_now_override)  # honour X-Now-Override for recency testing
    results: list[ScoreResult] = []
    for cid, relevancy in scores.items():
        chunk_dict = INDEX.get_chunk(cid)
        # chunk_dict is guaranteed non-None because cid came from score_query which
        # iterates INDEX.chunks; defensive fallback kept for type-checker peace.
        if chunk_dict is None:
            continue
        trust_score, _breakdown = TRUST.calculate(chunk_dict, now)
        rel_clamped = max(0.0, min(1.0, relevancy))
        trust_clamped = max(0.0, min(1.0, trust_score))
        combined = math.sqrt(rel_clamped * trust_clamped)              # geometric mean
        combined = max(0.0, min(1.0, combined))
        results.append(
            ScoreResult(
                chunk_id=cid,
                relevancy_score=rel_clamped,
                trustworthiness_score=trust_clamped,
                combined_score=combined,
            )
        )

    # Sort desc by combined_score; chunk_id asc as tie-break for byte-identical determinism
    results.sort(key=lambda r: (-r.combined_score, r.chunk_id))

    # Slice to top_k
    results = results[: req.top_k]

    return JSONResponse(
        status_code=200,
        content=ScoreResponse(prompt=req.prompt, results=results).model_dump(),
    )


@app.get("/score/explain/{chunk_id}", status_code=200)
async def get_explain(
    chunk_id: str,
    prompt: str,
    x_now_override: str | None = Header(None, alias="X-Now-Override"),
) -> JSONResponse:
    """GET /score/explain/{chunk_id}?prompt=... — full per-chunk scoring breakdown.

    Read-only: delegates to engine.explain_query which does not mutate INDEX.
    Returns 404 in two cases: chunk not found, or chunk exists but has zero
    token overlap with the prompt.
    """
    # `prompt` is a required query param — FastAPI enforces its presence.
    weights = DEFAULT_WEIGHTS  # weights are optional for explain; use defaults
    now = _resolve_now(x_now_override)  # honour X-Now-Override for recency testing
    result = explain_query(chunk_id, prompt, INDEX, weights, now=now)
    if result is None:
        # 404 covers both: chunk not found AND chunk exists but zero overlap with prompt
        return JSONResponse(
            status_code=404,
            content=Error(
                error="not_found",
                message="chunk not found or no overlap with prompt",
                details=None,
            ).model_dump(),
        )
    return JSONResponse(
        status_code=200,
        content=result.model_dump(),
    )


@app.get("/corpus/stats", status_code=200)
async def get_corpus_stats() -> JSONResponse:
    """GET /corpus/stats — on-demand corpus statistics.

    Empty corpus returns all-zero numeric fields and an empty top_multitokens_by_rarity list.
    """
    s = INDEX.stats()
    total_chunks = s["total_chunks"]
    unique_multitokens = s["unique_multitokens"]

    if total_chunks == 0:
        # Empty corpus: return zeroed response rather than 404
        body = CorpusStats(
            total_chunks=0,
            unique_multitokens=0,
            avg_chunk_length_chars=0.0,
            context_field_coverage=ContextFieldCoverage(
                title=0.0, category=0.0, tags=0.0, source=0.0, timestamp=0.0,
            ),
            top_multitokens_by_rarity=[],
        )
        return JSONResponse(status_code=200, content=body.model_dump())

    # avg_chunk_length_chars: mean of len(text) across all chunks
    total_len = 0
    counts = {"title": 0, "category": 0, "tags": 0, "source": 0, "timestamp": 0}
    for c in INDEX.chunks.values():
        total_len += len(c["text"])
        # Same presence rules as TrustScoreCalculator.field_completeness
        if c.get("title"):
            counts["title"] += 1
        if c.get("category"):
            counts["category"] += 1
        if bool(c.get("tags")):  # non-empty list
            counts["tags"] += 1
        if c.get("source"):
            counts["source"] += 1
        if c.get("timestamp"):
            counts["timestamp"] += 1
    avg_len = total_len / total_chunks

    coverage = ContextFieldCoverage(
        title=counts["title"] / total_chunks,
        category=counts["category"] / total_chunks,
        tags=counts["tags"] / total_chunks,
        source=counts["source"] / total_chunks,
        timestamp=counts["timestamp"] / total_chunks,
    )

    # top_multitokens_by_rarity: top 10 by log(N / freq) desc.
    # freq = number of chunks containing the multitoken.
    # Sort: highest rarity first; tie-break by multitoken string for determinism.
    N = total_chunks
    ranked_mts = sorted(
        INDEX.multitoken_to_chunks.items(),
        key=lambda kv: (-math.log(N / len(kv[1])), kv[0]),
    )
    top = [
        TopMultitoken(multitoken=mt, frequency=len(chunk_set))
        for mt, chunk_set in ranked_mts[:10]
        if len(chunk_set) > 0
    ]

    body = CorpusStats(
        total_chunks=total_chunks,
        unique_multitokens=unique_multitokens,
        avg_chunk_length_chars=avg_len,
        context_field_coverage=coverage,
        top_multitokens_by_rarity=top,
    )
    return JSONResponse(status_code=200, content=body.model_dump())


@app.get("/health", status_code=200)
async def get_health() -> JSONResponse:
    """GET /health — liveness and corpus readiness check.

    Returns:
        200 with {"status": "ok", "corpus_loaded": <bool>, "total_chunks": <int>}.
        corpus_loaded is true when at least one chunk has been indexed.
        Read-only. Always returns 200 — no corpus requirement.
    """
    total = INDEX.total_chunks
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "corpus_loaded": total > 0,
            "total_chunks": total,
        },
    )
