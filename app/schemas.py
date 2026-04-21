"""Pydantic v2 schemas for granville-rag-scorer.

Defines all request and response models:
  - Chunk / IndexRequest    — POST /index body
  - ScoreRequest / Weights  — POST /score body
  - ScoreResult / ScoreResponse — POST /score response
  - ExplainResponse and its nested breakdown types — GET /score/explain response
  - CorpusStats             — GET /corpus/stats response
  - Error                   — error envelope used by all endpoints

Request models use ConfigDict(extra="forbid") to reject unknown fields early.
Response models use the default (extra fields allowed) to stay forward-compatible.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# ---------------------------------------------------------------------------
# Chunk (request-side)
# ---------------------------------------------------------------------------


class Chunk(BaseModel):
    """A single document chunk submitted to POST /index.

    Constraints:
      chunk_id regex ^[a-zA-Z0-9_\\-\\.:]+$, 1-200 chars
      text 1-100,000 chars
      timestamp ISO 8601; future timestamps are rejected
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: Annotated[
        str,
        Field(pattern=r"^[a-zA-Z0-9_\-\.:]+$", min_length=1, max_length=200),
    ]
    text: Annotated[str, Field(min_length=1, max_length=100_000)]
    title: str | None = None
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    source: str | None = None
    timestamp: str | None = None

    @field_validator("timestamp", mode="after")
    @classmethod
    def _validate_timestamp(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            parsed = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamp must be ISO 8601") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        now_utc = datetime.now(timezone.utc)
        if parsed > now_utc:
            raise ValueError("timestamp cannot be in the future")
        return v  # stored as the original string, not a parsed datetime


# ---------------------------------------------------------------------------
# ScoreRequest + Weights
# ---------------------------------------------------------------------------


class Weights(BaseModel):
    """Weights for the 4 sub-scores. All values in [0, 1]; must sum to > 0."""

    model_config = ConfigDict(extra="forbid")

    mt_count: Annotated[float, Field(ge=0.0, le=1.0)]
    mt_rarity: Annotated[float, Field(ge=0.0, le=1.0)]
    mt_in_context: Annotated[float, Field(ge=0.0, le=1.0)]
    mt_length_bonus: Annotated[float, Field(ge=0.0, le=1.0)]

    @model_validator(mode="after")
    def _sum_positive(self) -> Self:
        total = (
            self.mt_count
            + self.mt_rarity
            + self.mt_in_context
            + self.mt_length_bonus
        )
        if total <= 0:
            raise ValueError("Weights must sum to > 0")
        return self


class ScoreRequest(BaseModel):
    """Body of POST /score."""

    model_config = ConfigDict(extra="forbid")

    prompt: Annotated[str, Field(min_length=1, max_length=1000)]
    top_k: Annotated[int, Field(ge=1, le=100)] = 10
    weights: Weights | None = None
    chunk_ids: list[str] | None = None


# ---------------------------------------------------------------------------
# ScoreResult (response-side)
# ---------------------------------------------------------------------------


class ScoreResult(BaseModel):
    """A single scored chunk in the POST /score response.

    combined_score = sqrt(relevancy_score * trustworthiness_score), enforced by the engine.
    """

    chunk_id: str
    relevancy_score: Annotated[float, Field(ge=0.0, le=1.0)]
    trustworthiness_score: Annotated[float, Field(ge=0.0, le=1.0)]
    combined_score: Annotated[float, Field(ge=0.0, le=1.0)]


# ---------------------------------------------------------------------------
# ExplainResponse + MatchedMultitoken (typed nested sub-models)
# ---------------------------------------------------------------------------


class MatchedMultitoken(BaseModel):
    """A single multitoken that matched between the prompt and the chunk."""

    multitoken: str
    n: Annotated[int, Field(ge=1, le=4)]
    rarity: float
    in_context: list[str]


class SubScoresRaw(BaseModel):
    mt_count: float
    mt_rarity: float
    mt_in_context: float
    mt_length_bonus: float


class SubRanks(BaseModel):
    mt_count: Annotated[int, Field(ge=1)]
    mt_rarity: Annotated[int, Field(ge=1)]
    mt_in_context: Annotated[int, Field(ge=1)]
    mt_length_bonus: Annotated[int, Field(ge=1)]


class NormalizedRanks(BaseModel):
    mt_count: Annotated[float, Field(ge=0.0, le=1.0)]
    mt_rarity: Annotated[float, Field(ge=0.0, le=1.0)]
    mt_in_context: Annotated[float, Field(ge=0.0, le=1.0)]
    mt_length_bonus: Annotated[float, Field(ge=0.0, le=1.0)]


class RelevancyBreakdown(BaseModel):
    sub_scores_raw: SubScoresRaw
    sub_ranks: SubRanks
    normalized_ranks: NormalizedRanks
    weights_applied: Weights
    final_score: Annotated[float, Field(ge=0.0, le=1.0)]
    matched_multitokens: list[MatchedMultitoken]


class TrustworthinessBreakdown(BaseModel):
    field_completeness: Annotated[float, Field(ge=0.0, le=1.0)]
    source_recency_days: int | None = None
    source_recency_score: Annotated[float, Field(ge=0.0, le=1.0)]
    cross_source_consistency: float | None = None  # null if not implemented
    final_score: Annotated[float, Field(ge=0.0, le=1.0)]


class ExplainResponse(BaseModel):
    """Full scoring breakdown for GET /score/explain/{chunk_id}."""

    chunk_id: str
    prompt: str
    relevancy: RelevancyBreakdown
    trustworthiness: TrustworthinessBreakdown
    combined_score: Annotated[float, Field(ge=0.0, le=1.0)]


# ---------------------------------------------------------------------------
# CorpusStats
# ---------------------------------------------------------------------------


class TopMultitoken(BaseModel):
    multitoken: str
    frequency: Annotated[int, Field(ge=1)]


class ContextFieldCoverage(BaseModel):
    title: Annotated[float, Field(ge=0.0, le=1.0)]
    category: Annotated[float, Field(ge=0.0, le=1.0)]
    tags: Annotated[float, Field(ge=0.0, le=1.0)]
    source: Annotated[float, Field(ge=0.0, le=1.0)]
    timestamp: Annotated[float, Field(ge=0.0, le=1.0)]


class CorpusStats(BaseModel):
    """Response body for GET /corpus/stats."""

    total_chunks: Annotated[int, Field(ge=0)]
    unique_multitokens: Annotated[int, Field(ge=0)]
    avg_chunk_length_chars: Annotated[float, Field(ge=0.0)]
    context_field_coverage: ContextFieldCoverage
    top_multitokens_by_rarity: list[TopMultitoken]


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class Error(BaseModel):
    """Error envelope returned by all endpoints on failure."""

    error: str
    message: str
    details: dict | None = None


# ---------------------------------------------------------------------------
# IndexRequest
# ---------------------------------------------------------------------------


class IndexRequest(BaseModel):
    """Body of POST /index. Accepts 1–1000 chunks per request."""

    model_config = ConfigDict(extra="forbid")

    chunks: Annotated[list[Chunk], Field(min_length=1, max_length=1000)]


# ---------------------------------------------------------------------------
# ScoreResponse
# ---------------------------------------------------------------------------


class ScoreResponse(BaseModel):
    """Response wrapper for POST /score — echoes the prompt alongside the ranked results."""

    prompt: str
    results: list[ScoreResult]
