"""Contract tests for trustworthiness scoring.

test_trust_field_completeness — covers:
  - chunk with all 5 metadata fields (title, category, tags, source, timestamp) -> field_completeness = 1.0
  - chunk with only required fields (title=None, category=None, tags=[], source=None, timestamp=None) -> field_completeness = 0.0
  Called directly on TRUST.calculate() (no HTTP layer needed for this sub-score).

test_trust_recency_decay — covers:
  - chunk timestamped "today" scores higher trustworthiness than chunk timestamped 1 year ago
  - Uses X-Now-Override header for deterministic "now"
  - Tested via TestClient POST /score (full HTTP path so X-Now-Override flows through _resolve_now())
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.engine import INDEX, TRUST
from app.main import app

# Module-level client — do NOT use as context manager (avoids lifespan triggering load_index)
client = TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def reset_index() -> None:
    """Reset the module-global INDEX singleton to empty state."""
    INDEX.chunks.clear()
    INDEX.multitoken_to_chunks.clear()
    INDEX.chunk_multitokens.clear()
    INDEX.multitoken_frequency.clear()
    INDEX.total_chunks = 0
    INDEX._chunks_since_snapshot = 0


def _index_chunks(chunks: list[dict]) -> None:
    """POST to /index to insert chunks into INDEX."""
    resp = client.post("/index", json={"chunks": chunks})
    assert resp.status_code == 200, f"Unexpected /index status: {resp.status_code}, body: {resp.text}"


# ---------------------------------------------------------------------------
# field_completeness (direct TRUST unit test, no HTTP)
# ---------------------------------------------------------------------------


def test_trust_field_completeness() -> None:
    """Chunk with all 5 metadata fields -> field_completeness=1.0; text-only -> 0.0."""
    now = datetime(2026, 4, 19, tzinfo=timezone.utc)

    # All 5 optional metadata fields populated
    full = {
        "chunk_id": "full",
        "text": "interest rates bonds market financial analysis",
        "title": "Market Analysis",
        "category": "finance",
        "tags": ["interest", "rates", "bonds"],
        "source": "financial-report-2026",
        "timestamp": "2026-04-18T00:00:00Z",
    }
    _, b1 = TRUST.calculate(full, now)
    assert b1["field_completeness"] == 1.0, f"Expected 1.0, got {b1['field_completeness']}"

    # All optional fields absent (text-only chunk)
    bare = {
        "chunk_id": "bare",
        "text": "interest rates bonds market financial analysis",
        "title": None,
        "category": None,
        "tags": [],
        "source": None,
        "timestamp": None,
    }
    _, b2 = TRUST.calculate(bare, now)
    assert b2["field_completeness"] == 0.0, f"Expected 0.0, got {b2['field_completeness']}"


# ---------------------------------------------------------------------------
# recency_decay (HTTP via X-Now-Override header)
# ---------------------------------------------------------------------------


def test_trust_recency_decay() -> None:
    """Fresh chunk (timestamp=today) scores higher trust than stale chunk (1 year ago)."""
    reset_index()

    now_iso = "2026-04-19T00:00:00Z"       # Fixed "now" for determinism
    old_iso = "2025-04-19T00:00:00Z"        # 1 year ago

    # Both chunks have identical text — only timestamp differs
    # This isolates the recency effect from any relevancy difference
    _index_chunks([
        {
            "chunk_id": "fresh",
            "text": "interest rates bond market financial",
            "timestamp": now_iso,
        },
        {
            "chunk_id": "stale",
            "text": "interest rates bond market financial",
            "timestamp": old_iso,
        },
    ])

    resp = client.post(
        "/score",
        json={"prompt": "interest rates"},
        headers={"X-Now-Override": now_iso},
    )
    assert resp.status_code == 200, f"POST /score failed: {resp.status_code} {resp.text}"

    results = {r["chunk_id"]: r for r in resp.json()["results"]}
    assert "fresh" in results, "fresh chunk not in results"
    assert "stale" in results, "stale chunk not in results"
    assert results["fresh"]["trustworthiness_score"] > results["stale"]["trustworthiness_score"], (
        f"fresh trust={results['fresh']['trustworthiness_score']} not > "
        f"stale trust={results['stale']['trustworthiness_score']}"
    )
