"""Contract tests for GET /score/explain MatchedMultitoken.n correctness.

test_explain_matched_multitoken_n — covers:
  - Unigram match -> n == 1
  - Bigram match -> n == 2
  - Verifies engine.py fix: mt.split("~") vs mt.split() (whitespace)
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.engine import INDEX
from app.main import app

# Module-level client — do NOT use as context manager (avoids lifespan triggering load_index)
client = TestClient(app, raise_server_exceptions=True)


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


def test_explain_matched_multitoken_n() -> None:
    """GET /score/explain returns correct n values: unigram=1, bigram=2."""
    reset_index()
    _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

    resp = client.get("/score/explain/doc1?prompt=interest+rates")
    assert resp.status_code == 200, f"GET /explain failed: {resp.status_code} {resp.text}"

    body = resp.json()
    matched = {m["multitoken"]: m["n"] for m in body["relevancy"]["matched_multitokens"]}

    assert "interest" in matched, f"unigram 'interest' missing from matched_multitokens: {matched}"
    assert matched["interest"] == 1, f"Expected n=1 for 'interest', got {matched['interest']}"

    assert "interest~rates" in matched, f"bigram 'interest~rates' missing: {matched}"
    assert matched["interest~rates"] == 2, f"Expected n=2 for 'interest~rates', got {matched['interest~rates']}"
