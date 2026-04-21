"""End-to-end API contract tests.

test_api_full_flow — covers:
  - POST /index → POST /score → GET /score/explain chain all return 200
  - ExplainResponse body contains top-level keys: relevancy, trustworthiness, combined_score
  - Exercises the complete request pipeline end-to-end

test_api_empty_corpus — covers:
  - POST /score on empty corpus returns 422 with error="empty_corpus"
  - Empty corpus guard in POST /score handler

test_health_empty — covers:
  - GET /health on empty corpus returns 200, status=ok, corpus_loaded=False, total_chunks=0

test_health_with_data — covers:
  - GET /health after indexing returns corpus_loaded=True, total_chunks matches indexed count

test_corpus_stats_empty — covers:
  - GET /corpus/stats on empty corpus returns zeroed structure, top_multitokens_by_rarity=[]

test_corpus_stats_with_data — covers:
  - GET /corpus/stats after indexing returns correct shape for all 5 fields
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.engine import INDEX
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
    INDEX.sorted_ngrams.clear()
    INDEX.total_chunks = 0
    INDEX._chunks_since_snapshot = 0


def _index_chunks(chunks: list[dict]) -> None:
    """POST to /index to insert chunks into INDEX."""
    resp = client.post("/index", json={"chunks": chunks})
    assert resp.status_code == 200, f"Unexpected /index status: {resp.status_code}, body: {resp.text}"


# ---------------------------------------------------------------------------
# full_flow (POST /index → POST /score → GET /explain chain)
# ---------------------------------------------------------------------------


def test_api_full_flow() -> None:
    """index → score → explain chain: all steps return 200 with correct shapes."""
    reset_index()
    _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds market"}])

    # Step 1: score
    score_resp = client.post("/score", json={"prompt": "interest rates"})
    assert score_resp.status_code == 200, f"POST /score failed: {score_resp.status_code} {score_resp.text}"
    results = score_resp.json()["results"]
    assert len(results) >= 1, "Expected at least 1 scored result"

    # Step 2: explain the top-ranked chunk
    chunk_id = results[0]["chunk_id"]
    explain_resp = client.get(f"/score/explain/{chunk_id}?prompt=interest+rates")
    assert explain_resp.status_code == 200, (
        f"GET /explain failed: {explain_resp.status_code} {explain_resp.text}"
    )

    body = explain_resp.json()
    assert "relevancy" in body, f"'relevancy' key missing from explain response: {body.keys()}"
    assert "trustworthiness" in body, f"'trustworthiness' key missing from explain response: {body.keys()}"
    assert "combined_score" in body, f"'combined_score' key missing from explain response: {body.keys()}"
    assert isinstance(body["combined_score"], float), (
        f"combined_score expected float, got {type(body['combined_score'])}"
    )


# ---------------------------------------------------------------------------
# empty_corpus (POST /score → 422 guard)
# ---------------------------------------------------------------------------


def test_api_empty_corpus() -> None:
    """POST /score on empty corpus returns 422 with error='empty_corpus'."""
    reset_index()
    resp = client.post("/score", json={"prompt": "interest rates"})
    assert resp.status_code == 422, f"Expected 422, got {resp.status_code}: {resp.text}"
    assert resp.json()["error"] == "empty_corpus", (
        f"Expected error='empty_corpus', got: {resp.json()}"
    )


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


def test_health_empty() -> None:
    """GET /health on empty corpus returns 200, corpus_loaded=False, total_chunks=0."""
    reset_index()
    resp = client.get("/health")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert body["status"] == "ok", f"Expected status=ok, got: {body}"
    assert body["corpus_loaded"] is False, f"Expected corpus_loaded=False, got: {body}"
    assert body["total_chunks"] == 0, f"Expected total_chunks=0, got: {body}"


def test_health_with_data() -> None:
    """GET /health after indexing returns corpus_loaded=True and correct total_chunks."""
    reset_index()
    _index_chunks([
        {"chunk_id": "h1", "text": "interest rates"},
        {"chunk_id": "h2", "text": "financial bonds"},
    ])
    resp = client.get("/health")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert body["status"] == "ok", f"Expected status=ok, got: {body}"
    assert body["corpus_loaded"] is True, f"Expected corpus_loaded=True, got: {body}"
    assert body["total_chunks"] == 2, f"Expected total_chunks=2, got: {body}"


# ---------------------------------------------------------------------------
# GET /corpus/stats
# ---------------------------------------------------------------------------


def test_corpus_stats_empty() -> None:
    """GET /corpus/stats on empty corpus returns zeroed structure."""
    reset_index()
    resp = client.get("/corpus/stats")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert body["total_chunks"] == 0
    assert body["unique_multitokens"] == 0
    assert body["avg_chunk_length_chars"] == 0.0
    assert body["top_multitokens_by_rarity"] == [], f"Expected empty list, got: {body['top_multitokens_by_rarity']}"
    coverage = body["context_field_coverage"]
    for field in ("title", "category", "tags", "source", "timestamp"):
        assert coverage[field] == 0.0, f"Expected {field}=0.0, got: {coverage[field]}"


def test_corpus_stats_with_data() -> None:
    """GET /corpus/stats after indexing returns correct shape and non-zero values."""
    reset_index()
    _index_chunks([{
        "chunk_id": "s1",
        "text": "interest rates financial bonds market",
        "title": "Finance 101",
        "category": "finance",
        "tags": ["rates", "bonds"],
        "source": "https://example.com",
        "timestamp": "2024-01-01T00:00:00Z",
    }])
    resp = client.get("/corpus/stats")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
    body = resp.json()
    assert body["total_chunks"] == 1
    assert body["unique_multitokens"] > 0
    assert body["avg_chunk_length_chars"] > 0.0
    assert isinstance(body["top_multitokens_by_rarity"], list)
    coverage = body["context_field_coverage"]
    for field in ("title", "category", "tags", "source", "timestamp"):
        assert coverage[field] == 1.0, f"Expected {field}=1.0, got: {coverage[field]}"


# ---------------------------------------------------------------------------
# Storage round-trip for sorted_ngrams
# ---------------------------------------------------------------------------


def test_sorted_ngrams_storage_round_trip(tmp_path) -> None:
    """save_index + load_index preserves sorted_ngrams field."""
    from app.engine import NestedHashIndex
    from app.schemas import Chunk
    from app.storage import save_index, load_index

    idx = NestedHashIndex()
    idx.add_chunk(Chunk(chunk_id="doc1", text="interest rates are high", tags=[]))
    assert "interest~rates" in idx.sorted_ngrams  # sanity: Plan 01 working

    path = tmp_path / "index.json"
    save_index(idx, path)
    loaded = load_index(path)

    assert loaded is not None
    assert "interest~rates" in loaded.sorted_ngrams
    assert loaded.sorted_ngrams["interest~rates"] == {"interest~rates"}


def test_sorted_ngrams_survives_restart(tmp_path) -> None:
    """sorted_ngrams assigned from loaded index enables bridge expansion after restart.

    Simulates the full restart path:
      1. Build index, add chunk, save to disk
      2. Load from disk into `loaded`
      3. Create an empty INDEX clone (`restarted`) — sorted_ngrams = {}
      4. Apply lifespan assignment: restarted.sorted_ngrams = loaded.sorted_ngrams
      5. Copy remaining fields so score_query has data to work with
      6. A reversed-word query "rates interest" must return non-zero score for "doc1"

    This test documents the contract that main.py lifespan MUST fulfill.
    If sorted_ngrams is NOT copied (step 4 removed), score_query returns {} for
    reversed-word queries — the bridge expansion finds nothing.
    """
    from app.engine import NestedHashIndex, score_query
    from app.schemas import Chunk
    from app.storage import save_index, load_index

    # Step 1: build populated index
    idx = NestedHashIndex()
    idx.add_chunk(Chunk(chunk_id="doc1", text="interest rates are high", tags=[]))
    assert "interest~rates" in idx.sorted_ngrams  # sanity check

    # Step 2: persist and reload
    path = tmp_path / "index.json"
    save_index(idx, path)
    loaded = load_index(path)
    assert loaded is not None
    assert "interest~rates" in loaded.sorted_ngrams  # storage round-trip OK

    # Step 3: create empty INDEX clone (simulates NestedHashIndex() at app startup)
    restarted = NestedHashIndex()
    assert restarted.sorted_ngrams == {}  # confirm bridge would be empty without fix

    # Step 4: apply all lifespan assignments (mirrors what main.py lifespan MUST do)
    restarted.chunks = loaded.chunks
    restarted.multitoken_to_chunks = loaded.multitoken_to_chunks
    restarted.chunk_multitokens = loaded.chunk_multitokens
    restarted.multitoken_frequency = loaded.multitoken_frequency
    restarted.total_chunks = loaded.total_chunks
    restarted.sorted_ngrams = loaded.sorted_ngrams  # THE FIX — main.py line being tested

    # Step 5: reversed-word query must match via bridge expansion
    weights = {"mt_count": 1.0, "mt_rarity": 1.0, "mt_in_context": 1.0, "mt_length_bonus": 1.0}
    result = score_query("rates interest", restarted, weights)

    assert "doc1" in result, (
        "reversed-word query must find doc1 after restart — "
        "bridge expansion requires sorted_ngrams to be assigned from loaded index"
    )
    assert result["doc1"] > 0, f"expected non-zero score for doc1, got {result.get('doc1')}"
