"""Integration tests for POST /score HTTP endpoint.

Covers:
  200 response shape — {prompt, results:[{chunk_id, relevancy_score,
                  trustworthiness_score, combined_score}]}
  results sorted by combined_score desc; top_k slicing
  empty corpus -> 422 error="empty_corpus";
                 no-overlap prompt -> 400 error="no_matches"

INDEX state is reset before each test via reset_index() helper to ensure isolation.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.engine import INDEX
from app.main import app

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


def _today_iso() -> str:
    """Return today's date as ISO 8601 UTC string (fresh = recency ~1.0)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Error path tests
# ---------------------------------------------------------------------------


class TestEmptyCorpus422:
    """POST /score on empty corpus returns 422 with error='empty_corpus'."""

    def test_empty_corpus_returns_422(self) -> None:
        reset_index()

        resp = client.post("/score", json={"prompt": "interest rates"})

        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "empty_corpus"

    def test_empty_corpus_response_has_message(self) -> None:
        reset_index()

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        assert "message" in body
        assert isinstance(body["message"], str)
        assert len(body["message"]) > 0


class TestNoMatches400:
    """POST /score with no-overlap prompt on non-empty corpus returns 400 with error='no_matches'."""

    def test_no_overlap_prompt_returns_400(self) -> None:
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        # Prompt with no token overlap with indexed chunks
        resp = client.post("/score", json={"prompt": "cooking pasta recipe"})

        assert resp.status_code == 400
        body = resp.json()
        assert body["error"] == "no_matches"

    def test_no_matches_response_has_message(self) -> None:
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={"prompt": "cooking pasta recipe"})

        body = resp.json()
        assert "message" in body
        assert isinstance(body["message"], str)
        assert len(body["message"]) > 0


# ---------------------------------------------------------------------------
# Valid request response shape tests
# ---------------------------------------------------------------------------


class TestValidRequest200:
    """POST /score 200 response with valid corpus — shape verification."""

    def test_score_valid_request_returns_200(self) -> None:
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={"prompt": "interest rates"})

        assert resp.status_code == 200

    def test_score_response_has_prompt_field(self) -> None:
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        assert "prompt" in body
        assert body["prompt"] == "interest rates"

    def test_score_response_has_results_list(self) -> None:
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        assert "results" in body
        assert isinstance(body["results"], list)

    def test_score_result_has_required_fields(self) -> None:
        """Each result must have chunk_id, relevancy_score, trustworthiness_score, combined_score."""
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        assert len(body["results"]) >= 1
        result = body["results"][0]
        assert "chunk_id" in result
        assert "relevancy_score" in result
        assert "trustworthiness_score" in result
        assert "combined_score" in result

    def test_score_result_chunk_id_matches_indexed(self) -> None:
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        chunk_ids = {r["chunk_id"] for r in body["results"]}
        assert "doc1" in chunk_ids

    def test_score_result_scores_in_valid_range(self) -> None:
        """All three scores must be in [0.0, 1.0]."""
        reset_index()
        _index_chunks([
            {"chunk_id": "doc1", "text": "interest rates financial bonds"},
            {"chunk_id": "doc2", "text": "interest rates economics market"},
        ])

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        for result in body["results"]:
            assert 0.0 <= result["relevancy_score"] <= 1.0, (
                f"relevancy_score out of range: {result['relevancy_score']}"
            )
            assert 0.0 <= result["trustworthiness_score"] <= 1.0, (
                f"trustworthiness_score out of range: {result['trustworthiness_score']}"
            )
            assert 0.0 <= result["combined_score"] <= 1.0, (
                f"combined_score out of range: {result['combined_score']}"
            )

    def test_combined_score_is_geometric_mean_of_rel_and_trust(self) -> None:
        """combined_score = sqrt(relevancy_score * trustworthiness_score)."""
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        result = body["results"][0]
        expected_combined = math.sqrt(result["relevancy_score"] * result["trustworthiness_score"])
        assert abs(result["combined_score"] - expected_combined) < 1e-9, (
            f"combined={result['combined_score']} != sqrt({result['relevancy_score']} * "
            f"{result['trustworthiness_score']}) = {expected_combined}"
        )


class TestTrustStub:
    """Chunks with all 5 metadata fields and a fresh timestamp have trust=1.0
    and combined_score == relevancy_score (since sqrt(rel*1.0) = rel)."""

    def test_full_metadata_trust_equals_one(self) -> None:
        """trustworthiness_score=1.0 when all 5 fields present + timestamp today."""
        reset_index()
        today = _today_iso()
        _index_chunks([{
            "chunk_id": "doc1",
            "text": "interest rates financial bonds analysis",
            "title": "Interest Rates Analysis",
            "category": "finance",
            "tags": ["interest", "rates"],
            "source": "financial-report",
            "timestamp": today,
        }])

        resp = client.post("/score", json={"prompt": "interest rates"})

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 1
        result = body["results"][0]
        # All 5 fields present + timestamp from today -> completeness=1.0, recency~1.0
        assert abs(result["trustworthiness_score"] - 1.0) < 1e-6, (
            f"Expected trust ~1.0, got {result['trustworthiness_score']}"
        )

    def test_full_metadata_combined_equals_relevancy(self) -> None:
        """When trust=1.0, combined_score == relevancy_score (sqrt(rel*1.0) = rel)."""
        reset_index()
        today = _today_iso()
        _index_chunks([{
            "chunk_id": "doc1",
            "text": "interest rates financial bonds analysis",
            "title": "Interest Rates Analysis",
            "category": "finance",
            "tags": ["interest", "rates"],
            "source": "financial-report",
            "timestamp": today,
        }])

        resp = client.post("/score", json={"prompt": "interest rates"})

        body = resp.json()
        result = body["results"][0]
        # combined = sqrt(rel * 1.0) = rel
        assert abs(result["combined_score"] - result["relevancy_score"]) < 1e-6, (
            f"Expected combined ~= relevancy when trust=1.0, "
            f"got combined={result['combined_score']}, relevancy={result['relevancy_score']}"
        )


class TestChunkIdsFilter:
    """chunk_ids filter restricts scoring candidates."""

    def test_chunk_ids_filter_excludes_non_listed_chunks(self) -> None:
        reset_index()
        _index_chunks([
            {"chunk_id": "doc1", "text": "interest rates financial bonds"},
            {"chunk_id": "doc2", "text": "interest rates economics market"},
            {"chunk_id": "doc3", "text": "interest rates bonds analysis"},
        ])

        resp = client.post("/score", json={
            "prompt": "interest rates",
            "chunk_ids": ["doc1", "doc2"],
        })

        assert resp.status_code == 200
        body = resp.json()
        result_ids = {r["chunk_id"] for r in body["results"]}
        assert "doc3" not in result_ids, f"doc3 should have been filtered out, got {result_ids}"

    def test_chunk_ids_filter_includes_only_listed_chunks(self) -> None:
        reset_index()
        _index_chunks([
            {"chunk_id": "doc1", "text": "interest rates financial bonds"},
            {"chunk_id": "doc2", "text": "interest rates economics market"},
            {"chunk_id": "doc3", "text": "interest rates bonds analysis"},
        ])

        resp = client.post("/score", json={
            "prompt": "interest rates",
            "chunk_ids": ["doc1"],
        })

        assert resp.status_code == 200
        body = resp.json()
        result_ids = {r["chunk_id"] for r in body["results"]}
        assert result_ids == {"doc1"}, f"Expected only doc1, got {result_ids}"

    def test_chunk_ids_filter_nonexistent_id_returns_no_matches(self) -> None:
        """chunk_ids with only non-existent IDs -> 400 no_matches."""
        reset_index()
        _index_chunks([{"chunk_id": "doc1", "text": "interest rates financial bonds"}])

        resp = client.post("/score", json={
            "prompt": "interest rates",
            "chunk_ids": ["ghost_id_that_does_not_exist"],
        })

        assert resp.status_code == 400
        body = resp.json()
        assert body["error"] == "no_matches"


# ---------------------------------------------------------------------------
# Sorting and top_k tests
# ---------------------------------------------------------------------------


class TestResultsSortedDesc:
    """results sorted by combined_score descending."""

    def test_results_sorted_by_combined_score_descending(self) -> None:
        reset_index()
        # doc_winner has title context boost; doc_loser has no context fields
        _index_chunks([
            {
                "chunk_id": "doc_winner",
                "text": "interest rates financial bonds market analysis",
                "title": "interest rates",
            },
            {
                "chunk_id": "doc_loser",
                "text": "interest rates",
            },
        ])

        resp = client.post("/score", json={"prompt": "interest rates"})

        assert resp.status_code == 200
        body = resp.json()
        results = body["results"]
        assert len(results) >= 2, f"Expected >=2 results, got {len(results)}"
        scores = [r["combined_score"] for r in results]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], (
                f"Results not sorted descending: scores={scores}"
            )

    def test_three_chunks_results_in_descending_order(self) -> None:
        reset_index()
        # Use varied text lengths and context fields to get differentiated scores
        _index_chunks([
            {
                "chunk_id": "chunk_a",
                "text": "interest rates bonds financial market analysis economics",
                "title": "interest rates",
                "category": "finance",
            },
            {
                "chunk_id": "chunk_b",
                "text": "interest rates economics",
            },
            {
                "chunk_id": "chunk_c",
                "text": "interest market analysis",
            },
        ])

        resp = client.post("/score", json={"prompt": "interest rates"})

        assert resp.status_code == 200
        body = resp.json()
        results = body["results"]
        scores = [r["combined_score"] for r in results]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], (
                f"Results not sorted descending: scores={scores}"
            )


class TestTopKSlicing:
    """top_k parameter limits result count."""

    def test_top_k_1_returns_single_result(self) -> None:
        reset_index()
        _index_chunks([
            {"chunk_id": "doc1", "text": "interest rates financial bonds"},
            {"chunk_id": "doc2", "text": "interest rates economics market"},
            {"chunk_id": "doc3", "text": "interest rates bonds analysis"},
        ])

        resp = client.post("/score", json={"prompt": "interest rates", "top_k": 1})

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 1, (
            f"top_k=1 should return 1 result, got {len(body['results'])}"
        )

    def test_top_k_2_returns_two_results(self) -> None:
        reset_index()
        _index_chunks([
            {"chunk_id": "doc1", "text": "interest rates financial bonds"},
            {"chunk_id": "doc2", "text": "interest rates economics market"},
            {"chunk_id": "doc3", "text": "interest rates bonds analysis"},
        ])

        resp = client.post("/score", json={"prompt": "interest rates", "top_k": 2})

        assert resp.status_code == 200
        body = resp.json()
        assert len(body["results"]) == 2, (
            f"top_k=2 should return 2 results, got {len(body['results'])}"
        )

    def test_top_k_larger_than_results_returns_all(self) -> None:
        reset_index()
        _index_chunks([
            {"chunk_id": "doc1", "text": "interest rates financial bonds"},
            {"chunk_id": "doc2", "text": "interest rates economics market"},
        ])

        resp = client.post("/score", json={"prompt": "interest rates", "top_k": 100})

        assert resp.status_code == 200
        body = resp.json()
        # top_k=100 but only 2 matching chunks -> get all 2
        assert len(body["results"]) == 2

    def test_top_k_1_returns_highest_combined_score(self) -> None:
        """top_k=1 must return the single result with the highest combined_score."""
        reset_index()
        _index_chunks([
            {
                "chunk_id": "doc_best",
                "text": "interest rates bonds financial analysis market economics",
                "title": "interest rates",
            },
            {"chunk_id": "doc_other", "text": "interest rates"},
        ])

        resp_all = client.post("/score", json={"prompt": "interest rates", "top_k": 100})
        resp_top1 = client.post("/score", json={"prompt": "interest rates", "top_k": 1})

        assert resp_all.status_code == 200
        assert resp_top1.status_code == 200
        all_results = resp_all.json()["results"]
        top1_results = resp_top1.json()["results"]
        assert len(top1_results) == 1
        best_chunk_id = max(all_results, key=lambda r: r["combined_score"])["chunk_id"]
        assert top1_results[0]["chunk_id"] == best_chunk_id
