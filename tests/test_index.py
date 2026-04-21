"""Tests for NestedHashIndex and INDEX singleton in app.engine.

Covers state structure, add_chunk, remove_chunk,
re-indexing invariant, and all query operations.
"""
from __future__ import annotations

import pytest

from app.engine import INDEX, NestedHashIndex, tokenize
from app.schemas import Chunk


def make_chunk(chunk_id: str, text: str, **kwargs) -> Chunk:
    """Helper to create a Chunk with minimal required fields."""
    return Chunk(chunk_id=chunk_id, text=text, tags=kwargs.get("tags", []))


class TestNestedHashIndexInit:
    """7-attribute state structure initialized: 5 dicts, total_chunks int, _chunks_since_snapshot int."""

    def test_has_all_required_attributes(self) -> None:
        idx = NestedHashIndex()
        for attr in ["chunks", "multitoken_to_chunks", "chunk_multitokens",
                     "multitoken_frequency", "total_chunks", "_chunks_since_snapshot"]:
            assert hasattr(idx, attr), f"missing attribute: {attr}"

    def test_initial_state_is_empty(self) -> None:
        idx = NestedHashIndex()
        assert idx.chunks == {}
        assert idx.multitoken_to_chunks == {}
        assert idx.chunk_multitokens == {}
        assert idx.multitoken_frequency == {}
        assert idx.total_chunks == 0
        assert idx._chunks_since_snapshot == 0


class TestAddChunk:
    """add_chunk semantics."""

    def test_new_chunk_increments_total(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates fed"))
        assert idx.total_chunks == 1

    def test_d03_counter_increments_on_new(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        assert idx._chunks_since_snapshot == 1

    def test_chunk_stored_as_dict_not_pydantic(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        stored = idx.get_chunk("doc1")
        assert isinstance(stored, dict), "stored value must be plain dict (chunk.model_dump())"

    def test_multitokens_indexed(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        assert "interest" in idx.chunk_multitokens["doc1"]
        assert "rates" in idx.chunk_multitokens["doc1"]
        assert "interest~rates" in idx.chunk_multitokens["doc1"]


class TestReindex:
    """re-indexing same chunk_id produces no orphan multitokens."""

    def test_reindex_total_chunks_unchanged(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates fed"))
        idx.add_chunk(make_chunk("doc1", "something else entirely"))
        assert idx.total_chunks == 1, "re-index must not change total_chunks"

    def test_reindex_d03_counter_increments(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates fed"))
        idx.add_chunk(make_chunk("doc1", "something else entirely"))
        assert idx._chunks_since_snapshot == 2, "re-index must increment snapshot counter"

    def test_reindex_removes_old_multitokens(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates fed"))
        idx.add_chunk(make_chunk("doc1", "something else entirely"))
        assert "interest" not in idx.chunk_multitokens["doc1"], "old multitoken must be removed"

    def test_reindex_invariant_len_equals_frequency(self) -> None:
        """Invariant: len(multitoken_to_chunks[mt]) == multitoken_frequency[mt]."""
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates fed"))
        idx.add_chunk(make_chunk("doc1", "something else entirely"))
        for mt, freq in idx.multitoken_frequency.items():
            assert len(idx.multitoken_to_chunks[mt]) == freq, f"invariant broken for {mt}"

    def test_d03_counter_increments_before_is_reindex_check(self) -> None:
        """counter increments unconditionally, even for re-index."""
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "first text"))
        assert idx._chunks_since_snapshot == 1
        idx.add_chunk(make_chunk("doc1", "second text"))
        assert idx._chunks_since_snapshot == 2


class TestRemoveChunk:
    """remove_chunk semantics."""

    def test_remove_decrements_total(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        idx.remove_chunk("doc1")
        assert idx.total_chunks == 0

    def test_remove_cleans_all_state(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        idx.remove_chunk("doc1")
        assert "doc1" not in idx.chunks
        assert "doc1" not in idx.chunk_multitokens

    def test_remove_nonexistent_is_noop(self) -> None:
        idx = NestedHashIndex()
        idx.remove_chunk("nonexistent")  # must not raise
        assert idx.total_chunks == 0


class TestQueryOperations:
    """query operations."""

    def test_get_chunks_with_multitoken_returns_set(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        result = idx.get_chunks_with_multitoken("interest")
        assert isinstance(result, set)
        assert "doc1" in result

    def test_get_chunks_with_unknown_multitoken_returns_empty_set(self) -> None:
        idx = NestedHashIndex()
        result = idx.get_chunks_with_multitoken("zzz_unknown")
        assert result == set()

    def test_get_frequency_returns_correct_count(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        idx.add_chunk(make_chunk("doc2", "interest something"))
        assert idx.get_frequency("interest") == 2

    def test_get_frequency_unknown_returns_zero(self) -> None:
        idx = NestedHashIndex()
        assert idx.get_frequency("zzz_unknown") == 0

    def test_get_chunk_returns_dict(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        result = idx.get_chunk("doc1")
        assert result is not None
        assert isinstance(result, dict)
        assert result["chunk_id"] == "doc1"

    def test_get_chunk_nonexistent_returns_none(self) -> None:
        idx = NestedHashIndex()
        assert idx.get_chunk("nonexistent") is None

    def test_stats_returns_correct_keys(self) -> None:
        idx = NestedHashIndex()
        s = idx.stats()
        assert "total_chunks" in s
        assert "unique_multitokens" in s

    def test_stats_returns_correct_values(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates"))
        s = idx.stats()
        assert s["total_chunks"] == 1
        assert s["unique_multitokens"] > 0


class TestINDEXSingleton:
    """module-global INDEX singleton is a NestedHashIndex instance."""

    def test_index_is_nested_hash_index(self) -> None:
        assert isinstance(INDEX, NestedHashIndex)


class TestSortedNgramsInit:
    """sorted_ngrams field initialized as empty dict."""

    def test_sorted_ngrams_exists(self) -> None:
        idx = NestedHashIndex()
        assert hasattr(idx, "sorted_ngrams"), "missing attribute: sorted_ngrams"

    def test_sorted_ngrams_initial_state_empty(self) -> None:
        idx = NestedHashIndex()
        assert idx.sorted_ngrams == {}


class TestSortedNgramsPopulation:
    """add_chunk populates sorted_ngrams with canonical key mapping."""

    def test_bigram_canonical_key_created(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates are high"))
        assert "interest~rates" in idx.sorted_ngrams

    def test_bigram_canonical_maps_to_ordered_variant(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "interest rates are high"))
        assert "interest~rates" in idx.sorted_ngrams["interest~rates"]

    def test_unigram_is_self_canonical(self) -> None:
        idx = NestedHashIndex()
        idx.add_chunk(make_chunk("doc1", "rates"))
        assert "rates" in idx.sorted_ngrams
        assert "rates" in idx.sorted_ngrams["rates"]
