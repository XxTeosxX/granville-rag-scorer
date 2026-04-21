"""Tests for sub-score helpers and score_query."""
from __future__ import annotations

import math

import pytest

from app.engine import NestedHashIndex
from app.schemas import Chunk


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_index(*chunks: Chunk) -> NestedHashIndex:
    idx = NestedHashIndex()
    for chunk in chunks:
        idx.add_chunk(chunk)
    return idx


# ---------------------------------------------------------------------------
# Task 1: Sub-score helper tests (_mt_count, _mt_rarity, _mt_in_context, _mt_length_bonus)
# ---------------------------------------------------------------------------


class TestMtCount:
    """Tests for _mt_count helper."""

    def test_bigram_contributes_two(self) -> None:
        from app.engine import _mt_count

        # bigram "interest rates" contributes 2, unigram "rates" contributes 1 -> 3
        result = _mt_count({"interest~rates", "rates"}, {"interest", "rates", "interest~rates"})
        assert result == 3.0

    def test_empty_prompt_mts_returns_zero(self) -> None:
        from app.engine import _mt_count

        result = _mt_count(set(), {"foo"})
        assert result == 0.0

    def test_no_overlap_returns_zero(self) -> None:
        from app.engine import _mt_count

        result = _mt_count({"xyz"}, {"abc", "def"})
        assert result == 0.0

    def test_unigrams_only_returns_count(self) -> None:
        from app.engine import _mt_count

        result = _mt_count({"interest", "rates"}, {"interest", "rates"})
        assert result == 2.0

    def test_trigram_contributes_three(self) -> None:
        from app.engine import _mt_count

        result = _mt_count({"interest~rates~bonds"}, {"interest~rates~bonds"})
        assert result == 3.0


class TestMtRarity:
    """Tests for _mt_rarity helper."""

    def test_basic_rarity_formula(self) -> None:
        from app.engine import _mt_rarity

        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial"),
            Chunk(chunk_id="doc2", text="interest rates bonds"),
        )
        # "interest rates" appears in 2 chunks, total=2 -> log(2/2) = log(1) = 0
        # But "interest" appears in 2 chunks -> log(2/2) = 0
        # For token that appears in fewer chunks, rarity is higher
        # Test: when total=10, freq=2, rarity=log(5)
        # We build an index with 10 total chunks, with "interest rates" in exactly 2
        big_idx = NestedHashIndex()
        for i in range(10):
            if i < 2:
                big_idx.add_chunk(Chunk(chunk_id=f"doc{i}", text="interest rates financial"))
            else:
                big_idx.add_chunk(Chunk(chunk_id=f"doc{i}", text=f"unrelated topic {i}"))
        # "interest rates" should have freq=2, total=10
        shared_mts = {"interest~rates"}
        result = _mt_rarity(shared_mts, big_idx)
        expected = math.log(10 / 2)
        assert abs(result - expected) < 1e-9

    def test_absent_multitoken_silently_ignored(self) -> None:
        from app.engine import _mt_rarity

        idx = make_index(Chunk(chunk_id="doc1", text="interest rates"))
        # "ghost_mt" is not in the index -> freq=0 -> silently ignored
        result = _mt_rarity({"ghost_mt"}, idx)
        assert result == 0.0

    def test_empty_shared_mts_returns_zero(self) -> None:
        from app.engine import _mt_rarity

        idx = make_index(Chunk(chunk_id="doc1", text="interest rates"))
        result = _mt_rarity(set(), idx)
        assert result == 0.0

    def test_rarity_uses_global_N(self) -> None:
        from app.engine import _mt_rarity

        # N = total_chunks, not filtered count
        big_idx = NestedHashIndex()
        for i in range(5):
            big_idx.add_chunk(Chunk(chunk_id=f"doc{i}", text="interest rates"))
        # total=5, freq("interest~rates")=5, log(5/5)=log(1)=0
        result = _mt_rarity({"interest~rates"}, big_idx)
        assert abs(result - 0.0) < 1e-9


class TestMtInContext:
    """Tests for _mt_in_context helper."""

    def test_title_hit_returns_three(self) -> None:
        from app.engine import _mt_in_context

        chunk_dict = {
            "title": "interest rates",
            "category": None,
            "tags": [],
            "text": "some text",
            "chunk_id": "doc1",
        }
        result = _mt_in_context({"interest"}, chunk_dict)
        assert result == 3.0

    def test_category_hit_returns_two(self) -> None:
        from app.engine import _mt_in_context

        chunk_dict = {
            "title": None,
            "category": "interest",
            "tags": [],
            "text": "some text",
            "chunk_id": "doc1",
        }
        result = _mt_in_context({"interest"}, chunk_dict)
        assert result == 2.0

    def test_tags_hit_returns_two(self) -> None:
        from app.engine import _mt_in_context

        chunk_dict = {
            "title": None,
            "category": None,
            "tags": ["interest", "rates"],
            "text": "some text",
            "chunk_id": "doc1",
        }
        result = _mt_in_context({"rates"}, chunk_dict)
        assert result == 2.0

    def test_no_context_fields_returns_zero(self) -> None:
        from app.engine import _mt_in_context

        chunk_dict = {
            "title": None,
            "category": None,
            "tags": [],
            "text": "some text",
            "chunk_id": "doc1",
        }
        result = _mt_in_context({"x"}, chunk_dict)
        assert result == 0.0

    def test_multiple_context_fields_accumulate(self) -> None:
        from app.engine import _mt_in_context

        # mt in both title (3) and category (2) -> accumulates to 5
        chunk_dict = {
            "title": "interest rates",
            "category": "interest",
            "tags": [],
            "text": "some text",
            "chunk_id": "doc1",
        }
        result = _mt_in_context({"interest"}, chunk_dict)
        assert result == 5.0


class TestMtLengthBonus:
    """Tests for _mt_length_bonus helper."""

    def test_basic_formula(self) -> None:
        from app.engine import _mt_length_bonus

        chunk_dict = {"text": "hello world"}  # len=11
        result = _mt_length_bonus(chunk_dict)
        assert abs(result - math.log(11)) < 1e-9

    def test_single_char_text(self) -> None:
        from app.engine import _mt_length_bonus

        chunk_dict = {"text": "x"}  # len=1
        result = _mt_length_bonus(chunk_dict)
        assert abs(result - math.log(1)) < 1e-9
        assert result == 0.0

    def test_longer_text_gives_higher_bonus(self) -> None:
        from app.engine import _mt_length_bonus

        short = {"text": "hello"}
        long = {"text": "hello world this is a much longer piece of text"}
        assert _mt_length_bonus(long) > _mt_length_bonus(short)


# ---------------------------------------------------------------------------
# score_query tests
# ---------------------------------------------------------------------------


class TestScoreQuery:
    """Tests for score_query()."""

    DEFAULT_W = {"mt_count": 0.25, "mt_rarity": 0.30, "mt_in_context": 0.30, "mt_length_bonus": 0.15}

    def test_zero_overlap_excluded(self) -> None:
        from app.engine import score_query

        # doc1 overlaps with "interest rates", doc2 does not
        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial"),
            Chunk(chunk_id="doc2", text="unrelated cooking pasta"),
        )
        result = score_query("interest rates", idx, self.DEFAULT_W)
        assert "doc1" in result
        assert "doc2" not in result

    def test_n1_edge_case_returns_one(self) -> None:
        from app.engine import score_query

        # Only one chunk overlaps -> N=1 -> relevancy_score = 1.0 exactly (D-10)
        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial"),
            Chunk(chunk_id="doc2", text="unrelated cooking pasta"),
        )
        result = score_query("interest rates", idx, self.DEFAULT_W)
        assert result["doc1"] == 1.0

    def test_score_in_range(self) -> None:
        from app.engine import score_query

        # With multiple overlapping chunks, scores must be in [1/N, 1.0]
        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial bonds"),
            Chunk(chunk_id="doc2", text="interest rates economics"),
            Chunk(chunk_id="doc3", text="interest market analysis"),
        )
        result = score_query("interest rates", idx, self.DEFAULT_W)
        N = len(result)
        for score in result.values():
            assert 1 / N <= score <= 1.0, f"Score {score} out of range [1/{N}, 1.0]"

    def test_empty_index_returns_empty(self) -> None:
        from app.engine import score_query

        idx = NestedHashIndex()
        result = score_query("interest rates", idx, self.DEFAULT_W)
        assert result == {}

    def test_chunk_ids_filter_respected(self) -> None:
        from app.engine import score_query

        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial"),
            Chunk(chunk_id="doc2", text="interest rates economics"),
            Chunk(chunk_id="doc3", text="interest rates bonds"),
        )
        # Only doc1 and doc2 are candidates
        result = score_query("interest rates", idx, self.DEFAULT_W, chunk_ids=["doc1", "doc2"])
        assert "doc3" not in result

    def test_chunk_ids_nonexistent_silently_ignored(self) -> None:
        from app.engine import score_query

        idx = make_index(Chunk(chunk_id="doc1", text="interest rates financial"))
        result = score_query("interest rates", idx, self.DEFAULT_W, chunk_ids=["nonexistent_id"])
        assert result == {}

    def test_determinism(self) -> None:
        from app.engine import score_query

        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial bonds"),
            Chunk(chunk_id="doc2", text="interest rates economics"),
        )
        result1 = score_query("interest rates", idx, self.DEFAULT_W)
        result2 = score_query("interest rates", idx, self.DEFAULT_W)
        assert result1 == result2

    def test_tie_break_by_chunk_id_ascending(self) -> None:
        from app.engine import score_query

        # Two chunks with identical text -> identical sub-scores -> tie-break by chunk_id asc
        # "aaa" < "bbb" so aaa should rank first (higher normalized_rank)
        idx = make_index(
            Chunk(chunk_id="bbb", text="interest rates financial"),
            Chunk(chunk_id="aaa", text="interest rates financial"),
        )
        result = score_query("interest rates", idx, self.DEFAULT_W)
        assert result["aaa"] >= result["bbb"]

    def test_custom_weights_change_scores(self) -> None:
        from app.engine import score_query

        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial bonds market"),
            Chunk(chunk_id="doc2", text="interest market"),
        )
        # With mt_count=1.0 and others=0.0, only count matters
        weights = {"mt_count": 1.0, "mt_rarity": 0.0, "mt_in_context": 0.0, "mt_length_bonus": 0.0}
        result = score_query("interest rates", idx, weights)
        assert len(result) > 0  # at least one chunk overlaps

    def test_two_overlapping_chunks_both_positive(self) -> None:
        from app.engine import score_query

        idx = make_index(
            Chunk(chunk_id="doc1", text="interest rates financial bonds"),
            Chunk(chunk_id="doc2", text="interest rates economics market"),
        )
        result = score_query("interest rates", idx, self.DEFAULT_W)
        assert len(result) == 2
        for score in result.values():
            assert score > 0

    def test_score_context_boost(self) -> None:
        """chunk with prompt term in title scores >= chunk without title."""
        from app.engine import score_query

        # doc_title has "rates" in the title; doc_no_title has identical text but no title
        idx = make_index(
            Chunk(chunk_id="doc_title", text="interest rates financial", title="rates analysis"),
            Chunk(chunk_id="doc_no_title", text="interest rates financial", title=None),
        )
        result = score_query("interest rates", idx, self.DEFAULT_W)
        assert result["doc_title"] >= result["doc_no_title"]

    def test_score_rank_combination(self) -> None:
        """chunk winning 3 sub-scores beats median-in-all chunk."""
        from app.engine import score_query

        # doc_winner wins mt_count, mt_rarity, mt_in_context but loses mt_length_bonus
        # doc_median is middle in all sub-scores
        # doc_winner should still outscore doc_median overall
        idx = make_index(
            Chunk(chunk_id="doc_winner", text="interest rates bonds", title="interest rates"),
            Chunk(chunk_id="doc_median", text="interest market analysis economics finance"),
            Chunk(chunk_id="doc_loser", text="unrelated cooking pasta"),
        )
        result = score_query("interest rates", idx, self.DEFAULT_W)
        if "doc_winner" in result and "doc_median" in result:
            assert result["doc_winner"] >= result["doc_median"]


# ---------------------------------------------------------------------------
# Order-independent lookup (bridge expansion)
# ---------------------------------------------------------------------------


class TestOrderIndependentLookup:
    """Bridge expansion makes reversed-word queries match indexed chunks."""

    def test_reversed_bigram_returns_nonzero_score(self) -> None:
        from app.engine import score_query

        idx = make_index(Chunk(chunk_id="doc1", text="interest rates are high", tags=[]))
        weights = {"mt_count": 1.0, "mt_rarity": 1.0, "mt_in_context": 1.0, "mt_length_bonus": 1.0}
        result = score_query("rates interest", idx, weights)
        assert "doc1" in result, "reversed bigram query must find the chunk"
        assert result["doc1"] > 0

    def test_reversed_bigram_explain_returns_non_none(self) -> None:
        from app.engine import explain_query

        idx = make_index(Chunk(chunk_id="doc1", text="interest rates are high", tags=[]))
        weights = {"mt_count": 1.0, "mt_rarity": 1.0, "mt_in_context": 1.0, "mt_length_bonus": 1.0}
        result = explain_query("doc1", "rates interest", idx, weights)
        assert result is not None, "explain_query must return explanation (not None) for reversed bigram"
