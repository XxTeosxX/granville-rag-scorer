"""Tests for tokenize() and _generate_ngrams() in app.engine.

Covers tokenize() and _generate_ngrams() behaviors.
"""
from __future__ import annotations

import pytest

from app.engine import tokenize


class TestTokenizerOrdering:
    """ordered n-grams; order preserved."""

    def test_unigrams_and_bigram_present(self) -> None:
        result = tokenize("interest rates")
        assert result == ["interest", "rates", "interest~rates"]

    def test_reversed_bigram_absent(self) -> None:
        assert "rates interest" not in tokenize("interest rates")

    def test_stopword_absent_but_bigram_correct(self) -> None:
        result = tokenize("the fed raised")
        assert result == ["fed", "raised", "fed~raised"]


class TestTokenizerStopwords:
    """stopwords removed."""

    def test_all_stopwords_removed(self) -> None:
        result = tokenize("the a an")
        assert result == []

    def test_stopword_the_absent(self) -> None:
        assert "the" not in tokenize("the fed raised")

    def test_stopword_does_not_appear_in_ngrams(self) -> None:
        # "fed raised" should exist but no ngram should start with "the"
        result = tokenize("the fed raised")
        for token in result:
            assert not token.startswith("the "), f"stopword leaked into ngram: {token}"


class TestTokenizerDigits:
    """single-digit numbers kept."""

    def test_digit_survives_one_char_filter(self) -> None:
        assert "25" in tokenize("raised by 25 bps")


class TestTokenizerInternalPunctuation:
    """internal hyphens and apostrophes preserved."""

    def test_apostrophe_preserved(self) -> None:
        assert tokenize("don't") == ["don't"]

    def test_hyphen_preserved(self) -> None:
        assert tokenize("co-op") == ["co-op"]

    def test_leading_hyphen_stripped(self) -> None:
        assert tokenize("-hello") == ["hello"]

    def test_trailing_hyphen_stripped(self) -> None:
        assert tokenize("world-") == ["world"]


class TestTokenizerEdgeCases:
    """edge cases."""

    def test_empty_string(self) -> None:
        assert tokenize("") == []

    def test_multi_space_collapses(self) -> None:
        result = tokenize("fed    raised")
        assert result == ["fed", "raised", "fed~raised"]
