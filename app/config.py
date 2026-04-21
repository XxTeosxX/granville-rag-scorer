"""Module-global constants for granville-rag-scorer.

Centralizes weights, n-gram limit, and stopwords so every module imports
from one place rather than duplicating magic values.
"""
from __future__ import annotations

DEFAULT_WEIGHTS: dict[str, float] = {
    "mt_count":        0.25,
    "mt_rarity":       0.30,
    "mt_in_context":   0.30,
    "mt_length_bonus": 0.15,
}

NGRAM_MAX: int = 4
MT_SEP: str = "~"

# Fixed stopword list — hardcoded rather than loaded from a file so any developer
# can read exactly which words are removed without running the service.
# frozenset: immutable, O(1) membership test, and iteration order is deterministic.
STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an",
    "is", "are", "was", "were",
    "to", "of", "in", "on", "at", "for",
    "and", "or", "but",
})
