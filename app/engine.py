"""Pure tokenizer and NestedHashIndex for granville-rag-scorer.

Provides the core scoring primitives:
  - tokenize() / _generate_ngrams(): deterministic text normalization pipeline
  - NestedHashIndex: in-memory inverted index with per-multitoken frequency tracking
  - score_query(): relevancy scoring via ranked sub-scores and weighted combination
  - TrustScoreCalculator: trustworthiness scoring based on metadata completeness and recency
  - explain_query(): full per-chunk breakdown for the /score/explain endpoint
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import re
from typing import TYPE_CHECKING

from app.config import MT_SEP, NGRAM_MAX, STOPWORDS
from app.schemas import (
    ExplainResponse,
    MatchedMultitoken,
    NormalizedRanks,
    RelevancyBreakdown,
    SubRanks,
    SubScoresRaw,
    TrustworthinessBreakdown,
    Weights,
)

if TYPE_CHECKING:
    from app.schemas import Chunk


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def _generate_ngrams(tokens: list[str]) -> list[str]:
    """Generate order-preserving n-grams for n in 1..NGRAM_MAX.

    Outer loop over gram size (n), inner loop over window position (i).
    Uses "~" as token separator (same as Granville's xllm5/6). Granville additionally
    maintains a sorted canonical index (tokens.sort()) for order-independent lookup
    across permutations — intentionally omitted here: RAG scoring rewards precision
    (exact order match) over recall (order-independent matching).

    Example: ["interest", "rates"] -> ["interest", "rates", "interest~rates"]
    """
    ngrams: list[str] = []
    for n in range(1, NGRAM_MAX + 1):
        for i in range(len(tokens) - n + 1):
            ngrams.append(MT_SEP.join(tokens[i : i + n]))
    return ngrams


def tokenize(text: str) -> list[str]:
    """Pure, deterministic tokenizer.

    Pipeline (6 steps):
      1. Guard empty input
      2. Lowercase
      3. Remove non-alnum except space, hyphen, apostrophe (unicode-aware); strip underscore
      4. Split by whitespace; strip leading/trailing hyphens and apostrophes from each token
      5. Remove stopwords (from app.config.STOPWORDS) and single-char non-digits
      6. Generate ordered n-grams via _generate_ngrams()
    """
    if not text:
        return []
    # Step 1+2: lowercase
    text = text.lower()
    # Step 3: remove non-alnum except space, hyphen, apostrophe; strip underscore
    text = re.sub(r"[^\w '-]", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    # Step 4: split and strip leading/trailing hyphens/apostrophes from each token
    raw = text.split()
    tokens = [t.strip("'-") for t in raw if t.strip("'-")]
    # Step 5: remove stopwords and single-char non-digits
    tokens = [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    # Step 6: ordered n-grams
    return _generate_ngrams(tokens)


# ---------------------------------------------------------------------------
# NestedHashIndex
# ---------------------------------------------------------------------------


class NestedHashIndex:
    """In-memory inverted index with frequency tracking.

    6-key state:
      chunks: dict[str, dict]            — chunk_id -> chunk.model_dump()
      multitoken_to_chunks: dict[str, set[str]]  — multitoken -> set of chunk_ids
      chunk_multitokens: dict[str, set[str]]     — chunk_id -> set of multitokens
      multitoken_frequency: dict[str, int]       — multitoken -> count of chunks containing it
      sorted_ngrams: dict[str, set[str]]         — canonical sorted key -> set of n-gram variants
      total_chunks: int                  — total unique chunk_ids ever added (not removed)
      _chunks_since_snapshot: int        — incremented on every add_chunk call to trigger
                                           periodic snapshots every 100 ingested chunks
    """

    def __init__(self) -> None:
        self.chunks: dict[str, dict] = {}
        self.multitoken_to_chunks: dict[str, set[str]] = {}
        self.chunk_multitokens: dict[str, set[str]] = {}
        self.multitoken_frequency: dict[str, int] = {}
        self.sorted_ngrams: dict[str, set[str]] = {}
        self.total_chunks: int = 0
        self._chunks_since_snapshot: int = 0  # incremented unconditionally on every add_chunk to trigger periodic snapshots

    def _remove_chunk_state(self, chunk_id: str) -> None:
        """Remove all index state for chunk_id without touching total_chunks."""
        del self.chunks[chunk_id]
        for mt in self.chunk_multitokens.pop(chunk_id, set()):
            self.multitoken_to_chunks[mt].discard(chunk_id)
            self.multitoken_frequency[mt] -= 1
            if self.multitoken_frequency[mt] == 0:
                del self.multitoken_to_chunks[mt]
                del self.multitoken_frequency[mt]

    def add_chunk(self, chunk: Chunk) -> None:
        """O(L) where L = multitokens in chunk.text."""
        self._chunks_since_snapshot += 1          # unconditional: counts every call, including re-indexes
        chunk_id = chunk.chunk_id
        is_reindex = chunk_id in self.chunks
        if is_reindex:
            self._remove_chunk_state(chunk_id)
        else:
            self.total_chunks += 1
        multitokens = set(tokenize(chunk.text))
        self.chunks[chunk_id] = chunk.model_dump()
        self.chunk_multitokens[chunk_id] = multitokens
        for mt in multitokens:
            self.multitoken_to_chunks.setdefault(mt, set()).add(chunk_id)
            self.multitoken_frequency[mt] = self.multitoken_frequency.get(mt, 0) + 1
        for mt in multitokens:
            canonical = MT_SEP.join(sorted(mt.split(MT_SEP)))
            self.sorted_ngrams.setdefault(canonical, set()).add(mt)

    def remove_chunk(self, chunk_id: str) -> None:
        """O(M) where M = multitokens of the chunk."""
        if chunk_id not in self.chunks:
            return
        self._remove_chunk_state(chunk_id)
        self.total_chunks -= 1

    def get_chunks_with_multitoken(self, mt: str) -> set[str]:
        """O(1). Returns empty set if mt not in index."""
        return self.multitoken_to_chunks.get(mt, set())

    def get_frequency(self, mt: str) -> int:
        """O(1). Returns 0 if mt not in index."""
        return self.multitoken_frequency.get(mt, 0)

    def get_chunk(self, chunk_id: str) -> dict | None:
        """O(1)."""
        return self.chunks.get(chunk_id)

    def stats(self) -> dict:
        """O(U) where U = unique multitokens."""
        return {
            "total_chunks": self.total_chunks,
            "unique_multitokens": len(self.multitoken_to_chunks),
        }


# ---------------------------------------------------------------------------
# Module-global singleton — import directly: from app.engine import INDEX, score_query
# ---------------------------------------------------------------------------
INDEX: NestedHashIndex = NestedHashIndex()


# ---------------------------------------------------------------------------
# Query expansion helper
# ---------------------------------------------------------------------------


def _expand_prompt_mts(prompt_mts: set[str], index: NestedHashIndex) -> set[str]:
    """Expand prompt multitokens with order-independent variants from sorted_ngrams.

    For each multitoken in prompt_mts, computes its canonical (sorted) form and
    adds all known permutation variants stored in index.sorted_ngrams. This allows
    queries like "rates interest" to match chunks indexed as "interest rates".
    """
    expanded: set[str] = set(prompt_mts)
    for mt in prompt_mts:
        canonical = MT_SEP.join(sorted(mt.split(MT_SEP)))
        expanded |= index.sorted_ngrams.get(canonical, set())
    return expanded


# ---------------------------------------------------------------------------
# Sub-score helpers
# ---------------------------------------------------------------------------


def _mt_count(prompt_mts: set[str], chunk_mts: set[str]) -> float:
    """mt_count = Σ n · 1[mt ∈ chunk_mts] for each mt in prompt_mts.

    n = len(mt.split("~")) is the n-gram size used as a length multiplier:
    unigrams contribute 1×, bigrams 2×, trigrams 3×, etc. This rewards
    longer phrase matches more than single-token matches.
    """
    return float(sum(len(mt.split(MT_SEP)) for mt in prompt_mts if mt in chunk_mts))


def _mt_rarity(shared_mts: set[str], index: NestedHashIndex) -> float:
    """mt_rarity = Σ log(N / freq(mt)) over shared_mts.

    N = index.total_chunks (global corpus size; ignores any chunk_ids subset filter
    so rarity is always corpus-wide, not subset-relative).
    Multitokens with freq=0 are silently skipped to avoid ZeroDivisionError in log().
    N==0 guard prevents math domain error if index state is corrupted.
    """
    N = index.total_chunks
    if N == 0:
        return 0.0  # corpus-level guard; freq > 0 check below is insufficient alone
    total = 0.0
    for mt in shared_mts:
        freq = index.get_frequency(mt)
        if freq > 0:
            total += math.log(N / freq)
    return total


def _mt_in_context(shared_mts: set[str], chunk_dict: dict) -> float:
    """mt_in_context = Σ weighted_presence per shared mt.

    Weights: title=3, category=2, tags=2. Null/missing fields contribute 0.
    A multitoken present in multiple context fields accumulates all applicable
    weights (max 7 per token when it appears in title + category + tags).
    """
    title_mts: set[str] = (
        set(tokenize(chunk_dict["title"])) if chunk_dict.get("title") else set()
    )
    category_mts: set[str] = (
        set(tokenize(chunk_dict["category"])) if chunk_dict.get("category") else set()
    )
    tags_text = " ".join(chunk_dict.get("tags") or [])
    tags_mts: set[str] = set(tokenize(tags_text)) if tags_text else set()
    total = 0.0
    for mt in shared_mts:
        if mt in title_mts:
            total += 3
        if mt in category_mts:
            total += 2
        if mt in tags_mts:
            total += 2
    return total


def _mt_length_bonus(chunk_dict: dict) -> float:
    """mt_length_bonus = log(len(chunk.text)).

    Pure chunk property — no prompt dependency. Always >= 0 because
    Pydantic enforces text min_length=1, so log receives at least 1.
    """
    return math.log(len(chunk_dict["text"]))


# ---------------------------------------------------------------------------
# RankCombiner + public score_query
# ---------------------------------------------------------------------------

REQUIRED_WEIGHT_KEYS: frozenset[str] = frozenset(
    {"mt_count", "mt_rarity", "mt_in_context", "mt_length_bonus"}
)


def score_query(
    prompt: str,
    index: NestedHashIndex,
    weights: dict[str, float],
    chunk_ids: list[str] | None = None,
) -> dict[str, float]:
    """Compute relevancy_score for all chunks overlapping with prompt.

    Returns dict[chunk_id, relevancy_score] for overlapping chunks only.
    Chunks with zero token overlap with the prompt are excluded entirely —
    they are omitted from results rather than returned with score 0.

    Algorithm:
      1. Tokenize prompt -> prompt_mts (set)
      2. Apply chunk_ids filter if provided; silently ignore ids not in the index
      3. For each candidate chunk: compute shared_mts = prompt_mts ∩ chunk_mts
      4. Exclude chunks where shared_mts is empty
      5. For each overlapping chunk: compute 4 raw sub-scores
      6. For each sub-score: sort desc + tie-break chunk_id asc -> rank 1..N
      7. normalized_rank = (N - rank + 1) / N
      8. relevancy = Σ(w_i * norm_rank_i) / Σ w_i  (weighted average of normalized ranks)
      9. Return dict[chunk_id, relevancy_score]
    """
    # guard against missing keys in weights dict
    missing = REQUIRED_WEIGHT_KEYS - weights.keys()
    if missing:
        raise ValueError(f"weights dict missing required keys: {missing}")
    # guard against all-zero weights causing ZeroDivisionError
    weight_sum = sum(weights.values())
    if weight_sum == 0.0:
        raise ValueError("weights must sum to > 0; got all-zero weights dict")

    prompt_mts: set[str] = _expand_prompt_mts(set(tokenize(prompt)), index)

    # Step 2: resolve candidate chunk_ids — if provided, restrict scoring to that subset;
    # chunk_ids not present in the index are silently ignored.
    if chunk_ids is not None:
        candidates = [cid for cid in chunk_ids if cid in index.chunks]
    else:
        candidates = list(index.chunks.keys())

    # Step 3+4: find overlapping chunks and compute raw sub-scores
    overlapping: list[tuple[str, dict[str, float]]] = []
    for cid in candidates:
        chunk_mts = index.chunk_multitokens.get(cid, set())
        shared_mts = prompt_mts & chunk_mts
        if not shared_mts:
            continue  # zero-overlap: omit entirely rather than returning score 0
        chunk_dict = index.chunks[cid]
        sub_scores = {
            "mt_count":        _mt_count(prompt_mts, chunk_mts),
            "mt_rarity":       _mt_rarity(shared_mts, index),
            "mt_in_context":   _mt_in_context(shared_mts, chunk_dict),
            "mt_length_bonus": _mt_length_bonus(chunk_dict),
        }
        overlapping.append((cid, sub_scores))

    if not overlapping:
        return {}

    N = len(overlapping)

    # Step 6+7: per sub-score ranking -> normalized ranks
    sub_score_keys = ["mt_count", "mt_rarity", "mt_in_context", "mt_length_bonus"]
    # norm_ranks[cid][sub_score_key] = normalized_rank value
    norm_ranks: dict[str, dict[str, float]] = {cid: {} for cid, _ in overlapping}

    for key in sub_score_keys:
        # Sort descending by sub-score; chunk_id ascending as tie-break for byte-identical determinism
        ranked = sorted(
            overlapping,
            key=lambda x, k=key: (-x[1][k], x[0]),
        )
        # Assign average normalized rank to tied groups so context-bearing chunks
        # aren't penalized by arbitrary chunk_id ordering when other sub-scores tie.
        i = 0
        while i < len(ranked):
            j = i + 1
            while j < len(ranked) and ranked[j][1][key] == ranked[i][1][key]:
                j += 1
            avg_rank = (i + j + 1) / 2  # average of 1-indexed ranks (i+1)..j
            avg_norm = (N - avg_rank + 1) / N
            for t in range(i, j):
                norm_ranks[ranked[t][0]][key] = avg_norm
            i = j

    # Step 8: weighted combination — relevancy = Σ(w_i × normalized_rank_i) / Σ w_i
    result: dict[str, float] = {}
    for cid, _ in overlapping:
        relevancy = sum(
            weights[k] * norm_ranks[cid][k] for k in sub_score_keys
        ) / weight_sum
        result[cid] = relevancy

    return result


# ---------------------------------------------------------------------------
# TrustScoreCalculator
# ---------------------------------------------------------------------------

# The 5 metadata fields counted for field_completeness scoring.
_TRUST_FIELDS: tuple[str, ...] = ("title", "category", "tags", "source", "timestamp")


class TrustScoreCalculator:
    """Pure, stateless trust score for a single chunk.

    Methods:
      field_completeness(chunk_dict) -> float     — fraction of the 5 metadata fields present
      source_recency(chunk_dict, now) -> tuple    — exp(-days/365) recency score, clamped [0,1]
      calculate(chunk_dict, now) -> tuple         — trust = 0.5×completeness + 0.5×recency

    cross_source_consistency is intentionally not implemented: it would require a
    corpus-level pass across all sources, which is out of scope for a stateless
    microservice. The final trust formula uses only the two available components,
    each weighted 0.5.
    """

    def __init__(self) -> None:
        # Stateless; __init__ defined for symmetry with NestedHashIndex (PATTERNS.md).
        pass

    def field_completeness(self, chunk_dict: dict) -> float:
        """Fraction of {title, category, tags, source, timestamp} present, divided by 5.

        Rules:
          - title/category/source/timestamp: non-empty string counts as present
            (empty string counts as NOT present)
          - tags: non-empty list counts as present (empty list counts as NOT present)
          - Returns a float in [0.0, 1.0] in 0.2 increments.
        """
        present = 0
        for field in _TRUST_FIELDS:
            value = chunk_dict.get(field)
            if field == "tags":
                if bool(value):  # non-empty list; empty list / None both falsy
                    present += 1
            else:
                if value:  # non-empty string; empty string / None both falsy
                    present += 1
        return present / 5.0

    def source_recency(
        self, chunk_dict: dict, now: datetime
    ) -> tuple[float, int | None]:
        """Returns (score, days_old).

        Formula: score = exp(-days_old / 365), clamped to [0, 1].
        Rules:
          - timestamp missing/null -> (0.5, None)  [neutral fallback]
          - timestamp unparseable  -> (0.5, None)  [defense-in-depth; Chunk validator
            rejects bad timestamps on /index, but this guards stale pickled data]
          - valid timestamp -> (clamp(exp(-days_old/365), 0, 1), days_old)
            where days_old = (now - timestamp).days  (clamp handles negative values
            from clock drift)
        """
        raw = chunk_dict.get("timestamp")
        if not raw:
            return (0.5, None)
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            return (0.5, None)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        days_old = (now - parsed).days
        score = math.exp(-days_old / 365.0)
        # Clamp to [0, 1] — guards against negative days_old from clock drift
        score = max(0.0, min(1.0, score))
        return (score, days_old)

    def calculate(
        self, chunk_dict: dict, now: datetime
    ) -> tuple[float, dict]:
        """Compute trustworthiness + breakdown for TrustworthinessBreakdown.

        Returns (trust_score, breakdown) where:
          breakdown = {
            "field_completeness":       float in [0,1],
            "source_recency_score":     float in [0,1],
            "source_recency_days":      int | None,
            "cross_source_consistency": None,   # not implemented — requires corpus-level pass
            "final_score":              float in [0,1],
          }
        Formula: trust = 0.5 * completeness + 0.5 * recency
        Final score is clamped to [0, 1].
        """
        completeness = self.field_completeness(chunk_dict)
        recency_score, recency_days = self.source_recency(chunk_dict, now)
        trust = 0.5 * completeness + 0.5 * recency_score
        trust = max(0.0, min(1.0, trust))
        breakdown = {
            "field_completeness": completeness,
            "source_recency_score": recency_score,
            "source_recency_days": recency_days,
            "cross_source_consistency": None,  # not implemented — would require corpus-level pass
            "final_score": trust,
        }
        return (trust, breakdown)


# ---------------------------------------------------------------------------
# Module-global singleton — import directly: from app.engine import TRUST
# ---------------------------------------------------------------------------
TRUST: TrustScoreCalculator = TrustScoreCalculator()


# ---------------------------------------------------------------------------
# /score/explain pipeline
# ---------------------------------------------------------------------------


def explain_query(
    chunk_id: str,
    prompt: str,
    index: NestedHashIndex,
    weights: dict[str, float],
    now: datetime | None = None,
) -> ExplainResponse | None:
    """Full explain pipeline for a single chunk.

    Returns ExplainResponse on success; returns None in two cases (caller
    translates to HTTP 404):
      1. chunk_id not in index
      2. chunk exists but shares zero multitokens with the prompt

    `now` parameter: if None, defaults to datetime.now(timezone.utc). The route
    handler passes the resolved X-Now-Override header value when present, which
    allows testing recency scoring without mocks.

    Algorithm:
      1. Guard weights — mirror score_query validation
      2. Resolve chunk_dict; return None if missing (404 case 1)
      3. Tokenize prompt -> prompt_mts; intersect with chunk_mts -> shared_mts
      4. Return None if shared_mts is empty (404 case 2)
      5. For ALL chunks in index with overlap, compute 4 raw sub-scores
         (ranks are relative to the full overlapping set, not single-chunk isolation)
      6. Per sub-score: sort desc, tie-break chunk_id asc, assign rank 1..N
      7. normalized_rank = (N - rank + 1) / N
      8. relevancy = Σ(w_i * norm_rank_i) / Σ w_i
      9. Build matched_multitokens for the requested chunk (sorted for determinism)
     10. trust = TRUST.calculate(chunk_dict, now)
     11. combined_score = sqrt(relevancy * trust), clamped [0,1]
         (geometric mean penalizes imbalance between relevancy and trust)
     12. Return ExplainResponse
    """
    # Step 1: weight guards (mirror score_query lines 245-251 exactly)
    missing = REQUIRED_WEIGHT_KEYS - weights.keys()
    if missing:
        raise ValueError(f"weights dict missing required keys: {missing}")
    weight_sum = sum(weights.values())
    if weight_sum == 0.0:
        raise ValueError("weights must sum to > 0; got all-zero weights dict")

    # Step 2: resolve requested chunk — return None (404) if not found
    chunk_dict = index.get_chunk(chunk_id)
    if chunk_dict is None:
        return None

    # Step 3: tokenize and intersect
    prompt_mts: set[str] = _expand_prompt_mts(set(tokenize(prompt)), index)
    chunk_mts: set[str] = index.chunk_multitokens.get(chunk_id, set())
    shared_mts: set[str] = prompt_mts & chunk_mts

    # Step 4: zero-overlap case — return None (404) when chunk exists but has no token match
    if not shared_mts:
        return None

    # Step 5: full-corpus sub-score computation — ranks are relative to ALL overlapping
    # chunks so the explain score matches what /score would produce for this chunk
    overlapping: list[tuple[str, dict[str, float]]] = []
    for cid in index.chunks:
        cmts = index.chunk_multitokens.get(cid, set())
        cshared = prompt_mts & cmts
        if not cshared:
            continue
        cdict = index.chunks[cid]
        sub_scores = {
            "mt_count":        _mt_count(prompt_mts, cmts),
            "mt_rarity":       _mt_rarity(cshared, index),
            "mt_in_context":   _mt_in_context(cshared, cdict),
            "mt_length_bonus": _mt_length_bonus(cdict),
        }
        overlapping.append((cid, sub_scores))

    N = len(overlapping)
    sub_score_keys = ["mt_count", "mt_rarity", "mt_in_context", "mt_length_bonus"]

    # Step 6+7: rank + normalize (same logic as score_query, but also retaining
    # integer ranks for SubRanks so the explain response can show them)
    ranks: dict[str, dict[str, int]] = {cid: {} for cid, _ in overlapping}
    norm_ranks: dict[str, dict[str, float]] = {cid: {} for cid, _ in overlapping}
    for key in sub_score_keys:
        ranked = sorted(
            overlapping,
            key=lambda x, k=key: (-x[1][k], x[0]),
        )
        # Assign average rank to tied groups (mirrors score_query tie-averaging
        # so that explain_query relevancy matches /score output for the same chunk)
        i = 0
        while i < len(ranked):
            j = i + 1
            while j < len(ranked) and ranked[j][1][key] == ranked[i][1][key]:
                j += 1
            avg_rank = (i + j + 1) / 2  # average of 1-indexed ranks (i+1)..j
            avg_norm = (N - avg_rank + 1) / N
            for t in range(i, j):
                cid_t = ranked[t][0]
                # round() gives an int midpoint for tied SubRanks
                ranks[cid_t][key] = round(avg_rank)
                norm_ranks[cid_t][key] = avg_norm
            i = j

    # Step 8: relevancy for requested chunk
    raw_for_chunk = next((s for cid, s in overlapping if cid == chunk_id), None)
    if raw_for_chunk is None:
        # Invariant violation: chunk passed overlap check but not found in corpus pass
        return None  # caller translates to 404; better than unhandled StopIteration
    relevancy = sum(
        weights[k] * norm_ranks[chunk_id][k] for k in sub_score_keys
    ) / weight_sum
    # clamp to [0.0, 1.0]
    relevancy = max(0.0, min(1.0, relevancy))

    # Step 9: matched_multitokens for the requested chunk
    # Reuse the title/category/tags tokenization style from _mt_in_context
    # (engine.py lines 185-192) to determine in_context flags per mt.
    title_mts: set[str] = (
        set(tokenize(chunk_dict["title"])) if chunk_dict.get("title") else set()
    )
    category_mts: set[str] = (
        set(tokenize(chunk_dict["category"])) if chunk_dict.get("category") else set()
    )
    tags_text = " ".join(chunk_dict.get("tags") or [])
    tags_mts: set[str] = set(tokenize(tags_text)) if tags_text else set()

    matched: list[MatchedMultitoken] = []
    for mt in sorted(shared_mts):  # sorted for determinism
        freq = index.get_frequency(mt)
        rarity = math.log(index.total_chunks / freq) if freq > 0 else 0.0
        in_ctx: list[str] = []
        if mt in title_mts:
            in_ctx.append("title")
        if mt in category_mts:
            in_ctx.append("category")
        if mt in tags_mts:
            in_ctx.append("tags")
        matched.append(
            MatchedMultitoken(
                multitoken=mt,
                n=len(mt.split(MT_SEP)),
                rarity=rarity,
                in_context=in_ctx,
            )
        )

    weights_applied = Weights(
        mt_count=weights["mt_count"],
        mt_rarity=weights["mt_rarity"],
        mt_in_context=weights["mt_in_context"],
        mt_length_bonus=weights["mt_length_bonus"],
    )

    relevancy_breakdown = RelevancyBreakdown(
        sub_scores_raw=SubScoresRaw(**raw_for_chunk),
        sub_ranks=SubRanks(**ranks[chunk_id]),
        normalized_ranks=NormalizedRanks(**norm_ranks[chunk_id]),
        weights_applied=weights_applied,
        final_score=relevancy,
        matched_multitokens=matched,
    )

    # Step 10: trust breakdown via the module-level TRUST singleton
    if now is None:
        now = datetime.now(timezone.utc)
    trust_score, breakdown = TRUST.calculate(chunk_dict, now)

    trust_breakdown = TrustworthinessBreakdown(
        field_completeness=breakdown["field_completeness"],
        source_recency_days=breakdown["source_recency_days"],
        source_recency_score=breakdown["source_recency_score"],
        cross_source_consistency=breakdown["cross_source_consistency"],
        final_score=max(0.0, min(1.0, breakdown["final_score"])),
    )

    # Step 11: combined_score = sqrt(rel * trust), clamped [0,1]
    # Geometric mean: penalizes chunks that score high on one dimension but low on the other
    combined = math.sqrt(max(0.0, relevancy) * max(0.0, trust_score))
    combined = max(0.0, min(1.0, combined))

    # Step 12: return
    return ExplainResponse(
        chunk_id=chunk_id,
        prompt=prompt,
        relevancy=relevancy_breakdown,
        trustworthiness=trust_breakdown,
        combined_score=combined,
    )
