# granville-rag-scorer

A deterministic, explainable RAG scoring service. No LLM calls, no embeddings, no vector DB. Implements Vincent Granville's multitoken n-gram scoring algorithm from [VincentGranville/xLLM](https://github.com/VincentGranville/xLLM) and [VincentGranville/Large-Language-Models](https://github.com/VincentGranville/Large-Language-Models). Every score is traceable to its formula in the source code — no black-box inference at runtime.

The service indexes text chunks and scores them against a prompt using 4 sub-scores combined via normalized sub-ranks, returning top-K results with a full breakdown. `combined_score = sqrt(relevancy × trustworthiness)` — a geometric mean that penalizes imbalance. A chunk that is highly relevant but untrustworthy gets a combined_score close to 0.

## 🚀 Quickstart

Docker and curl required.

**Step 1 — Start the service:**

```bash
docker compose up -d
```

```
[+] Running 1/1  scorer Started
```

**Step 2 — Index 10 sample chunks:**

```bash
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d @sample_chunks.json
```

```json
{"indexed": 10, "total_chunks": 10, "unique_multitokens": 373}
```

**Step 3 — Score a query:**

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"prompt": "interest rates federal reserve monetary policy", "top_k": 3}'
```

```json
{
  "prompt": "interest rates federal reserve monetary policy",
  "results": [
    {"chunk_id": "chunk-001", "relevancy_score": 0.92, "trustworthiness_score": 0.96, "combined_score": 0.94},
    {"chunk_id": "chunk-006", "relevancy_score": 0.58, "trustworthiness_score": 0.25, "combined_score": 0.38}
  ]
}
```

chunk-001 scores highest because its text, title, category, and tags all contain "interest rates" and "federal reserve" — strong multitoken overlap in content and metadata. chunk-006 has text overlap but no metadata fields (text-only chunk) — low trustworthiness penalizes it.

## ✅ Definition of Done

Run the full 6-step DoD sequence:

```bash
bash dod.sh
```

Executes: docker up → readiness wait → /health → /index → /score → /explain. Exits 0 and prints `DoD: ALL PASS` when all steps succeed. Requires only `bash`, `curl`, and `docker`.

## 🏗️ Architecture

Pure Python pipeline — no external runtime dependencies.

```mermaid
flowchart TD
    A[HTTP Request] --> B["FastAPI</br>/index  /score  /explain"]
    B --> C["Tokenizer</br>ordered n-grams 1–4"]
    C --> D["NestedHashIndex</br>in-memory · JSON persist"]
    D --> E[Sub-score Engine]
    E --> F1["mt_count</br>n-gram size × overlap"]
    E --> F2["mt_rarity</br>log N/freq"]
    E --> F3["mt_in_context</br>title+3 category+2 tags+2"]
    E --> F4["mt_length_bonus</br>log char length"]
    F1 & F2 & F3 & F4 --> G["RankCombiner</br>normalized sub-ranks × weights"]
    G --> H["TrustScoreCalculator</br>field_completeness · source_recency"]
    H --> I["combined_score = √(relevancy × trust)"]

    style B fill:#2d6a4f,stroke:#1b4332,color:#fff
    style I fill:#2d6a4f,stroke:#1b4332,color:#fff

    N1["❌ No LLM"]
    N2["❌ No Embeddings"]
    N3["❌ No Vector DB"]
    style N1 fill:#c0392b,stroke:#922b21,color:#fff
    style N2 fill:#c0392b,stroke:#922b21,color:#fff
    style N3 fill:#c0392b,stroke:#922b21,color:#fff
```

## 🔍 Why this approach

Traditional RAG evaluation relies on LLM-as-judge (expensive, non-deterministic, requires API key) or dense embeddings (opaque, hardware-accelerated, embedding model drift). Granville's core insight is that ordered n-gram multitokens act as a deterministic "attention mechanism" — a bigram "interest rates" is not the same signal as "rates interest," word order carries semantic weight without any neural network. Every match can be listed, every weight can be inspected, every sub-score can be recalculated by hand.

This service implements **Base xLLM items 2–7** from the xLLM spec (sorted n-grams, nested hash index, relevancy scoring, trustworthiness). The full xLLM platform also includes a custom DNN built from scratch, variable-length embeddings, anomaly-detection agents, NoGAN data synthesis, and multimodal retrieval — none of which are in scope here.

- [VincentGranville/xLLM](https://github.com/VincentGranville/xLLM) — textual spec for Base xLLM items 2–7: sorted n-grams, nested hashes, relevancy scores, trustworthiness
- [VincentGranville/Large-Language-Models](https://github.com/VincentGranville/Large-Language-Models) — Python reference implementation across three generations: `xllm5/xllm5_util.py` → `xllm6/xllm6_util.py` → `xllm6/enterprise/xllm-enterprise-v2.py`

## 🔬 Differences from the reference implementation

The Python reference code in `Large-Language-Models` was analyzed and compared directly. These are the intentional deviations and why:

**Sorted canonical index — implemented**

Granville's `xllm5_util.py` builds a secondary `sorted_ngrams` index: for each n-gram, tokens are sorted alphabetically (`tokens.sort()`) to create a canonical key that groups all permutations. `"machine learning"` and `"learning machine"` both map to `"learning~machine"`, enabling order-independent lookup.

This implementation follows the same approach. `NestedHashIndex.sorted_ngrams` maps each canonical key to the set of observed permutation variants. During scoring, `_expand_prompt_mts` computes the canonical form of every prompt multitoken and adds all known variants from the index — so a query containing `"rates interest"` will match chunks indexed as `"interest rates"`. The expanded set is then used for all four sub-score computations.

**Context weights — fixed constants instead of runtime-configurable**

Granville's `update_tables` uses `extraWeights` dict tunable per query: `weight += extraWeights['title']`. This implementation uses fixed constants (title=3, category=2, tags=2) matching the semantic hierarchy. The four sub-score *weights* remain fully configurable per request via the `weights` field in `POST /score`.

**Stemming — omitted**

The reference uses `singularize` (pattern library) and `Speller` (autocorrect). Granville's own code comments document the failure mode: `spell('feller') = 'seller'`. Stemming was omitted to preserve byte-identical determinism across environments. The tradeoff: plural forms ("rates" vs "rate") are treated as distinct tokens.

**PMI table — out of scope**

`xllm6_util.py` and `xllm-enterprise.py` implement `create_pmi_table` and `custom_pmi` for suggesting related prompts. PMI is an input-assistance feature (UI layer), not a scoring component. A `GET /suggested-prompts` endpoint would be the right home for this.

## 📊 How it compares to RAGAS

| Aspect | granville-rag-scorer | RAGAS |
|--------|---------------------|-------|
| Latency | Fast (CPU, in-memory) | Slow (LLM round-trip per eval) |
| Cost | Free (no API calls) | API cost per evaluation |
| Deterministic | ✅ Yes — byte-identical | ❌ No — LLM output varies |
| Requires API key | ❌ No | ✅ Yes (OpenAI or similar) |
| Captures synonyms/paraphrase | ❌ No | ✅ Yes (semantic matching) |
| Scores are explainable | ✅ Yes (`/explain` endpoint) | Partial |
| Setup complexity | Low (`docker compose up`) | High (API key + dataset) |

The ❌ in "Captures synonyms/paraphrase" is intentional — see What this is NOT.

## ⚠️ What this is NOT

- ❌ **This does not capture paraphrase or synonyms** — matching is lexical (multitoken overlap). "monetary easing" will not match "quantitative easing" unless the exact tokens appear in both prompt and chunk. Word-order matters; semantic equivalence is invisible to this scorer.
- ❌ **This does not replace RAGAS** — RAGAS evaluates answer faithfulness and relevance using semantic understanding. granville-rag-scorer evaluates lexical signal strength and metadata quality. Different problem, different tool.
- ❌ **Not production-ready** — this is a portfolio showcase demonstrating the algorithm. A production deployment would require, at minimum:
  - **Auth & security**: JWT/OAuth2, restricted CORS (no `*`), per-IP/user rate limiting (slowapi + Redis), security headers (CSP, HSTS), Docker image CVE scanning (Trivy)
  - **Observability**: structured JSON logs with `trace_id`/`request_id` (structlog), Prometheus metrics (p95/p99 latency, RPS, error rate), distributed tracing with OpenTelemetry
  - **Granular health checks**: `/health/live` (process alive) and `/health/ready` (dependencies OK) — the current `/health` endpoint serves as liveness only
  - **12-factor config**: secrets via environment variables (pydantic-settings), never hardcoded; environment-specific configs
  - **Resilience**: graceful shutdown (SIGTERM → drain requests), timeouts on all outbound calls, write endpoint idempotency
  - **Deploy pipeline**: lint, tests, security scan and build; semantic versioning; immutable Docker images with explicit tags (never `latest` in prod)
  - **Runtime limits**: CPU/memory requests and limits defined, autoscaling, multi-replica multi-AZ deployment

## 🔌 API

| Method | Path | Description |
|--------|------|-------------|
| POST | `/index` | Index one or more chunks |
| POST | `/score` | Score a prompt against the corpus |
| GET | `/score/explain/{chunk_id}` | Full score breakdown for one chunk |
| GET | `/corpus/stats` | Corpus statistics |
| GET | `/health` | Health check |

### POST /index

Request body: `{"chunks": [<Chunk>, ...]}` (1–1000 chunks per request)

```json
{
  "chunks": [{
    "chunk_id": "chunk-001",
    "text": "interest rates bonds market central bank federal reserve monetary policy inflation",
    "title": "Monetary Policy Overview",
    "category": "macroeconomics",
    "tags": ["interest-rates", "bonds", "federal-reserve"],
    "source": "federal-reserve-report-2026",
    "timestamp": "2026-03-15T00:00:00Z"
  }]
}
```

Response 200:
```json
{"indexed": 1, "total_chunks": 1, "unique_multitokens": 92}
```

Response 400 (invalid input):
```json
{"error": "invalid_input", "message": "chunk_id must match pattern ^[a-zA-Z0-9_\\-\\.:]+$", "details": {}}
```

### POST /score

Request body:

```json
{
  "prompt": "interest rates federal reserve monetary policy",
  "top_k": 5,
  "weights": null,
  "chunk_ids": null
}
```

`chunk_ids` filters scoring to specific chunks; `weights` overrides the default weights. Both are optional.

Response 200:
```json
{
  "prompt": "interest rates federal reserve monetary policy",
  "results": [
    {"chunk_id": "chunk-001", "relevancy_score": 0.92, "trustworthiness_score": 0.96, "combined_score": 0.94}
  ]
}
```

### GET /score/explain/{chunk_id}?prompt=...

Returns the full score breakdown for a single chunk against a given prompt. The `prompt` query parameter is **required**.

```bash
curl "http://localhost:8000/score/explain/chunk-001?prompt=interest+rates+federal+reserve"
```

Response:
```json
{
  "chunk_id": "chunk-001",
  "prompt": "interest rates federal reserve",
  "relevancy": {
    "sub_scores_raw": {"mt_count": 4.0, "mt_rarity": 3.22, "mt_in_context": 7.0, "mt_length_bonus": 4.43},
    "sub_ranks": {"mt_count": 1, "mt_rarity": 1, "mt_in_context": 1, "mt_length_bonus": 3},
    "normalized_ranks": {"mt_count": 1.0, "mt_rarity": 1.0, "mt_in_context": 1.0, "mt_length_bonus": 0.73},
    "weights_applied": {"mt_count": 0.25, "mt_rarity": 0.30, "mt_in_context": 0.30, "mt_length_bonus": 0.15},
    "final_score": 0.94,
    "matched_multitokens": [
      {"multitoken": "federal reserve", "n": 2, "rarity": 2.30, "in_context": []},
      {"multitoken": "interest rates", "n": 2, "rarity": 2.30, "in_context": ["tags"]}
    ]
  },
  "trustworthiness": {
    "field_completeness": 1.0,
    "source_recency_days": 35,
    "source_recency_score": 0.91,
    "cross_source_consistency": null,
    "final_score": 0.96
  },
  "combined_score": 0.95
}
```

### GET /corpus/stats

Returns aggregate statistics for the indexed corpus.

```bash
curl http://localhost:8000/corpus/stats
```

```json
{
  "total_chunks": 10,
  "unique_multitokens": 373,
  "avg_chunk_length_chars": 88.3,
  "context_field_coverage": {"title": 0.6, "category": 0.6, "tags": 0.6, "source": 0.6, "timestamp": 0.6},
  "top_multitokens_by_rarity": [
    {"multitoken": "black-scholes pricing", "frequency": 1},
    {"multitoken": "rag pipeline vector", "frequency": 1}
  ]
}
```

### GET /health

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "corpus_loaded": true, "total_chunks": 10}
```

## 🧮 Sub-scores explained

The relevancy score is built from 4 sub-scores. Each is computed independently for every chunk that has at least one multitoken overlap with the prompt, then converted to normalized ranks before combining. This rank-based approach makes sub-scores comparable across their different numeric scales.

**mt_count** — Counts multitoken overlap weighted by n-gram size. A bigram "federal reserve" (n=2) contributes 2 points; a unigram "rates" (n=1) contributes 1. Formula: `Σ n` for each shared multitoken. Example: prompt "interest rates federal reserve", chunk-001 shares "interest rates" (n=2), "federal" (n=1), "interest" (n=1) → mt_count = 4. Bigrams count double — rewards specific multi-word matches over single-term overlap.

**mt_rarity** — Rewards matches on rare terms. Formula: `Σ log(N / freq(mt))` where N = total chunks indexed. Example with 10 chunks: "federal reserve" appears in 1 chunk → rarity = log(10/1) = 2.30. "rates" in 4 chunks → log(10/4) = 0.92. A rare technical term contributes more than a common word.

**mt_in_context** — Rewards chunks whose metadata fields echo the prompt. Formula: title match = +3, category match = +2, tags match = +2 per shared multitoken. Example: "interest rates" in chunk-001's tags (["interest-rates"]) → tokenized as bigram "interest rates" → mt_in_context += 2. Same multitoken in multiple fields accumulates (max 3+2+2=7 per multitoken).

**mt_length_bonus** — Regularizer that favors richer context. Formula: `log(len(chunk.text))`. Example: chunk-001 text has 84 chars → log(84) ≈ 4.43. A 10-char text gets log(10) = 2.30. Logarithmic scaling prevents very long chunks from dominating, while still rewarding dense content over sparse snippets.

**RankCombiner** — Converts raw sub-scores to normalized ranks. For N overlapping chunks, rank 1 = best. `normalized_rank = (N - rank + 1) / N`. Final: `relevancy = Σ(w_i × normalized_rank_i) / Σ w_i`. Default weights: mt_count=0.25, mt_rarity=0.30, mt_in_context=0.30, mt_length_bonus=0.15. Why ranks instead of raw values? Each sub-score has a different numeric scale (log vs count); ranking makes them comparable without fragile min-max scaling.

**TrustScoreCalculator** — Measures metadata quality: `field_completeness = fraction of {title, category, tags, source, timestamp} present`. `source_recency = exp(-days_old / 365)` (or 0.5 if no timestamp). `trust = 0.5 × completeness + 0.5 × recency`. chunk-001 (5/5 fields, 35 days old): completeness=1.0, recency≈0.91, trust≈0.96. chunk-006 (text-only, no timestamp): completeness=0.0, recency=0.5, trust=0.25.

**Combined score** — Geometric mean: `combined_score = sqrt(relevancy × trust)`. chunk-001: sqrt(0.92 × 0.96) ≈ 0.94. A chunk that is highly relevant but untrustworthy (relevancy=1.0, trust=0.0) gets combined_score=0.0 — the geometric mean penalizes imbalance between the two dimensions.

## 🚧 Limitations and future work

- **No semantic understanding** — synonyms, paraphrases, and conceptual equivalences are invisible to the scorer. "monetary easing" and "quantitative easing" score 0 overlap even though they describe the same policy tool.
- **No cross-source consistency** — `cross_source_consistency` is `null` in this implementation. A v2 would detect corroborating or conflicting claims across multiple sources and factor that into trustworthiness.
- **No caching on /explain** — `/explain` recomputes the full breakdown on every call. A production version would cache breakdown results keyed by (chunk_id, prompt, weights).
- **No auth or rate limiting** — intended as a portfolio showcase; add authentication middleware and rate limiting before any public deployment.
- **Single-process, in-memory index** — the `NestedHashIndex` is not thread-safe for concurrent writes. Writes are single-threaded by uvicorn's default single-worker model.
- **Index snapshot risk** — the index snapshots to disk at N=100 chunks or on shutdown. If the process is killed mid-write, the `.tmp` file is abandoned and recovery is manual.

## 🏅 Credits

Algorithm and theoretical foundation by **Vincent Granville** (BondingAI):

- [VincentGranville/xLLM](https://github.com/VincentGranville/xLLM) — textual spec for Base xLLM items 2–7 (sorted n-grams, nested hashes, relevancy + trustworthiness scores); no Python scoring code in this repo
- [VincentGranville/Large-Language-Models](https://github.com/VincentGranville/Large-Language-Models) — Python reference implementation across three generations:
  - `llm5/llm5.py` — original foundational version (deprecated)
  - `xllm5/xllm5_util.py` — `build_ngrams`, `create_hash`, `stem_data` (n-gram indexing and canonicalization)
  - `xllm6/xllm6_util.py` — `update_nestedHash`, `update_tables`, `create_pmi_table`
  - `xllm6/enterprise/xllm-enterprise-v2.py` — `update_dict`, `extraWeights`, real-time fine-tuning via `xllm-enterprise-v2-user.py`

This is an original Python implementation of Granville's multitoken n-gram scoring spec, built as a portfolio showcase. All runtime computation is local — no LLM API calls, no embeddings, no vector database.
