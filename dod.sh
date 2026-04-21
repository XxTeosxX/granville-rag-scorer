#!/usr/bin/env bash
# granville-rag-scorer — Definition of Done verification
# Run from scoring-service/ directory: bash dod.sh
# Requires: bash, curl, docker (with compose plugin v2)
set -eo pipefail

SCORER_URL="http://localhost:8000"

# --- Dependency check ---
command -v docker >/dev/null 2>&1 || { echo "ERROR: docker is required but not found"; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "ERROR: curl is required but not found"; exit 1; }

# --- Working directory check ---
if [ ! -f "sample_chunks.json" ]; then
  echo "ERROR: sample_chunks.json not found."
  echo "       Run this script from the scoring-service/ directory: bash dod.sh"
  exit 1
fi

echo "================================================"
echo " granville-rag-scorer — Definition of Done"
echo "================================================"
echo ""

# Step 1: Start the service
echo "==> [1/6] Starting scorer service..."
docker compose up -d
echo "    Service started (or already running)"
echo ""

# Step 2: Wait for readiness (retry loop — 199MB image may take 10-30s on first pull)
echo "==> [2/6] Waiting for service to be ready..."
RETRIES=15
until curl -sf "$SCORER_URL/health" | grep -q '"ok"'; do
  if [ "$RETRIES" -eq 0 ]; then
    echo "ERROR: scorer did not become ready after 30 seconds"
    echo "       Check logs with: docker compose logs scorer"
    exit 1
  fi
  RETRIES=$((RETRIES - 1))
  sleep 2
done
echo "    Health check passed"
echo ""

# Step 3: Verify /health response
echo "==> [3/6] Health check..."
curl -sf "$SCORER_URL/health"
echo ""
echo ""

# Step 4: Index 10 sample chunks
echo "==> [4/6] Indexing 10 sample chunks from sample_chunks.json..."
INDEX_RESPONSE=$(curl -sf -X POST "$SCORER_URL/index" \
  -H "Content-Type: application/json" \
  -d @sample_chunks.json)
echo "$INDEX_RESPONSE" | grep -q '"indexed"' || { echo "ERROR: /index response missing 'indexed' key"; exit 1; }
echo "    $INDEX_RESPONSE"
echo ""

# Step 5: Score a query
echo "==> [5/6] Scoring query: 'interest rates federal reserve monetary policy'..."
SCORE_RESPONSE=$(curl -sf -X POST "$SCORER_URL/score" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"interest rates federal reserve monetary policy","top_k":5}')
echo "$SCORE_RESPONSE" | grep -q '"combined_score"' || { echo "ERROR: /score response missing 'combined_score' key"; exit 1; }
echo "    Top result: $(echo "$SCORE_RESPONSE" | grep -o '"chunk_id":"[^"]*"' | head -1 || true)"
echo ""

# Step 6: Explain breakdown for chunk-001
echo "==> [6/6] Explain breakdown for chunk-001..."
EXPLAIN_RESPONSE=$(curl -sf \
  "$SCORER_URL/score/explain/chunk-001?prompt=interest+rates+federal+reserve+monetary+policy")
echo "$EXPLAIN_RESPONSE" | grep -q '"matched_multitokens"' || { echo "ERROR: /explain response missing 'matched_multitokens' key"; exit 1; }
echo "    Explain response received (matched_multitokens present)"
echo ""

# All steps passed
echo "================================================"
echo " DoD: ALL PASS (steps 1-6)"
echo "================================================"
echo ""
echo "NOTE: verify README renders on GitHub"
echo "      (manual visual check — push branch and view README.md)"
