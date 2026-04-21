"""Atomic JSON persistence for NestedHashIndex.

Writes are atomic: data is serialized to a .tmp file first, then os.replace()
swaps it into place — on POSIX this is a single syscall, so a crash mid-write
never leaves a corrupt index file.

Storage is called only after Pydantic has fully validated the request, so the
persisted index always reflects a consistent, validated state.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.engine import NestedHashIndex


# ---------------------------------------------------------------------------
# Module-level constant (CWD-independent path)
# ---------------------------------------------------------------------------

# Resolves to scoring-service/data/index.json regardless of invocation CWD.
# Matches Docker volume mount at /app/data/ (CMD runs from /app/).
INDEX_PATH: Path = Path(__file__).parent.parent / "data" / "index.json"


# ---------------------------------------------------------------------------
# Persistence functions
# ---------------------------------------------------------------------------


def save_index(index: NestedHashIndex, path: Path = INDEX_PATH) -> None:
    """Atomic JSON write: .tmp + os.replace() (POSIX-atomic)."""
    state = {
        "chunks": index.chunks,
        "multitoken_to_chunks": {
            k: list(v) for k, v in index.multitoken_to_chunks.items()
        },
        "chunk_multitokens": {
            k: list(v) for k, v in index.chunk_multitokens.items()
        },
        "multitoken_frequency": index.multitoken_frequency,
        "total_chunks": index.total_chunks,
        "_chunks_since_snapshot": index._chunks_since_snapshot,
        "sorted_ngrams": {
            k: sorted(list(v)) for k, v in index.sorted_ngrams.items()
        },
    }
    tmp = Path(str(path) + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


def load_index(path: Path = INDEX_PATH) -> NestedHashIndex | None:
    """Return index restored from JSON if path exists, else None."""
    if not path.exists():
        return None
    with open(path) as f:
        state = json.load(f)
    from app.engine import NestedHashIndex  # avoid circular at module level
    idx = NestedHashIndex()
    idx.chunks = state["chunks"]
    idx.multitoken_to_chunks = {
        k: set(v) for k, v in state["multitoken_to_chunks"].items()
    }
    idx.chunk_multitokens = {
        k: set(v) for k, v in state["chunk_multitokens"].items()
    }
    idx.multitoken_frequency = state["multitoken_frequency"]
    idx.total_chunks = state["total_chunks"]
    idx._chunks_since_snapshot = state.get("_chunks_since_snapshot", 0)
    idx.sorted_ngrams = {
        k: set(v) for k, v in state.get("sorted_ngrams", {}).items()
    }
    return idx
