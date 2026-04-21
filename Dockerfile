# syntax=docker/dockerfile:1
# Multi-stage Dockerfile for granville-rag-scorer

# ---------------------------------------------------------------------------
# Stage 1: builder — install runtime deps into .venv using uv + uv.lock
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

# Pin uv version for reproducibility (matches local uv 0.9.24)
COPY --from=ghcr.io/astral-sh/uv:0.9.24 /uv /uvx /bin/

WORKDIR /app

# UV environment settings:
# UV_COMPILE_BYTECODE=0: skip .pyc precompilation — reduces image size
# UV_LINK_MODE=copy: required for Docker cache mounts (avoids symlinks across filesystems)
ENV UV_COMPILE_BYTECODE=0 UV_LINK_MODE=copy

# Install runtime dependencies first (separate layer — changes less often than app code)
# --locked: requires uv.lock to match pyproject.toml
# --no-dev: excludes [dependency-groups].dev (pytest, httpx)
# --no-install-project: installs only transitive deps, not the app package itself
COPY uv.lock pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Copy app source and install the app package itself (changes more often — separate layer)
# tests/ and .venv/ are excluded by .dockerignore — only app/ and related files are copied
# README.md is required by hatchling metadata validation (pyproject.toml readme = "README.md")
COPY README.md ./
COPY app/ ./app/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Strip debug symbols from .so binaries and remove unneeded files to reduce image size.
# Install binutils (strip tool) in builder — it does NOT go into the runtime image.
# This removes ~30-50% of uvloop/pydantic-core binary sizes.
RUN apt-get update && apt-get install -y --no-install-recommends binutils \
    && rm -rf /var/lib/apt/lists/* \
    && find /app/.venv -name "*.so" -exec strip --strip-unneeded {} + \
    && find /app/.venv -name "*.pyi" -delete \
    && find /app/.venv -name "RECORD" -delete

# ---------------------------------------------------------------------------
# Stage 2: runtime — minimal image with only the venv and app code
# ---------------------------------------------------------------------------
FROM python:3.13-slim

# Install curl for HEALTHCHECK
# curl is NOT present in python:3.13-slim (verified — must be installed)
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user and group
RUN groupadd -g 1001 appgroup \
    && useradd -u 1001 -g appgroup -m -d /home/appuser -s /bin/false appuser

WORKDIR /app

# Copy only the .venv and app/ from builder — no uv binary, no build tools in runtime
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appgroup /app/app /app/app

# Create /app/data directory with appuser ownership BEFORE switching to appuser
# This ensures storage.save_index() can write index.pkl when the volume is mounted
# (Pitfall 4 from RESEARCH.md: if created as root, volume write fails)
RUN mkdir -p /app/data && chown appuser:appgroup /app/data

# Add venv bin to PATH so uvicorn and other tools are directly accessible
ENV PATH="/app/.venv/bin:$PATH"

# Switch to non-root user
USER appuser

EXPOSE 8000

# HEALTHCHECK: curl hits the /health endpoint
# --start-period=15s: gives uvicorn time to start before first check
# --interval=30s: check every 30s after start-period
# --timeout=10s: max time for curl to complete
# --retries=3: mark unhealthy after 3 consecutive failures
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# CMD
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
