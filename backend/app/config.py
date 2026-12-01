"""Runtime configuration, read from environment variables (and backend/.env if present)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

def _clean_key(raw: str | None) -> str | None:
    # Dashboards happily keep a pasted trailing newline, space or quotes, which Google rejects as invalid.
    if not raw:
        return None
    key = raw.strip().strip("\"'").strip()
    if key.upper().startswith("GEMINI_API_KEY="):  # whole .env line pasted as the value
        key = key.split("=", 1)[1].strip().strip("\"'")
    return key or None


GEMINI_API_KEY = _clean_key(os.getenv("GEMINI_API_KEY")) or _clean_key(os.getenv("GOOGLE_API_KEY"))


def key_fingerprint() -> dict | None:
    """Length + short SHA-256 prefix: lets you compare deployed vs local keys without revealing either."""
    import hashlib

    if not GEMINI_API_KEY:
        return None
    return {"length": len(GEMINI_API_KEY), "sha256_8": hashlib.sha256(GEMINI_API_KEY.encode()).hexdigest()[:8]}

# "gemini" when a key is configured, otherwise the deterministic offline mock.
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or ("gemini" if GEMINI_API_KEY else "mock")).lower()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Tried in order when the primary model is overloaded (503), rate-limited (429) or times out
# before producing any output. Comma-separated; empty disables fallback.
FALLBACK_MODELS = [
    m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.6-flash,gemini-3.5-flash-lite").split(",") if m.strip()
]
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "45"))
# If a model hasn't produced its first chunk within this time, fail over to the next one.
LLM_FIRST_CHUNK_TIMEOUT_S = float(os.getenv("LLM_FIRST_CHUNK_TIMEOUT_S", "15"))

KB_DIR = Path(os.getenv("KB_DIR", BACKEND_DIR / "data" / "kb"))
KB_INDEX_PATH = Path(os.getenv("KB_INDEX_PATH", BACKEND_DIR / "data" / "kb_index.json"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "3"))
# Cosine-similarity thresholds for gemini-embedding-001 (768-d), calibrated on in-scope vs out-of-scope
# questions: in-scope 0.67-0.79, off-topic 0.48-0.58. Passages below RAG_MIN_SCORE never reach the prompt.
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.62"))
RAG_HIGH_SCORE = float(os.getenv("RAG_HIGH_SCORE", "0.70"))
# Secondary verification: share of an answer's content words that must appear in its sources.
GROUNDING_MIN_SUPPORT = float(os.getenv("GROUNDING_MIN_SUPPORT", "0.4"))

TOOL_MAX_ATTEMPTS = int(os.getenv("TOOL_MAX_ATTEMPTS", "3"))
TOOL_TIMEOUT_S = float(os.getenv("TOOL_TIMEOUT_S", "4"))
TOOL_FAILURE_RATE = float(os.getenv("TOOL_FAILURE_RATE", "0"))  # random transient failures, 0..1
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "8"))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "8"))

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()]
# e.g. r"https://.*\.vercel\.app" to allow Vercel preview deployments
CORS_ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX") or None

# USD per 1M tokens (input, output). Estimates only: override with PRICE_INPUT_PER_M / PRICE_OUTPUT_PER_M
# when the published price for your model differs.
PRICING_PER_M: dict[str, tuple[float, float]] = {
    # Introductory rate through 2026-12-31; Google lists $1.50 / $7.50 from 2027-01-01.
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.7-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}


def price_for(model: str) -> tuple[float, float]:
    env_in, env_out = os.getenv("PRICE_INPUT_PER_M"), os.getenv("PRICE_OUTPUT_PER_M")
    if env_in and env_out:
        return float(env_in), float(env_out)
    return PRICING_PER_M.get(model, PRICING_PER_M["gemini-3.8-flash"])


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = price_for(model)
    return round(input_tokens / 1e6 * p_in + output_tokens / 1e6 * p_out, 8)
