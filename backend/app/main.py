"""HTTP API.

POST   /chat                     -> text/event-stream (see app/agent.py for the event contract)
GET    /health                   -> provider/model/kb info
GET    /sessions/{id}            -> history + token/cost totals
GET    /sessions/{id}/traces     -> all prompt traces for the session
DELETE /sessions/{id}
"""

from __future__ import annotations

import json
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import config
from .agent import kb, provider, run_turn
from .store import store
from .tools import CUSTOMERS

SCENARIOS = {
    "C-1001": "Pro, healthy account, last month's uptime 99.6% (eligible for a service credit)",
    "C-1002": "Starter (free) plan, no contract",
    "C-1003": "Enterprise with SSO enforced (support can't reset MFA)",
    "C-1004": "Pro, payment failed: account past due, actions blocked",
    "C-1005": "Enterprise, contract service is down (graceful degradation)",
}

app = FastAPI(title="Nimbus Support Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_origin_regex=config.CORS_ORIGIN_REGEX,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Session-Id"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)
    mode: Literal["text", "voice"] = "text"
    chaos: bool = False  # inject a transient failure into the first attempt of every tool call (demo)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    session = store.get_or_create(req.session_id)

    async def events():
        async for event, data in run_turn(session, req.message.strip(), req.mode, chaos=req.chaos):
            yield _sse(event, data)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Session-Id": session.id},
    )


@app.get("/health")
async def health() -> dict:
    p_in, p_out = config.price_for(config.MODEL)
    return {
        "ok": True,
        "provider": provider.name,
        "model": config.MODEL,
        "pricing_per_m": {"input": p_in, "output": p_out},
        "fallback_models": config.FALLBACK_MODELS if provider.name == "gemini" else [],
        "kb_chunks": len(kb.chunks),
        "retrieval": kb.mode,
        "retrieval_note": kb.vector_error,
        "rag_threshold": config.RAG_MIN_SCORE if kb.mode == "vector" else None,
        "api_key": config.key_fingerprint(),
    }


@app.get("/demo/customers")
async def demo_customers() -> list[dict]:
    """Mock accounts for trying the tool chain (fictional data)."""
    return [
        {"customer_id": cid, "name": c["name"], "email": c["email"], "pin": c["pin"], "tier": c["tier"], "scenario": SCENARIOS[cid]}
        for cid, c in CUSTOMERS.items()
    ]


@app.get("/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    s = store.get(session_id)
    if not s:  # unknown/new id: empty session (created on first /chat)
        return {"session_id": session_id, "created_at": None, "turns": 0, "messages": [], "totals": {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0}}
    return s.summary()


@app.get("/sessions/{session_id}/traces")
async def get_traces(session_id: str) -> list[dict]:
    s = store.get(session_id)
    return [t for t in s.traces if t["status"] != "running"] if s else []


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    return {"deleted": store.delete(session_id)}
