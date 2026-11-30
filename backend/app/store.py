"""In-memory session store. One session is shared by text chat and voice mode."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .tools import _new_identity, public_state


@dataclass
class Session:
    id: str
    created_at: float = field(default_factory=time.time)
    # text-only conversation history: {"role": "user"|"model", "text": str, "mode": "text"|"voice"}
    history: list[dict[str, Any]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    # verified customer + tool-chain progress; shared by chat and voice because both use this session
    identity: dict[str, Any] = field(default_factory=_new_identity)

    def summary(self) -> dict[str, Any]:
        done = [t for t in self.traces if t.get("status") != "running"]
        return {
            "session_id": self.id,
            "created_at": self.created_at,
            "turns": len(done),
            "messages": self.history,
            "state": public_state(self.identity),
            "totals": {
                "input_tokens": sum(t["input_tokens"] for t in done),
                "output_tokens": sum(t["output_tokens"] for t in done),
                "cost_usd": round(sum(t["cost_usd"] for t in done), 8),
            },
        }


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: str | None) -> Session:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        sid = session_id or uuid.uuid4().hex
        self._sessions[sid] = Session(id=sid)
        return self._sessions[sid]

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None


store = SessionStore()
