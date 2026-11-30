"""The support agent: retrieve -> (LLM -> tools)* -> answer, emitted as a stream of SSE-ready events.

Event types yielded by `run_turn` (each is `(event_name, data_dict)`):

  session      {session_id, turn_id, provider, model, mode}
  step         {id, label, status: "started"|"completed"|"failed", ms?, detail?}
  retrieval    {query, docs: [{id, title, source, score, snippet}]}
  tool_call    {id, name, args}
  tool_result  {id, name, ok, result, ms}
  token        {text}
  retry        {call_index, model, reason, next_model, at_ms}   (model failover before any output)
  usage        {call_index, model, input_tokens, output_tokens, estimated, latency_ms, ttft_ms, cost_usd}
  trace        <full trace object, see _new_trace>
  error        {message}
  done         {turn_id, status, latency_ms, ttft_ms, input_tokens, output_tokens, cost_usd}

If the client disconnects (e.g. the user barges in during voice mode) the generator is cancelled;
the trace is then stored with status "aborted" and the partial answer is kept in history.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from . import config
from .kb import KnowledgeBase
from .llm import estimate_tokens, make_provider
from .store import Session
from .tools import run_tool, ticket_allowed

kb = KnowledgeBase(config.KB_DIR)
provider = make_provider()

BASE_SYSTEM = """You are the customer support assistant for Acme Outfitters, an online outdoor-gear store.

Rules:
- Answer only from the knowledge base excerpts below and from tool results. If neither covers the question, say so and offer to escalate to a human with create_ticket.
- Use lookup_order before discussing any specific order, and check_refund_eligibility before promising a refund or cancellation.
- If the customer asks for a human or is clearly upset, call create_ticket right away. If they just accepted your offer of a specialist, call it too.
- Messages like "stop", "wait" or "never mind" are not requests: acknowledge briefly and do not call any tool.
- Never invent order details, tracking numbers, dates or policies.
- Your only actions are the tools above. You cannot start returns, cancel orders, issue refunds or change accounts yourself: explain how the customer does it, or escalate with create_ticket. Never offer to do something you have no tool for.
- Be warm, concise and concrete. Ask for the order number (format ORD-1234) when you need it."""

VOICE_SYSTEM = """
VOICE MODE: your reply will be spoken aloud. Use at most three short sentences, plain conversational language,
no markdown, no lists, no URLs, and do not read out long tracking numbers."""


def build_system(docs: list[dict], mode: str) -> str:
    parts = [BASE_SYSTEM]
    if mode == "voice":
        parts.append(VOICE_SYSTEM)
    if docs:
        rendered = "\n\n".join(f"[{d['id']}] {d['title']}\n{d['text']}" for d in docs)
        parts.append(f"\nKnowledge base excerpts (most relevant first):\n\n{rendered}")
    else:
        parts.append("\nKnowledge base excerpts: none matched this question.")
    return "\n".join(parts)


def _now_ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _new_trace(session: Session, turn_id: str, message: str, mode: str) -> dict[str, Any]:
    return {
        "turn_id": turn_id,
        "session_id": session.id,
        "mode": mode,
        "provider": provider.name,
        "model": config.MODEL,
        "pricing_per_m": dict(zip(("input", "output"), config.price_for(config.MODEL))),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "user_message": message,
        "status": "running",
        "retrieval": None,
        "llm_calls": [],
        "tool_calls": [],
        "steps": [],
        "answer": "",
        "latency_ms": 0,
        "ttft_ms": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "tokens_estimated": provider.name == "mock",
        "cost_usd": 0.0,
        "error": None,
    }


async def run_turn(session: Session, message: str, mode: str = "text") -> AsyncIterator[tuple[str, dict]]:
    turn_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    trace = _new_trace(session, turn_id, message, mode)
    session.traces.append(trace)
    answer_parts: list[str] = []
    steps: dict[str, dict] = {}

    def step(sid: str, label: str, status: str, detail: str | None = None) -> tuple[str, dict]:
        now = time.perf_counter()
        if status == "started":
            steps[sid] = {"id": sid, "label": label, "status": status, "start_ms": _now_ms(t0), "_t": now}
            trace["steps"].append(steps[sid])
            data = {"id": sid, "label": label, "status": status}
        else:
            s = steps[sid]
            s["status"] = status
            s["ms"] = round((now - s.pop("_t")) * 1000)
            if detail:
                s["detail"] = detail
            data = {"id": sid, "label": label, "status": status, "ms": s["ms"], "detail": detail}
        return ("step", data)

    try:
        yield ("session", {"session_id": session.id, "turn_id": turn_id, "provider": provider.name, "model": config.MODEL, "mode": mode})

        # 1. Retrieval
        yield step("retrieve", "Searching knowledge base", "started")
        query = message
        docs = kb.search(query, k=config.RETRIEVAL_TOP_K)
        trace["retrieval"] = {"query": query, "docs": docs}
        yield step("retrieve", "Searching knowledge base", "completed", f"{len(docs)} passage{'s' if len(docs) != 1 else ''}")
        yield (
            "retrieval",
            {
                "query": query,
                "docs": [{k: d[k] for k in ("id", "title", "source", "score")} | {"snippet": d["text"][:180]} for d in docs],
            },
        )

        # 2. Agent loop
        system = build_system(docs, mode)
        history = [{"role": h["role"], "text": h["text"]} for h in session.history[-config.HISTORY_TURNS * 2 :]]
        messages: list[dict] = history + [{"role": "user", "text": message}]

        for round_idx in range(config.MAX_TOOL_ROUNDS + 1):
            final_round = round_idx == config.MAX_TOOL_ROUNDS
            sid = f"llm-{round_idx}"
            label = "Thinking" if round_idx == 0 else "Reviewing tool results"
            yield step(sid, label, "started")
            call_t0 = time.perf_counter()
            call = {
                "index": round_idx,
                "model": config.MODEL,
                "system": system,
                "messages": [{k: v for k, v in m.items() if k != "raw"} for m in messages],
                "response_text": "",
                "function_calls": [],
                "ttft_ms": None,
                "latency_ms": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated": True,
                "cost_usd": 0.0,
                "retries": [],
            }
            trace["llm_calls"].append(call)
            fcalls: list[dict] = []
            raw = None
            text = ""
            usage = None

            async for ev in provider.stream(system, messages, docs=docs):
                if ev["type"] == "text":
                    if call["ttft_ms"] is None:
                        call["ttft_ms"] = round((time.perf_counter() - call_t0) * 1000)
                    if trace["ttft_ms"] is None:
                        trace["ttft_ms"] = _now_ms(t0)
                    text += ev["text"]
                    answer_parts.append(ev["text"])
                    call["response_text"] = text
                    yield ("token", {"text": ev["text"]})
                elif ev["type"] == "function_call":
                    if call["ttft_ms"] is None:
                        call["ttft_ms"] = round((time.perf_counter() - call_t0) * 1000)
                    fcalls.append(ev)
                    call["function_calls"].append({k: ev[k] for k in ("id", "name", "args")})
                elif ev["type"] == "model":
                    call["model"] = trace["model"] = ev["model"]
                elif ev["type"] == "retry":
                    r = {k: ev[k] for k in ("model", "reason", "next_model")}
                    r["at_ms"] = round((time.perf_counter() - call_t0) * 1000)
                    call["retries"].append(r)
                    yield ("retry", {"call_index": round_idx, **r})
                elif ev["type"] == "raw":
                    raw = ev["content"]
                elif ev["type"] == "usage":
                    usage = ev

            call["latency_ms"] = round((time.perf_counter() - call_t0) * 1000)
            if usage is None:  # provider gave no usage: estimate
                usage = {
                    "input_tokens": estimate_tokens(system + "".join(m.get("text") or "" for m in messages)),
                    "output_tokens": estimate_tokens(text),
                    "estimated": True,
                }
            call["input_tokens"] = usage["input_tokens"]
            call["output_tokens"] = usage["output_tokens"]
            call["estimated"] = usage["estimated"]
            call["model"] = usage.get("model", call["model"])
            call["cost_usd"] = config.estimate_cost(call["model"], usage["input_tokens"], usage["output_tokens"])
            trace["input_tokens"] += call["input_tokens"]
            trace["output_tokens"] += call["output_tokens"]
            trace["cost_usd"] = round(trace["cost_usd"] + call["cost_usd"], 8)
            if not call["estimated"]:
                trace["tokens_estimated"] = False

            detail = f"{len(fcalls)} tool call{'s' if len(fcalls) != 1 else ''}" if fcalls else "answer"
            yield step(sid, label, "completed", detail)
            yield (
                "usage",
                {
                    "call_index": round_idx,
                    "model": call["model"],
                    "input_tokens": call["input_tokens"],
                    "output_tokens": call["output_tokens"],
                    "estimated": call["estimated"],
                    "latency_ms": call["latency_ms"],
                    "ttft_ms": call["ttft_ms"],
                    "cost_usd": call["cost_usd"],
                },
            )
            messages.append({"role": "model", "text": text, "function_calls": fcalls, "raw": raw})

            if not fcalls:
                break
            if final_round:
                note = "\n\nI wasn't able to finish looking that up. Let me connect you with a specialist."
                answer_parts.append(note)
                yield ("token", {"text": note})
                break

            # 3. Tools
            results = []
            blocked_reason: str | None = None
            for fc in fcalls:
                tool_sid = f"tool-{fc['id']}-{round_idx}"
                tool_label = f"Calling {fc['name']}"
                yield step(tool_sid, tool_label, "started")
                yield ("tool_call", {"id": fc["id"], "name": fc["name"], "args": fc["args"]})
                tt0 = time.perf_counter()
                allowed, why = (True, "")
                if fc["name"] == "create_ticket":
                    prev_answer = next((h["text"] for h in reversed(session.history) if h["role"] == "model"), "")
                    allowed, why = ticket_allowed(message, prev_answer)
                if not allowed:
                    blocked_reason = why
                    result, ok = {"blocked": True, "reason": why}, False
                else:
                    try:
                        result, ok = await run_tool(fc["name"], fc["args"]), True
                    except Exception as e:  # tool errors are reported to the model, not fatal
                        result, ok = {"error": str(e)}, False
                ms = round((time.perf_counter() - tt0) * 1000)
                trace["tool_calls"].append({"id": fc["id"], "name": fc["name"], "args": fc["args"], "ok": ok, "result": result, "ms": ms})
                yield step(tool_sid, tool_label, "completed" if ok else "failed")
                yield ("tool_result", {"id": fc["id"], "name": fc["name"], "ok": ok, "result": result, "ms": ms})
                results.append({"id": fc["id"], "name": fc["name"], "response": result})
            messages.append({"role": "tool", "results": results})

            if blocked_reason:
                # Guardrail: the escalation wasn't clearly requested. Answer deterministically instead of
                # handing back to the model, which may otherwise claim the ticket was created anyway.
                trace["guardrail"] = {"tool": "create_ticket", "reason": blocked_reason}
                question = "Would you like me to connect you with a human support specialist?"
                if answer_parts:
                    question = " " + question
                if trace["ttft_ms"] is None:
                    trace["ttft_ms"] = _now_ms(t0)
                answer_parts.append(question)
                yield ("token", {"text": question})
                break

        trace["status"] = "ok"
    except asyncio.CancelledError:
        trace["status"] = "aborted"
        raise
    except Exception as e:  # surface provider errors to the client instead of dropping the stream
        trace["status"] = "error"
        trace["error"] = f"{type(e).__name__}: {e}"
        yield ("error", {"message": trace["error"]})
    finally:
        for s in trace["steps"]:
            if "_t" in s:  # steps interrupted mid-flight
                s.pop("_t")
                s["status"] = "aborted" if trace["status"] == "aborted" else "failed"
        for c in trace["llm_calls"]:
            if c["latency_ms"] is None:  # call never finished
                start = next((s["start_ms"] for s in trace["steps"] if s["id"] == f"llm-{c['index']}"), 0)
                c["latency_ms"] = _now_ms(t0) - start
                if trace["status"] != "aborted":
                    continue  # rejected/failed request: nothing billed, leave tokens at 0
                # cut off mid-stream by the client: no usage reported, so estimate what was consumed
                prompt = c["system"] + "".join(str(m.get("text") or m.get("results") or "") for m in c["messages"])
                c["input_tokens"] = estimate_tokens(prompt)
                c["output_tokens"] = estimate_tokens(c["response_text"]) if c["response_text"] else 0
                c["estimated"] = True
                c["cost_usd"] = config.estimate_cost(c["model"], c["input_tokens"], c["output_tokens"])
                trace["input_tokens"] += c["input_tokens"]
                trace["output_tokens"] += c["output_tokens"]
                trace["cost_usd"] = round(trace["cost_usd"] + c["cost_usd"], 8)
                trace["tokens_estimated"] = True
        trace["pricing_per_m"] = dict(zip(("input", "output"), config.price_for(trace["model"])))
        trace["latency_ms"] = _now_ms(t0)
        answer = "".join(answer_parts).strip()
        trace["answer"] = answer
        if trace["status"] in ("ok", "aborted"):
            session.history.append({"role": "user", "text": message, "mode": mode})
            stored = answer if trace["status"] == "ok" else (answer + " [interrupted by user]").strip()
            session.history.append({"role": "model", "text": stored, "mode": mode})

    yield ("trace", trace)
    yield (
        "done",
        {k: trace[k] for k in ("turn_id", "status", "latency_ms", "ttft_ms", "input_tokens", "output_tokens", "cost_usd", "tokens_estimated")},
    )
