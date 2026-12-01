"""The support agent: retrieve -> (LLM -> tools)* -> answer -> verify, streamed as SSE-ready events.

Event types yielded by `run_turn` (each is `(event_name, data_dict)`):

  session      {session_id, turn_id, provider, model, mode}
  state        {verified, customer_id, name, company, tier, contract_status, checked}   (shared chat + voice)
  step         {id, label, status: "started"|"completed"|"failed", ms?, detail?}
  retrieval    {query, method, tiers, confidence, confidence_label, threshold, docs: [{id, title, score, used, snippet}]}
  tool_call    {id, name, args}
  tool_retry   {id, name, attempt, max_attempts, error, retry_in_ms}
  tool_result  {id, name, ok, attempts, result, ms}
  token        {text}
  retry        {call_index, model, reason, next_model, at_ms}   (LLM failover before any output)
  guardrail    {type, detail}   (low_confidence | ticket_blocked | ungrounded)
  usage        {call_index, model, input_tokens, output_tokens, estimated, latency_ms, ttft_ms, cost_usd}
  trace        <full trace object, see _new_trace>
  error        {message}
  done         {turn_id, status, latency_ms, ttft_ms, input_tokens, output_tokens, cost_usd}

If the client disconnects (e.g. the user barges in during voice mode) the generator is cancelled;
the trace is then stored with status "aborted" and the partial answer is kept in history.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from . import config
from .kb import GeminiEmbedder, KnowledgeBase, tokenize
from .llm import _short_error, estimate_tokens, make_provider
from .store import Session
from .tools import public_state, run_tool, ticket_allowed

kb = KnowledgeBase(
    config.KB_DIR,
    GeminiEmbedder(config.GEMINI_API_KEY) if config.GEMINI_API_KEY else None,
    config.KB_INDEX_PATH,
    min_score=config.RAG_MIN_SCORE,
    high_score=config.RAG_HIGH_SCORE,
)
provider = make_provider()
_KB_VOCAB = {t for c in kb.chunks for t in c.tokens}

BASE_SYSTEM = """You are the customer support agent for Nimbus, a team workspace and project management product with Starter (free), Pro and Enterprise plans.

How to work:
- General product and policy questions: answer only from the policy excerpts below. If they don't cover the question, say you don't have that information and offer to connect the customer with a specialist. Never guess.
- Anything about the customer's own account (plan, seats, billing, credits, MFA, contract, upgrades) needs identity verification first: ask for the account email and 4-digit support PIN, then call verify_identity. Never reveal whether the email or the PIN was wrong.
- After verification, call get_subscription and check_contract_status before advising on or changing the account. Use get_tier_docs for plan-specific guidance (limits, how-tos, policies for their tier).
- To change something, call execute_action. If it returns status "denied", explain the reason and the policy in plain words. Only say an action is done when execute_action returned status "completed", and quote its confirmation number.
- If a tool reports the service is unavailable, say that system is temporarily down, don't guess its data, and offer to escalate.
- Escalate with create_ticket when the customer asks for a human, is clearly upset, or an action needs approval. If they just accepted your offer of a specialist, call it.
- Messages like "stop", "wait" or "never mind" are not requests: acknowledge briefly and call no tool.
- Be warm, concise and concrete."""

VOICE_SYSTEM = """
VOICE MODE: your reply will be spoken aloud. Use at most three short sentences, plain conversational language,
no markdown, no lists, no URLs, and don't read out long IDs digit by digit unless asked."""


def _render_state(identity: dict[str, Any]) -> str:
    if not identity["verified"]:
        return "Customer: NOT verified yet."
    s = f"Customer: verified as {identity['name']} ({identity['company']}), customer {identity['customer_id']}, {identity['tier']} plan"
    if identity["contract_status"]:
        s += f", contract {identity['contract_status']}"
    return s + f". Already checked this session: {', '.join(identity['checked']) or 'nothing'}."


def build_system(retrieval: dict[str, Any], identity: dict[str, Any], mode: str) -> str:
    parts = [BASE_SYSTEM]
    if mode == "voice":
        parts.append(VOICE_SYSTEM)
    parts.append("\nSession state (persists across chat and voice): " + _render_state(identity))
    used = [d for d in retrieval["docs"] if d["used"]]
    if used:
        rendered = "\n\n".join(f"[{d['id']}] {d['title']}\n{d['text']}" for d in used)
        parts.append(f"\nPolicy excerpts (retrieval confidence: {retrieval['confidence_label']}):\n\n{rendered}")
    else:
        parts.append(
            "\nPolicy excerpts: NONE passed the relevance threshold for this message. If it's a product or policy "
            "question, say you don't have that information and offer a specialist. Account questions still go through the tools."
        )
    return "\n".join(parts)


# --------------------------------------------------------------------------- secondary verification

_GENERIC = set(
    tokenize(
        "would like help happy sorry please thank thanks account specialist connect support team verify verified "
        "could sure right here have need check also just able that's you're i'm we're it's let know anything else "
        "great glad today currently understand frustrating apologize issue question information details looks "
        "appears seems going make sure want customer workspace nimbus email address support pin number confirm "
        "confirmation done completed request requested someone human reach follow shortly soon assist assistance "
        "offer welcome hello hi there about your our their they them this that with what when which happen "
        "into provide look looking take give"
    )
)
_NUM = re.compile(r"\d+(?:\.\d+)?")
_COMMON = set(
    tokenize(
        "month months week weeks year years today yesterday tomorrow recently earlier later morning evening "
        "first second third again still already maybe really actually basically quick quickly thing things "
        "problem problems trouble working broken issue issues happened happen every always never"
    )
)


_REFUSAL = re.compile(
    r"\b(don't|do not|doesn't|does not|didn't) (have|mention|cover|include|sell|offer|provide|carry|support)\b"
    r"|\bnot (sure|certain)\b|\b(couldn't|can't|cannot) (find|confirm|verify)\b"
    r"|\bno (information|details|policy)\b|\bnot covered\b|\bnot something we\b|\boutside (of )?what\b",
    re.I,
)


def grounding_check(answer: str, sources: str, question: str) -> dict[str, Any]:
    """Model-free secondary verification: is the answer supported by its sources (policy passages that passed
    the threshold, tool results, earlier agent replies)? The customer's own words never count as evidence.

    Flags when: most content words are unsupported, 2+ numbers appear in no source, or the answer talks about
    a key term from the question that no source mentions (e.g. asserts something about "HIPAA") without
    saying it doesn't know."""
    src_tokens = set(tokenize(sources))
    words = [w for w in tokenize(answer) if len(w) >= 4 and not w.isdigit() and w not in _GENERIC]
    supported = [w for w in words if w in src_tokens]
    support = len(supported) / len(words) if words else 1.0
    src_nums = {n.rstrip("0").rstrip(".") for n in _NUM.findall(sources.replace(",", ""))}
    nums = [n for n in _NUM.findall(answer.replace(",", "")) if n.rstrip("0").rstrip(".") not in src_nums]
    # A term the customer introduced that the whole knowledge base has never heard of ("HIPAA"), which the
    # answer then makes claims about, is the classic hallucination; ordinary product words ("plan") aren't.
    q_terms = {w for w in tokenize(question) if len(w) >= 4 and not w.isdigit() and w not in _GENERIC}
    # Only distinctive terms count: short everyday words ("last" month) aren't claims about an unknown topic.
    novel = sorted(
        t for t in q_terms & set(words)
        if len(t) >= 5 and t not in src_tokens and t not in _KB_VOCAB and t not in _COMMON
    )
    refusal = bool(_REFUSAL.search(answer))
    # the ratio is noisy on short replies ("please share your email and PIN"), so it needs 10+ content words
    flagged = not refusal and ((len(words) >= 10 and support < config.GROUNDING_MIN_SUPPORT) or len(nums) >= 2 or bool(novel))
    return {
        "support": round(support, 2),
        "content_words": len(words),
        "unsupported_terms": sorted(set(words) - set(supported))[:12],
        "unsupported_numbers": nums[:6],
        "unsourced_question_terms": novel,
        "refusal": refusal,
        "flagged": flagged,
    }


# --------------------------------------------------------------------------- turn


def _now_ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _new_trace(session: Session, turn_id: str, message: str, mode: str) -> dict[str, Any]:
    return {
        "turn_id": turn_id, "session_id": session.id, "mode": mode, "provider": provider.name, "model": config.MODEL,
        "pricing_per_m": dict(zip(("input", "output"), config.price_for(config.MODEL))),
        "started_at": datetime.now(timezone.utc).isoformat(), "user_message": message, "status": "running",
        "retrieval": None, "llm_calls": [], "tool_calls": [], "steps": [], "guardrails": [], "grounding": None,
        "state_before": public_state(session.identity), "state_after": None, "answer": "",
        "latency_ms": 0, "ttft_ms": None, "input_tokens": 0, "output_tokens": 0,
        "tokens_estimated": provider.name == "mock", "cost_usd": 0.0, "error": None,
    }


def _mask_pin(text: str, pin: str | None) -> str:
    return re.sub(rf"\b{re.escape(pin)}\b", "••••", text) if pin else text


def _mask_args(args: dict[str, Any], pin: str | None) -> dict[str, Any]:
    return {k: ("••••" if k == "pin" else _mask_pin(v, pin) if isinstance(v, str) else v) for k, v in args.items()}


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


_FOLLOW_UP = re.compile(r"^\s*(and|also|what about|how about|same for|and for|for)\b|\b(it|that|this|those|them)\b\??\s*$", re.I)


def retrieval_query(message: str, history: list[dict[str, Any]]) -> str:
    """Credential-only messages ("priya@acme.com 4821") and explicit follow-ups ("and on Enterprise?") carry
    little meaning alone, so they search together with the previous question. A new short question
    ("do you sell kayaks?") is searched on its own, so off-topic questions still score low."""
    prev = next((h["text"] for h in reversed(history) if h["role"] == "user"), "")
    has_credentials = bool(_EMAIL_RE.search(message))
    core = _EMAIL_RE.sub(" ", message)
    core = re.sub(r"\b(pin|my|is|it's|email|i'm|im|hi|hello)\b|\d+", " ", core, flags=re.I)
    if not prev or len(tokenize(core)) >= 3 and not _FOLLOW_UP.search(message):
        return message
    if has_credentials or _FOLLOW_UP.search(message):
        return f"{prev} {core.strip()}".strip()
    return message


async def run_turn(session: Session, message: str, mode: str = "text", chaos: bool = False) -> AsyncIterator[tuple[str, dict]]:
    turn_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    trace = _new_trace(session, turn_id, message, mode)
    session.traces.append(trace)
    identity = session.identity
    answer_parts: list[str] = []
    steps: dict[str, dict] = {}
    # evidence for the grounding check: earlier agent replies + session state (+ passages and tool results below)
    sources: list[str] = [h["text"] for h in session.history[-6:] if h["role"] == "model"] + [_render_state(session.identity)]
    pin_used: str | None = None
    deterministic_reply = False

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

    def guardrail(kind: str, detail: dict[str, Any]) -> tuple[str, dict]:
        g = {"type": kind, "detail": detail}
        trace["guardrails"].append(g)
        return ("guardrail", g)

    def say(text: str) -> tuple[str, dict]:
        if trace["ttft_ms"] is None:
            trace["ttft_ms"] = _now_ms(t0)
        answer_parts.append(text)
        return ("token", {"text": text})

    try:
        yield ("session", {"session_id": session.id, "turn_id": turn_id, "provider": provider.name, "model": config.MODEL, "mode": mode})
        yield ("state", public_state(identity))

        # 1. Retrieval (filtered to the verified customer's tier), gated by a similarity threshold
        yield step("retrieve", "Searching policies", "started")
        retrieval = await kb.search(retrieval_query(message, session.history), tier=identity["tier"] if identity["verified"] else None, k=config.RETRIEVAL_TOP_K)
        trace["retrieval"] = retrieval
        used = [d for d in retrieval["docs"] if d["used"]]
        sources += [d["text"] for d in used]
        detail = f"{len(used)}/{len(retrieval['docs'])} above {retrieval['threshold']} · {retrieval['confidence_label']} confidence"
        if retrieval["method"] != "vector":
            detail += " · keyword fallback"
        yield step("retrieve", "Searching policies", "completed", detail)
        yield (
            "retrieval",
            {k: retrieval[k] for k in ("query", "method", "tiers", "confidence", "confidence_label", "threshold", "fallback_reason")}
            | {"docs": [{k: d[k] for k in ("id", "title", "source", "score", "used")} | {"snippet": d["text"][:180]} for d in retrieval["docs"]]},
        )
        if not used:
            yield guardrail("low_confidence", {"top_score": retrieval["confidence"], "threshold": retrieval["threshold"],
                                               "action": "no policy passages given to the model; it must not guess"})

        # 2. Agent loop
        history = [{"role": h["role"], "text": h["text"]} for h in session.history[-config.HISTORY_TURNS * 2 :]]
        messages: list[dict] = history + [{"role": "user", "text": message}]

        for round_idx in range(config.MAX_TOOL_ROUNDS + 1):
            final_round = round_idx == config.MAX_TOOL_ROUNDS
            system = build_system(retrieval, identity, mode)  # rebuilt: state may change between rounds
            sid = f"llm-{round_idx}"
            label = "Thinking" if round_idx == 0 else "Reviewing tool results"
            yield step(sid, label, "started")
            call_t0 = time.perf_counter()
            call = {
                "index": round_idx, "model": config.MODEL, "system": system,
                "messages": [{k: v for k, v in m.items() if k != "raw"} for m in messages],
                "response_text": "", "function_calls": [], "ttft_ms": None, "latency_ms": None,
                "input_tokens": 0, "output_tokens": 0, "estimated": True, "cost_usd": 0.0, "retries": [],
            }
            trace["llm_calls"].append(call)
            fcalls: list[dict] = []
            raw = None
            text = ""
            usage = None

            async for ev in provider.stream(system, messages, docs=used, state=identity):
                if ev["type"] == "text":
                    if call["ttft_ms"] is None:
                        call["ttft_ms"] = round((time.perf_counter() - call_t0) * 1000)
                    text += ev["text"]
                    call["response_text"] = text
                    yield say(ev["text"])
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
                usage = {"input_tokens": estimate_tokens(system + "".join(m.get("text") or "" for m in messages)),
                         "output_tokens": estimate_tokens(text), "estimated": True}
            call["input_tokens"], call["output_tokens"] = usage["input_tokens"], usage["output_tokens"]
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
            yield ("usage", {"call_index": round_idx} | {k: call[k] for k in ("model", "input_tokens", "output_tokens", "estimated", "latency_ms", "ttft_ms", "cost_usd")})
            messages.append({"role": "model", "text": text, "function_calls": fcalls, "raw": raw})

            if not fcalls:
                break
            if final_round:
                yield say("\n\nI wasn't able to finish that. Let me connect you with a specialist.")
                deterministic_reply = True
                break

            # 3. Tools (with retries; state machine + policy checks live in tools.py)
            results = []
            blocked_reason: str | None = None
            for fc in fcalls:
                tool_sid = f"tool-{fc['id']}-{round_idx}"
                tool_label = f"Calling {fc['name']}"
                yield step(tool_sid, tool_label, "started")
                if fc["name"] == "verify_identity":
                    pin_used = re.sub(r"\D", "", str(fc["args"].get("pin", ""))) or None
                yield ("tool_call", {"id": fc["id"], "name": fc["name"], "args": _mask_args(fc["args"], pin_used)})
                tt0 = time.perf_counter()
                attempts, retries = 1, []
                if fc["name"] == "create_ticket":
                    prev_answer = next((h["text"] for h in reversed(session.history) if h["role"] == "model"), "")
                    allowed, why = ticket_allowed(message, prev_answer)
                    if not allowed:
                        blocked_reason = why
                if blocked_reason and fc["name"] == "create_ticket":
                    result, ok = {"blocked": True, "reason": blocked_reason}, False
                    yield guardrail("ticket_blocked", {"reason": blocked_reason})
                else:
                    result, ok = {"error": "no result"}, False
                    async for ev in run_tool(fc["name"], fc["args"], identity, chaos=chaos):
                        if ev["type"] == "retry":
                            retries.append({k: ev[k] for k in ("attempt", "error", "retry_in_ms")})
                            yield ("tool_retry", {"id": fc["id"], "name": fc["name"]} | {k: ev[k] for k in ("attempt", "max_attempts", "error", "retry_in_ms")})
                        else:
                            result, ok, attempts = ev["result"], ev["ok"], ev["attempts"]
                ms = round((time.perf_counter() - tt0) * 1000)
                trace["tool_calls"].append({"id": fc["id"], "name": fc["name"], "args": fc["args"], "ok": ok, "attempts": attempts,
                                            "retries": retries, "result": result, "ms": ms})
                sources.append(json.dumps(result, default=str))
                status_detail = f"{attempts} attempts" if attempts > 1 else None
                yield step(tool_sid, tool_label, "completed" if ok else "failed", status_detail)
                yield ("tool_result", {"id": fc["id"], "name": fc["name"], "ok": ok, "attempts": attempts, "result": result, "ms": ms})
                yield ("state", public_state(identity))
                results.append({"id": fc["id"], "name": fc["name"], "response": result})
            messages.append({"role": "tool", "results": results})

            if blocked_reason:
                # Escalation wasn't clearly requested: answer deterministically instead of handing back to the
                # model, which may otherwise claim the ticket was created anyway.
                yield say((" " if answer_parts else "") + "Would you like me to connect you with a human support specialist?")
                deterministic_reply = True
                break

        # 4. Secondary verification of the final answer against its sources
        answer_now = "".join(answer_parts).strip()
        if answer_now and not deterministic_reply:
            # the agent's own procedure (verification steps, escalation offer) is legitimate evidence too
            g = grounding_check(answer_now, "\n".join(sources + [_render_state(identity), BASE_SYSTEM]), message)
            trace["grounding"] = g
            if g["flagged"]:
                yield guardrail("ungrounded", g)
                yield say("\n\nI couldn't verify all of that against our documentation, so please treat it with caution. "
                          "I can connect you with a specialist to confirm.")

        trace["status"] = "ok"
    except asyncio.CancelledError:
        trace["status"] = "aborted"
        raise
    except Exception as e:  # surface provider errors to the client instead of dropping the stream
        trace["status"] = "error"
        trace["error"] = f"{type(e).__name__}: {e}"  # full detail stays in the trace / observability drawer
        # Graceful fallback for the customer (and spoken in voice mode); no raw provider errors in the chat.
        yield say(("\n\n" if answer_parts else "") + "Sorry, I'm having trouble reaching our AI service right now. "
                  "Please try again in a moment, or ask me to connect you with a specialist.")
        yield ("error", {"message": f"Model unavailable ({_short_error(e)}). Full details are in the trace."})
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
        # The support PIN is a credential: keep it out of stored history and traces.
        if pin_used:
            trace["user_message"] = _mask_pin(trace["user_message"], pin_used)
            for c in trace["llm_calls"]:
                for m in c["messages"]:
                    if m.get("text"):
                        m["text"] = _mask_pin(m["text"], pin_used)
                for f in c["function_calls"]:
                    f["args"] = _mask_args(f["args"], pin_used)
            for t in trace["tool_calls"]:
                t["args"] = _mask_args(t["args"], pin_used)
        trace["state_after"] = public_state(identity)
        trace["pricing_per_m"] = dict(zip(("input", "output"), config.price_for(trace["model"])))
        trace["latency_ms"] = _now_ms(t0)
        answer = "".join(answer_parts).strip()
        trace["answer"] = answer
        if trace["status"] in ("ok", "aborted"):
            session.history.append({"role": "user", "text": _mask_pin(message, pin_used), "mode": mode})
            stored = answer if trace["status"] == "ok" else (answer + " [interrupted by user]").strip()
            session.history.append({"role": "model", "text": stored, "mode": mode})

    yield ("trace", trace)
    yield ("done", {k: trace[k] for k in ("turn_id", "status", "latency_ms", "ttft_ms", "input_tokens", "output_tokens", "cost_usd", "tokens_estimated")})
