"""LLM providers behind one streaming interface.

`provider.stream(system, messages)` yields dict events:
  {"type": "text", "text": str}
  {"type": "function_call", "id": str, "name": str, "args": dict}
  {"type": "usage", "input_tokens": int, "output_tokens": int, "estimated": bool}
  {"type": "raw", "content": Any}      # provider-native model turn, replayed on the next round
  {"type": "model", "model": str}      # model about to be called (Gemini failover)
  {"type": "retry", "model", "reason", "next_model"}  # a model failed before output; trying next_model

Messages use a neutral format:
  {"role": "user", "text": str}
  {"role": "model", "text": str, "function_calls": [...], "raw": Any | None}
  {"role": "tool", "results": [{"id", "name", "response"}]}
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from datetime import date
from typing import Any, AsyncIterator

from . import config
from .tools import TOOL_SPECS


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


# --------------------------------------------------------------------------- Gemini


def _short_error(e: Exception) -> str:
    if isinstance(e, TimeoutError):
        return f"no response within {config.LLM_FIRST_CHUNK_TIMEOUT_S:g}s"
    code = getattr(e, "code", None)
    status = getattr(e, "status", None)
    if code:
        return f"{code} {status or ''}".strip()
    return type(e).__name__


class GeminiProvider:
    """Gemini with failover.

    Before any output has streamed, a 503/5xx gets one quick retry on the primary model; 429 (quota),
    404 (model retired) and timeouts/network errors move straight to the next model in
    config.FALLBACK_MODELS. A model that failed is skipped for a cooldown so later turns don't pay the
    same latency. Once output has started streaming, errors are raised (we can't un-send tokens).
    """

    name = "gemini"
    COOLDOWN_S = {404: 3600.0}  # retired model: skip for an hour
    DEFAULT_COOLDOWN_S = 300.0  # overloaded / rate-limited / timed out: skip for 5 minutes

    def __init__(self, api_key: str, model: str, fallbacks: list[str] | None = None):
        from google import genai
        from google.genai import errors, types

        self.types = types
        self.errors = errors
        self.model = model
        self.models = [model] + [m for m in (fallbacks or []) if m != model]
        self._cooldown_until: dict[str, float] = {}
        # Retries are handled here (with failover), so turn the SDK's own retries off.
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(config.LLM_TIMEOUT_S * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.tool = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
                for t in TOOL_SPECS
            ]
        )

    def _contents(self, messages: list[dict]) -> list[Any]:
        t = self.types
        out = []
        for m in messages:
            if m["role"] == "user":
                out.append(t.Content(role="user", parts=[t.Part.from_text(text=m["text"])]))
            elif m["role"] == "model":
                if m.get("raw") is not None:
                    out.append(m["raw"])  # keeps thought signatures intact
                elif m.get("text"):
                    out.append(t.Content(role="model", parts=[t.Part.from_text(text=m["text"])]))
            elif m["role"] == "tool":
                parts = [
                    t.Part.from_function_response(
                        name=r["name"], response=r["response"] if isinstance(r["response"], dict) else {"result": r["response"]}
                    )
                    for r in m["results"]
                ]
                out.append(t.Content(role="user", parts=parts))
        return out

    def _failover_ok(self, e: Exception) -> bool:
        if isinstance(e, self.errors.APIError):
            return e.code in (404, 408, 429, 500, 502, 503, 504)
        return not isinstance(e, (ValueError, TypeError, KeyError))  # timeouts / connection errors

    async def stream(self, system: str, messages: list[dict], docs: list[dict] | None = None,
                     state: dict | None = None) -> AsyncIterator[dict]:
        # docs and session state are already rendered into `system`
        t = self.types
        cfg = t.GenerateContentConfig(
            system_instruction=system,
            tools=[self.tool],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.3,
        )
        contents = self._contents(messages)
        loop = asyncio.get_running_loop()
        now = loop.time()
        candidates = [m for m in self.models if self._cooldown_until.get(m, 0) <= now] or self.models
        last_err: Exception | None = None

        for i, model in enumerate(candidates):
            attempts = 2 if i == 0 else 1
            for attempt in range(attempts):
                yield {"type": "model", "model": model}
                emitted = False
                started = loop.time()
                gen = self._stream_once(model, contents, cfg)
                try:
                    # Overloaded models can take a long time even to return their 503, so bound the wait
                    # for the first chunk and fail over instead of leaving the user staring at a spinner.
                    try:
                        first = await asyncio.wait_for(gen.__anext__(), timeout=config.LLM_FIRST_CHUNK_TIMEOUT_S)
                    except StopAsyncIteration:
                        return
                    emitted = True
                    yield first
                    async for ev in gen:
                        yield ev
                    self._cooldown_until.pop(model, None)
                    return
                except Exception as e:
                    if emitted or not self._failover_ok(e):
                        raise
                    last_err = e
                    code = getattr(e, "code", None)
                    failed_fast = loop.time() - started < 3.0
                    retry_same = attempt + 1 < attempts and code in (500, 502, 503, 504) and failed_fast
                    nxt = model if retry_same else (candidates[i + 1] if i + 1 < len(candidates) else None)
                    yield {"type": "retry", "model": model, "reason": _short_error(e), "next_model": nxt}
                    if retry_same:
                        await asyncio.sleep(1.0)
                        continue
                    self._cooldown_until[model] = loop.time() + self.COOLDOWN_S.get(code, self.DEFAULT_COOLDOWN_S)
                    break
                finally:
                    await gen.aclose()
        assert last_err is not None
        raise last_err

    async def _stream_once(self, model: str, contents: list[Any], cfg: Any) -> AsyncIterator[dict]:
        t = self.types
        parts: list[Any] = []
        usage = None
        n_calls = 0
        async for chunk in await self.client.aio.models.generate_content_stream(model=model, contents=contents, config=cfg):
            if chunk.usage_metadata:
                usage = chunk.usage_metadata
            cand = chunk.candidates[0] if chunk.candidates else None
            if not cand or not cand.content or not cand.content.parts:
                continue
            for part in cand.content.parts:
                parts.append(part)
                if part.function_call:
                    n_calls += 1
                    fc = part.function_call
                    yield {
                        "type": "function_call",
                        "id": fc.id or f"call_{n_calls}",
                        "name": fc.name,
                        "args": dict(fc.args or {}),
                    }
                elif part.text and not part.thought:
                    yield {"type": "text", "text": part.text}
        yield {"type": "raw", "content": t.Content(role="model", parts=parts)}
        if usage:
            yield {
                "type": "usage",
                "input_tokens": usage.prompt_token_count or 0,
                "output_tokens": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
                "estimated": False,
                "model": model,
            }


# --------------------------------------------------------------------------- Mock

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PIN = re.compile(r"(?<![\d$.])(\d{4})(?![\d%])")
_HUMAN = re.compile(r"\bhuman\b|\bperson\b|real agent|representative|escalat|complain|ticket|speak (to|with)|talk (to|with)|account team", re.I)
_ANGRY = re.compile(r"ridiculous|unacceptable|furious|terrible|worst|urgent|asap", re.I)
_GREETING = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b[\s!.?]*$", re.I)
_THANKS = re.compile(r"^\s*(thanks|thank you|thx|cheers)\b", re.I)
_INTENTS: list[tuple[str, re.Pattern[str]]] = [
    ("credit", re.compile(r"credit|downtime|outage|uptime|compensat", re.I)),
    ("seats", re.compile(r"\bseats?\b|licen[cs]es?|more users|add \d+ (users|people)", re.I)),
    ("mfa", re.compile(r"\bmfa\b|2fa|two[- ]factor|authenticator|lost (my )?phone", re.I)),
    ("billing_cycle", re.compile(r"annual|yearly|billing cycle|switch to (monthly|annual)", re.I)),
    ("upgrade", re.compile(r"upgrade|move to enterprise", re.I)),
    ("plan", re.compile(r"my (plan|subscription|account|contract)|which plan|what plan|renewal|my tier", re.I)),
]
_ACTION_FOR = {
    "credit": "issue_service_credit", "seats": "add_seats", "mfa": "reset_mfa",
    "billing_cycle": "change_billing_cycle", "upgrade": "open_upgrade_request",
}


def _intent(text: str) -> str | None:
    return next((name for name, rx in _INTENTS if rx.search(text)), None)


def _sentences(text: str, n: int) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:n])


def _human_date(iso: str | None) -> str:
    if not iso:
        return "unknown"
    d = date.fromisoformat(iso)
    return d.strftime("%B ") + str(d.day)


class MockProvider:
    """Deterministic stand-in for an LLM: rule-based planning over the same tools, grounded answers.

    It drives the same agent loop, tool chain, streaming and tracing as Gemini, so the whole app runs
    without an API key. It is intentionally simple: it covers the demo flows, not open conversation.
    """

    name = "mock"

    def __init__(self, model: str):
        self.model = model

    async def stream(self, system: str, messages: list[dict], docs: list[dict] | None = None,
                     state: dict | None = None) -> AsyncIterator[dict]:
        await asyncio.sleep(random.uniform(0.25, 0.55))  # time-to-first-token
        state = state or {}
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        text = messages[last_user]["text"]
        prior_user = [m["text"] for m in messages[:last_user] if m["role"] == "user"]
        results: dict[str, dict] = {}
        for m in messages[last_user + 1 :]:
            if m["role"] == "tool":
                for r in m["results"]:
                    results[r["name"]] = r["response"]

        call = self._plan(text, prior_user, results, state)
        if call:
            name, args = call
            yield {"type": "function_call", "id": f"call_{len(results) + 1}", "name": name, "args": args}
            out_text = json.dumps({"name": name, "args": args})
        else:
            out_text = self._answer(text, prior_user, results, state, docs or [], voice="VOICE MODE" in system)
            for word in re.findall(r"\S+\s*", out_text):
                yield {"type": "text", "text": word}
                await asyncio.sleep(random.uniform(0.012, 0.035))

        prompt_chars = len(system) + sum(len(json.dumps(m, default=str)) for m in messages)
        yield {"type": "usage", "input_tokens": estimate_tokens("x" * prompt_chars), "output_tokens": estimate_tokens(out_text), "estimated": True}

    def _current_intent(self, text: str, prior_user: list[str]) -> str | None:
        # a message that only carries credentials continues the previous request
        if _intent(text):
            return _intent(text)
        if _EMAIL.search(text) and prior_user:
            return _intent(prior_user[-1])
        return None

    def _plan(self, text: str, prior_user: list[str], results: dict, state: dict) -> tuple[str, dict] | None:
        if "create_ticket" in results:
            return None
        if _HUMAN.search(text) or _ANGRY.search(text):
            return ("create_ticket", {"subject": "Customer asked for a specialist", "description": text,
                                      "priority": "high" if _ANGRY.search(text) else "normal"})
        intent = self._current_intent(text, prior_user)
        if not state.get("verified"):
            email, pin = _EMAIL.search(text), _PIN.search(_EMAIL.sub(" ", text))
            if email and pin and "verify_identity" not in results:
                return ("verify_identity", {"email": email.group(0), "pin": pin.group(1)})
            return None
        if intent is None:
            return None
        checked = state.get("checked", [])
        if "subscription" not in checked and "get_subscription" not in results:
            return ("get_subscription", {})
        contract = results.get("check_contract_status")
        if "contract" not in checked and contract is None:
            return ("check_contract_status", {})
        if contract and contract.get("degraded"):
            return None
        request = text if _intent(text) else (prior_user[-1] if prior_user else text)  # the ask, not the credentials
        request = _PIN.sub(" ", _EMAIL.sub(" ", request)).strip()
        if intent != "plan" and "get_tier_docs" not in results:
            return ("get_tier_docs", {"topic": request})
        action = _ACTION_FOR.get(intent)
        if action and "execute_action" not in results:
            args: dict[str, Any] = {"action": action, "reason": request[:200]}
            if action == "add_seats":
                n = re.search(r"\b(\d{1,3})\b", request)
                args["seats"] = int(n.group(1)) if n else 5
            if action == "change_billing_cycle":
                args["billing_cycle"] = "monthly" if re.search(r"monthly", text, re.I) else "annual"
            return ("execute_action", args)
        return None

    def _answer(self, text: str, prior_user: list[str], results: dict, state: dict, docs: list[dict], voice: bool) -> str:
        if t := results.get("create_ticket"):
            if t.get("blocked"):
                return "Would you like me to connect you with a human support specialist?"
            return (f"I've escalated this to a specialist. Your ticket is {t['ticket_id']} ({t['priority']} priority); "
                    f"expect a first response within {t['first_response_hours']} hours.")
        v = results.get("verify_identity")
        if v is not None and not v.get("verified"):
            if v.get("reason") == "locked":
                return "Verification is locked for 30 minutes after too many failed attempts. Please try again later."
            return "Those details don't match our records. Please check the email and PIN and try again." + (
                f" You have {v['attempts_left']} attempts left." if v.get("attempts_left") else "")
        intent = self._current_intent(text, prior_user)
        if not state.get("verified"):
            if intent:
                return "I can help with that. First I need to verify you: what's your account email and the 4-digit support PIN from Settings, Security?"
        contract = results.get("check_contract_status")
        if contract and contract.get("degraded"):
            return ("I couldn't reach our contract system just now, so I can't confirm your contract or make account changes. "
                    "Please try again shortly, or I can connect you with a specialist.")
        act = results.get("execute_action")
        if act:
            if act.get("status") == "denied":
                return f"I can't do that: {act['reason']}"
            if act.get("status") == "completed":
                a = act["action"]
                msg = {
                    "issue_service_credit": f"Done: I've applied a ${act.get('amount_usd', 0):.2f} service credit to your next invoice.",
                    "add_seats": f"Done: I've added {act.get('seats_added')} seats, so you now have {act.get('new_total_seats')}.",
                    "reset_mfa": "Done: I've reset two-factor authentication. Sign in and enrol a new authenticator.",
                    "change_billing_cycle": f"Done: your billing cycle is now {act.get('billing_cycle')}, effective {act.get('effective')}.",
                    "open_upgrade_request": f"Done: I've opened an upgrade request. {act.get('next_step', '')}",
                }[a]
                return msg + f" Confirmation {act['confirmation']}."
            return f"That didn't go through: {act.get('error', 'unknown error')}"
        sub = results.get("get_subscription")
        if intent == "plan" and sub:
            c = contract or {}
            return (f"You're on the {sub['tier'].title()} plan with {sub['seats']} seats ({sub['seats_used']} in use), billed "
                    f"{sub['billing_cycle'] or 'n/a'}, renewing {_human_date(sub['renewal_date'])}. Contract status: {c.get('status', 'unknown')}.")
        if v is not None and v.get("verified"):
            return f"Thanks, {v['name']}, you're verified. How can I help with the {v['company']} workspace?"
        tier_docs = results.get("get_tier_docs")
        pool = (tier_docs or {}).get("docs") or docs
        if _GREETING.match(text):
            return "Hi! I'm the Nimbus support assistant. I can answer plan and policy questions, and once you're verified I can check your subscription and make account changes. How can I help?"
        if _THANKS.match(text):
            return "You're welcome! Anything else I can help with?"
        if pool:
            return _sentences(pool[0]["text"], 2 if voice else 3)
        return "I don't have information about that in our documentation, and I don't want to guess. I can connect you with a specialist if you'd like."


def make_provider() -> GeminiProvider | MockProvider:
    if config.LLM_PROVIDER == "gemini":
        if not config.GEMINI_API_KEY:
            raise RuntimeError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set")
        return GeminiProvider(config.GEMINI_API_KEY, config.MODEL, config.FALLBACK_MODELS)
    return MockProvider(config.MODEL)
