"""LLM providers behind one streaming interface.

`provider.stream(system, messages)` yields dict events:
  {"type": "text", "text": str}
  {"type": "function_call", "id": str, "name": str, "args": dict}
  {"type": "usage", "input_tokens": int, "output_tokens": int, "estimated": bool}
  {"type": "raw", "content": Any}      # provider-native model turn, replayed on the next round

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
from .tools import TOOL_SPECS, normalize_order_id


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


# --------------------------------------------------------------------------- Gemini


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        from google import genai
        from google.genai import types

        self.types = types
        self.model = model
        self.client = genai.Client(api_key=api_key)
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

    async def stream(self, system: str, messages: list[dict], docs: list[dict] | None = None) -> AsyncIterator[dict]:
        # docs are already rendered into `system`
        t = self.types
        cfg = t.GenerateContentConfig(
            system_instruction=system,
            tools=[self.tool],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.3,
        )
        parts: list[Any] = []
        usage = None
        n_calls = 0
        async for chunk in await self.client.aio.models.generate_content_stream(
            model=self.model, contents=self._contents(messages), config=cfg
        ):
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
            }


# --------------------------------------------------------------------------- Mock

_STRICT_ORDER_RE = re.compile(r"\bORD[-\s]?(\d{4})\b|\border\s*(?:number|no\.?|#)?\s*#?(\d{4})\b|#(\d{4})\b", re.I)
_REFUND = re.compile(r"refund|return|money back|send (it )?back|cancel", re.I)
_HUMAN = re.compile(r"\bhuman\b|\bperson\b|real agent|representative|escalat|complain|ticket|speak (to|with)|talk (to|with)", re.I)
_STATUS = re.compile(r"where|status|track|shipped|arriv|deliver|order", re.I)
_ANGRY = re.compile(r"angry|furious|ridiculous|unacceptable|terrible|worst|urgent|asap", re.I)
_GREETING = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b[\s!.?]*$", re.I)
_THANKS = re.compile(r"^\s*(thanks|thank you|thx|cheers)\b", re.I)


def find_order_id(text: str) -> str | None:
    m = _STRICT_ORDER_RE.search(text)
    if not m:
        return None
    return normalize_order_id(next(g for g in m.groups() if g))


def _human_date(iso: str | None) -> str:
    if not iso:
        return "unknown"
    d = date.fromisoformat(iso)
    return d.strftime("%A, %B ") + str(d.day)


def _sentences(text: str, n: int) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])


class MockProvider:
    """Deterministic stand-in for an LLM: rule-based tool planning + grounded answers from retrieved docs.

    It exercises the same agent loop, streaming, tool chain and tracing as the real provider, so the
    whole app runs without an API key.
    """

    name = "mock"

    def __init__(self, model: str):
        self.model = model

    async def stream(self, system: str, messages: list[dict], docs: list[dict] | None = None) -> AsyncIterator[dict]:
        await asyncio.sleep(random.uniform(0.25, 0.55))  # time-to-first-token
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        user_text = messages[last_user]["text"]
        this_turn = messages[last_user + 1 :]
        results: dict[str, dict] = {}
        for m in this_turn:
            if m["role"] == "tool":
                for r in m["results"]:
                    results[r["name"]] = r["response"]

        call = self._plan(user_text, messages[:last_user], results)
        if call:
            name, args = call
            yield {"type": "function_call", "id": f"call_{len(results) + 1}", "name": name, "args": args}
            out_text = json.dumps({"name": name, "args": args})
        else:
            out_text = self._answer(user_text, messages[:last_user], results, docs or [], voice="VOICE MODE" in system)
            for word in re.findall(r"\S+\s*", out_text):
                yield {"type": "text", "text": word}
                await asyncio.sleep(random.uniform(0.012, 0.035))

        prompt_chars = len(system) + sum(len(json.dumps(m, default=str)) for m in messages)
        yield {"type": "usage", "input_tokens": estimate_tokens("x" * prompt_chars), "output_tokens": estimate_tokens(out_text), "estimated": True}

    # ---- planning
    def _order_id(self, user_text: str, history: list[dict]) -> str | None:
        oid = find_order_id(user_text)
        if oid:
            return oid
        for m in reversed(history):
            oid = find_order_id(m.get("text") or "")
            if oid:
                return oid
        return None

    def _plan(self, text: str, history: list[dict], results: dict) -> tuple[str, dict] | None:
        if _HUMAN.search(text) and "create_ticket" not in results:
            oid = self._order_id(text, history)
            return (
                "create_ticket",
                {
                    "subject": f"Customer requested a specialist{f' about {oid}' if oid else ''}",
                    "description": text,
                    "priority": "high" if _ANGRY.search(text) else "normal",
                },
            )
        if "create_ticket" in results:
            return None
        explicit = find_order_id(text)
        oid = self._order_id(text, history)
        wants_refund = bool(_REFUND.search(text))
        if oid and (explicit or wants_refund or _STATUS.search(text)) and "lookup_order" not in results:
            return ("lookup_order", {"order_id": oid})
        if (
            oid
            and wants_refund
            and results.get("lookup_order", {}).get("found")
            and "check_refund_eligibility" not in results
        ):
            return ("check_refund_eligibility", {"order_id": oid})
        return None

    # ---- answering
    def _answer(self, text: str, history: list[dict], results: dict, docs: list[dict], voice: bool) -> str:
        if t := results.get("create_ticket"):
            return (
                f"I've escalated this to a support specialist. Your ticket number is {t['ticket_id']} "
                f"({t['priority']} priority), and you'll get an email reply within {t['first_response_sla_hours']} hours."
            )
        out: list[str] = []
        order = results.get("lookup_order")
        refund = results.get("check_refund_eligibility")
        if order is not None and (refund is None or not order.get("found")):
            if not order.get("found"):
                return (
                    f"I couldn't find an order with the ID {order['order_id']}. Could you double-check it? "
                    "Order numbers look like ORD-1234 and are in your confirmation email."
                )
            items = " and ".join(order["items"])
            status = order["status"]
            if status == "shipped":
                out.append(
                    f"Your order {order['order_id']} ({items}) has shipped with {order['carrier']}"
                    f" and should arrive by {_human_date(order['estimated_delivery'])}."
                )
                if not voice:
                    out.append(f"The tracking number is {order['tracking_number']}.")
            elif status == "delivered":
                out.append(f"Your order {order['order_id']} ({items}) was delivered on {_human_date(order['delivered_on'])}.")
            else:
                out.append(
                    f"Your order {order['order_id']} ({items}) is still being prepared at our warehouse and should arrive by "
                    f"{_human_date(order['estimated_delivery'])}."
                )
        if refund is not None:
            if refund.get("eligible") and refund.get("action") == "cancel":
                out.append("Good news: it hasn't shipped yet, so I can cancel it for a full refund. Would you like me to go ahead?")
            elif refund.get("eligible"):
                out.append(
                    f"It's eligible for a full refund of ${refund['refund_amount_usd']:.2f} if you start the return by "
                    f"{_human_date(refund['return_by'])}. Start it from the Orders page and we'll email a prepaid label; "
                    "the refund lands 5 to 7 business days after we receive it."
                )
            else:
                out.append(f"Unfortunately it isn't eligible for a refund: {refund['reason'].rstrip('.')}.")
                if refund.get("alternative"):
                    out.append(refund["alternative"])
        if out:
            return " ".join(out)

        if _GREETING.match(text):
            return "Hi! I'm the Acme Outfitters support assistant. I can track orders, check refunds, and answer questions about shipping, returns, and warranties. How can I help?"
        if _THANKS.match(text):
            return "You're welcome! Is there anything else I can help with?"
        if (_REFUND.search(text) or re.search(r"\b(my|the) order\b", text, re.I)) and not self._order_id(text, history):
            return "I can help with that. What's your order number? It looks like ORD-1234 and is in your confirmation email."

        relevant = [d for d in docs if d["score"] >= 2.0]
        if relevant:
            top = relevant[0]
            answer = _sentences(top["text"], 3)
            if len(relevant) > 1 and relevant[1]["score"] > top["score"] * 0.8 and not voice:
                answer += " " + _sentences(relevant[1]["text"], 1)
            return answer
        return (
            "I'm not certain about that one, and I don't want to guess. "
            "I can connect you with a specialist if you'd like — just say so."
        )


def make_provider() -> GeminiProvider | MockProvider:
    if config.LLM_PROVIDER == "gemini":
        if not config.GEMINI_API_KEY:
            raise RuntimeError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set")
        return GeminiProvider(config.GEMINI_API_KEY, config.MODEL)
    return MockProvider(config.MODEL)
