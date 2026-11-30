"""Mock support back-office: identity, subscriptions, contracts, tier docs and account actions.

The tool chain is gated by a small state machine kept on the session (shared by chat and voice):

    UNVERIFIED --verify_identity--> VERIFIED --get_subscription + check_contract_status--> PROFILED
    PROFILED --execute_action (policy-checked)--> action done

Account tools never take a customer id from the model: they act on the customer verified in this
session, so a prompt can't make the agent read or change someone else's account.

Resilience: every tool call runs with a timeout and retries transient failures with backoff. Failures
can be injected (TOOL_FAILURE_RATE, or `chaos` per request), and one demo customer's contract service
is permanently down to show graceful degradation.
"""

from __future__ import annotations

import asyncio
import random
import re
import time
from datetime import date, timedelta
from typing import Any, AsyncIterator

from . import config

_today = date.today()


# --------------------------------------------------------------------------- demo data

CUSTOMERS: dict[str, dict[str, Any]] = {
    "C-1001": {
        "name": "Priya Shah", "email": "priya@acme-robotics.com", "pin": "4821", "company": "Acme Robotics",
        "tier": "pro", "seats": 25, "seats_used": 23, "price_per_seat": 12.0, "billing_cycle": "monthly",
        "renewal": _today + timedelta(days=15), "last_month_uptime_pct": 99.6, "sso": False,
        "contract": {"status": "active", "payment_status": "current", "start": date(2025, 12, 15), "end": None},
    },
    "C-1002": {
        "name": "Marcus Lee", "email": "marcus@leedesign.studio", "pin": "1357", "company": "Lee Design Studio",
        "tier": "starter", "seats": 5, "seats_used": 4, "price_per_seat": 0.0, "billing_cycle": None,
        "renewal": None, "last_month_uptime_pct": 99.6, "sso": False,
        "contract": {"status": "none", "payment_status": "n/a", "start": None, "end": None},
    },
    "C-1003": {
        "name": "Dana Ortiz", "email": "dana@globex.com", "pin": "2468", "company": "Globex",
        "tier": "enterprise", "seats": 400, "seats_used": 388, "price_per_seat": 22.0, "billing_cycle": "annual",
        "renewal": date(2027, 6, 30), "last_month_uptime_pct": 99.97, "sso": True,
        "contract": {"status": "active", "payment_status": "current", "start": date(2025, 7, 1), "end": date(2027, 6, 30),
                     "csm": "Jordan Blake"},
    },
    "C-1004": {
        "name": "Tom Becker", "email": "tom@initech.io", "pin": "9090", "company": "Initech",
        "tier": "pro", "seats": 12, "seats_used": 12, "price_per_seat": 12.0, "billing_cycle": "monthly",
        "renewal": _today + timedelta(days=24), "last_month_uptime_pct": 99.6, "sso": False,
        "contract": {"status": "past_due", "payment_status": "failed", "start": date(2024, 3, 2), "end": None,
                     "failed_on": _today - timedelta(days=6), "amount_due_usd": 144.0},
    },
    "C-1005": {
        "name": "Ava Chen", "email": "ava@umbrella.health", "pin": "5555", "company": "Umbrella Health",
        "tier": "enterprise", "seats": 150, "seats_used": 141, "price_per_seat": 22.0, "billing_cycle": "annual",
        "renewal": date(2027, 1, 31), "last_month_uptime_pct": 99.9, "sso": True,
        "contract": {"status": "active", "payment_status": "current", "start": date(2026, 2, 1), "end": date(2027, 1, 31)},
        "contract_service_down": True,  # simulated permanent outage of the contract system for this account
    },
}

ACTIONS = ["issue_service_credit", "add_seats", "reset_mfa", "change_billing_cycle", "open_upgrade_request"]
TICKETS: dict[str, dict[str, Any]] = {}
ACTION_LOG: list[dict[str, Any]] = []


class ToolError(Exception):
    """Permanent failure: reported to the model, not retried."""


class TransientToolError(Exception):
    """Upstream hiccup: retried with backoff."""


def _iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


def _new_identity() -> dict[str, Any]:
    return {
        "verified": False, "customer_id": None, "name": None, "company": None, "tier": None,
        "contract_status": None, "checked": [], "failed_attempts": 0, "locked_until": 0.0,
    }


def public_state(identity: dict[str, Any]) -> dict[str, Any]:
    return {k: identity[k] for k in ("verified", "customer_id", "name", "company", "tier", "contract_status", "checked")}


def _customer(identity: dict[str, Any]) -> dict[str, Any]:
    if not identity["verified"]:
        raise ToolError("identity_not_verified: ask the customer for their account email and 4-digit support PIN, then call verify_identity")
    return CUSTOMERS[identity["customer_id"]]


# --------------------------------------------------------------------------- tools


async def verify_identity(identity: dict[str, Any], email: str, pin: str) -> dict[str, Any]:
    if identity["locked_until"] > time.time():
        return {"verified": False, "reason": "locked", "message": "Too many failed attempts. Verification is locked for 30 minutes."}
    email_n = re.sub(r"\s+", "", str(email)).lower().replace("(at)", "@").replace("[at]", "@")
    pin_n = re.sub(r"\D", "", str(pin))
    for cid, c in CUSTOMERS.items():
        if c["email"] == email_n and c["pin"] == pin_n:
            identity.update(
                verified=True, customer_id=cid, name=c["name"], company=c["company"], tier=c["tier"],
                contract_status=None, checked=[], failed_attempts=0,
            )
            return {"verified": True, "customer_id": cid, "name": c["name"], "company": c["company"]}
    identity["failed_attempts"] += 1
    left = 3 - identity["failed_attempts"]
    if left <= 0:
        identity["locked_until"] = time.time() + 30 * 60
        return {"verified": False, "reason": "locked", "message": "Verification failed 3 times and is now locked for 30 minutes."}
    return {"verified": False, "reason": "no_match", "attempts_left": left,
            "message": "Email and PIN don't match an account. Never reveal which of the two was wrong."}


async def get_subscription(identity: dict[str, Any]) -> dict[str, Any]:
    c = _customer(identity)
    identity["tier"] = c["tier"]
    if "subscription" not in identity["checked"]:
        identity["checked"].append("subscription")
    monthly_fee = round(c["seats"] * c["price_per_seat"], 2)
    return {
        "tier": c["tier"], "seats": c["seats"], "seats_used": c["seats_used"], "billing_cycle": c["billing_cycle"],
        "price_per_seat_usd": c["price_per_seat"], "monthly_fee_usd": monthly_fee, "renewal_date": _iso(c["renewal"]),
        "sso_enforced": c["sso"], "last_month_uptime_pct": c["last_month_uptime_pct"],
    }


async def check_contract_status(identity: dict[str, Any]) -> dict[str, Any]:
    c = _customer(identity)
    if c.get("contract_service_down"):
        raise TransientToolError("contract service unavailable (HTTP 503)")
    k = c["contract"]
    identity["contract_status"] = k["status"]
    if "contract" not in identity["checked"]:
        identity["checked"].append("contract")
    out = {"status": k["status"], "payment_status": k["payment_status"], "start_date": _iso(k["start"]), "end_date": _iso(k["end"])}
    if k.get("failed_on"):
        out.update(payment_failed_on=_iso(k["failed_on"]), amount_due_usd=k["amount_due_usd"])
    if k.get("csm"):
        out["customer_success_manager"] = k["csm"]
    return out


async def get_tier_docs(identity: dict[str, Any], topic: str) -> dict[str, Any]:
    c = _customer(identity)
    from .agent import kb  # late import: kb is built at agent import time

    r = await kb.search(topic, tier=c["tier"], k=3)
    used = [d for d in r["docs"] if d["used"]]
    return {
        "tier": c["tier"], "method": r["method"], "confidence": r["confidence"], "confidence_label": r["confidence_label"],
        "docs": [{"title": d["title"], "text": d["text"], "score": d["score"]} for d in used],
        **({"note": "No sufficiently relevant policy found for this tier; do not guess."} if not used else {}),
    }


def _deny(reason: str, policy: str) -> dict[str, Any]:
    return {"status": "denied", "reason": reason, "policy": policy}


async def execute_action(identity: dict[str, Any], action: str, reason: str = "", amount_usd: float | None = None,
                         seats: int | None = None, billing_cycle: str | None = None) -> dict[str, Any]:
    c = _customer(identity)
    if action not in ACTIONS:
        raise ToolError(f"unknown action {action!r}; valid actions: {', '.join(ACTIONS)}")
    missing = [s for s in ("subscription", "contract") if s not in identity["checked"]]
    if missing:
        raise ToolError(f"precondition_failed: call {' and '.join('get_subscription' if m == 'subscription' else 'check_contract_status' for m in missing)} first")
    tier, status = c["tier"], c["contract"]["status"]
    good_standing = status == "active" and c["contract"]["payment_status"] == "current"

    if action == "issue_service_credit":
        if tier == "starter":
            return _deny("Starter has no uptime commitment, so no service credits.", "SLA > Uptime commitments")
        if not good_standing:
            return _deny(f"Account is {status}; credits require an active, paid-up subscription.", "SLA > Service credit policy")
        monthly = c["seats"] * c["price_per_seat"]
        target = 99.9 if tier == "pro" else 99.95
        shortfall_steps = int(round((target - c["last_month_uptime_pct"]) * 10, 6))
        if shortfall_steps <= 0:
            return _deny(f"Last month's uptime ({c['last_month_uptime_pct']}%) met the {target}% commitment.", "SLA > Service credit policy")
        cap = 0.30 if tier == "pro" else 0.50
        eligible = round(min(shortfall_steps * 0.10, cap) * monthly, 2)
        amount = eligible if amount_usd is None else float(amount_usd)
        if amount > eligible:
            return _deny(f"Requested ${amount:.2f} exceeds the policy amount of ${eligible:.2f}.", "SLA > Service credit policy")
        if amount > 500:
            return _deny("Credits above $500 need account team approval; open a ticket.", "SLA > Service credit policy")
        detail = {"amount_usd": amount, "applied_to": "next invoice", "eligible_usd": eligible}
    elif action == "add_seats":
        n = int(seats or 0)
        if tier == "starter":
            return _deny("Starter is limited to 5 users; upgrade to Pro to add seats.", "Seats > Seat limits")
        if not good_standing:
            return _deny(f"Seats can't be added while the account is {status}.", "Seats > Adding seats")
        if not 1 <= n <= 50:
            return _deny("Support can add 1 to 50 seats per request; larger increases go through the account team.", "Seats > Adding seats")
        c["seats"] += n
        detail = {"seats_added": n, "new_total_seats": c["seats"], "prorated": tier == "pro"}
    elif action == "reset_mfa":
        if tier == "enterprise" and c["sso"]:
            return _deny("MFA is managed by the customer's identity provider (SSO); support can't reset it.", "Account security > MFA reset")
        detail = {"mfa_reset_for": c["email"], "next_step": "User signs in and enrols a new authenticator."}
    elif action == "change_billing_cycle":
        if tier != "pro":
            return _deny("Only Pro has a choice of billing cycle.", "Plans and billing > Billing cycles")
        if not good_standing:
            return _deny(f"Plan changes are blocked while the account is {status}.", "Plans and billing > Failed payments")
        if billing_cycle not in ("monthly", "annual") or billing_cycle == c["billing_cycle"]:
            return _deny(f"Billing cycle is already {c['billing_cycle']} or the requested cycle is invalid.", "Plans and billing > Billing cycles")
        c["billing_cycle"] = billing_cycle
        detail = {"billing_cycle": billing_cycle,
                  "effective": "immediately, prorated" if billing_cycle == "annual" else "at next renewal"}
    else:  # open_upgrade_request
        if tier == "enterprise":
            return _deny("Already on Enterprise.", "Plans")
        detail = {"from_tier": tier, "to_tier": "pro" if tier == "starter" else "enterprise",
                  "next_step": "Self-serve from Settings, Billing." if tier == "starter" else "An account executive will contact the owner within 1 business day."}

    conf = f"ACT-{random.randint(100000, 999999)}"
    ACTION_LOG.append({"confirmation": conf, "customer_id": identity["customer_id"], "action": action, "reason": reason, **detail})
    return {"status": "completed", "action": action, "confirmation": conf, **detail}


async def create_ticket(identity: dict[str, Any], subject: str, description: str, priority: str = "normal") -> dict[str, Any]:
    priority = priority if priority in {"low", "normal", "high"} else "normal"
    tid = f"TCK-{random.randint(10000, 99999)}"
    TICKETS[tid] = {"subject": subject, "description": description, "priority": priority, "customer_id": identity.get("customer_id")}
    tier = identity.get("tier")
    sla = {"enterprise": 1, "pro": 8}.get(tier or "", 24) if priority != "high" else 1 if tier == "enterprise" else 4
    return {"ticket_id": tid, "priority": priority, "first_response_hours": sla}


# --------------------------------------------------------------------------- escalation guardrail
# create_ticket pages a human, and small models read vague replies as consent. It only runs when the
# customer's latest message asks for a human, accepts an offer to escalate, or is clearly angry.
_ASKS_FOR_HUMAN = re.compile(
    r"\b(human|person|real (agent|person)|representative|specialist|someone|somebody|agent|manager|supervisor|"
    r"escalat\w*|ticket|complain\w*|speak (to|with)|talk (to|with)|call me|contact me|account (team|manager))\b",
    re.I,
)
_AFFIRMATIVE = re.compile(
    r"^\s*(yes|yeah|yep|yup|sure|ok(ay)?|please( do)?|go ahead|do it|that would be (great|good)|i would|i'd like that)\b", re.I
)
_ANGRY = re.compile(r"\b(ridiculous|unacceptable|furious|terrible|worst|disgusting|outrageous|scam|lawyer|chargeback)\b", re.I)
_OFFERED = re.compile(r"\b(specialist|human|ticket|someone|person|team|escalat\w*)\b", re.I)


def ticket_allowed(user_message: str, previous_answer: str) -> tuple[bool, str]:
    if _ASKS_FOR_HUMAN.search(user_message):
        return True, "customer asked for a human"
    if _ANGRY.search(user_message):
        return True, "customer is clearly upset"
    if _AFFIRMATIVE.search(user_message) and _OFFERED.search(previous_answer or ""):
        return True, "customer accepted the offer to escalate"
    return False, "customer has not clearly asked for a human"


# --------------------------------------------------------------------------- specs + runner

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "verify_identity",
        "description": "Verify the workspace admin with their account email and 4-digit support PIN. Required before any account tool.",
        "parameters": {"type": "object", "properties": {"email": {"type": "string"}, "pin": {"type": "string"}}, "required": ["email", "pin"]},
    },
    {
        "name": "get_subscription",
        "description": "Get the verified customer's plan tier, seats, billing cycle, monthly fee, renewal date, SSO status and last month's uptime.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "check_contract_status",
        "description": "Get the verified customer's contract status (active / past_due / expired / none), payment status and dates.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_tier_docs",
        "description": "Search the help docs and guides for the verified customer's plan tier (tier-specific answers, limits, how-tos).",
        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
    },
    {
        "name": "execute_action",
        "description": "Perform an account action for the verified customer. Requires get_subscription and check_contract_status first. Policy-checked; may return status 'denied' with the reason.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ACTIONS},
                "reason": {"type": "string"},
                "amount_usd": {"type": "number", "description": "issue_service_credit only; omit to use the policy amount"},
                "seats": {"type": "integer", "description": "add_seats only"},
                "billing_cycle": {"type": "string", "enum": ["monthly", "annual"], "description": "change_billing_cycle only"},
            },
            "required": ["action", "reason"],
        },
    },
    {
        "name": "create_ticket",
        "description": "Escalate to a human specialist. Use when the customer asks for a human, an action needs approval, or a system is down.",
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"}, "description": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            },
            "required": ["subject", "description"],
        },
    },
]

_IMPLS = {
    "verify_identity": verify_identity, "get_subscription": get_subscription, "check_contract_status": check_contract_status,
    "get_tier_docs": get_tier_docs, "execute_action": execute_action, "create_ticket": create_ticket,
}
_SIM_LATENCY = {"get_tier_docs": (0.05, 0.15)}


async def run_tool(name: str, args: dict[str, Any], identity: dict[str, Any], chaos: bool = False) -> AsyncIterator[dict[str, Any]]:
    """Run a tool with timeout + retries. Yields {"type": "retry", ...} events, then {"type": "result", ok, result, attempts}."""
    fn = _IMPLS.get(name)
    if fn is None:
        yield {"type": "result", "ok": False, "attempts": 0, "result": {"error": f"unknown tool {name!r}"}}
        return
    attempts = config.TOOL_MAX_ATTEMPTS
    for attempt in range(1, attempts + 1):
        try:
            lo, hi = _SIM_LATENCY.get(name, (0.15, 0.4))
            await asyncio.sleep(random.uniform(lo, hi))  # simulated network latency
            if (chaos and attempt == 1) or random.random() < config.TOOL_FAILURE_RATE:
                raise TransientToolError("simulated upstream timeout")
            result = await asyncio.wait_for(fn(identity, **args), timeout=config.TOOL_TIMEOUT_S)
            yield {"type": "result", "ok": True, "attempts": attempt, "result": result}
            return
        except (TransientToolError, asyncio.TimeoutError) as e:
            err = str(e) or "timeout"
            if attempt < attempts:
                delay = 0.4 * 2 ** (attempt - 1)
                yield {"type": "retry", "attempt": attempt, "max_attempts": attempts, "error": err, "retry_in_ms": round(delay * 1000)}
                await asyncio.sleep(delay)
                continue
            yield {"type": "result", "ok": False, "attempts": attempt,
                   "result": {"error": "service_unavailable", "detail": err, "degraded": True,
                              "instruction": "Tell the customer this system is temporarily unavailable; do not guess its data. Offer to escalate."}}
            return
        except ToolError as e:
            yield {"type": "result", "ok": False, "attempts": attempt, "result": {"error": str(e)}}
            return
        except TypeError as e:  # bad arguments from the model
            yield {"type": "result", "ok": False, "attempts": attempt, "result": {"error": f"invalid arguments: {e}"}}
            return
