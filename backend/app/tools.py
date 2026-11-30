"""Tools the agent can call, backed by an in-memory demo order system."""

from __future__ import annotations

import asyncio
import random
import re
from datetime import date, timedelta
from typing import Any

_today = date.today()

ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "items": ["Trailblazer 45L Backpack"],
        "total": 129.00,
        "status": "shipped",
        "placed_on": _today - timedelta(days=3),
        "carrier": "UPS",
        "tracking": "1Z999AA10123456784",
        "eta": _today + timedelta(days=2),
        "delivered_on": None,
    },
    "ORD-1002": {
        "items": ["Summit Down Jacket (M)", "Merino Beanie"],
        "total": 248.50,
        "status": "delivered",
        "placed_on": _today - timedelta(days=14),
        "carrier": "FedEx",
        "tracking": "794698765432",
        "eta": None,
        "delivered_on": _today - timedelta(days=10),
    },
    "ORD-1003": {
        "items": ["Ridge 2P Tent"],
        "total": 349.00,
        "status": "processing",
        "placed_on": _today,
        "carrier": None,
        "tracking": None,
        "eta": _today + timedelta(days=6),
        "delivered_on": None,
    },
    "ORD-1004": {
        "items": ["Alpine Trekking Poles"],
        "total": 89.99,
        "status": "delivered",
        "placed_on": _today - timedelta(days=52),
        "carrier": "USPS",
        "tracking": "9400111899223344556677",
        "eta": None,
        "delivered_on": _today - timedelta(days=45),
    },
}

RETURN_WINDOW_DAYS = 30
TICKETS: dict[str, dict[str, Any]] = {}

ORDER_ID_RE = re.compile(r"\b(?:ord(?:er)?[\s#:-]*)?#?(\d{4})\b", re.I)


def normalize_order_id(value: str) -> str:
    m = ORDER_ID_RE.search(str(value))
    return f"ORD-{m.group(1)}" if m else str(value).strip().upper()


def _iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


def lookup_order(order_id: str) -> dict[str, Any]:
    oid = normalize_order_id(order_id)
    order = ORDERS.get(oid)
    if not order:
        return {"found": False, "order_id": oid, "message": "No order with that ID."}
    return {
        "found": True,
        "order_id": oid,
        "items": order["items"],
        "total_usd": order["total"],
        "status": order["status"],
        "placed_on": _iso(order["placed_on"]),
        "carrier": order["carrier"],
        "tracking_number": order["tracking"],
        "estimated_delivery": _iso(order["eta"]),
        "delivered_on": _iso(order["delivered_on"]),
    }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    oid = normalize_order_id(order_id)
    order = ORDERS.get(oid)
    if not order:
        return {"order_id": oid, "eligible": False, "reason": "Order not found."}
    if order["status"] == "processing":
        return {
            "order_id": oid,
            "eligible": True,
            "action": "cancel",
            "reason": "Order has not shipped yet, so it can be cancelled for a full refund.",
        }
    if order["status"] != "delivered":
        return {
            "order_id": oid,
            "eligible": False,
            "reason": "Order is still in transit. Returns can be started once it is delivered.",
        }
    deadline = order["delivered_on"] + timedelta(days=RETURN_WINDOW_DAYS)
    if _today <= deadline:
        return {
            "order_id": oid,
            "eligible": True,
            "action": "return",
            "return_by": deadline.isoformat(),
            "refund_amount_usd": order["total"],
            "reason": f"Delivered {(_today - order['delivered_on']).days} days ago, within the {RETURN_WINDOW_DAYS}-day window.",
        }
    return {
        "order_id": oid,
        "eligible": False,
        "reason": f"Delivered {(_today - order['delivered_on']).days} days ago, outside the {RETURN_WINDOW_DAYS}-day return window.",
        "alternative": "Items may still be covered by the 1-year warranty.",
    }


def create_ticket(subject: str, description: str, priority: str = "normal") -> dict[str, Any]:
    priority = priority if priority in {"low", "normal", "high"} else "normal"
    ticket_id = f"TCK-{random.randint(10000, 99999)}"
    TICKETS[ticket_id] = {"subject": subject, "description": description, "priority": priority}
    return {
        "ticket_id": ticket_id,
        "priority": priority,
        "first_response_sla_hours": 4 if priority == "high" else 24,
    }


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "lookup_order",
        "description": "Look up an order's status, items, carrier, tracking number and delivery dates.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. ORD-1001"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "check_refund_eligibility",
        "description": "Check whether an order can be returned/refunded or cancelled, and by when.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. ORD-1001"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "create_ticket",
        "description": "Escalate to a human support specialist by creating a support ticket.",
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "description": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            },
            "required": ["subject", "description"],
        },
    },
]

_IMPLS = {
    "lookup_order": lookup_order,
    "check_refund_eligibility": check_refund_eligibility,
    "create_ticket": create_ticket,
}


async def run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    fn = _IMPLS.get(name)
    if fn is None:
        raise ValueError(f"Unknown tool: {name}")
    await asyncio.sleep(random.uniform(0.15, 0.45))  # simulate a downstream API call
    return fn(**args)
