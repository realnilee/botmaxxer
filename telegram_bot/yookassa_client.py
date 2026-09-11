"""Minimal async client for ЮKassa's own REST API (api.yookassa.ru/v3) --
direct integration, NOT Telegram's built-in Payments API (send_invoice/
pre_checkout_query/successful_payment; see telegram_bot/config.py's
YOOKASSA_SHOP_ID docstring for why the bot switched to this).

Only the two operations this bot needs: create a payment with a redirect
confirmation (the buyer pays on ЮKassa's own hosted page, returns to the
bot afterward) and poll a payment's status. No webhook receiver -- this bot
only does Telegram long polling, it has no HTTP server to receive ЮKassa's
webhook callbacks, so confirmation is done by polling GET /payments/{id}
instead (see telegram_bot/handlers.py's _poll_payment_and_deliver).
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

API_BASE = "https://api.yookassa.ru/v3"


class YooKassaError(Exception):
    """Raised for a non-2xx response from the ЮKassa API -- carries the
    raw response body (if any) so callers can log/surface ЮKassa's own
    error description instead of a generic HTTP status."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"ЮKassa API error {status}: {body}")


@dataclass(frozen=True)
class PaymentResult:
    payment_id: str
    status: str  # "pending" | "waiting_for_capture" | "succeeded" | "canceled"
    confirmation_url: Optional[str]  # only set on creation (status="pending")


def _auth(shop_id: str, secret_key: str) -> aiohttp.BasicAuth:
    return aiohttp.BasicAuth(login=shop_id, password=secret_key)


async def create_payment(
    *, shop_id: str, secret_key: str, amount_rub: int, description: str, return_url: str,
) -> PaymentResult:
    """Creates a payment with confirmation.type="redirect" -- the buyer is
    sent to confirmation_url (ЮKassa's own hosted checkout page) to enter
    card details; ЮKassa redirects back to return_url afterward (a Telegram
    deep link, see handlers.py's _send_shop_screen/cb_buy_full_report).

    capture=True (auto-capture): a successful card charge moves straight to
    status="succeeded" -- this is a single fixed-price digital good, there
    is no "confirm shipment then capture" workflow to justify two-phase
    capture.

    Idempotence-Key is a fresh UUID per call (Bot API docs: v4 UUID
    recommended) -- this bot never intentionally retries an identical
    create_payment with the same key, so idempotency here is purely a
    safety net against an accidental double-tap of Buy being read as two
    unrelated payments by mistake, not a feature this code manages
    end-to-end (a genuine network-level retry would need to reuse the key,
    which this function doesn't support -- not needed for a single
    interactive create_payment call triggered by one button tap)."""
    payload = {
        "amount": {"value": f"{amount_rub}.00", "currency": "RUB"},
        "capture": True,
        "confirmation": {"type": "redirect", "return_url": return_url},
        "description": description,
    }
    headers = {"Idempotence-Key": str(uuid.uuid4())}
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{API_BASE}/payments", json=payload, headers=headers, auth=_auth(shop_id, secret_key),
        ) as response:
            body_text = await response.text()
            if response.status >= 400:
                raise YooKassaError(response.status, body_text)
            data = await response.json()
    confirmation = data.get("confirmation") or {}
    return PaymentResult(
        payment_id=data["id"], status=data["status"], confirmation_url=confirmation.get("confirmation_url"),
    )


async def get_payment_status(*, shop_id: str, secret_key: str, payment_id: str) -> str:
    """Returns the raw ЮKassa status string ("pending" |
    "waiting_for_capture" | "succeeded" | "canceled") -- callers compare
    against the exact values, no normalization here since this is a thin
    wrapper, not a business-logic layer."""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{API_BASE}/payments/{payment_id}", auth=_auth(shop_id, secret_key)) as response:
            body_text = await response.text()
            if response.status >= 400:
                raise YooKassaError(response.status, body_text)
            data = await response.json()
    return data["status"]
