"""Telegram Stars (the English bot's payment method): invoices, the pre-checkout
gate, crediting a successful payment exactly once, and operator refunds."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
import telegram_bot.history as history
from telegram_bot.keyboards import (
    CB_BUY_FULL_REPORT, CB_BUY_PACK_PREFIX, PACKS, PRICE_FIRST_PURCHASE_RUB, PRICE_FULL_REPORT_RUB,
)
from telegram_bot.pending_purchase import PendingPurchaseStore
from tests.test_telegram_bot import _fake_result, _make_callback

ADMIN_ID = 990001


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


@pytest.fixture
def pending_purchases() -> PendingPurchaseStore:
    return PendingPurchaseStore()


@pytest.fixture(autouse=True)
def stars_mode(monkeypatch):
    monkeypatch.setattr(handlers.bot_config, "PAYMENT_PROVIDER", "stars")
    monkeypatch.setattr(handlers.bot_config, "ADMIN_USER_IDS", {ADMIN_ID})


def _query(payload: str, *, currency: str = "XTR", amount: int = PRICE_FULL_REPORT_RUB) -> MagicMock:
    query = MagicMock()
    query.invoice_payload = payload
    query.currency = currency
    query.total_amount = amount
    query.from_user.id = 5
    query.answer = AsyncMock()
    return query


def _payment_message(user_id: int, payload: str, *, amount: int, charge_id: str, currency: str = "XTR") -> MagicMock:
    message = MagicMock()
    message.from_user.id = user_id
    message.successful_payment = SimpleNamespace(
        invoice_payload=payload, currency=currency, total_amount=amount, telegram_payment_charge_id=charge_id,
    )
    message.answer = AsyncMock()
    message.bot = MagicMock()
    message.bot.send_message = AsyncMock()
    return message


# ---------------------------------------------------------------------------
# Invoices
# ---------------------------------------------------------------------------

def test_buying_a_report_sends_a_stars_invoice_at_the_first_purchase_price(pending_purchases, db_path):
    user_id = 800001
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)
    callback.bot.send_invoice = AsyncMock()

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    kwargs = callback.bot.send_invoice.call_args.kwargs
    assert kwargs["chat_id"] == user_id
    assert kwargs["currency"] == "XTR"
    assert kwargs["provider_token"] == ""
    assert kwargs["payload"] == "stars:single"
    assert [(p.label, p.amount) for p in kwargs["prices"]][0][1] == PRICE_FIRST_PURCHASE_RUB
    assert len(kwargs["prices"]) == 1  # Stars invoices allow exactly one price line


def test_a_returning_buyer_is_invoiced_the_full_price(pending_purchases, db_path):
    user_id = 800002
    history.record_purchase(db_path, user_id, amount_rub=PRICE_FIRST_PURCHASE_RUB)
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)
    callback.bot.send_invoice = AsyncMock()

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    assert callback.bot.send_invoice.call_args.kwargs["prices"][0].amount == PRICE_FULL_REPORT_RUB


def test_no_invoice_when_there_is_no_analysis_to_unlock(pending_purchases, db_path):
    callback = _make_callback(800003, CB_BUY_FULL_REPORT)
    callback.bot.send_invoice = AsyncMock()

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    callback.bot.send_invoice.assert_not_called()
    callback.message.answer.assert_awaited_once_with(handlers.PENDING_PURCHASE_EXPIRED_TEXT)


def test_buying_a_pack_sends_an_invoice_for_the_pack_price(pending_purchases, db_path):
    pack = PACKS[1]
    callback = _make_callback(800004, f"{CB_BUY_PACK_PREFIX}{pack.pack_id}")
    callback.bot.send_invoice = AsyncMock()

    asyncio.run(handlers.cb_buy_pack(callback, pending_purchases, db_path))

    kwargs = callback.bot.send_invoice.call_args.kwargs
    assert kwargs["payload"] == f"stars:{pack.pack_id}"
    assert kwargs["prices"][0].amount == pack.price_rub
    assert kwargs["currency"] == "XTR"


def test_stars_mode_never_touches_yookassa(monkeypatch, pending_purchases, db_path):
    create_payment_mock = AsyncMock()
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", "1")
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", "x")
    callback = _make_callback(800005, f"{CB_BUY_PACK_PREFIX}{PACKS[0].pack_id}")
    callback.bot.send_invoice = AsyncMock()

    asyncio.run(handlers.cb_buy_pack(callback, pending_purchases, db_path))

    create_payment_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Pre-checkout gate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("payload,amount", [
    ("stars:single", PRICE_FIRST_PURCHASE_RUB),
    ("stars:single", PRICE_FULL_REPORT_RUB),
    *[(f"stars:{p.pack_id}", p.price_rub) for p in PACKS],
])
def test_pre_checkout_approves_our_invoices(payload, amount):
    query = _query(payload, amount=amount)

    asyncio.run(handlers.on_pre_checkout(query))

    assert query.answer.call_args.kwargs["ok"] is True


@pytest.mark.parametrize("payload,currency,amount", [
    ("stars:single", "XTR", 1),  # an amount we never invoiced
    ("stars:p3", "XTR", PRICE_FULL_REPORT_RUB),  # pack id with the wrong price
    ("stars:single", "USD", PRICE_FULL_REPORT_RUB),  # not Stars
    ("stars:no_such_pack", "XTR", 100),
    ("somebody-elses-payload", "XTR", PRICE_FULL_REPORT_RUB),
])
def test_pre_checkout_rejects_anything_that_is_not_ours(payload, currency, amount):
    query = _query(payload, currency=currency, amount=amount)

    asyncio.run(handlers.on_pre_checkout(query))

    assert query.answer.call_args.kwargs["ok"] is False
    assert query.answer.call_args.kwargs["error_message"]


# ---------------------------------------------------------------------------
# Successful payment
# ---------------------------------------------------------------------------

def test_a_paid_pack_credits_the_balance_and_records_the_purchase(pending_purchases, db_path):
    pack = PACKS[0]
    message = _payment_message(800010, f"stars:{pack.pack_id}", amount=pack.price_rub, charge_id="charge-1")

    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))

    assert history.get_credits(db_path, 800010) == pack.credits
    assert history.has_purchased_before(db_path, 800010) is True
    message.bot.send_message.assert_awaited_once()


def test_the_same_payment_is_never_credited_twice(pending_purchases, db_path):
    pack = PACKS[0]
    message = _payment_message(800011, f"stars:{pack.pack_id}", amount=pack.price_rub, charge_id="charge-dup")

    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))
    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))

    assert history.get_credits(db_path, 800011) == pack.credits


def test_a_paid_single_report_unlocks_the_waiting_analysis(monkeypatch, pending_purchases, db_path):
    deliver_mock = AsyncMock()
    monkeypatch.setattr(handlers, "_deliver_html_report_by_user_id", deliver_mock)
    user_id = 800012
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    message = _payment_message(user_id, "stars:single", amount=PRICE_FIRST_PURCHASE_RUB, charge_id="charge-single")

    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))

    deliver_mock.assert_awaited_once()
    assert history.get_credits(db_path, user_id) == 0  # the one credit it bought was spent on this report
    assert pending_purchases.peek(user_id) is None


def test_a_paid_single_report_whose_analysis_expired_becomes_a_credit_not_a_loss(pending_purchases, db_path):
    user_id = 800013
    message = _payment_message(user_id, "stars:single", amount=PRICE_FULL_REPORT_RUB, charge_id="charge-late")

    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))

    assert history.get_credits(db_path, user_id) == 1
    assert "1" in message.bot.send_message.call_args.args[1]


def test_a_payment_that_is_not_ours_credits_nothing(pending_purchases, db_path):
    message = _payment_message(800014, "somebody-elses-payload", amount=100, charge_id="charge-x")

    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))

    assert history.get_credits(db_path, 800014) == 0
    message.bot.send_message.assert_not_called()


def test_a_payment_in_another_currency_credits_nothing(pending_purchases, db_path):
    message = _payment_message(800015, "stars:single", amount=100, charge_id="charge-y", currency="USD")

    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))

    assert history.get_credits(db_path, 800015) == 0


# ---------------------------------------------------------------------------
# /paysupport and /refund
# ---------------------------------------------------------------------------

def test_paysupport_explains_refunds_and_how_to_reach_support():
    message = MagicMock()
    message.from_user.id = 1
    message.answer = AsyncMock()

    asyncio.run(handlers.cmd_paysupport(message))

    text = message.answer.call_args.args[0]
    assert handlers.TERMS_REFUND_TEXT in text
    assert handlers.SUPPORT_USERNAME in text


def _refund_message(user_id: int) -> MagicMock:
    message = MagicMock()
    message.from_user.id = user_id
    message.answer = AsyncMock()
    message.bot = MagicMock()
    message.bot.refund_star_payment = AsyncMock()
    return message


def _seed_paid_pack(pending_purchases, db_path, *, user_id=800020, charge_id="charge-r", pack=PACKS[0]) -> None:
    message = _payment_message(user_id, f"stars:{pack.pack_id}", amount=pack.price_rub, charge_id=charge_id)
    asyncio.run(handlers.on_successful_payment(message, pending_purchases, db_path))


def test_admin_refund_returns_the_stars_and_takes_back_the_credits(pending_purchases, db_path):
    pack = PACKS[0]
    _seed_paid_pack(pending_purchases, db_path, pack=pack)
    message = _refund_message(ADMIN_ID)

    asyncio.run(handlers.cmd_refund(message, SimpleNamespace(args="charge-r"), db_path))

    message.bot.refund_star_payment.assert_awaited_once_with(user_id=800020, telegram_payment_charge_id="charge-r")
    assert history.get_credits(db_path, 800020) == 0
    assert history.get_completed_pack_payment(db_path, "charge-r") is None  # now marked refunded


def test_refund_only_takes_back_credits_that_are_still_unspent(pending_purchases, db_path):
    pack = PACKS[0]
    _seed_paid_pack(pending_purchases, db_path, pack=pack)
    assert history.consume_credit(db_path, 800020)  # one already spent on a report
    message = _refund_message(ADMIN_ID)

    asyncio.run(handlers.cmd_refund(message, SimpleNamespace(args="charge-r"), db_path))

    assert history.get_credits(db_path, 800020) == 0  # the remaining 2, not below zero


def test_a_payment_can_only_be_refunded_once(pending_purchases, db_path):
    _seed_paid_pack(pending_purchases, db_path)
    first, second = _refund_message(ADMIN_ID), _refund_message(ADMIN_ID)

    asyncio.run(handlers.cmd_refund(first, SimpleNamespace(args="charge-r"), db_path))
    asyncio.run(handlers.cmd_refund(second, SimpleNamespace(args="charge-r"), db_path))

    first.bot.refund_star_payment.assert_awaited_once()
    second.bot.refund_star_payment.assert_not_called()


def test_refund_is_ignored_for_anyone_but_an_admin(pending_purchases, db_path):
    _seed_paid_pack(pending_purchases, db_path)
    message = _refund_message(123456)

    asyncio.run(handlers.cmd_refund(message, SimpleNamespace(args="charge-r"), db_path))

    message.bot.refund_star_payment.assert_not_called()
    message.answer.assert_not_called()
    assert history.get_credits(db_path, 800020) == PACKS[0].credits


def test_a_refund_telegram_refuses_changes_nothing(pending_purchases, db_path):
    _seed_paid_pack(pending_purchases, db_path)
    message = _refund_message(ADMIN_ID)
    message.bot.refund_star_payment = AsyncMock(side_effect=RuntimeError("CHARGE_ALREADY_REFUNDED"))

    asyncio.run(handlers.cmd_refund(message, SimpleNamespace(args="charge-r"), db_path))

    assert history.get_credits(db_path, 800020) == PACKS[0].credits
    assert history.get_completed_pack_payment(db_path, "charge-r") is not None
    assert "refused" in message.answer.call_args.args[0]


def test_refund_without_an_id_shows_usage(db_path):
    message = _refund_message(ADMIN_ID)

    asyncio.run(handlers.cmd_refund(message, SimpleNamespace(args=None), db_path))

    assert "Usage" in message.answer.call_args.args[0]


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------

def test_remove_credits_never_goes_below_zero(db_path):
    history.add_credits(db_path, 1, 2)
    assert history.remove_credits(db_path, 1, 5) == 2
    assert history.get_credits(db_path, 1) == 0
    assert history.remove_credits(db_path, 1, 5) == 0
    assert history.remove_credits(db_path, 999, 1) == 0


def test_mark_refunded_works_once(db_path):
    history.create_pending_pack_payment(
        db_path, payment_id="p", telegram_user_id=1, pack_id="p3", credits=3, amount_rub=350,
    )
    assert history.mark_pack_payment_refunded(db_path, "p") is False  # still pending, not credited
    history.claim_pending_pack_payment(db_path, "p")
    assert history.mark_pack_payment_refunded(db_path, "p") is True
    assert history.mark_pack_payment_refunded(db_path, "p") is False
