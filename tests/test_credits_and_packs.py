"""Prepaid credits ("пакеты разборов"): storage (history.py), bundle pricing
and buttons (keyboards.py), the leak-free preview caption, spending a credit
instead of paying, buying a bundle through ЮKassa, and crediting buyers
exactly once even if the bot restarts mid-payment."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
import telegram_bot.history as history
from telegram_bot import keyboards
from telegram_bot.keyboards import CB_BUY_FULL_REPORT, CB_BUY_PACK_PREFIX, PACKS, PRICE_FIRST_PURCHASE_RUB, PRICE_FULL_REPORT_RUB
from telegram_bot.pending_purchase import PendingPurchaseStore
from tests.test_telegram_bot import _fake_payment_result, _fake_result, _make_callback


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


@pytest.fixture
def pending_purchases() -> PendingPurchaseStore:
    return PendingPurchaseStore()


@pytest.fixture(autouse=True)
def _no_admin_and_no_real_polling(monkeypatch):
    monkeypatch.setattr(handlers.bot_config, "ADMIN_USER_IDS", set())
    monkeypatch.setattr(handlers, "_PAYMENT_POLL_INTERVAL_SECONDS", 999999.0)


def _configure_yookassa(monkeypatch) -> None:
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", "1399480")
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", "fake_secret_key")


def _fake_bot() -> MagicMock:
    bot = MagicMock()
    bot.send_message = AsyncMock()
    bot.send_photo = AsyncMock()
    bot.send_document = AsyncMock()
    return bot


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def test_credits_start_at_zero_and_accumulate(db_path):
    assert history.get_credits(db_path, 1) == 0
    history.add_credits(db_path, 1, 3)
    history.add_credits(db_path, 1, 5)
    assert history.get_credits(db_path, 1) == 8
    assert history.get_credits(db_path, 2) == 0  # per-user


def test_consume_credit_spends_one_and_never_goes_negative(db_path):
    history.add_credits(db_path, 1, 1)
    assert history.consume_credit(db_path, 1) is True
    assert history.get_credits(db_path, 1) == 0
    assert history.consume_credit(db_path, 1) is False
    assert history.get_credits(db_path, 1) == 0
    assert history.consume_credit(db_path, 999) is False  # user with no row at all


def test_pending_pack_payment_can_only_be_claimed_once(db_path):
    history.create_pending_pack_payment(
        db_path, payment_id="pay1", telegram_user_id=7, pack_id="p3", credits=3, amount_rub=349,
    )
    first = history.claim_pending_pack_payment(db_path, "pay1")
    assert first is not None and first.telegram_user_id == 7 and first.credits == 3 and first.amount_rub == 349
    assert history.claim_pending_pack_payment(db_path, "pay1") is None
    assert history.claim_pending_pack_payment(db_path, "never-existed") is None


def test_canceled_pack_payment_cannot_be_claimed(db_path):
    history.create_pending_pack_payment(
        db_path, payment_id="pay2", telegram_user_id=7, pack_id="p3", credits=3, amount_rub=349,
    )
    history.cancel_pending_pack_payment(db_path, "pay2")
    assert history.claim_pending_pack_payment(db_path, "pay2") is None


def test_list_pending_pack_payments_skips_claimed_and_too_old(db_path):
    history.create_pending_pack_payment(
        db_path, payment_id="fresh", telegram_user_id=1, pack_id="p3", credits=3, amount_rub=349,
    )
    history.create_pending_pack_payment(
        db_path, payment_id="done", telegram_user_id=2, pack_id="p3", credits=3, amount_rub=349,
    )
    history.claim_pending_pack_payment(db_path, "done")

    ids = {p.payment_id for p in history.list_pending_pack_payments(db_path, max_age_seconds=3600)}
    assert ids == {"fresh"}
    assert history.list_pending_pack_payments(db_path, max_age_seconds=-1) == []  # everything counts as too old


# ---------------------------------------------------------------------------
# Bundle pricing / buttons
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,word", [
    (1, "разбор"), (2, "разбора"), (3, "разбора"), (4, "разбора"), (5, "разборов"), (10, "разборов"),
    (11, "разборов"), (12, "разборов"), (21, "разбор"), (22, "разбора"), (0, "разборов"),
])
def test_razbor_plural(n, word):
    assert keyboards.razbor_word(n) == word


def test_every_pack_is_cheaper_per_report_and_bigger_packs_save_more():
    savings = [keyboards.pack_savings_percent(p) for p in PACKS]
    assert all(s > 0 for s in savings)
    assert savings == sorted(savings) and len(set(savings)) == len(savings)  # strictly increasing with size
    for pack in PACKS:
        assert keyboards.pack_price_per_report(pack) < PRICE_FULL_REPORT_RUB


def test_packs_keyboard_has_one_button_per_pack_with_price_and_saving():
    rows = keyboards.packs_keyboard().inline_keyboard
    assert len(rows) == len(PACKS)
    for row, pack in zip(rows, PACKS):
        button = row[0]
        assert button.callback_data == f"{CB_BUY_PACK_PREFIX}{pack.pack_id}"
        assert f"{pack.price_rub}₽" in button.text
        assert f"−{keyboards.pack_savings_percent(pack)}%" in button.text


def test_free_preview_keyboard_switches_to_unlock_when_user_has_credits():
    without = keyboards.free_preview_keyboard(PRICE_FULL_REPORT_RUB, 0).inline_keyboard[0][0]
    with_credits = keyboards.free_preview_keyboard(PRICE_FULL_REPORT_RUB, 4).inline_keyboard[0][0]
    assert f"{PRICE_FULL_REPORT_RUB}₽" in without.text
    assert "4" in with_credits.text and "₽" not in with_credits.text
    assert without.callback_data == with_credits.callback_data == CB_BUY_FULL_REPORT


# ---------------------------------------------------------------------------
# Caption: sales copy only, never the blurred result
# ---------------------------------------------------------------------------

def test_preview_caption_has_no_result_data_and_pitches_unlocking():
    text = handlers._format_free_preview(PRICE_FULL_REPORT_RUB, 0)
    assert text.startswith(handlers.FREE_PREVIEW_HEADER)
    assert "разблокировать" in text
    for leaked in ("Оценка:", "PSL:", "Сильные стороны", "/100"):
        assert leaked not in text


def test_preview_caption_shows_first_purchase_discount_only_when_eligible():
    assert f"{PRICE_FIRST_PURCHASE_RUB}₽ вместо {PRICE_FULL_REPORT_RUB}₽" in handlers._format_free_preview(PRICE_FIRST_PURCHASE_RUB, 0)
    assert "вместо" not in handlers._format_free_preview(PRICE_FULL_REPORT_RUB, 0)


def test_preview_caption_mentions_balance_instead_of_offers_when_user_has_credits():
    text = handlers._format_free_preview(PRICE_FULL_REPORT_RUB, 2)
    assert "На твоём балансе: 2 разбора" in text
    assert "пакетом" not in text


# ---------------------------------------------------------------------------
# Spending a credit instead of paying
# ---------------------------------------------------------------------------

def test_buy_with_credits_spends_one_credit_and_never_touches_yookassa(monkeypatch, pending_purchases, db_path):
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", None)  # works without payments configured
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", None)
    create_payment_mock = AsyncMock()
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    deliver_mock = AsyncMock()
    monkeypatch.setattr(handlers, "_deliver_html_report_by_user_id", deliver_mock)
    user_id = 700001
    history.add_credits(db_path, user_id, 3)
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    deliver_mock.assert_awaited_once()
    create_payment_mock.assert_not_called()
    assert history.get_credits(db_path, user_id) == 2
    assert pending_purchases.peek(user_id) is None  # consumed
    assert "Осталось на балансе: 2" in callback.message.answer.call_args.args[0]
    assert history.has_purchased_before(db_path, user_id) is False  # spending credits is not a purchase


def test_buy_with_credits_but_expired_analysis_keeps_the_credit(monkeypatch, pending_purchases, db_path):
    deliver_mock = AsyncMock()
    monkeypatch.setattr(handlers, "_deliver_html_report_by_user_id", deliver_mock)
    user_id = 700002
    history.add_credits(db_path, user_id, 1)
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)  # nothing pending for this user

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    deliver_mock.assert_not_called()
    assert history.get_credits(db_path, user_id) == 1
    callback.message.answer.assert_awaited_once_with(handlers.PENDING_PURCHASE_EXPIRED_TEXT)


def test_failed_delivery_refunds_the_credit_and_keeps_the_analysis(monkeypatch, pending_purchases, db_path):
    monkeypatch.setattr(handlers, "_deliver_html_report_by_user_id", AsyncMock(side_effect=RuntimeError("boom")))
    user_id = 700003
    history.add_credits(db_path, user_id, 1)
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    assert history.get_credits(db_path, user_id) == 1  # refunded
    assert pending_purchases.peek(user_id) is not None  # can simply retry
    callback.message.answer.assert_awaited_once_with(handlers.REPORT_ERROR_TEXT)


def test_zero_credits_still_goes_through_normal_payment(monkeypatch, pending_purchases, db_path):
    _configure_yookassa(monkeypatch)
    create_payment_mock = AsyncMock(return_value=_fake_payment_result())
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    user_id = 700004
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)
    callback.bot.get_me = AsyncMock(return_value=MagicMock(username="FaceMetricss_bot"))

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    create_payment_mock.assert_awaited_once()


# ---------------------------------------------------------------------------
# Buying a bundle
# ---------------------------------------------------------------------------

def test_buying_a_pack_charges_the_pack_price_and_records_the_pending_payment(monkeypatch, pending_purchases, db_path):
    _configure_yookassa(monkeypatch)
    create_payment_mock = AsyncMock(return_value=_fake_payment_result(payment_id="pack-pay-1"))
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    pack = PACKS[1]
    user_id = 700010
    callback = _make_callback(user_id, f"{CB_BUY_PACK_PREFIX}{pack.pack_id}")
    callback.bot.get_me = AsyncMock(return_value=MagicMock(username="FaceMetricss_bot"))

    asyncio.run(handlers.cb_buy_pack(callback, pending_purchases, db_path))

    assert create_payment_mock.call_args.kwargs["amount_rub"] == pack.price_rub
    assert callback.message.answer.call_args.args[0] == handlers.PACK_PAYMENT_LINK_TEXT
    pending = history.list_pending_pack_payments(db_path, max_age_seconds=3600)
    assert [(p.payment_id, p.telegram_user_id, p.credits, p.amount_rub) for p in pending] == [
        ("pack-pay-1", user_id, pack.credits, pack.price_rub),
    ]
    assert history.get_credits(db_path, user_id) == 0  # nothing credited until ЮKassa confirms


def test_unknown_pack_id_is_rejected_without_creating_a_payment(monkeypatch, pending_purchases, db_path):
    _configure_yookassa(monkeypatch)
    create_payment_mock = AsyncMock()
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    callback = _make_callback(700011, f"{CB_BUY_PACK_PREFIX}p999999")

    asyncio.run(handlers.cb_buy_pack(callback, pending_purchases, db_path))

    create_payment_mock.assert_not_called()
    callback.message.answer.assert_awaited_once_with(handlers.INVALID_CALLBACK_TEXT)


def test_buying_a_pack_without_yookassa_shows_coming_soon(monkeypatch, pending_purchases, db_path):
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", None)
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", None)
    callback = _make_callback(700012, f"{CB_BUY_PACK_PREFIX}{PACKS[0].pack_id}")

    asyncio.run(handlers.cb_buy_pack(callback, pending_purchases, db_path))

    callback.message.answer.assert_awaited_once_with(handlers.PAYMENTS_COMING_SOON_TEXT)


def test_packs_screen_lists_every_pack_and_the_users_balance(db_path):
    history.add_credits(db_path, 700013, 4)
    callback = _make_callback(700013, keyboards.CB_SHOW_PACKS)

    asyncio.run(handlers.cb_show_packs(callback, db_path))

    text = callback.message.answer.call_args.args[0]
    for pack in PACKS:
        assert f"{pack.price_rub}₽" in text
    assert "На балансе: 4 разбора" in text


# ---------------------------------------------------------------------------
# Crediting a confirmed pack payment
# ---------------------------------------------------------------------------

def _pending_pack(db_path, *, payment_id="pp1", user_id=700020, pack=PACKS[0]) -> None:
    history.create_pending_pack_payment(
        db_path, payment_id=payment_id, telegram_user_id=user_id, pack_id=pack.pack_id,
        credits=pack.credits, amount_rub=pack.price_rub,
    )


def test_confirmed_pack_credits_the_buyer_and_records_the_purchase(pending_purchases, db_path):
    pack = PACKS[0]
    _pending_pack(db_path, pack=pack)
    bot = _fake_bot()

    asyncio.run(handlers._finish_pack_payment(bot, "pp1", pending_purchases, db_path))

    assert history.get_credits(db_path, 700020) == pack.credits
    assert history.has_purchased_before(db_path, 700020) is True  # used up the first-purchase discount
    bot.send_message.assert_awaited_once()
    assert "На баланс зачислено" in bot.send_message.call_args.args[1] or "зачислено" in bot.send_message.call_args.args[1]


def test_confirmed_pack_is_credited_only_once_even_if_two_pollers_notice_it(pending_purchases, db_path):
    pack = PACKS[0]
    _pending_pack(db_path, pack=pack)
    bot = _fake_bot()

    asyncio.run(handlers._finish_pack_payment(bot, "pp1", pending_purchases, db_path))
    asyncio.run(handlers._finish_pack_payment(bot, "pp1", pending_purchases, db_path))  # e.g. a post-restart resume

    assert history.get_credits(db_path, 700020) == pack.credits
    assert bot.send_message.await_count == 1


def test_confirmed_pack_with_a_waiting_analysis_unlocks_it_immediately(monkeypatch, pending_purchases, db_path):
    deliver_mock = AsyncMock()
    monkeypatch.setattr(handlers, "_deliver_html_report_by_user_id", deliver_mock)
    pack = PACKS[0]
    _pending_pack(db_path, pack=pack)
    pending_purchases.put(700020, _fake_result(front_ok=True, embedded=True))
    bot = _fake_bot()

    asyncio.run(handlers._finish_pack_payment(bot, "pp1", pending_purchases, db_path))

    deliver_mock.assert_awaited_once()
    assert history.get_credits(db_path, 700020) == pack.credits - 1
    assert pending_purchases.peek(700020) is None


def test_confirmed_pack_refunds_the_credit_if_immediate_delivery_fails(monkeypatch, pending_purchases, db_path):
    monkeypatch.setattr(handlers, "_deliver_html_report_by_user_id", AsyncMock(side_effect=RuntimeError("boom")))
    pack = PACKS[0]
    _pending_pack(db_path, pack=pack)
    pending_purchases.put(700020, _fake_result(front_ok=True, embedded=True))
    bot = _fake_bot()

    asyncio.run(handlers._finish_pack_payment(bot, "pp1", pending_purchases, db_path))

    assert history.get_credits(db_path, 700020) == pack.credits  # bought credits all still there
    assert pending_purchases.peek(700020) is not None
    assert bot.send_message.call_args.args[1] == handlers.REPORT_ERROR_TEXT


def test_poll_pack_payment_credits_on_success_and_cancels_on_canceled(monkeypatch, pending_purchases, db_path):
    _configure_yookassa(monkeypatch)
    monkeypatch.setattr(handlers, "_PAYMENT_POLL_INTERVAL_SECONDS", 0.0)
    _pending_pack(db_path, payment_id="ok-pay", user_id=700030)
    _pending_pack(db_path, payment_id="cancel-pay", user_id=700031)
    statuses = {"ok-pay": "succeeded", "cancel-pay": "canceled"}

    async def fake_status(*, shop_id, secret_key, payment_id):
        return statuses[payment_id]

    monkeypatch.setattr(handlers.yookassa_client, "get_payment_status", fake_status)
    bot = _fake_bot()

    asyncio.run(handlers._poll_pack_payment(bot, "ok-pay", pending_purchases, db_path))
    asyncio.run(handlers._poll_pack_payment(bot, "cancel-pay", pending_purchases, db_path))

    assert history.get_credits(db_path, 700030) == PACKS[0].credits
    assert history.get_credits(db_path, 700031) == 0
    assert history.claim_pending_pack_payment(db_path, "cancel-pay") is None  # marked canceled, not claimable


# ---------------------------------------------------------------------------
# Restart safety
# ---------------------------------------------------------------------------

def test_resume_reattaches_pollers_for_pending_payments_after_a_restart(monkeypatch, pending_purchases, db_path):
    _configure_yookassa(monkeypatch)
    _pending_pack(db_path, payment_id="left-over-1", user_id=700040)
    _pending_pack(db_path, payment_id="left-over-2", user_id=700041)
    bot = _fake_bot()

    async def run() -> int:
        return handlers.resume_pack_payment_polls(bot, pending_purchases, db_path)

    assert asyncio.run(run()) == 2


def test_resume_does_nothing_without_yookassa_credentials(monkeypatch, pending_purchases, db_path):
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", None)
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", None)
    _pending_pack(db_path)

    async def run() -> int:
        return handlers.resume_pack_payment_polls(_fake_bot(), pending_purchases, db_path)

    assert asyncio.run(run()) == 0
