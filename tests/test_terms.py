"""/terms: the seller-requisites / prices / delivery / refund screen a payment
processor (Robokassa, ЮKassa) checks before activating a shop, plus the price
list shared with /shop."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import telegram_bot.handlers as handlers
from telegram_bot import keyboards


def _terms_message() -> MagicMock:
    message = MagicMock()
    message.from_user.id = 1
    message.answer = AsyncMock()
    return message


@pytest.fixture
def requisites(monkeypatch):
    monkeypatch.setattr(handlers.bot_config, "SELLER_NAME", "Иванов Иван Иванович")
    monkeypatch.setattr(handlers.bot_config, "SELLER_INN", "123456789012")
    monkeypatch.setattr(handlers.bot_config, "SELLER_EMAIL", "seller@example.com")


def test_terms_shows_requisites_contacts_prices_delivery_and_refund(requisites):
    text = handlers._terms_text()

    assert "Иванов Иван Иванович" in text and "самозанятый" in text
    assert "ИНН: 123456789012" in text
    assert "seller@example.com" in text
    assert handlers.SUPPORT_USERNAME in text
    assert "Возврат и отказ от услуги" in text
    assert "отправляется в этот чат автоматически" in text
    assert "/privacy" in text


def test_terms_lists_every_price_the_shop_can_charge(requisites):
    text = handlers._terms_text()

    assert f"{keyboards.PRICE_FULL_REPORT_RUB}₽" in text
    assert f"{keyboards.PRICE_FIRST_PURCHASE_RUB}₽" in text
    for pack in keyboards.PACKS:
        assert f"{pack.price_rub}₽" in text


def test_unset_requisites_are_omitted_never_shown_as_placeholders(monkeypatch):
    monkeypatch.setattr(handlers.bot_config, "SELLER_NAME", "")
    monkeypatch.setattr(handlers.bot_config, "SELLER_INN", "")
    monkeypatch.setattr(handlers.bot_config, "SELLER_EMAIL", "")

    text = handlers._terms_text()

    assert "ИНН" not in text and "E-mail" not in text and "самозанятый" not in text
    assert handlers.SUPPORT_USERNAME in text  # the contact that always exists is still there


def test_cmd_terms_sends_the_terms_text(requisites):
    message = _terms_message()

    asyncio.run(handlers.cmd_terms(message))

    message.answer.assert_awaited_once_with(handlers._terms_text())


def test_shop_screen_shows_the_same_prices_and_points_to_terms():
    text = handlers.SHOP_SCREEN_TEXT

    assert "/terms" in text
    for line in handlers._price_list_lines():
        assert line in text


def test_terms_fits_in_one_telegram_message(requisites):
    assert len(handlers._terms_text()) < 4096


def test_help_mentions_terms():
    assert "/terms" in handlers.HELP_TEXT
