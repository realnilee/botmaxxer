"""Telegram bot configuration -- environment-variable-only secrets.

TELEGRAM_BOT_TOKEN is never hardcoded, never logged, never written by this
codebase into a committed file -- see .env.example for the variable name
callers must set (a real .env with the actual token is a local, gitignored
file the operator creates themselves).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Loads a local .env file if present (harmless no-op otherwise) -- purely a
# local-dev convenience so an operator doesn't have to export the token in
# their shell every time; production deployment can set the real
# environment variable directly and skip .env entirely.
load_dotenv()

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")

# Monetization: the Telegram Payments provider token for ЮKassa, issued by
# BotFather (/mybots -> Payments -> ЮKassa) AFTER Telegram approves the
# payment-provider verification screenshots (see telegram_bot/handlers.py's
# SHOP_SCREEN_TEXT/_send_shop_screen) -- NOT the ЮKassa API secret key
# below. Currently UNUSED by cb_buy_full_report (see YOOKASSA_SHOP_ID's
# docstring for why the bot switched to direct ЮKassa API integration
# instead) -- kept defined/read so it can come back if Telegram's built-in
# Payments flow becomes viable again, without re-adding the env var.
YOOKASSA_PROVIDER_TOKEN = os.environ.get("YOOKASSA_PROVIDER_TOKEN")

# Direct ЮKassa API integration (api.yookassa.ru), NOT Telegram's built-in
# Payments API -- see telegram_bot/yookassa_client.py. Both required
# together: YOOKASSA_SHOP_ID (the numeric merchant id shown in the ЮKassa
# dashboard under Настройки/Магазины) and YOOKASSA_SECRET_KEY (Настройки ->
# Интеграция -> Ключи API, the "live_..."/"test_..." string -- this is the
# key from the ЮKassa dashboard itself, distinct from a Telegram BotFather
# provider token). HTTP Basic Auth uses shop_id as the username and the
# secret key as the password (see yookassa_client.py).
#
# Switched to this from Telegram's built-in send_invoice/pre_checkout_query/
# successful_payment flow (kept above, unused) because that flow returned
# "Вы не можете принимать платежи с карт. Обратитесь к менеджеру" for every
# card entered, and this direct-API path surfaces ЮKassa's own error
# response/payment status instead of an opaque Telegram Payments sheet --
# easier to diagnose whether the merchant account itself is still pending
# activation vs. a real integration bug.
YOOKASSA_SHOP_ID = os.environ.get("YOOKASSA_SHOP_ID")
YOOKASSA_SECRET_KEY = os.environ.get("YOOKASSA_SECRET_KEY")

# Phase 12: single configurable path for the analysis-history SQLite file --
# not a secret, so a sensible default ships in .env.example itself (unlike
# TELEGRAM_BOT_TOKEN, which is always blank there). Relative paths resolve
# against the current working directory the bot is started from.
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", "data/analyses.sqlite3"))

# Comma-separated Telegram numeric user IDs (e.g. "111111,222222") that skip
# payment entirely and get the full HTML report for free -- for the bot
# owner/operator to generate content-marketing material (TikTok/VK/etc.
# videos showing the real paid report) without paying themselves on every
# run. See telegram_bot/handlers.py::cb_buy_full_report. Get your own numeric
# ID from @userinfobot on Telegram. Empty by default -- no one bypasses
# payment unless explicitly listed here.
ADMIN_USER_IDS = {
    int(raw_id) for raw_id in os.environ.get("ADMIN_USER_IDS", "").split(",") if raw_id.strip()
}

# Telegram username users are told to contact (help, privacy, /terms).
SUPPORT_USERNAME = os.environ.get("SUPPORT_USERNAME", "@realnileee").strip()

# Seller requisites shown on the /terms screen (handlers.py::_terms_text) --
# payment processors (Robokassa, ЮKassa) check that the connected resource
# shows who the seller is. Deliberately env-only, never committed: this is
# personal data (full name, tax id) and the repository is public. Any left
# empty is simply omitted from the screen (and a startup warning is logged,
# see bot.py), so an unfilled placeholder can never be shown to users.
SELLER_NAME = os.environ.get("SELLER_NAME", "").strip()
SELLER_INN = os.environ.get("SELLER_INN", "").strip()
SELLER_EMAIL = os.environ.get("SELLER_EMAIL", "").strip()


# How this bot takes money: "yookassa" (ЮKassa hosted checkout, rubles -- the
# Russian bot) or "stars" (Telegram Stars invoices -- the English bot). Chosen
# per process like BOT_LANG (see cv_pipeline/lang.py); defaults to the natural
# pairing for the language so a plain BOT_LANG=en process works out of the box.
from cv_pipeline.lang import IS_EN  # noqa: E402 -- kept next to its only use

PAYMENT_PROVIDER = os.environ.get("PAYMENT_PROVIDER", "stars" if IS_EN else "yookassa").strip().lower()
if PAYMENT_PROVIDER not in ("yookassa", "stars"):
    raise RuntimeError(f"PAYMENT_PROVIDER={PAYMENT_PROVIDER!r} is not supported; use 'yookassa' or 'stars'.")


def require_token() -> str:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and fill in a real token, "
            "or export TELEGRAM_BOT_TOKEN in the environment before starting the bot."
        )
    return TELEGRAM_BOT_TOKEN
