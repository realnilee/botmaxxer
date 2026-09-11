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
# (that "live_..." key lives in the ЮKassa dashboard and is only used if a
# bot integrates directly against ЮKassa's own API instead of Telegram's
# built-in send_invoice/pre_checkout_query/successful_payment flow, which is
# what this bot actually uses). Optional: with this unset, cb_buy_full_report
# falls back to PAYMENTS_COMING_SOON_TEXT instead of raising, so the rest of
# the bot (analysis, history, /shop) keeps working before/without a token.
YOOKASSA_PROVIDER_TOKEN = os.environ.get("YOOKASSA_PROVIDER_TOKEN")

# Phase 12: single configurable path for the analysis-history SQLite file --
# not a secret, so a sensible default ships in .env.example itself (unlike
# TELEGRAM_BOT_TOKEN, which is always blank there). Relative paths resolve
# against the current working directory the bot is started from.
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", "data/analyses.sqlite3"))


def require_token() -> str:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and fill in a real token, "
            "or export TELEGRAM_BOT_TOKEN in the environment before starting the bot."
        )
    return TELEGRAM_BOT_TOKEN
