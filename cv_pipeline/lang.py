"""Which language this bot process speaks -- decided ONCE at startup from the
BOT_LANG environment variable ("ru", the default, or "en"), never per user.

The Russian and English bots are the same code run as two separate processes
(see DEPLOY.md), each with its own token, database and payment setup, so a
plain module-level switch is enough: user-facing strings are chosen at import
time with `t(ru, en)` and everything downstream just sees ordinary strings.
Keeping the Russian original right next to its English counterpart at every
call site means the Russian bot's behaviour is provably unchanged (its text is
the first argument, untouched) and a reviewer can proofread both languages in
one place.

Lives in cv_pipeline (not telegram_bot) because the report/scoring layer needs
it too, and cv_pipeline must never import telegram_bot.
"""
from __future__ import annotations

import os
from typing import TypeVar

from dotenv import load_dotenv

# Same local-dev convenience telegram_bot.config already provides -- needed
# here as well because cv_pipeline modules can be imported before that config
# module has had a chance to load .env. A no-op when the variable is already
# set in the real environment (systemd's EnvironmentFile in production).
load_dotenv()

SUPPORTED_LANGS = ("ru", "en")

LANG: str = os.environ.get("BOT_LANG", "ru").strip().lower()
if LANG not in SUPPORTED_LANGS:
    raise RuntimeError(f"BOT_LANG={LANG!r} is not supported; use one of {SUPPORTED_LANGS}.")

IS_EN: bool = LANG == "en"

T = TypeVar("T")


def t(ru: T, en: T) -> T:
    """The Russian value in the Russian bot, the English one in the English
    bot. Works for any type (strings, numbers, tuples), not just text."""
    return en if IS_EN else ru
