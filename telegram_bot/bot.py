"""Entry point: `python -m telegram_bot.bot` (or `python telegram_bot/bot.py`).

Creates ONE long-lived FaceLandmarkExtractor for the process lifetime
(loading the MediaPipe model per-message would be wasteful and slow) and
ONE asyncio.Lock serializing access to it across concurrent Telegram
updates -- see telegram_bot/services.py::run_analysis for why the lock
exists. Both, plus the Phase 12 analysis-history database path, are handed
to handlers via aiogram's dispatcher workflow_data (plain keyword
injection, no DI framework).
"""
from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.types import BotCommand

from cv_pipeline.landmarks import FaceLandmarkExtractor
from telegram_bot import config as bot_config
from telegram_bot.config import DATABASE_PATH, require_token
from telegram_bot.handlers import resume_pack_payment_polls, router
from telegram_bot.history import init_db
from telegram_bot.pending_purchase import PendingPurchaseStore
from telegram_bot.ratelimit import RateLimiter
from telegram_bot.session import SessionManager
from cv_pipeline.lang import t

logger = logging.getLogger(__name__)

# Phase 19 sec.1/25: the Telegram-native command menu (Bot API
# setMyCommands) -- ONLY commands with a real handler in handlers.py belong
# here. /skip stays a working, undocumented shortcut (not shown in the
# menu) rather than being added just because it exists -- see sec.1's own
# "don't list commands the bot doesn't do" instruction.
_BOT_COMMANDS = [
    BotCommand(command="start", description=t("🚀 Новая оценка", "🚀 New rating")),
    BotCommand(command="history", description=t("📚 Мои оценки", "📚 My ratings")),
    BotCommand(command="compare", description=t("📊 Сравнить оценки", "📊 Compare ratings")),
    BotCommand(command="help", description=t("❓ Помощь", "❓ Help")),
    BotCommand(command="privacy", description=t("🔒 Конфиденциальность", "🔒 Privacy")),
    BotCommand(command="restart", description=t("🔄 Начать заново", "🔄 Start over")),
    BotCommand(command="cancel", description=t("❌ Отменить", "❌ Cancel")),
    BotCommand(command="shop", description=t("💳 Магазин", "💳 Shop")),
    BotCommand(command="terms", description=t("📄 Условия и возврат", "📄 Terms and refunds")),
]


async def _register_commands(bot: Bot) -> None:
    """Phase 19 sec.1/3: registers the Telegram-native command menu at
    startup. Best-effort -- a registration failure (network hiccup, API
    error) must not prevent the bot from starting; the bot still works
    fully via typed commands and the in-chat menu either way. Never logs
    str(exc) -- aiogram's own exceptions shouldn't embed the token, but
    this matches the same never-log-raw-exception posture used everywhere
    else the token is nearby (see scripts/phase18_check_token.py). A
    standalone function (not inlined in main()) so it's testable without
    mocking the rest of the startup sequence."""
    try:
        await bot.set_my_commands(_BOT_COMMANDS)
        logger.info("event=commands_registered count=%s", len(_BOT_COMMANDS))
    except Exception as exc:
        logger.warning("event=commands_registration_failed reason=%s", type(exc).__name__)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # Fails fast on the cheapest, most fundamental check first -- before
    # touching the filesystem (init_db) or loading the MediaPipe model
    # (FaceLandmarkExtractor, a multi-second load) for a run that can't
    # start a bot session anyway.
    token = require_token()

    missing_requisites = [
        name for name, value in (
            ("SELLER_NAME", bot_config.SELLER_NAME), ("SELLER_INN", bot_config.SELLER_INN),
            ("SELLER_EMAIL", bot_config.SELLER_EMAIL),
        ) if not value
    ]
    if missing_requisites:
        logger.warning("event=seller_requisites_missing missing=%s (see /terms)", ",".join(missing_requisites))

    try:
        init_db(DATABASE_PATH)
    except Exception as exc:
        # Phase 15 sec.12: a missing DATABASE_PATH directory is already
        # handled (init_db creates it) -- this is specifically for an
        # UNUSABLE existing file (corrupted, wrong permissions, not a
        # SQLite database at all), which must not surface as a bare
        # traceback with no indication of what to check.
        logger.error("event=db_init_failed path=%s reason=%s", DATABASE_PATH, exc)
        raise RuntimeError(
            f"Could not initialize the analysis-history database at '{DATABASE_PATH}'. "
            "Check that the path is writable and, if the file already exists, that it is a valid SQLite database."
        ) from exc
    logger.info("event=db_initialized path=%s", DATABASE_PATH)

    # Phase 22 (found during live testing, unrelated to profile detection):
    # a full front+profile HTML report with embedded photos is ~10-11MB --
    # aiogram's own default session timeout (60s, see aiogram.client.
    # session.base.DEFAULT_TIMEOUT) was observed to be too tight for that
    # upload on a real connection during live testing, twice producing a
    # ~67s TelegramNetworkError timeout that cost the user a full minute
    # and forced a retry. Raised to 120s -- a session-level HTTP setting,
    # not a change to what gets embedded/rendered.
    bot = Bot(token=token, session=AiohttpSession(timeout=120.0))
    dispatcher = Dispatcher()
    dispatcher.include_router(router)

    await _register_commands(bot)

    # Phase 22: a SECOND FaceLandmarkExtractor, built with a much lower
    # detection/presence confidence than MediaPipe's 0.5 default, used ONLY
    # as a profile-view detection fallback (cv_pipeline/pipeline.py's
    # PROFILE_FALLBACK_* machinery) when the primary extractor's first pass
    # fails or lands outside the "profile" yaw bucket -- never used for
    # front. 0.1 is not a round-number guess: it is the value the Phase 22
    # diagnostic (docs/06_face_engine_redesign.md sec.32) found actually
    # recovers realistic Telegram-compressed profile photos; 0.2-0.3 were
    # tried first and recovered noticeably fewer. Loaded once at startup
    # like the primary extractor -- reused for the process lifetime,
    # protected by the SAME extractor_lock (see services.run_analysis).
    with FaceLandmarkExtractor() as extractor, FaceLandmarkExtractor(
        min_face_detection_confidence=0.1, min_face_presence_confidence=0.1,
    ) as profile_fallback_extractor:
        dispatcher["extractor"] = extractor
        dispatcher["profile_fallback_extractor"] = profile_fallback_extractor
        dispatcher["extractor_lock"] = asyncio.Lock()
        dispatcher["sessions"] = SessionManager()
        dispatcher["db_path"] = DATABASE_PATH
        dispatcher["pending_purchases"] = PendingPurchaseStore()
        # Pack payments that were mid-checkout when the bot last stopped
        # (e.g. a deploy) must still credit their buyers -- see
        # handlers.resume_pack_payment_polls.
        resumed = resume_pack_payment_polls(bot, dispatcher["pending_purchases"], DATABASE_PATH)
        logger.info("event=pack_payment_polls_resumed count=%s", resumed)
        # Pre-launch hardening: general message limiter (20 messages / 10s
        # per user -- generous enough for normal use, e.g. mashing through
        # history pagination, but stops a deliberate flood) and a much
        # stricter analysis limiter (5 full analyses / 60s per user -- the
        # expensive MediaPipe path, see telegram_bot/ratelimit.py's module
        # docstring). Both in-memory, both reset on restart.
        dispatcher["message_rate_limiter"] = RateLimiter(max_events=20, window_seconds=10.0)
        dispatcher["analysis_rate_limiter"] = RateLimiter(max_events=5, window_seconds=60.0)

        logger.info("event=bot_starting")
        try:
            await dispatcher.start_polling(bot)
        finally:
            await bot.session.close()
            logger.info("event=bot_stopped")


if __name__ == "__main__":
    asyncio.run(main())
