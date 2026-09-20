"""Telegram handlers -- the Phase 11/12 conversation flow described in
docs/06_face_engine_redesign.md sec.23-24. Every call into cv_pipeline goes
through telegram_bot.services (analyze_face / PdfReportRenderer / photo
decoding / analysis history) -- this module only orchestrates Telegram I/O,
session state, and message text/buttons, never geometry/scoring/quality/SQL
logic of its own.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardMarkup, LabeledPrice, Message, PreCheckoutQuery

from cv_pipeline.landmarks import FaceLandmarkExtractor
from cv_pipeline.lang import IS_EN, t
from cv_pipeline.presentation_types import AnalysisResult, PhotoMetadata
from cv_pipeline.recommendations import RecommendationResult
from telegram_bot.comparison import ComparisonResult
from telegram_bot import history
from telegram_bot.history import AnalysisRecord
from telegram_bot.keyboards import (
    CB_ADD_PROFILE,
    CB_BUY_FULL_REPORT,
    CB_BUY_PACK_PREFIX,
    CB_CONSENT_AGREE,
    CB_CONTINUE_FRONT_ONLY,
    CB_DELETE_ALL_NO,
    CB_DELETE_ALL_YES,
    CB_HISTORY_COMPARE_CANCEL,
    CB_HISTORY_COMPARE_START,
    CB_HISTORY_OPEN,
    CB_RESTART,
    CB_RESUME,
    CB_RETRY,
    CB_SEX_FEMALE,
    CB_SEX_MALE,
    CB_SHOW_PACKS,
    CB_START_ANALYSIS,
    CURRENCY,
    MENU_COMPARE_TEXT,
    MENU_HELP_TEXT,
    MENU_HISTORY_TEXT,
    MENU_NEW_ANALYSIS_TEXT,
    MENU_SHOP_TEXT,
    PACKS,
    PACKS_BY_ID,
    PRICE_FIRST_PURCHASE_RUB,
    PRICE_FULL_REPORT_RUB,
    Pack,
    cancel_keyboard,
    consent_keyboard,
    delete_all_confirm_keyboard,
    free_preview_keyboard,
    history_compare_select_keyboard,
    history_delete_confirm_keyboard,
    history_entry_keyboard,
    history_list_keyboard,
    main_menu_keyboard,
    pack_price_per_report,
    pack_savings_percent,
    packs_keyboard,
    payment_link_keyboard,
    razbor_word,
    rejection_keyboard,
    resume_keyboard,
    sex_selection_keyboard,
    shop_keyboard,
    start_keyboard,
    waiting_for_profile_keyboard,
)
from telegram_bot import yookassa_client
from telegram_bot.preview_card import decode_embedded_image_bgr, render_preview_card
from telegram_bot.pending_purchase import PENDING_PURCHASE_TTL, PendingPurchaseStore
from telegram_bot.ratelimit import RateLimiter
from telegram_bot.services import (
    HISTORY_PAGE_SIZE,
    IdenticalAnalysesError,
    PhotoDecodeError,
    SavedAnalysisUnavailableError,
    build_comparison,
    build_recommendations,
    build_saved_recommendations,
    decode_photo_bytes,
    delete_from_history,
    format_rejection_message,
    list_history,
    render_comparison_pdf,
    render_html,
    render_pdf,
    render_recommendations_pdf,
    render_saved_analysis,
    render_saved_analysis_html,
    current_analysis_queue_depth,
    run_analysis,
    save_analysis_to_history,
)
from cv_pipeline.ru_labels import psl_tier_label_ru
from telegram_bot import config as bot_config
from telegram_bot.session import Session, SessionManager
from telegram_bot.states import UserState

# Pre-launch privacy requirement: bump this if PRIVACY_TEXT's substance ever
# changes in a way that should force existing users to re-consent (a wording
# typo fix does not need a bump; a change to WHAT is collected/retained
# does). See telegram_bot/history.py's has_given_consent/record_consent.
CONSENT_POLICY_VERSION = "1"

# The bot's own @username never changes at runtime -- fetched once (get_me,
# the same call cb_buy_full_report already makes per-purchase) and cached
# module-wide so the free-preview card (see _finalize) doesn't pay a network
# round-trip on every single analysis.
_bot_username_cache: Optional[str] = None


async def _get_bot_username(bot: Bot) -> str:
    global _bot_username_cache
    if _bot_username_cache is None:
        me = await bot.get_me()
        _bot_username_cache = me.username
    return _bot_username_cache


def _price_for_user(db_path: Path, user_id: int) -> int:
    """Growth hack: a user's first-ever purchase is discounted to
    PRICE_FIRST_PURCHASE_RUB (50₽), every purchase after that is the full
    PRICE_FULL_REPORT_RUB (150₽) -- see history.has_purchased_before/
    record_purchase for the durable (survives restarts) tracking this
    relies on. The admin whitelist bypass (cb_buy_full_report) never calls
    this -- it isn't a purchase at all, so it can't consume the discount."""
    if history.has_purchased_before(db_path, user_id):
        return PRICE_FULL_REPORT_RUB
    return PRICE_FIRST_PURCHASE_RUB

logger = logging.getLogger(__name__)
router = Router(name="looksmax_mvp")


@router.message.outer_middleware()
async def _message_rate_limit_middleware(handler, message: Message, data: dict):
    """Pre-launch hardening: the GENERAL per-user limiter (see
    telegram_bot/ratelimit.py), applied as outer middleware so it runs for
    every message BEFORE any handler-specific logic (including the
    consent gate) -- a flood of messages from one user is throttled the
    same way regardless of what state their session is in. `outer_
    middleware` (not plain `middleware`) so it also covers updates that
    would otherwise be filtered out before reaching a specific handler,
    matching how aiogram recommends global rate limiting be implemented.
    The stricter analysis-specific limiter is separate and checked only at
    the actual analysis trigger point (_finalize) -- see its own comment."""
    limiter: Optional[RateLimiter] = data.get("message_rate_limiter")
    if limiter is not None and message.from_user is not None:
        if not limiter.allow(message.from_user.id):
            await message.answer(RATE_LIMITED_TEXT)
            return None
    return await handler(message, data)

SUPPORT_USERNAME = bot_config.SUPPORT_USERNAME
SUPPORT_LINE = f"🆘 Поддержка: {SUPPORT_USERNAME}\nЕсли что-то не работает или есть вопросы — напиши в поддержку."

START_TEXT = (
    "Привет 👋\n\n"
    "Я могу оценить пропорции и визуальные метрики лица "
    "и прислать подробный отчёт.\n\n"
    "Для начала скажи, как к тебе обращаться в отчёте."
)
# Pre-launch privacy requirement: shown ONCE per user (per
# CONSENT_POLICY_VERSION) before the first sex/photo prompt -- see
# WAITING_FOR_CONSENT handling below and telegram_bot/history.py's
# consent functions. Kept short and specific (not a wall of legal text) per
# the explicit "honest, not a hidden formality" instruction -- the fuller
# explanation lives in PRIVACY_TEXT, reachable any time via /privacy.
CONSENT_TEXT = (
    "Прежде чем продолжить, подтверди несколько вещей 🙏\n\n"
    "Нажимая «Согласен», ты подтверждаешь, что:\n"
    "1️⃣ тебе есть 18 лет;\n"
    "2️⃣ ты отправляешь свои собственные фотографии (или у тебя есть право их использовать);\n"
    "3️⃣ фотографии используются только для проведения оценки;\n"
    "4️⃣ сами фотографии НЕ сохраняются постоянно — после анализа они удаляются, в истории остаются "
    "только результаты (оценка, метрики, рекомендации), без исходных фото;\n"
    "5️⃣ результаты оценки сохраняются в твоей истории — доступны через «Мои оценки»;\n"
    "6️⃣ ты можешь в любой момент удалить свои сохранённые данные — команда /privacy.\n\n"
    "Подробности — в любой момент по команде /privacy."
)
PRIVACY_TEXT = (
    "🔒 Конфиденциальность\n\n"
    "Что НЕ сохраняется:\n"
    "• сами фотографии — они используются только в момент анализа и для отчёта, который ты получаешь сразу, "
    "после этого удаляются;\n"
    "• в истории оценок фото не хранится в каком-либо виде.\n\n"
    "Что сохраняется в истории:\n"
    "• результаты оценки — итоговый балл, PSL-уровень, метрики, категории, рекомендации;\n"
    "• дата оценки и выбранный пол.\n\n"
    "Для чего используются фото:\n"
    "• только для проведения текущего анализа и формирования отчёта, который приходит тебе в чат.\n\n"
    "Как удалить свои данные:\n"
    "• удалить отдельную оценку — кнопка 🗑 в «Мои оценки»;\n"
    "• удалить вообще всю историю и согласие — команда /deletemydata.\n\n"
    f"{SUPPORT_LINE}"
)
DELETE_ALL_CONFIRM_TEXT = (
    "⚠️ Это удалит ВСЮ твою сохранённую историю оценок безвозвратно.\n\n"
    "Продолжить?"
)
DELETE_ALL_DONE_TEXT = "Готово — вся твоя история удалена."
RATE_LIMITED_TEXT = "Слишком много запросов подряд 🙏\n\nПодожди немного и попробуй снова."
SEX_PROMPT_TEXT = "Ты мужчина или женщина?"
# Phase 19 sec.2: sent as a SECOND message right after START_TEXT so the
# persistent ReplyKeyboardMarkup menu can be attached -- a single
# sendMessage can only carry one reply_markup (either the inline "Начать
# оценку" button on the greeting above, or this keyboard, not both).
MAIN_MENU_HINT_TEXT = (
    f"{MENU_NEW_ANALYSIS_TEXT} · {MENU_HISTORY_TEXT} · {MENU_COMPARE_TEXT} · {MENU_HELP_TEXT}\n\n"
    "Меню внизу всегда под рукой — не нужно запоминать команды."
)
# Phase 20 sec.3/6/8/9/10: "анализ" retired as the primary user-facing noun
# (see docs/06_face_engine_redesign.md sec.31); the old "⚠️ Это не
# медицинская консультация и не диагноз" line is dropped, not reworded --
# see cv_pipeline/html_report.py's _render_header docstring for why a
# narrower claim doesn't need that framing at all; support contact and more
# explicit photo-as-document guidance added per sec.9/10.
HELP_TEXT = (
    "❓ Как это работает\n\n"
    "Бот оценивает фото лица и считает итоговую оценку (0–100 баллов) и PSL-уровень на основе визуальных "
    "пропорций и метрик — это продуктовая аналитика по фото, а не научная оценка внешности.\n\n"
    f"{MENU_NEW_ANALYSIS_TEXT} — присылаешь фото анфас (и по желанию профиль), получаешь оценку, "
    "PSL-уровень, разбор по категориям и рекомендации — всё в одном HTML-отчёте.\n"
    f"{MENU_HISTORY_TEXT} — история сохраняется и доступна даже после перезапуска бота. Там же можно "
    "открыть или удалить любую сохранённую оценку.\n"
    f"{MENU_COMPARE_TEXT} — можно сравнить две сохранённые оценки между собой и увидеть, что изменилось.\n"
    "/privacy — какие данные сохраняются, какие нет, и как их удалить.\n"
    "/terms — стоимость, условия, возврат и реквизиты.\n\n"
    "Как фотографироваться:\n"
    "• Анфас — смотри прямо в камеру, лицо полностью в кадре, без сильных фильтров.\n"
    "• Профиль — строго сбоку, максимально чистый ракурс, без волос на лице.\n"
    "• Хорошее ровное освещение.\n"
    "• Для максимального качества отправляй фото как файл 📎, а не как обычную фотографию — "
    "Telegram может сжать обычное фото, из-за чего лицо (особенно в профиль) иногда не распознаётся.\n"
    "• Если профиль не распознался — попробуй отправить именно его файлом (📎).\n\n"
    f"{SUPPORT_LINE}"
)
RESUME_TEXT = "У тебя уже есть незавершённая оценка."
RESTART_TEXT = "Начинаем заново 🔄"
CANCEL_TEXT = "Оценка отменена.\n\nКогда захочешь попробовать снова — нажми кнопку ниже."
FRONT_ACCEPTED_TEXT = (
    "Фото анфас получено ✅\n\n"
    "Теперь можно добавить фото в профиль.\n"
    "Это повысит количество доступных измерений.\n\n"
    "💡 Профиль лучше отправить файлом (📎), а не обычной фотографией — Telegram может сжать "
    "фото при обычной отправке, и лицо сбоку иногда перестаёт распознаваться.\n\n"
    "Что делаем?"
)
DUPLICATE_FRONT_TEXT = "Я уже получил анфас.\n\nТы можешь:"
WAITING_FOR_PROFILE_HINT = "Жду фото в профиль 📸, либо выбери один из вариантов:"
WAITING_FOR_FRONT_HINT = "Отправь фотографию лица анфас 📸"

# Pre-launch UX gap (audit finding): a visual onboarding guide was
# completely absent -- users only ever saw text instructions, never
# examples of what "good"/"bad" actually look like. Shown ONCE per
# session, right after sex selection (_accept_sex below) and before the
# first photo prompt -- not repeated on /resume (see _prompt_for_state,
# which deliberately does NOT re-show it) since a returning user already
# saw it once in this same session.
PHOTO_INSTRUCTIONS_IMAGE = (
    Path(__file__).resolve().parent.parent / "media" / t("photo_instructions.png", "photo_instructions_en.png")
)
PHOTO_INSTRUCTIONS_CAPTION = (
    "📸 Как правильно сфотографироваться\n\n"
    "Анфас:\n"
    "• смотри прямо в камеру, без наклона и поворота головы;\n"
    "• лицо полностью в кадре, ровное нейтральное выражение;\n"
    "• хорошее ровное освещение, без резких теней;\n"
    "• без очков, волосы не закрывают лицо.\n\n"
    "Профиль:\n"
    "• строго сбоку (не 3/4), камера на уровне глаз;\n"
    "• видны контуры носа, губ и подбородка;\n"
    "• волосы не закрывают лицо и линию челюсти;\n"
    "• без наушников и головных уборов.\n\n"
    "Светлый ровный фон и хорошее качество фото — без сильного сжатия и фильтров."
)

PROGRESS_QUALITY = "🔍 Проверяю качество..."
PROGRESS_ANALYZING = "🧠 Оцениваю лицо..."
PROGRESS_SCORING = "📊 Рассчитываю показатели..."
PROGRESS_PDF = "🌐 Формирую отчёт..."
PROGRESS_DONE = "✅ Готово!"
QUEUE_POSITION_TEXT = "⏳ Сейчас обрабатываю другие оценки. Впереди тебя: {n}. Скоро дойдёт очередь!"

# Phase 20 sec.5/19: HTML is the ONLY document the Telegram flow sends now
# -- REPORT_CAPTION/RECOMMENDATIONS_PDF_CAPTION stay defined (still used by
# _send_report/_send_recommendations, kept for compatibility/tests per
# sec.19's explicit "не удаляй PDF renderer без необходимости"), but
# neither caption is used by the live _finalize/cb_history_view flow
# anymore -- see docs/06_face_engine_redesign.md sec.31.
REPORT_CAPTION = "📄 Основной отчёт"
HTML_REPORT_CAPTION = "🌐 Отчёт"
# Sent alongside HTML_REPORT_CAPTION's document once a purchase is confirmed
# (see _deliver_html_report_by_user_id) -- the SAME preview card the free
# preview showed, re-rendered with blurred=False so every category number
# is legible (see telegram_bot.preview_card.render_preview_card).
UNLOCKED_CARD_CAPTION = "🔓 Полный разбор открыт"
INVALID_CONTENT_TEXT = "Жду фотографию 📸\n\nОтправь фото лица анфас."
# Phase 19 sec.13-14: 📎 document upload -- Telegram does not recompress a
# document the way it does a `photo` (see docs/06_face_engine_redesign.md
# sec.29 for the confirmed measurement), so this is the practical fix for a
# profile that keeps failing face detection only through the compressed
# `photo` path.
UNSUPPORTED_DOCUMENT_TEXT = "Этот файл не подходит 📎\n\nПришли фото в формате JPG, PNG или WEBP."
PROFILE_FACE_DETECTION_RETRY_TEXT = (
    "❌ Не удалось распознать профиль.\n\n"
    "Чаще всего причина — сжатие фото в Telegram. Попробуй:\n"
    "• отправить то же фото файлом через 📎 (обычно сразу помогает);\n"
    "• либо переснять: строго боком, лицо видно полностью, без волос на лице, хорошее освещение."
)
REPORT_ERROR_TEXT = "Не удалось сформировать отчёт.\n\nПопробуй ещё раз."
UNEXPECTED_ERROR_TEXT = "Что-то пошло не так. Попробуй, пожалуйста, ещё раз чуть позже."
SKIP_NOT_READY_TEXT = "Сначала отправь фотографию анфас."
ALREADY_PROCESSING_TEXT = "Уже обрабатываю предыдущее фото, подожди немного 🙏"
HISTORY_OFFER_TEXT = "Хочешь посмотреть историю прошлых оценок?"

# Phase 12 (Phase 20 sec.3: "анализ" -> "оценка" in every user-facing string)
HISTORY_EMPTY_TEXT = "📚 Мои оценки\n\nУ тебя пока нет сохранённых оценок."
HISTORY_LIST_ERROR_TEXT = "Не удалось загрузить историю оценок. Попробуй ещё раз позже."
HISTORY_DELETE_PROMPT_TEXT = "Удалить эту оценку?"
# Phase 20 sec.4: no separate "Оценка удалена" text anymore -- the
# confirmation message is edited straight into the freshly rebuilt list (or
# the empty state), which is stronger, more useful confirmation than a
# static line (see cb_history_delete_yes).
HISTORY_DELETE_CANCELLED_TEXT = "Отменено."
# Phase 12 sec.13: an unsupported schema_version gets its OWN honest
# message (distinct from the generic "couldn't open it" case below) --
# never a raw exception/traceback.
_HISTORY_ERROR_TEXTS = {
    "not_found": "Не удалось открыть эту оценку. Попробуй ещё раз позже.",
    "corrupted": "Не удалось открыть эту оценку. Попробуй ещё раз позже.",
    "unsupported_schema": "Эту старую оценку больше нельзя открыть в текущей версии бота.",
}
_HISTORY_GENERIC_ERROR_TEXT = "Не удалось открыть эту оценку. Попробуй ещё раз позже."

# Phase 13: comparison of two saved evaluations
COMPARE_STEP1_HEADER = "📊 Выбери более старую оценку"
COMPARE_STEP2_HEADER = "Теперь выбери более новую оценку"
COMPARE_NOT_ENOUGH_TEXT = "Недостаточно сохранённых оценок для сравнения — нужно минимум две."
COMPARISON_GENERATING_TEXT = "📊 Сравниваю оценки..."
COMPARISON_IDENTICAL_TEXT = "Нельзя сравнить оценку с самой собой.\nВыбери другую оценку."
COMPARISON_CANCELLED_TEXT = "Сравнение отменено."
COMPARISON_REPORT_CAPTION = "✅ Сравнение готово 📊"
# Phase 13 sec.12/15: ownership-scoped lookups (telegram_bot.history) return
# the SAME "not found" result for "doesn't exist" and "belongs to another
# user" -- deliberately, so a forged id can't be used to enumerate which ids
# exist for other users (identical invariant to Phase 12's
# render_saved_analysis, see test_get_and_delete_indistinguishable_for_wrong_owner_vs_missing_id
# in tests/test_history.py). Because of that, "not found" and "not yours"
# CANNOT be given two different user-facing messages without adding an
# unsafe ownership-bypassing lookup (explicitly forbidden, sec.12) -- so
# both map to ONE deliberately non-committal text below, a considered
# deviation from this phase's illustrative two-message example; see the
# Phase 13 final report for the full explanation.
_COMPARISON_ERROR_TEXTS = {
    "not_found": "Эта оценка недоступна.",
    "corrupted": "Не удалось открыть одну из оценок.",
    "unsupported_schema": "Эту старую оценку больше нельзя открыть в текущей версии бота.",
}
_COMPARISON_GENERIC_ERROR_TEXT = "Не удалось сравнить оценки. Попробуй ещё раз позже."

# Phase 14: recommendation engine
RECOMMENDATIONS_HEADER = "📊 Оценка готова"
RECOMMENDATIONS_PRIORITIES_HEADER = "🎯 На что обратить внимание:"
RECOMMENDATIONS_STRENGTHS_HEADER = "💪 Сильные стороны:"
RECOMMENDATIONS_PDF_CAPTION = "🎯 Рекомендации"

# Monetization: free preview (score + tier + up to 3 strengths, text only)
# shown instead of the full HTML report -- see _format_free_preview and
# _finalize. The full report (metrics, photo annotations, personalized
# recommendations) is the paid product, see keyboards.PRICE_FULL_REPORT_RUB.
FREE_PREVIEW_HEADER = "🔒 Оценка готова — результат скрыт"
# Sales copy under the fully blurred card. Deliberately contains NO score,
# tier or strengths: the card's blur is the paywall, so anything printed
# here would just leak the very thing being sold.
FREE_PREVIEW_UNLOCK_TEXT = (
    "Твой результат уже посчитан. Купи полный разбор, чтобы разблокировать:\n"
    "• свой PSL-балл и тир\n"
    "• оценку по Структуре, Гармонии и Подаче\n"
    "• все метрики лица с аннотациями на твоём фото\n"
    "• персональные рекомендации, что улучшить"
)
# Shown when the buyer is still eligible for the first-purchase discount
# (see keyboards.PRICE_FIRST_PURCHASE_RUB / _price_for_user); {full} is
# filled in at format time so a price change needs no second edit here.
FREE_PREVIEW_DISCOUNT_LINE = "🎁 Первая покупка — {price}₽ вместо {full}₽, только сейчас."
FREE_PREVIEW_CREDITS_LINE = "💰 На твоём балансе: {credits} {word} — открой этот одним нажатием."
FREE_PREVIEW_PACKS_LINE = "📦 Берёшь пакетом — каждый разбор дешевле, до −{percent}%."

# Shown by /shop and the "💳 Магазин" menu button -- must work WITHOUT a
# prior analysis (see _send_shop_screen), since this is also the screen
# Telegram's payment-provider verification form asks for a screenshot of
# (product description + fixed price + a buy button).
def _price_list_lines() -> list[str]:
    """The full price list -- single report, first-purchase price, bundles --
    shared by the shop screen and /terms so the two can never disagree (a
    payment processor's moderator compares them)."""
    lines = [
        t(f"▫️ 1 разбор — {PRICE_FULL_REPORT_RUB}₽", f"▫️ 1 report — {PRICE_FULL_REPORT_RUB}{CURRENCY}"),
        t(
            f"▫️ Первая покупка — {PRICE_FIRST_PURCHASE_RUB}₽ (один раз, для новых покупателей)",
            f"▫️ First purchase — {PRICE_FIRST_PURCHASE_RUB}{CURRENCY} (once, for new buyers)",
        ),
    ]
    for pack in PACKS:
        lines.append(t(
            f"▫️ {pack.credits} {razbor_word(pack.credits)} — {pack.price_rub}₽ "
            f"({pack_price_per_report(pack)}₽/шт, −{pack_savings_percent(pack)}%)",
            f"▫️ {pack.credits} {razbor_word(pack.credits)} — {pack.price_rub}{CURRENCY} "
            f"({pack_price_per_report(pack)}{CURRENCY} each, −{pack_savings_percent(pack)}%)",
        ))
    return lines


SHOP_SCREEN_TEXT = (
    t(
        "💳 Botmaxxer — AI-анализ лица\n\n"
        "Полный разбор внешности по фото: подробные метрики лица, аннотации "
        "прямо на твоём фото и персональные рекомендации. Отчёт приходит в чат "
        "сразу после оплаты.\n\n"
        "Стоимость:\n",
        "💳 Face Verdict — AI face rating\n\n"
        "A full breakdown of your face from a photo: detailed metrics, annotations "
        "drawn on your own photo and personalized recommendations. The report "
        "arrives in this chat right after payment.\n\n"
        "Prices:\n",
    )
    + "\n".join(_price_list_lines())
    + "\n\n"
    + t("📄 Условия, возврат и реквизиты — /terms", "📄 Terms, refunds and seller details — /terms")
)

# Shown when YOOKASSA_SHOP_ID/YOOKASSA_SECRET_KEY are unset (see
# telegram_bot/config.py) -- lets the rest of the bot (analysis, /shop, the
# free preview) keep working before those are configured or if they're ever
# unset again.
PAYMENTS_COMING_SOON_TEXT = (
    "Оплата картой скоро будет доступна — сейчас мы подключаем платёжную "
    "систему. Загляните позже 🙏"
)

PENDING_PURCHASE_EXPIRED_TEXT = (
    "Не нашёл свежий анализ для оплаты — пришли фото ещё раз, чтобы получить "
    "результат и купить полный разбор."
)
PAYMENT_LINK_TEXT = "Ссылка на оплату готова — после оплаты отчёт придёт сюда автоматически."
PAYMENT_CREATION_FAILED_TEXT = "Не удалось создать платёж. Попробуй ещё раз через пару минут."

# Prepaid bundles ("пакеты разборов") -- see keyboards.PACKS.
CREDIT_SPENT_TEXT = "✅ Разбор открыт. Осталось на балансе: {left}."
PACK_PAYMENT_LINK_TEXT = "Ссылка на оплату пакета готова — после оплаты баланс пополнится автоматически."
PACK_PAID_TEXT = (
    "✅ Оплата прошла — на баланс зачислено {credits} {word}.\n"
    "Теперь на балансе: {balance}.\n\n"
    "Пришли фото (📸 Новая оценка) — результат откроется одним нажатием, без оплаты."
)
PACK_PAID_UNLOCKING_TEXT = (
    "✅ Оплата прошла — на баланс зачислено {credits} {word}.\n"
    "Открываю твой разбор — 1 списан, осталось на балансе: {left}."
)
# Longest a pack payment is polled for after creation. Far longer than the
# single-report flow's 20 min because a pack has no expiring AnalysisResult
# to protect -- see history.pending_pack_payments and resume_pack_payment_polls
# for what happens if the bot restarts mid-payment.
PACK_PAYMENT_POLL_WINDOW = timedelta(minutes=60)

# _poll_payment_and_deliver has no webhook to react to instantly (this bot
# only does Telegram long polling, no HTTP server -- see
# yookassa_client.py's module docstring) -- 5s balances "notice a real
# payment reasonably fast" against hammering ЮKassa's API for a payment
# that, realistically, takes at least the time to type in a card number.
_PAYMENT_POLL_INTERVAL_SECONDS = 5.0

# Phase 15: a forged, hand-crafted, or stale (pre-restart) callback_data
# string is never trusted to parse cleanly -- see _parse_callback_int/
# _parse_callback_two_ints below and Phase 15 sec.6.
INVALID_CALLBACK_TEXT = "Не удалось обработать запрос. Попробуй ещё раз через /history."


def _format_history_saved_at(created_at_iso: str) -> str:
    try:
        dt = datetime.fromisoformat(created_at_iso)
    except ValueError:
        return created_at_iso
    return dt.strftime(t("%d.%m.%Y — %H:%M", "%Y-%m-%d — %H:%M"))


def _pluralize_ru(n: int, one: str, few: str, many: str) -> str:
    """Standard Russian plural-form selection (1 оценка / 2 оценки / 5
    оценок) -- the 11-14 exception (always the 'many' form) applies
    regardless of the last digit, per standard Russian grammar."""
    n_abs = abs(n) % 100
    last_digit = n_abs % 10
    if 11 <= n_abs <= 14:
        return many
    if last_digit == 1:
        return one
    if 2 <= last_digit <= 4:
        return few
    return many


def _format_history_tier(psl_tier: Optional[str]) -> str:
    return psl_tier_label_ru(psl_tier)


def _format_history_score(overall_score: Optional[float]) -> str:
    return f"{overall_score:.1f}/100" if overall_score is not None else t("н/д", "n/a")


def _format_history_page_text(records: list[AnalysisRecord], total: int, page: int) -> str:
    noun = t(_pluralize_ru(total, "оценка", "оценки", "оценок"), "rating" if total == 1 else "ratings")
    lines = [t(f"📚 Мои оценки\n\nУ тебя сохранено: {total} {noun}.", f"📚 My ratings\n\nSaved: {total} {noun}.")]
    start_index = page * HISTORY_PAGE_SIZE
    for offset, record in enumerate(records, start=1):
        n = start_index + offset
        lines.append(
            f"\n{n}. {_format_history_saved_at(record.created_at)}\n"
            f"   {t('Оценка', 'Score')}: {_format_history_score(record.overall_score)}\n"
            f"   PSL: {_format_history_tier(record.psl_tier)}"
        )
    return "\n".join(lines)


def _format_compare_select_text(records: list[AnalysisRecord], page: int, header: str) -> str:
    lines = [header]
    start_index = page * HISTORY_PAGE_SIZE
    for offset, record in enumerate(records, start=1):
        n = start_index + offset
        lines.append(
            f"\n{n}. {_format_history_saved_at(record.created_at)} — "
            f"{t('Оценка', 'Score')} {_format_history_score(record.overall_score)} — PSL {_format_history_tier(record.psl_tier)}"
        )
    return "\n".join(lines)


def _format_comparison_summary(comparison: ComparisonResult) -> str:
    if comparison.old_score is not None and comparison.new_score is not None:
        score_block = t(
            f"Оценка:\n{comparison.old_score:.1f} → {comparison.new_score:.1f}\n"
            f"Изменение оценки: {comparison.score_delta:+.1f}",
            f"Score:\n{comparison.old_score:.1f} → {comparison.new_score:.1f}\n"
            f"Score change: {comparison.score_delta:+.1f}",
        )
    else:
        score_block = t("Оценка: недостаточно данных для сравнения", "Score: not enough data to compare")
    psl_block = f"PSL:\n{_format_history_tier(comparison.old_psl_tier)} → {_format_history_tier(comparison.new_psl_tier)}"
    counts_block = t(
        f"Показателей улучшилось: {comparison.improved_count}\n"
        f"Без изменений: {comparison.unchanged_count}\n"
        f"Ухудшилось: {comparison.worsened_count}",
        f"Metrics improved: {comparison.improved_count}\n"
        f"Unchanged: {comparison.unchanged_count}\n"
        f"Got worse: {comparison.worsened_count}",
    )
    if comparison.unavailable_count:
        counts_block += t(
            f"\nНедоступно для сравнения: {comparison.unavailable_count}",
            f"\nNot available for comparison: {comparison.unavailable_count}",
        )
    return t(
        f"📊 Сравнение готово\n\n{score_block}\n\n{psl_block}\n\n{counts_block}\n\nФормирую подробный отчёт...",
        f"📊 Comparison ready\n\n{score_block}\n\n{psl_block}\n\n{counts_block}\n\nBuilding the detailed report...",
    )


def _format_recommendations_summary(result: AnalysisResult, recommendations: RecommendationResult) -> str:
    score = result.psl.score_0_100 if result.psl is not None else None
    tier = result.psl.tier_label if result.psl is not None else None
    lines = [RECOMMENDATIONS_HEADER, ""]
    score_label = t("Оценка", "Score")
    lines.append(f"{score_label}: {score:.1f}/100" if score is not None else f"{score_label}: {t('н/д', 'n/a')}")
    lines.append(f"PSL: {_format_history_tier(tier)}")
    if recommendations.priorities:
        lines.append("")
        lines.append(RECOMMENDATIONS_PRIORITIES_HEADER)
        for item in recommendations.priorities:
            lines.append(f"{item.priority}. {item.title}")
    if recommendations.strengths:
        lines.append("")
        lines.append(RECOMMENDATIONS_STRENGTHS_HEADER)
        for item in recommendations.strengths:
            lines.append(f"• {item.title}")
    return "\n".join(lines)


def _format_free_preview(price: int = PRICE_FULL_REPORT_RUB, credits: int = 0) -> str:
    """Monetization: the caption under the blurred preview card -- pure
    sales copy, no result data (see FREE_PREVIEW_UNLOCK_TEXT). `price` and
    `credits` are display-only (see _price_for_user / history.get_credits):
    they pick which offer line to show, never what's actually charged."""
    lines = [FREE_PREVIEW_HEADER, "", FREE_PREVIEW_UNLOCK_TEXT, ""]
    if credits > 0:
        lines.append(FREE_PREVIEW_CREDITS_LINE.format(credits=credits, word=razbor_word(credits)))
    else:
        if price < PRICE_FULL_REPORT_RUB:
            lines.append(FREE_PREVIEW_DISCOUNT_LINE.format(price=price, full=PRICE_FULL_REPORT_RUB))
        lines.append(FREE_PREVIEW_PACKS_LINE.format(percent=max(pack_savings_percent(p) for p in PACKS)))
    return "\n".join(lines)


def _prompt_for_state(session: Session) -> tuple[str, Optional[InlineKeyboardMarkup]]:
    if session.state == UserState.WAITING_FOR_CONSENT:
        return CONSENT_TEXT, consent_keyboard()
    if session.state == UserState.WAITING_FOR_SEX:
        return SEX_PROMPT_TEXT, sex_selection_keyboard()
    if session.state == UserState.WAITING_FOR_FRONT:
        return WAITING_FOR_FRONT_HINT, None
    if session.state == UserState.WAITING_FOR_PROFILE:
        return WAITING_FOR_PROFILE_HINT, waiting_for_profile_keyboard()
    return ALREADY_PROCESSING_TEXT, None


def _parse_callback_int(data: Optional[str]) -> Optional[int]:
    """Defensive parse for a single trailing int in callback_data (e.g.
    'history:view:42') -- a forged, hand-edited, or stale callback (a
    button from before a bot restart/redeploy, or a crafted Bot API
    request) must never raise inside a handler. Returns None on ANY
    malformed input (non-numeric, empty, missing) rather than letting
    int()/ValueError escape -- see Phase 15 sec.6. Deliberately does NOT
    reject negative/huge-but-numeric values here: those parse fine and are
    already handled safely and uniformly by the ownership-scoped DB lookup
    downstream (returns 'not found', see telegram_bot/history.py)."""
    if not data:
        return None
    try:
        return int(data.rsplit(":", 1)[-1])
    except ValueError:
        return None


def _parse_callback_two_ints(data: Optional[str]) -> Optional[tuple[int, int]]:
    """Same, for callback_data carrying TWO trailing ints
    ('history:cmp2:<older_id>:<newer_id>' / 'history:cmp2p:<older_id>:<page>')
    -- tolerates any number of parts (a malformed split is not an error
    here, just an unparseable callback), only the last two matter."""
    if not data:
        return None
    parts = data.split(":")
    if len(parts) < 2:
        return None
    try:
        return int(parts[-2]), int(parts[-1])
    except ValueError:
        return None


async def _safe_edit(message: Message, text: str, reply_markup: Optional[InlineKeyboardMarkup] = None) -> None:
    """Progress-message editing is a UX nicety, not a correctness
    requirement -- Telegram can reject an edit (e.g. 'message is not
    modified', message deleted by the user) and that must never break the
    surrounding analysis flow."""
    try:
        await message.edit_text(text, reply_markup=reply_markup)
    except Exception:
        logger.debug("event=progress_edit_failed", exc_info=True)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

async def _fast_forward_past_consent_if_already_given(session: Session, db_path: Path, user_id: int) -> bool:
    """A session sitting at WAITING_FOR_CONSENT is not necessarily a user
    who has never consented -- /cancel (SessionManager.clear) or a bot
    restart discards the in-memory Session entirely, so the NEXT session
    created for a returning, already-consented user also defaults to
    WAITING_FOR_CONSENT (see session.py). Consent itself is a persisted
    SQLite fact (telegram_bot.history.has_given_consent/record_consent),
    so it survives that -- this checks the DB and, if consent is already
    on file for the current policy version, advances the session straight
    to WAITING_FOR_SEX without re-prompting. Returns True if the session
    is now past the gate (caller may proceed), False if the caller must
    still show the consent prompt."""
    if history.has_given_consent(db_path, user_id, current_policy_version=CONSENT_POLICY_VERSION):
        session.state = UserState.WAITING_FOR_SEX
        return True
    return False


async def _consent_or_sex_prompt(message: Message, sessions: SessionManager, db_path: Path, user_id: int) -> None:
    """Shared by cmd_start/cmd_restart/cb_restart/cb_start_analysis: a
    freshly (re)created session's very first prompt is the consent screen
    UNLESS this user already has an on-file, current-policy-version consent
    record in SQLite -- a returning user is never asked again. Session.state
    defaults to WAITING_FOR_CONSENT (see session.py); this function is what
    actually fast-forwards a consenting-already user's session straight to
    WAITING_FOR_SEX so the rest of the flow (handle_photo,
    _dispatch_incoming_image, etc.) doesn't need its own consent check."""
    session = sessions.get_or_create(user_id)
    if await _fast_forward_past_consent_if_already_given(session, db_path, user_id):
        await message.answer(SEX_PROMPT_TEXT, reply_markup=sex_selection_keyboard())
    else:
        session.state = UserState.WAITING_FOR_CONSENT
        await message.answer(CONSENT_TEXT, reply_markup=consent_keyboard())


_SOURCE_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,40}")


def _clean_source(raw: Optional[str]) -> Optional[str]:
    """The payload of /start <payload> (a t.me/<bot>?start=<payload> link)
    -- only short, plain tokens are kept; anything else (a user typing junk
    after /start) is ignored rather than stored."""
    if not raw:
        return None
    raw = raw.strip()
    return raw if _SOURCE_PATTERN.fullmatch(raw) else None


@router.message(CommandStart())
async def cmd_start(
    message: Message, sessions: SessionManager, db_path: Path, command: Optional[CommandObject] = None,
) -> None:
    user_id = message.from_user.id
    source = _clean_source(command.args if command is not None else None)
    if source is not None:
        try:
            if history.record_source(db_path, user_id, source):
                logger.info("user_id=%s event=start_source source=%s", user_id, source)
        except Exception:
            logger.exception("user_id=%s event=start_source_failed", user_id)  # never break /start over analytics
    session = sessions.get(user_id)
    if session is not None and session.front_image is not None:
        logger.info("user_id=%s event=start_resume_prompt", user_id)
        await message.answer(RESUME_TEXT, reply_markup=resume_keyboard())
        await message.answer(MAIN_MENU_HINT_TEXT, reply_markup=main_menu_keyboard())
        return
    sessions.reset(user_id)
    logger.info("user_id=%s event=start", user_id)
    await message.answer(START_TEXT, reply_markup=start_keyboard())
    # Phase 19 sec.2: persistent main-navigation menu -- a separate message
    # because a single sendMessage can only carry one reply_markup (see
    # MAIN_MENU_HINT_TEXT's docstring above).
    await message.answer(MAIN_MENU_HINT_TEXT, reply_markup=main_menu_keyboard())


@router.message(Command("restart"))
async def cmd_restart(message: Message, sessions: SessionManager, db_path: Path) -> None:
    user_id = message.from_user.id
    sessions.reset(user_id)
    logger.info("user_id=%s event=restart", user_id)
    await message.answer(RESTART_TEXT)
    await _consent_or_sex_prompt(message, sessions, db_path, user_id)


@router.message(Command("privacy"))
async def cmd_privacy(message: Message) -> None:
    logger.info("user_id=%s event=privacy_viewed", message.from_user.id)
    await message.answer(PRIVACY_TEXT)


TERMS_REFUND_TEXT = (
    "Возврат и отказ от услуги:\n"
    "• Отчёт формируется автоматически и отправляется в чат сразу после оплаты.\n"
    "• Если оплата прошла, а отчёт не пришёл или пришёл повреждённым и получить его повторно не удалось — "
    "вернём полную стоимость. Напиши в поддержку в течение 14 дней после оплаты и укажи время платежа.\n"
    "• Разборы из пакета, которые ты ещё не открыл, можно вернуть: стоимость неиспользованных разборов "
    "возвращается по заявке в поддержку в течение 14 дней после оплаты пакета.\n"
    "• После того как отчёт получен, услуга считается оказанной в полном объёме — возврат за него не производится.\n"
    "• Возврат делается тем же способом, которым была оплата, в срок до 10 рабочих дней после одобрения заявки."
)


def _terms_text() -> str:
    """The /terms screen: who the seller is, what is sold and for how much,
    how delivery works, and the refund procedure -- the items a payment
    processor checks on the connected resource before activating a shop.
    Seller requisites come from env (config.SELLER_*) and any that are unset
    are omitted rather than shown as a placeholder."""
    seller = [t("📄 Условия оказания услуг", "📄 Terms of service"), "", t("Исполнитель:", "Seller:")]
    if bot_config.SELLER_NAME:
        seller.append(t(
            f"{bot_config.SELLER_NAME}, самозанятый (плательщик налога на профессиональный доход)",
            f"{bot_config.SELLER_NAME}, self-employed individual (Russia)",
        ))
    if bot_config.SELLER_INN:
        seller.append(t(f"ИНН: {bot_config.SELLER_INN}", f"Tax ID (INN): {bot_config.SELLER_INN}"))
    if bot_config.SELLER_EMAIL:
        seller.append(f"E-mail: {bot_config.SELLER_EMAIL}")
    seller.append(t(f"Поддержка в Telegram: {SUPPORT_USERNAME}", f"Support on Telegram: {SUPPORT_USERNAME}"))

    sections = [
        "\n".join(seller),
        t(
            "Услуга:\nAI-анализ лица по фотографии: итоговая оценка, разбор по категориям, метрики с аннотациями на "
            "фото и рекомендации. Результат носит развлекательный характер и не является медицинской или научной оценкой.",
            "Service:\nAI face analysis from a photo: an overall score, a breakdown by category, metrics annotated on "
            "your photo and recommendations. The result is for entertainment and is not a medical or scientific "
            "assessment.",
        ),
        t("Стоимость (цены в рублях):\n", f"Prices (in Telegram Stars, {CURRENCY}):\n") + "\n".join(_price_list_lines()),
        t(
            "Оплата и получение:\nОплата банковской картой на защищённой странице платёжного сервиса. Полный отчёт "
            "(изображение и HTML-файл) отправляется в этот чат автоматически сразу после подтверждения оплаты.",
            "Payment and delivery:\nPayment is made in Telegram Stars inside this chat. The full report (an image "
            "and an HTML file) is sent to this chat automatically right after the payment is confirmed.",
        ),
        TERMS_REFUND_TEXT,
        t("Персональные данные и удаление истории — /privacy.", "Personal data and deleting your history — /privacy."),
    ]
    return "\n\n".join(sections)


@router.message(Command("terms"))
async def cmd_terms(message: Message) -> None:
    logger.info("user_id=%s event=terms_viewed", message.from_user.id)
    await message.answer(_terms_text())


@router.message(Command("deletemydata"))
async def cmd_delete_my_data(message: Message) -> None:
    logger.info("user_id=%s event=delete_all_prompt", message.from_user.id)
    await message.answer(DELETE_ALL_CONFIRM_TEXT, reply_markup=delete_all_confirm_keyboard())


@router.callback_query(F.data == CB_DELETE_ALL_YES)
async def cb_delete_all_yes(callback: CallbackQuery, sessions: SessionManager, db_path: Path) -> None:
    await callback.answer()
    user_id = callback.from_user.id
    deleted_count = await asyncio.to_thread(history.delete_all_analyses, db_path, user_id)
    await asyncio.to_thread(history.delete_consent, db_path, user_id)
    sessions.reset(user_id)
    logger.info("user_id=%s event=delete_all_confirmed deleted_count=%s", user_id, deleted_count)
    await callback.message.edit_text(DELETE_ALL_DONE_TEXT)


@router.callback_query(F.data == CB_DELETE_ALL_NO)
async def cb_delete_all_no(callback: CallbackQuery) -> None:
    await callback.answer()
    logger.info("user_id=%s event=delete_all_cancelled", callback.from_user.id)
    await callback.message.edit_text(HISTORY_DELETE_CANCELLED_TEXT)


@router.callback_query(F.data == CB_CONSENT_AGREE)
async def cb_consent_agree(callback: CallbackQuery, sessions: SessionManager, db_path: Path) -> None:
    await callback.answer()
    user_id = callback.from_user.id
    session = sessions.get_or_create(user_id)
    if session.state != UserState.WAITING_FOR_CONSENT:
        return  # stale/duplicate tap, same guard style as _accept_sex below
    await asyncio.to_thread(history.record_consent, db_path, user_id, policy_version=CONSENT_POLICY_VERSION)
    session.state = UserState.WAITING_FOR_SEX
    logger.info("user_id=%s event=consent_given policy_version=%s", user_id, CONSENT_POLICY_VERSION)
    await callback.message.answer(SEX_PROMPT_TEXT, reply_markup=sex_selection_keyboard())


@router.message(Command("cancel"))
async def cmd_cancel(message: Message, sessions: SessionManager) -> None:
    user_id = message.from_user.id
    sessions.clear(user_id)
    logger.info("user_id=%s event=cancel", user_id)
    await message.answer(CANCEL_TEXT, reply_markup=cancel_keyboard())


@router.message(Command("skip"))
async def cmd_skip(
    message: Message, sessions: SessionManager, extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock,
    db_path: Path, pending_purchases: PendingPurchaseStore, analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    await _continue_front_only(
        message.from_user.id, message, sessions, extractor, extractor_lock, db_path, pending_purchases,
        analysis_rate_limiter=analysis_rate_limiter,
    )


@router.message(Command("history"))
async def cmd_history(message: Message, db_path: Path) -> None:
    await _send_history_page(message, message.from_user.id, db_path, page=0)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    logger.info("user_id=%s event=help", message.from_user.id)
    await message.answer(HELP_TEXT)


@router.message(Command("compare"))
async def cmd_compare(message: Message, db_path: Path) -> None:
    await _send_compare_start(message, message.from_user.id, db_path)


async def _send_shop_screen(message: Message) -> None:
    """Deliberately independent of Session/db_path/any prior analysis --
    reachable cold, right after /start, with no photo ever sent. This is
    also the exact screen Telegram's payment-provider verification form
    asks for a screenshot of (product description + a fixed price + a buy
    button), so it must work standalone, not as a step inside the analysis
    flow."""
    logger.info("user_id=%s event=shop_viewed", message.from_user.id)
    await message.answer(SHOP_SCREEN_TEXT, reply_markup=shop_keyboard())


@router.message(Command("shop"))
async def cmd_shop(message: Message) -> None:
    await _send_shop_screen(message)


# ---------------------------------------------------------------------------
# Phase 19 sec.2: persistent main-menu (ReplyKeyboardMarkup) button
# handlers -- each reuses an EXISTING command's logic, never a copy of it.
# Must be registered before the F.photo / catch-all handlers further down
# so these exact-text messages aren't swallowed by handle_other.
# ---------------------------------------------------------------------------

@router.message(F.text == MENU_NEW_ANALYSIS_TEXT)
async def menu_new_analysis(message: Message, sessions: SessionManager, db_path: Path) -> None:
    await cmd_restart(message, sessions, db_path)


@router.message(F.text == MENU_HISTORY_TEXT)
async def menu_history(message: Message, db_path: Path) -> None:
    await cmd_history(message, db_path)


@router.message(F.text == MENU_COMPARE_TEXT)
async def menu_compare(message: Message, db_path: Path) -> None:
    await _send_compare_start(message, message.from_user.id, db_path)


@router.message(F.text == MENU_HELP_TEXT)
async def menu_help(message: Message) -> None:
    await cmd_help(message)


@router.message(F.text == MENU_SHOP_TEXT)
async def menu_shop(message: Message) -> None:
    await _send_shop_screen(message)


# ---------------------------------------------------------------------------
# Callback (inline button) handlers
# ---------------------------------------------------------------------------

@router.callback_query(F.data == CB_START_ANALYSIS)
async def cb_start_analysis(callback: CallbackQuery, sessions: SessionManager, db_path: Path) -> None:
    await callback.answer()
    await _consent_or_sex_prompt(callback.message, sessions, db_path, callback.from_user.id)


@router.callback_query(F.data == CB_BUY_FULL_REPORT)
async def cb_buy_full_report(callback: CallbackQuery, pending_purchases: PendingPurchaseStore, db_path: Path) -> None:
    """Monetization: tapping Buy (from BOTH the free-preview keyboard and
    the /shop keyboard -- same callback_data, see
    keyboards.free_preview_keyboard/shop_keyboard) creates a real ЮKassa
    payment via direct API integration (telegram_bot/yookassa_client.py)
    once YOOKASSA_SHOP_ID/YOOKASSA_SECRET_KEY are set. With either unset,
    falls back to PAYMENTS_COMING_SOON_TEXT so the rest of the bot keeps
    working.

    Direct API integration, NOT Telegram's built-in send_invoice -- see
    telegram_bot/config.py's YOOKASSA_SHOP_ID docstring for why (Telegram
    Payments returned an opaque "contact your manager" card-payment error
    for every card, direct API surfaces ЮKassa's own status/error instead).
    The buyer pays on ЮKassa's own hosted page (confirmation.type=redirect)
    and is redirected back to the bot afterward; since this bot has no HTTP
    server to receive ЮKassa's webhook, confirmation is done by polling
    (see _poll_payment_and_deliver) rather than a webhook receiver."""
    await callback.answer()
    user_id = callback.from_user.id

    # Content-marketing bypass: whitelisted admin IDs (ADMIN_USER_IDS in
    # .env) get the exact same HTML report a paying customer would, with no
    # ЮKassa payment created at all -- lets the operator generate real
    # report screenshots/videos for ads without paying themselves each time.
    # Checked first so it works regardless of whether ЮKassa is configured.
    if user_id in bot_config.ADMIN_USER_IDS:
        result = pending_purchases.pop_if_valid(user_id)
        if result is None:
            logger.info("user_id=%s event=admin_bypass_no_pending_analysis", user_id)
            await callback.message.answer(PENDING_PURCHASE_EXPIRED_TEXT)
            return
        try:
            await _deliver_html_report_by_user_id(callback.bot, user_id, result)
            logger.info("user_id=%s event=admin_free_report_delivered", user_id)
        except Exception:
            logger.exception("user_id=%s event=admin_free_report_failed", user_id)
            await callback.message.answer(REPORT_ERROR_TEXT)
        return

    # Prepaid balance: a user holding credits (bought via a pack, see
    # cb_buy_pack) opens the report by spending one -- no payment involved,
    # so this also works with ЮKassa unconfigured. The credit is taken
    # atomically BEFORE delivery and handed back if delivery can't happen,
    # so a failure never costs the user a credit for nothing.
    if history.get_credits(db_path, user_id) > 0:
        if pending_purchases.peek(user_id) is None:
            logger.info("user_id=%s event=credit_unlock_no_pending_analysis", user_id)
            await callback.message.answer(PENDING_PURCHASE_EXPIRED_TEXT)
            return
        if history.consume_credit(db_path, user_id):
            result = pending_purchases.pop_if_valid(user_id)
            if result is None:
                history.add_credits(db_path, user_id, 1)
                await callback.message.answer(PENDING_PURCHASE_EXPIRED_TEXT)
                return
            try:
                await _deliver_html_report_by_user_id(callback.bot, user_id, result)
                logger.info("user_id=%s event=credit_report_delivered", user_id)
                await callback.message.answer(
                    CREDIT_SPENT_TEXT.format(left=history.get_credits(db_path, user_id)),
                )
            except Exception:
                logger.exception("user_id=%s event=credit_report_failed", user_id)
                history.add_credits(db_path, user_id, 1)
                pending_purchases.put(user_id, result)
                await callback.message.answer(REPORT_ERROR_TEXT)
            return

    if bot_config.PAYMENT_PROVIDER == "stars":
        if pending_purchases.peek(user_id) is None:
            logger.info("user_id=%s event=buy_tapped_no_pending_analysis", user_id)
            await callback.message.answer(PENDING_PURCHASE_EXPIRED_TEXT)
            return
        await _send_stars_invoice(
            callback.bot, user_id, item_id=STARS_SINGLE_ID, credits=1, price=_price_for_user(db_path, user_id),
        )
        return

    if not bot_config.YOOKASSA_SHOP_ID or not bot_config.YOOKASSA_SECRET_KEY:
        logger.info("user_id=%s event=buy_tapped_payments_not_yet_live", user_id)
        await callback.message.answer(PAYMENTS_COMING_SOON_TEXT)
        return

    if pending_purchases.peek(user_id) is None:
        logger.info("user_id=%s event=buy_tapped_no_pending_analysis", user_id)
        await callback.message.answer(PENDING_PURCHASE_EXPIRED_TEXT)
        return

    bot_user = await callback.bot.get_me()
    return_url = f"https://t.me/{bot_user.username}"
    price = _price_for_user(db_path, user_id)
    try:
        payment = await yookassa_client.create_payment(
            shop_id=bot_config.YOOKASSA_SHOP_ID,
            secret_key=bot_config.YOOKASSA_SECRET_KEY,
            amount_rub=price,
            description=t("Полный разбор внешности — Botmaxxer", "Full face report — Face Verdict"),
            return_url=return_url,
        )
    except yookassa_client.YooKassaError:
        logger.exception("user_id=%s event=payment_creation_failed", user_id)
        await callback.message.answer(PAYMENT_CREATION_FAILED_TEXT)
        return

    if payment.confirmation_url is None:
        logger.error("user_id=%s event=payment_missing_confirmation_url payment_id=%s", user_id, payment.payment_id)
        await callback.message.answer(PAYMENT_CREATION_FAILED_TEXT)
        return

    logger.info("user_id=%s event=payment_created payment_id=%s amount_rub=%s", user_id, payment.payment_id, price)
    await callback.message.answer(
        PAYMENT_LINK_TEXT, reply_markup=payment_link_keyboard(payment.confirmation_url),
    )
    asyncio.create_task(
        _poll_payment_and_deliver(callback.bot, user_id, payment.payment_id, pending_purchases, db_path, price),
    )


async def _poll_payment_and_deliver(
    bot: Bot, user_id: int, payment_id: str, pending_purchases: PendingPurchaseStore, db_path: Path, amount_rub: int,
) -> None:
    """Background task started right after a payment is created -- this bot
    has no HTTP server to receive ЮKassa's webhook, so confirmation is done
    by polling GET /payments/{id} instead (see yookassa_client.py's module
    docstring). Bounded by PENDING_PURCHASE_TTL (the same window the
    AnalysisResult itself is held for -- polling past that point would find
    a succeeded payment with nothing left to deliver, worse than stopping)
    at a fixed interval; a real success delivers the report immediately
    instead of waiting for the next tick to notice."""
    deadline = asyncio.get_running_loop().time() + PENDING_PURCHASE_TTL.total_seconds()
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(_PAYMENT_POLL_INTERVAL_SECONDS)
        try:
            status = await yookassa_client.get_payment_status(
                shop_id=bot_config.YOOKASSA_SHOP_ID, secret_key=bot_config.YOOKASSA_SECRET_KEY, payment_id=payment_id,
            )
        except yookassa_client.YooKassaError:
            logger.exception("user_id=%s event=payment_status_check_failed payment_id=%s", user_id, payment_id)
            continue

        if status == "succeeded":
            logger.info("user_id=%s event=payment_confirmed payment_id=%s", user_id, payment_id)
            # Recorded as soon as the money is confirmed moved, regardless of
            # whether delivery below succeeds -- a delivery failure (network
            # hiccup, card rendering bug) must never let the SAME real
            # payment re-claim the first-purchase discount on a retry.
            try:
                history.record_purchase(db_path, user_id, amount_rub=amount_rub)
            except Exception:
                logger.exception("user_id=%s event=purchase_record_failed payment_id=%s", user_id, payment_id)
            result = pending_purchases.pop_if_valid(user_id)
            if result is None:
                logger.info("user_id=%s event=pending_purchase_missing_after_payment payment_id=%s", user_id, payment_id)
                await bot.send_message(user_id, PENDING_PURCHASE_EXPIRED_TEXT)
                return
            try:
                await _deliver_html_report_by_user_id(bot, user_id, result)
                logger.info("user_id=%s event=paid_report_sent payment_id=%s", user_id, payment_id)
            except Exception:
                logger.exception("user_id=%s event=paid_report_failed payment_id=%s", user_id, payment_id)
                await bot.send_message(user_id, REPORT_ERROR_TEXT)
            return

        if status == "canceled":
            logger.info("user_id=%s event=payment_canceled payment_id=%s", user_id, payment_id)
            return

    logger.info("user_id=%s event=payment_poll_timed_out payment_id=%s", user_id, payment_id)


def _packs_screen_text(credits: int) -> str:
    price_lines = _price_list_lines()  # [single, first-purchase, *packs]
    lines = [
        t("📦 Пакеты разборов", "📦 Report bundles"),
        "",
        t("Чем больше берёшь — тем дешевле каждый разбор:", "The more you buy, the cheaper each report:"),
        "",
        *price_lines[:1],
        *price_lines[2:],
        "",
        t(f"💰 На балансе: {credits} {razbor_word(credits)}", f"💰 Balance: {credits} {razbor_word(credits)}"),
        t(
            "Разборы не сгорают — списывается по одному, когда открываешь результат.",
            "Reports never expire — one is spent each time you unlock a result.",
        ),
    ]
    return "\n".join(lines)


@router.callback_query(F.data == CB_SHOW_PACKS)
async def cb_show_packs(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    user_id = callback.from_user.id
    logger.info("user_id=%s event=packs_viewed", user_id)
    await callback.message.answer(
        _packs_screen_text(history.get_credits(db_path, user_id)), reply_markup=packs_keyboard(),
    )


@router.callback_query(F.data.startswith(CB_BUY_PACK_PREFIX))
async def cb_buy_pack(callback: CallbackQuery, pending_purchases: PendingPurchaseStore, db_path: Path) -> None:
    """Buying a prepaid bundle: same ЮKassa redirect flow as a single report,
    but the payment is recorded in the DB first (history.pending_pack_payments)
    so a bot restart while the buyer is on ЮKassa's page can't lose their
    credits -- see resume_pack_payment_polls. The pack is looked up by id in
    keyboards.PACKS_BY_ID; the price charged always comes from THERE, never
    from anything in the callback_data."""
    await callback.answer()
    user_id = callback.from_user.id
    pack = PACKS_BY_ID.get(callback.data[len(CB_BUY_PACK_PREFIX):])
    if pack is None:
        await callback.message.answer(INVALID_CALLBACK_TEXT)
        return

    if bot_config.PAYMENT_PROVIDER == "stars":
        await _send_stars_invoice(
            callback.bot, user_id, item_id=pack.pack_id, credits=pack.credits, price=pack.price_rub,
        )
        return

    if not bot_config.YOOKASSA_SHOP_ID or not bot_config.YOOKASSA_SECRET_KEY:
        logger.info("user_id=%s event=pack_tapped_payments_not_yet_live", user_id)
        await callback.message.answer(PAYMENTS_COMING_SOON_TEXT)
        return

    bot_user = await callback.bot.get_me()
    try:
        payment = await yookassa_client.create_payment(
            shop_id=bot_config.YOOKASSA_SHOP_ID,
            secret_key=bot_config.YOOKASSA_SECRET_KEY,
            amount_rub=pack.price_rub,
            description=t(
                f"Пакет: {pack.credits} {razbor_word(pack.credits)} — Botmaxxer",
                f"Bundle: {pack.credits} {razbor_word(pack.credits)} — Face Verdict",
            ),
            return_url=f"https://t.me/{bot_user.username}",
        )
    except yookassa_client.YooKassaError:
        logger.exception("user_id=%s event=pack_payment_creation_failed pack=%s", user_id, pack.pack_id)
        await callback.message.answer(PAYMENT_CREATION_FAILED_TEXT)
        return

    if payment.confirmation_url is None:
        logger.error("user_id=%s event=pack_payment_missing_confirmation_url payment_id=%s", user_id, payment.payment_id)
        await callback.message.answer(PAYMENT_CREATION_FAILED_TEXT)
        return

    history.create_pending_pack_payment(
        db_path, payment_id=payment.payment_id, telegram_user_id=user_id, pack_id=pack.pack_id,
        credits=pack.credits, amount_rub=pack.price_rub,
    )
    logger.info(
        "user_id=%s event=pack_payment_created payment_id=%s pack=%s amount_rub=%s",
        user_id, payment.payment_id, pack.pack_id, pack.price_rub,
    )
    await callback.message.answer(
        PACK_PAYMENT_LINK_TEXT, reply_markup=payment_link_keyboard(payment.confirmation_url),
    )
    asyncio.create_task(_poll_pack_payment(callback.bot, payment.payment_id, pending_purchases, db_path))


async def _poll_pack_payment(
    bot: Bot, payment_id: str, pending_purchases: PendingPurchaseStore, db_path: Path,
) -> None:
    """Background poller for ONE pack payment (see _poll_payment_and_deliver
    for why polling and not a webhook). Ends on a final ЮKassa status or
    after PACK_PAYMENT_POLL_WINDOW; a payment still unpaid then simply stays
    'pending' in the DB and is picked up again by resume_pack_payment_polls
    if the bot restarts within the resume window."""
    deadline = asyncio.get_running_loop().time() + PACK_PAYMENT_POLL_WINDOW.total_seconds()
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(_PAYMENT_POLL_INTERVAL_SECONDS)
        try:
            status = await yookassa_client.get_payment_status(
                shop_id=bot_config.YOOKASSA_SHOP_ID, secret_key=bot_config.YOOKASSA_SECRET_KEY, payment_id=payment_id,
            )
        except yookassa_client.YooKassaError:
            logger.exception("event=pack_payment_status_check_failed payment_id=%s", payment_id)
            continue

        if status == "succeeded":
            await _finish_pack_payment(bot, payment_id, pending_purchases, db_path)
            return
        if status == "canceled":
            logger.info("event=pack_payment_canceled payment_id=%s", payment_id)
            history.cancel_pending_pack_payment(db_path, payment_id)
            return


async def _finish_pack_payment(
    bot: Bot, payment_id: str, pending_purchases: PendingPurchaseStore, db_path: Path,
) -> None:
    """Credits the buyer for a confirmed pack payment. Idempotent: the
    claim (history.claim_pending_pack_payment) succeeds exactly once per
    payment, so the original poller and a post-restart resume can both
    reach this without double-crediting. If the buyer still has a fresh
    analysis waiting, one credit is spent immediately and the report
    delivered -- they just paid to see it, no second tap needed."""
    claimed = history.claim_pending_pack_payment(db_path, payment_id)
    if claimed is None:
        return
    user_id = claimed.telegram_user_id
    history.record_purchase(db_path, user_id, amount_rub=claimed.amount_rub)
    history.add_credits(db_path, user_id, claimed.credits)
    logger.info(
        "user_id=%s event=pack_payment_confirmed payment_id=%s credits=%s amount_rub=%s",
        user_id, payment_id, claimed.credits, claimed.amount_rub,
    )
    word = razbor_word(claimed.credits)

    result = pending_purchases.pop_if_valid(user_id)
    if result is not None and history.consume_credit(db_path, user_id):
        left = history.get_credits(db_path, user_id)
        await bot.send_message(user_id, PACK_PAID_UNLOCKING_TEXT.format(credits=claimed.credits, word=word, left=left))
        try:
            await _deliver_html_report_by_user_id(bot, user_id, result)
            logger.info("user_id=%s event=pack_report_delivered payment_id=%s", user_id, payment_id)
        except Exception:
            logger.exception("user_id=%s event=pack_report_failed payment_id=%s", user_id, payment_id)
            history.add_credits(db_path, user_id, 1)
            pending_purchases.put(user_id, result)
            await bot.send_message(user_id, REPORT_ERROR_TEXT)
        return

    if result is not None:
        pending_purchases.put(user_id, result)
    balance = history.get_credits(db_path, user_id)
    await bot.send_message(
        user_id, PACK_PAID_TEXT.format(credits=claimed.credits, word=word, balance=f"{balance} {razbor_word(balance)}"),
    )


# How far back a still-pending pack payment is worth re-polling after a
# restart -- ЮKassa expires an unpaid payment on its own, so anything older
# than this is abandoned, not waiting.
_PACK_RESUME_MAX_AGE_SECONDS = 3 * 3600.0


def resume_pack_payment_polls(bot: Bot, pending_purchases: PendingPurchaseStore, db_path: Path) -> int:
    """Called once at startup (bot.py): re-attaches a poller to every pack
    payment still pending from before the restart, so a buyer who paid while
    the bot was being redeployed still gets their credits. Returns how many
    were resumed. No-op without ЮKassa credentials."""
    if not bot_config.YOOKASSA_SHOP_ID or not bot_config.YOOKASSA_SECRET_KEY:
        return 0
    pending = history.list_pending_pack_payments(db_path, max_age_seconds=_PACK_RESUME_MAX_AGE_SECONDS)
    for payment in pending:
        asyncio.create_task(_poll_pack_payment(bot, payment.payment_id, pending_purchases, db_path))
    return len(pending)


# ---------------------------------------------------------------------------
# Telegram Stars (the English bot's payment method, PAYMENT_PROVIDER=stars).
# No hosted checkout and nothing to poll: Telegram itself shows the payment
# sheet inside the chat, asks us to approve it (pre_checkout_query) and then
# sends a successful_payment message. Everything after that reuses the
# bundle machinery -- a single report is simply a bundle of ONE credit -- so
# crediting is already idempotent, survives restarts, and a payment made after
# the buyer's analysis expired still ends up as a credit instead of being lost.
# ---------------------------------------------------------------------------

STARS_PAYLOAD_PREFIX = "stars:"
STARS_SINGLE_ID = "single"


def _stars_item(payload: str) -> Optional[tuple[str, int, set[int]]]:
    """(item_id, credits, amounts we would ever have invoiced) for an invoice
    payload of ours, or None for anything else."""
    if not payload.startswith(STARS_PAYLOAD_PREFIX):
        return None
    item_id = payload[len(STARS_PAYLOAD_PREFIX):]
    if item_id == STARS_SINGLE_ID:
        return item_id, 1, {PRICE_FIRST_PURCHASE_RUB, PRICE_FULL_REPORT_RUB}
    pack = PACKS_BY_ID.get(item_id)
    if pack is None:
        return None
    return item_id, pack.credits, {pack.price_rub}


async def _send_stars_invoice(bot: Bot, chat_id: int, *, item_id: str, credits: int, price: int) -> None:
    """One invoice, priced in Stars (currency XTR, no provider token; Stars
    prices are whole stars, not minor units). The payload only says WHAT was
    bought -- what we credit and accept always comes from the server-side
    tables (_stars_item), never from the payload's contents."""
    if item_id == STARS_SINGLE_ID:
        title = t("Полный разбор", "Full report")
        description = t(
            "Полный разбор лица: все метрики с аннотациями на фото и рекомендации.",
            "Your full face report: every metric annotated on your photo, plus recommendations.",
        )
    else:
        title = t(f"{credits} {razbor_word(credits)}", f"{credits} {razbor_word(credits)}")
        description = t(
            f"Пакет из {credits} полных разборов — зачисляется на баланс.",
            f"A bundle of {credits} full reports — added to your balance.",
        )
    await bot.send_invoice(
        chat_id=chat_id, title=title, description=description, payload=f"{STARS_PAYLOAD_PREFIX}{item_id}",
        currency="XTR", prices=[LabeledPrice(label=title, amount=price)], provider_token="",
    )
    logger.info("user_id=%s event=stars_invoice_sent item=%s amount=%s", chat_id, item_id, price)


@router.pre_checkout_query()
async def on_pre_checkout(query: PreCheckoutQuery) -> None:
    """Telegram waits (10 s) for our yes/no before charging the buyer:
    approve only an invoice of ours, in Stars, for an amount we could have
    asked for."""
    item = _stars_item(query.invoice_payload)
    ok = item is not None and query.currency == "XTR" and query.total_amount in item[2]
    if not ok:
        logger.warning(
            "user_id=%s event=stars_pre_checkout_rejected payload=%r currency=%s amount=%s",
            query.from_user.id, query.invoice_payload, query.currency, query.total_amount,
        )
    await query.answer(ok=ok, error_message=None if ok else t(
        "Не удалось подтвердить платёж. Попробуй ещё раз.", "Couldn't confirm the payment. Please try again.",
    ))


@router.message(F.successful_payment)
async def on_successful_payment(message: Message, pending_purchases: PendingPurchaseStore, db_path: Path) -> None:
    payment = message.successful_payment
    user_id = message.from_user.id
    item = _stars_item(payment.invoice_payload)
    if payment.currency != "XTR" or item is None:
        logger.error(
            "user_id=%s event=stars_unknown_payment payload=%r currency=%s amount=%s charge_id=%s",
            user_id, payment.invoice_payload, payment.currency, payment.total_amount, payment.telegram_payment_charge_id,
        )
        return
    item_id, credits, _amounts = item
    charge_id = payment.telegram_payment_charge_id
    try:
        history.create_pending_pack_payment(
            db_path, payment_id=charge_id, telegram_user_id=user_id, pack_id=item_id, credits=credits,
            amount_rub=payment.total_amount,
        )
    except sqlite3.IntegrityError:
        logger.info("user_id=%s event=stars_payment_already_processed charge_id=%s", user_id, charge_id)
        return
    logger.info("user_id=%s event=stars_payment_received charge_id=%s item=%s amount=%s", user_id, charge_id, item_id, payment.total_amount)
    await _finish_pack_payment(message.bot, charge_id, pending_purchases, db_path)


@router.message(Command("paysupport"))
async def cmd_paysupport(message: Message) -> None:
    """Telegram requires every bot that takes payments to answer /paysupport
    with how to get help with a payment."""
    logger.info("user_id=%s event=paysupport_viewed", message.from_user.id)
    await message.answer(f"{TERMS_REFUND_TEXT}\n\n{SUPPORT_LINE}")


@router.message(Command("refund"))
async def cmd_refund(message: Message, command: CommandObject, db_path: Path) -> None:
    """Operator-only: /refund <telegram_payment_charge_id> returns a Stars
    payment to the buyer and takes back the credits it bought (as many as are
    still unspent). The charge id is what /paysupport requests and the bot's
    own logs (event=stars_payment_received) show."""
    if message.from_user.id not in bot_config.ADMIN_USER_IDS:
        return
    charge_id = (command.args or "").strip()
    if not charge_id:
        await message.answer("Usage: /refund <telegram_payment_charge_id>")
        return
    payment = history.get_completed_pack_payment(db_path, charge_id)
    if payment is None:
        await message.answer("No credited payment with that id (unknown, still pending, or already refunded).")
        return
    try:
        await message.bot.refund_star_payment(user_id=payment.telegram_user_id, telegram_payment_charge_id=charge_id)
    except Exception as exc:
        logger.exception("user_id=%s event=stars_refund_failed charge_id=%s", message.from_user.id, charge_id)
        await message.answer(f"Telegram refused the refund: {type(exc).__name__}. Nothing was changed.")
        return
    history.mark_pack_payment_refunded(db_path, charge_id)
    removed = history.remove_credits(db_path, payment.telegram_user_id, payment.credits)
    logger.info(
        "user_id=%s event=stars_refunded charge_id=%s buyer=%s amount=%s credits_removed=%s",
        message.from_user.id, charge_id, payment.telegram_user_id, payment.amount_rub, removed,
    )
    await message.answer(
        f"Refunded {payment.amount_rub}⭐ to user {payment.telegram_user_id}; "
        f"{removed} of the {payment.credits} credit(s) it bought were still unspent and were taken back."
    )


async def _send_photo_instructions(chat: Message, user_id: int) -> None:
    """Best-effort visual onboarding (see PHOTO_INSTRUCTIONS_IMAGE's
    docstring) -- a missing/unreadable image file must never block the
    actual analysis flow, only the instructional nicety on top of it, so
    any failure here is logged and swallowed rather than propagated."""
    try:
        await chat.answer_photo(FSInputFile(PHOTO_INSTRUCTIONS_IMAGE), caption=PHOTO_INSTRUCTIONS_CAPTION)
    except Exception:
        logger.exception("user_id=%s event=photo_instructions_failed", user_id)


async def _accept_sex(callback: CallbackQuery, sessions: SessionManager, sex: str) -> None:
    """Shared by cb_sex_male/cb_sex_female. Only ever writes session.sex if
    the session is still genuinely waiting for it -- a stale/duplicate
    button tap (double-click, or a button from a session the user has since
    /restart'd past) must not silently rewrite an already-in-progress
    session's sex or replay the front-photo prompt out of order."""
    await callback.answer()
    user_id = callback.from_user.id
    session = sessions.get_or_create(user_id)
    if session.state != UserState.WAITING_FOR_SEX:
        return
    session.sex = sex
    session.state = UserState.WAITING_FOR_FRONT
    logger.info("user_id=%s event=sex_selected sex=%s", user_id, sex)
    await _send_photo_instructions(callback.message, user_id)
    await callback.message.answer(WAITING_FOR_FRONT_HINT)


@router.callback_query(F.data == CB_SEX_MALE)
async def cb_sex_male(callback: CallbackQuery, sessions: SessionManager) -> None:
    await _accept_sex(callback, sessions, "male")


@router.callback_query(F.data == CB_SEX_FEMALE)
async def cb_sex_female(callback: CallbackQuery, sessions: SessionManager) -> None:
    await _accept_sex(callback, sessions, "female")


@router.callback_query(F.data == CB_RESUME)
async def cb_resume(callback: CallbackQuery, sessions: SessionManager) -> None:
    await callback.answer()
    session = sessions.get_or_create(callback.from_user.id)
    text, keyboard = _prompt_for_state(session)
    await callback.message.answer(text, reply_markup=keyboard)


@router.callback_query(F.data == CB_RESTART)
async def cb_restart(callback: CallbackQuery, sessions: SessionManager, db_path: Path) -> None:
    await callback.answer()
    user_id = callback.from_user.id
    sessions.reset(user_id)
    logger.info("user_id=%s event=restart_via_button", user_id)
    await callback.message.answer(RESTART_TEXT)
    await _consent_or_sex_prompt(callback.message, sessions, db_path, user_id)


@router.callback_query(F.data == CB_ADD_PROFILE)
async def cb_add_profile(callback: CallbackQuery, sessions: SessionManager) -> None:
    await callback.answer()
    await callback.message.answer(t("Жду фото в профиль 📸", "Waiting for your side-profile photo 📸"))


@router.callback_query(F.data == CB_RETRY)
async def cb_retry(callback: CallbackQuery, sessions: SessionManager) -> None:
    await callback.answer()
    session = sessions.get_or_create(callback.from_user.id)
    text, keyboard = _prompt_for_state(session)
    await callback.message.answer(text, reply_markup=keyboard)


@router.callback_query(F.data == CB_CONTINUE_FRONT_ONLY)
async def cb_continue_front_only(
    callback: CallbackQuery, sessions: SessionManager, extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock,
    db_path: Path, pending_purchases: PendingPurchaseStore, analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    await callback.answer()
    await _continue_front_only(
        callback.from_user.id, callback.message, sessions, extractor, extractor_lock, db_path, pending_purchases,
        analysis_rate_limiter=analysis_rate_limiter,
    )


# ---------------------------------------------------------------------------
# Phase 12: analysis history
# ---------------------------------------------------------------------------

@router.callback_query(F.data == CB_HISTORY_OPEN)
async def cb_history_open(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    await _send_history_page(callback.message, callback.from_user.id, db_path, page=0)


@router.callback_query(F.data.startswith("history:page:"))
async def cb_history_page(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    page = _parse_callback_int(callback.data)
    if page is None:
        await _safe_edit(callback.message, INVALID_CALLBACK_TEXT)
        return
    await _edit_history_page(callback.message, callback.from_user.id, db_path, page=page)


@router.callback_query(F.data.startswith("history:view:"))
async def cb_history_view(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    user_id = callback.from_user.id
    analysis_id = _parse_callback_int(callback.data)
    if analysis_id is None:
        await callback.message.answer(INVALID_CALLBACK_TEXT)
        return

    # Phase 20 sec.5: HTML is the ONLY report the Telegram flow sends now --
    # same critical-path shape _finalize uses below. render_saved_analysis_html
    # goes through the same ownership-scoped loader as the old PDF path and
    # never re-runs analyze_face (see tests/test_history_service.py's
    # fail-if-called guard).
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:  # Phase 22: see _send_html_report's docstring
        html_path = Path(tmp_dir) / "report.html"
        try:
            await render_saved_analysis_html(db_path, user_id, analysis_id, html_path)
        except SavedAnalysisUnavailableError as exc:
            logger.info("user_id=%s event=history_view_unavailable analysis_id=%s reason=%s", user_id, analysis_id, exc.reason)
            await callback.message.answer(_HISTORY_ERROR_TEXTS.get(exc.reason, _HISTORY_GENERIC_ERROR_TEXT))
            return
        except Exception:
            logger.exception("user_id=%s event=history_view_failed analysis_id=%s", user_id, analysis_id)
            await callback.message.answer(_HISTORY_GENERIC_ERROR_TEXT)
            return
        await callback.message.answer_document(FSInputFile(html_path), caption=HTML_REPORT_CAPTION)

    # Phase 14 sec.17 / Phase 20 sec.5: short in-chat recommendations
    # SUMMARY for a REOPENED historical analysis -- best-effort, never
    # re-runs analyze_face. The full recommendations (title + description
    # for every item) already live INSIDE the HTML report sent above; this
    # is just a quick glance, not a second delivery of the same content.
    try:
        historical_result, recommendations = await build_saved_recommendations(db_path, user_id, analysis_id)
        await _send_recommendations_summary(callback.message, historical_result, recommendations)
    except Exception:
        logger.exception("user_id=%s event=history_recommendations_failed analysis_id=%s", user_id, analysis_id)


@router.callback_query(F.data.startswith("history:del:"))
async def cb_history_delete_prompt(callback: CallbackQuery) -> None:
    await callback.answer()
    parsed = _parse_callback_two_ints(callback.data)
    if parsed is None:
        await callback.message.answer(INVALID_CALLBACK_TEXT)
        return
    analysis_id, page = parsed
    await callback.message.answer(HISTORY_DELETE_PROMPT_TEXT, reply_markup=history_delete_confirm_keyboard(analysis_id, page))


@router.callback_query(F.data.startswith("history:delyes:"))
async def cb_history_delete_yes(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    user_id = callback.from_user.id
    parsed = _parse_callback_two_ints(callback.data)
    if parsed is None:
        await _safe_edit(callback.message, INVALID_CALLBACK_TEXT)
        return
    analysis_id, page = parsed
    try:
        deleted = await delete_from_history(db_path, user_id, analysis_id)
    except Exception:
        logger.exception("user_id=%s event=history_delete_failed analysis_id=%s", user_id, analysis_id)
        await _safe_edit(callback.message, _HISTORY_GENERIC_ERROR_TEXT)
        return
    if not deleted:
        await _safe_edit(callback.message, _HISTORY_GENERIC_ERROR_TEXT)
        return
    # Phase 20 sec.4: dynamic update -- rebuild the list at the SAME page
    # this delete button was shown on (right after removing the row) and
    # show it in place of the confirmation prompt, instead of leaving a
    # stale "N сохранено" list around until the user re-runs /history.
    # _build_history_page already degrades page/total correctly if this
    # was the last item on that page (clamps to the new last page, or the
    # empty state if nothing is left at all) -- no separate logic needed
    # here for "was this the last one".
    logger.info("user_id=%s event=history_delete_confirmed analysis_id=%s", user_id, analysis_id)
    await _edit_history_page(callback.message, user_id, db_path, page=page)


@router.callback_query(F.data.startswith("history:delno:"))
async def cb_history_delete_no(callback: CallbackQuery) -> None:
    await callback.answer()
    await _safe_edit(callback.message, HISTORY_DELETE_CANCELLED_TEXT)


async def _send_history_page(chat: Message, user_id: int, db_path: Path, *, page: int) -> None:
    text, keyboard = await _build_history_page(user_id, db_path, page)
    await chat.answer(text, reply_markup=keyboard)


async def _edit_history_page(message: Message, user_id: int, db_path: Path, *, page: int) -> None:
    text, keyboard = await _build_history_page(user_id, db_path, page)
    await _safe_edit(message, text, reply_markup=keyboard)


async def _build_history_page(user_id: int, db_path: Path, page: int) -> tuple[str, Optional[InlineKeyboardMarkup]]:
    # Phase 15 sec.13: a forged/stale page number (negative, or past the
    # last real page -- e.g. records were deleted since the button was
    # shown) must degrade to a real page, not a blank one or a crash.
    page = max(0, page)
    try:
        records, total = await list_history(db_path, user_id, page=page)
    except Exception:
        logger.exception("user_id=%s event=history_list_failed", user_id)
        return HISTORY_LIST_ERROR_TEXT, None
    if total == 0:
        # Phase 21 sec.16: an empty state must still offer a next action,
        # not a dead end -- reuses the exact same button cancel_keyboard()
        # already offers for the identical "start a new evaluation" intent.
        return HISTORY_EMPTY_TEXT, cancel_keyboard()
    total_pages = max(1, math.ceil(total / HISTORY_PAGE_SIZE))
    if page >= total_pages:
        page = total_pages - 1
        records, total = await list_history(db_path, user_id, page=page)
    text = _format_history_page_text(records, total, page)
    keyboard = history_list_keyboard(records, page=page, total_pages=total_pages, total=total)
    return text, keyboard


# ---------------------------------------------------------------------------
# Phase 13: analysis comparison
# ---------------------------------------------------------------------------

@router.callback_query(F.data == CB_HISTORY_COMPARE_START)
async def cb_history_compare_start(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    await _edit_compare_step(callback.message, callback.from_user.id, db_path, step=1, older_id=None, page=0)


@router.callback_query(F.data.startswith("history:cmp1p:"))
async def cb_history_compare_page1(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    page = _parse_callback_int(callback.data)
    if page is None:
        await _safe_edit(callback.message, INVALID_CALLBACK_TEXT)
        return
    await _edit_compare_step(callback.message, callback.from_user.id, db_path, step=1, older_id=None, page=page)


@router.callback_query(F.data.startswith("history:cmp1:"))
async def cb_history_compare_pick_older(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    older_id = _parse_callback_int(callback.data)
    if older_id is None:
        await _safe_edit(callback.message, INVALID_CALLBACK_TEXT)
        return
    await _edit_compare_step(callback.message, callback.from_user.id, db_path, step=2, older_id=older_id, page=0)


@router.callback_query(F.data.startswith("history:cmp2p:"))
async def cb_history_compare_page2(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    parsed = _parse_callback_two_ints(callback.data)
    if parsed is None:
        await _safe_edit(callback.message, INVALID_CALLBACK_TEXT)
        return
    older_id, page = parsed
    await _edit_compare_step(callback.message, callback.from_user.id, db_path, step=2, older_id=older_id, page=page)


@router.callback_query(F.data == CB_HISTORY_COMPARE_CANCEL)
async def cb_history_compare_cancel(callback: CallbackQuery) -> None:
    await callback.answer()
    await _safe_edit(callback.message, COMPARISON_CANCELLED_TEXT)


@router.callback_query(F.data.startswith("history:cmp2:"))
async def cb_history_compare_finish(callback: CallbackQuery, db_path: Path) -> None:
    await callback.answer()
    user_id = callback.from_user.id
    parsed = _parse_callback_two_ints(callback.data)
    if parsed is None:
        await callback.message.answer(INVALID_CALLBACK_TEXT)
        return
    older_id, newer_id = parsed

    # Phase 13 sec.11: checked BEFORE any DB lookup/PDF generation.
    if older_id == newer_id:
        await callback.message.answer(COMPARISON_IDENTICAL_TEXT)
        return

    progress = await callback.message.answer(COMPARISON_GENERATING_TEXT)
    try:
        comparison, older_record, newer_record, older_result, newer_result = await build_comparison(
            db_path, user_id, older_id, newer_id,
        )
    except IdenticalAnalysesError:
        await _safe_edit(progress, COMPARISON_IDENTICAL_TEXT)
        return
    except SavedAnalysisUnavailableError as exc:
        logger.info(
            "user_id=%s event=comparison_unavailable older_id=%s newer_id=%s reason=%s",
            user_id, older_id, newer_id, exc.reason,
        )
        await _safe_edit(progress, _COMPARISON_ERROR_TEXTS.get(exc.reason, _COMPARISON_GENERIC_ERROR_TEXT))
        return
    except Exception:
        logger.exception("user_id=%s event=comparison_failed older_id=%s newer_id=%s", user_id, older_id, newer_id)
        await _safe_edit(progress, _COMPARISON_GENERIC_ERROR_TEXT)
        return

    await _safe_edit(progress, _format_comparison_summary(comparison))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:  # Phase 22: see _send_html_report's docstring
        pdf_path = Path(tmp_dir) / "comparison.pdf"
        try:
            await render_comparison_pdf(
                comparison, older_result, newer_result, older_record.created_at, newer_record.created_at, pdf_path,
            )
        except Exception:
            logger.exception(
                "user_id=%s event=comparison_pdf_failed older_id=%s newer_id=%s", user_id, older_id, newer_id,
            )
            await callback.message.answer(_COMPARISON_GENERIC_ERROR_TEXT)
            return
        await callback.message.answer_document(FSInputFile(pdf_path), caption=COMPARISON_REPORT_CAPTION)


async def _edit_compare_step(
    message: Message, user_id: int, db_path: Path, *, step: int, older_id: Optional[int], page: int,
) -> None:
    text, keyboard = await _build_compare_step(user_id, db_path, step=step, older_id=older_id, page=page)
    await _safe_edit(message, text, reply_markup=keyboard)


async def _send_compare_start(chat: Message, user_id: int, db_path: Path) -> None:
    """Phase 19: entry point for /compare and the 📊 Сравнить menu button --
    both are plain text messages, not callbacks, so there's no existing
    message to EDIT (unlike CB_HISTORY_COMPARE_START's cb_history_compare_start,
    which edits the history list message in place). Reuses the exact same
    _build_compare_step step-1 state the inline flow already uses; only the
    delivery (a new message vs. an edit) differs -- no comparison logic is
    duplicated."""
    text, keyboard = await _build_compare_step(user_id, db_path, step=1, older_id=None, page=0)
    await chat.answer(text, reply_markup=keyboard)


async def _build_compare_step(
    user_id: int, db_path: Path, *, step: int, older_id: Optional[int], page: int,
) -> tuple[str, Optional[InlineKeyboardMarkup]]:
    # Phase 15 sec.13/14: same page-clamping as _build_history_page.
    page = max(0, page)
    try:
        records, total = await list_history(db_path, user_id, page=page)
    except Exception:
        logger.exception("user_id=%s event=history_list_failed", user_id)
        return HISTORY_LIST_ERROR_TEXT, None
    if total < 2:
        # Phase 21 sec.16: same "offer a next action" fix as the empty
        # history list above.
        return COMPARE_NOT_ENOUGH_TEXT, cancel_keyboard()
    total_pages = max(1, math.ceil(total / HISTORY_PAGE_SIZE))
    if page >= total_pages:
        page = total_pages - 1
        records, total = await list_history(db_path, user_id, page=page)
    header = COMPARE_STEP1_HEADER if step == 1 else COMPARE_STEP2_HEADER
    text = _format_compare_select_text(records, page, header)
    keyboard = history_compare_select_keyboard(records, step=step, page=page, total_pages=total_pages, older_id=older_id)
    return text, keyboard


# ---------------------------------------------------------------------------
# Photos and everything else
# ---------------------------------------------------------------------------

_ACCEPTED_DOCUMENT_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
_ACCEPTED_DOCUMENT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


async def _download_and_decode(message: Message, file_id: str, *, source: str) -> np.ndarray:
    """Shared by handle_photo and handle_document (Phase 19 sec.13) -- the
    only difference between the two upload paths is which file_id is used
    to look up the file; decoding and everything downstream (quality gate,
    face detection, scoring) is the exact same existing pipeline either
    way. `source` only names the log event (photo_downloaded vs
    document_downloaded), never logs the bytes themselves -- see
    docs/06_face_engine_redesign.md sec.29 for why this measurement
    mattered (Telegram's own photo-mode compression, confirmed there as the
    root cause of profile face-detection failures that don't reproduce
    offline)."""
    file = await message.bot.get_file(file_id)
    buffer = await message.bot.download_file(file.file_path)
    raw_bytes = buffer.read()
    image_bgr = decode_photo_bytes(raw_bytes)
    logger.info(
        "user_id=%s event=%s_downloaded width=%s height=%s bytes=%s",
        message.from_user.id, source, image_bgr.shape[1], image_bgr.shape[0], len(raw_bytes),
    )
    return image_bgr


async def _dispatch_incoming_image(
    message: Message, sessions: SessionManager, session: Session, image_bgr: np.ndarray,
    extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock, db_path: Path,
    pending_purchases: PendingPurchaseStore,
    profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
    analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    """Shared front/profile dispatch, identical for a `photo` or `document`
    upload once decoded -- see _download_and_decode's docstring."""
    user_id = message.from_user.id
    if session.state == UserState.WAITING_FOR_CONSENT:
        if not await _fast_forward_past_consent_if_already_given(session, db_path, user_id):
            # Same reasoning as the WAITING_FOR_SEX branch below, one step
            # earlier in the flow: a photo sent before consent is answered
            # is never processed -- just re-prompted.
            await message.answer(CONSENT_TEXT, reply_markup=consent_keyboard())
            return
    if session.state == UserState.WAITING_FOR_SEX:
        # A user who sends a photo before answering the sex prompt (ignores
        # the buttons, or the prompt scrolled away) still gets asked --
        # never silently treated as front/profile with sex left None, and
        # never a rejected/discarded photo (Session doesn't retain it
        # either way, so nothing is lost by asking again).
        await message.answer(SEX_PROMPT_TEXT, reply_markup=sex_selection_keyboard())
        return
    if session.state == UserState.WAITING_FOR_FRONT:
        await _handle_front(
            user_id, message, sessions, session, image_bgr, extractor, extractor_lock,
            analysis_rate_limiter=analysis_rate_limiter,
        )
    else:
        await _handle_profile(
            user_id, message, sessions, session, image_bgr, extractor, extractor_lock, db_path, pending_purchases,
            profile_fallback_extractor=profile_fallback_extractor, analysis_rate_limiter=analysis_rate_limiter,
        )


@router.message(F.photo)
async def handle_photo(
    message: Message, sessions: SessionManager, extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock,
    db_path: Path, pending_purchases: PendingPurchaseStore, profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
    analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    user_id = message.from_user.id
    session = sessions.get_or_create(user_id)

    if session.state == UserState.PROCESSING:
        await message.answer(ALREADY_PROCESSING_TEXT)
        return
    if session.state == UserState.WAITING_FOR_CONSENT:
        if not await _fast_forward_past_consent_if_already_given(session, db_path, user_id):
            await message.answer(CONSENT_TEXT, reply_markup=consent_keyboard())
            return
    if session.state == UserState.WAITING_FOR_SEX:
        await message.answer(SEX_PROMPT_TEXT, reply_markup=sex_selection_keyboard())
        return

    try:
        photo = message.photo[-1]  # highest-resolution size Telegram offers
        image_bgr = await _download_and_decode(message, photo.file_id, source="photo")
    except PhotoDecodeError:
        logger.info("user_id=%s event=photo_decode_failed", user_id)
        await message.answer(INVALID_CONTENT_TEXT)
        return
    except Exception:
        logger.exception("user_id=%s event=telegram_download_failed", user_id)
        await message.answer(UNEXPECTED_ERROR_TEXT)
        return

    await _dispatch_incoming_image(
        message, sessions, session, image_bgr, extractor, extractor_lock, db_path, pending_purchases,
        profile_fallback_extractor=profile_fallback_extractor, analysis_rate_limiter=analysis_rate_limiter,
    )


@router.message(F.document)
async def handle_document(
    message: Message, sessions: SessionManager, extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock,
    db_path: Path, pending_purchases: PendingPurchaseStore, profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
    analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    """Phase 19 sec.13: 📎 'send the original' fallback -- Telegram does not
    recompress a document upload the way it does a `photo`, so this reaches
    the exact same decode_photo_bytes -> quality gate -> analyze_face
    pipeline handle_photo already uses, just fed from an uncompressed
    source. Only jpg/jpeg/png/webp are accepted -- anything else gets a
    clear rejection instead of a confusing decode failure."""
    user_id = message.from_user.id
    session = sessions.get_or_create(user_id)

    if session.state == UserState.PROCESSING:
        await message.answer(ALREADY_PROCESSING_TEXT)
        return
    if session.state == UserState.WAITING_FOR_CONSENT:
        if not await _fast_forward_past_consent_if_already_given(session, db_path, user_id):
            await message.answer(CONSENT_TEXT, reply_markup=consent_keyboard())
            return
    if session.state == UserState.WAITING_FOR_SEX:
        await message.answer(SEX_PROMPT_TEXT, reply_markup=sex_selection_keyboard())
        return

    document = message.document
    mime_ok = document.mime_type in _ACCEPTED_DOCUMENT_MIME_TYPES if document.mime_type else False
    name_ok = (document.file_name or "").lower().endswith(_ACCEPTED_DOCUMENT_EXTENSIONS)
    if not (mime_ok or name_ok):
        logger.info("user_id=%s event=document_rejected_unsupported_type mime=%s", user_id, document.mime_type)
        await message.answer(UNSUPPORTED_DOCUMENT_TEXT)
        return

    try:
        image_bgr = await _download_and_decode(message, document.file_id, source="document")
    except PhotoDecodeError:
        logger.info("user_id=%s event=document_decode_failed", user_id)
        await message.answer(INVALID_CONTENT_TEXT)
        return
    except Exception:
        logger.exception("user_id=%s event=telegram_document_download_failed", user_id)
        await message.answer(UNEXPECTED_ERROR_TEXT)
        return

    await _dispatch_incoming_image(
        message, sessions, session, image_bgr, extractor, extractor_lock, db_path, pending_purchases,
        profile_fallback_extractor=profile_fallback_extractor, analysis_rate_limiter=analysis_rate_limiter,
    )


@router.message()
async def handle_other(message: Message) -> None:
    await message.answer(INVALID_CONTENT_TEXT)


# ---------------------------------------------------------------------------
# Core flow
# ---------------------------------------------------------------------------

async def _handle_front(
    user_id: int, chat: Message, sessions: SessionManager, session: Session, image_bgr: np.ndarray,
    extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock,
    analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    if analysis_rate_limiter is not None and not analysis_rate_limiter.allow(user_id):
        logger.info("user_id=%s event=analysis_rate_limited stage=front", user_id)
        await chat.answer(RATE_LIMITED_TEXT)
        return
    session.state = UserState.PROCESSING
    progress = await chat.answer(PROGRESS_QUALITY)
    queue_ahead = current_analysis_queue_depth()
    if queue_ahead > 0:
        await _safe_edit(progress, QUEUE_POSITION_TEXT.format(n=queue_ahead))
    try:
        await _safe_edit(progress, PROGRESS_ANALYZING)
        result = await run_analysis(image_bgr, None, extractor=extractor, extractor_lock=extractor_lock, sex=session.sex)
    except Exception:
        logger.exception("user_id=%s event=analysis_failed stage=front", user_id)
        session.state = UserState.WAITING_FOR_FRONT
        await _safe_edit(progress, UNEXPECTED_ERROR_TEXT)
        return

    if result.front_photo is None or result.front_photo.rejected:
        logger.info("user_id=%s event=front_rejected", user_id)
        session.state = UserState.WAITING_FOR_FRONT
        await _safe_edit(progress, _rejection_text(result.front_photo), reply_markup=rejection_keyboard())
        return

    logger.info("user_id=%s event=front_accepted", user_id)
    session.front_image = image_bgr
    session.state = UserState.WAITING_FOR_PROFILE
    await _safe_edit(progress, FRONT_ACCEPTED_TEXT, reply_markup=waiting_for_profile_keyboard())


async def _handle_profile(
    user_id: int, chat: Message, sessions: SessionManager, session: Session, image_bgr: np.ndarray,
    extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock, db_path: Path,
    pending_purchases: PendingPurchaseStore,
    profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
    analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    await _finalize(
        user_id, chat, sessions, session.front_image, image_bgr, extractor, extractor_lock, db_path, pending_purchases,
        profile_fallback_extractor=profile_fallback_extractor, analysis_rate_limiter=analysis_rate_limiter,
    )


async def _continue_front_only(
    user_id: int, chat: Message, sessions: SessionManager, extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock,
    db_path: Path, pending_purchases: PendingPurchaseStore, analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    session = sessions.get(user_id)
    if session is not None and session.state == UserState.PROCESSING:
        await chat.answer(ALREADY_PROCESSING_TEXT)
        return
    if session is None or session.state != UserState.WAITING_FOR_PROFILE or session.front_image is None:
        await chat.answer(SKIP_NOT_READY_TEXT)
        return
    logger.info("user_id=%s event=continue_front_only", user_id)
    await _finalize(
        user_id, chat, sessions, session.front_image, None, extractor, extractor_lock, db_path, pending_purchases,
        analysis_rate_limiter=analysis_rate_limiter,
    )


def _rejection_text(photo: Optional[PhotoMetadata]) -> str:
    # Phase 19 sec.14: a profile photo that fails at the face_detection stage
    # gets a SPECIFIC, actionable message (confirmed root cause: Telegram's
    # own photo-mode compression, see docs/06_face_engine_redesign.md
    # sec.29) instead of the generic rejection text -- format_rejection_message
    # itself is untouched, still used for every other rejection shape.
    if photo is not None and photo.view == "profile" and photo.rejection_stage == "face_detection":
        return PROFILE_FACE_DETECTION_RETRY_TEXT
    return format_rejection_message(photo) if photo is not None else UNEXPECTED_ERROR_TEXT


async def _finalize(
    user_id: int, chat: Message, sessions: SessionManager, front_image: np.ndarray, profile_image: Optional[np.ndarray],
    extractor: FaceLandmarkExtractor, extractor_lock: asyncio.Lock, db_path: Path,
    pending_purchases: PendingPurchaseStore,
    profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
    analysis_rate_limiter: Optional[RateLimiter] = None,
) -> None:
    if analysis_rate_limiter is not None and not analysis_rate_limiter.allow(user_id):
        logger.info("user_id=%s event=analysis_rate_limited stage=finalize", user_id)
        await chat.answer(RATE_LIMITED_TEXT)
        return
    session = sessions.get_or_create(user_id)
    session.state = UserState.PROCESSING
    started = time.monotonic()
    logger.info("user_id=%s event=processing_started has_profile=%s", user_id, profile_image is not None)

    progress = await chat.answer(PROGRESS_QUALITY)

    # Pre-launch hardening: this bot serializes ALL analyses behind one
    # global lock (see services.run_analysis's docstring for why a
    # semaphore wasn't chosen instead) -- a user arriving while someone
    # else's analysis is already in flight would otherwise just see
    # PROGRESS_ANALYZING sit still with no explanation. current_analysis_
    # queue_depth() counts everyone currently queued OR running; > 0 here
    # means at least one other analysis is ahead of this one.
    queue_ahead = current_analysis_queue_depth()
    if queue_ahead > 0:
        await _safe_edit(progress, QUEUE_POSITION_TEXT.format(n=queue_ahead))

    try:
        await _safe_edit(progress, PROGRESS_ANALYZING)
        # embed_images=True ONLY here (the final, report-producing call) --
        # the resulting photo goes into THIS user's freshly-sent report
        # only. It is NOT persisted: save_analysis_to_history (below, via
        # services._strip_embedded_images) always clears front_image/
        # profile_image before writing to SQLite, regardless of what this
        # call produces -- see that function's docstring for the pre-launch
        # privacy fix this replaced. See also cv_pipeline/analyze.py's
        # embed_images docstring and docs/06_face_engine_redesign.md sec.23.
        result = await run_analysis(
            front_image, profile_image, extractor=extractor, extractor_lock=extractor_lock, embed_images=True,
            profile_fallback_extractor=profile_fallback_extractor, sex=session.sex,
        )
    except Exception:
        logger.exception("user_id=%s event=analysis_failed stage=finalize", user_id)
        # Guarded: a concurrent /restart or /cancel may have already
        # replaced/removed this user's session while analysis was running
        # in the background -- clearing BY KEY here would wipe out
        # whatever fresher session the user has since started (Phase 15
        # sec.4). Only touch it if it's still the same session object.
        if sessions.is_current(user_id, session):
            sessions.clear(user_id)
        await _safe_edit(progress, UNEXPECTED_ERROR_TEXT)
        return

    if result.front_photo is None or result.front_photo.rejected:
        logger.info("user_id=%s event=front_rejected_at_finalize", user_id)
        if sessions.is_current(user_id, session):
            sessions.reset(user_id)
        await _safe_edit(progress, _rejection_text(result.front_photo), reply_markup=rejection_keyboard())
        return

    if profile_image is not None and (result.profile_photo is None or result.profile_photo.rejected):
        stage = result.profile_photo.rejection_stage if result.profile_photo is not None else None
        yaw = result.profile_photo.yaw_degrees if result.profile_photo is not None else None
        logger.info("user_id=%s event=profile_rejected stage=%s yaw=%s", user_id, stage, yaw)
        session.state = UserState.WAITING_FOR_PROFILE  # keep front_image, let them retry or continue front-only
        if stage == "angle_mismatch":
            # Most likely explanation, using the EXISTING rejection_stage
            # classification (not a new heuristic): the photo just sent
            # doesn't look like a profile -- often because the user resent
            # their front photo by mistake. Same friendly options either way.
            await _safe_edit(progress, DUPLICATE_FRONT_TEXT, reply_markup=waiting_for_profile_keyboard())
        else:
            await _safe_edit(progress, _rejection_text(result.profile_photo), reply_markup=rejection_keyboard())
        return

    profile_yaw = result.profile_photo.yaw_degrees if result.profile_photo is not None else None
    logger.info(
        "user_id=%s event=analysis_accepted has_profile=%s profile_yaw=%s", user_id, profile_image is not None, profile_yaw,
    )
    await _safe_edit(progress, PROGRESS_SCORING)

    # Monetization: the full HTML report (metrics, photo annotations,
    # recommendations) is now the PAID product -- what every analysis gets
    # for free is a branded PNG "reveal" card (score + tier + category
    # breakdown, see telegram_bot.preview_card) with the free-preview text
    # as its caption, plus a Buy button. Content-marketing motivated: this
    # card is designed to be reposted as-is (has its own watermark/CTA), so
    # a plain text message no longer serves the product's own marketing
    # loop the way an image does. The critical path (a failure here IS
    # reported to the user) is now building/sending that card, not HTML
    # generation -- render_html only runs once payment is confirmed (see
    # cb_buy_full_report) or via the legacy render_pdf/_send_report/
    # _send_html_report paths kept for history/tests.
    try:
        bot_username = await _get_bot_username(chat.bot)
        price = _price_for_user(db_path, user_id)
        credits = history.get_credits(db_path, user_id)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:  # Phase 22: see _send_html_report's docstring
            card_path = Path(tmp_dir) / "preview.png"
            render_preview_card(result, front_image, bot_username, card_path, blurred=True)
            await chat.answer_photo(
                FSInputFile(card_path), caption=_format_free_preview(price, credits),
                reply_markup=free_preview_keyboard(price, credits),
            )
        await _safe_edit(progress, PROGRESS_DONE)
        logger.info("user_id=%s event=free_preview_sent", user_id)
    except Exception:
        logger.exception("user_id=%s event=free_preview_failed", user_id)
        await _safe_edit(progress, REPORT_ERROR_TEXT)
        return
    finally:
        elapsed = time.monotonic() - started
        logger.info("user_id=%s event=processing_finished processing_time=%.2f", user_id, elapsed)

    # Holds the embed_images=True result (with the user's own photo) just
    # long enough to complete a purchase made right after seeing the free
    # preview, WITHOUT keeping it in Session -- see
    # telegram_bot/pending_purchase.py's module docstring for why Session
    # specifically must not be the place this lives.
    pending_purchases.put(user_id, result)

    # Phase 12: only a genuinely successful, non-rejected analysis reaches
    # this point (both rejection branches above already returned) -- save
    # AFTER the preview is safely in the user's hands, and a DB hiccup here
    # must never retroactively spoil an otherwise-successful report or
    # crash the bot (Phase 12 sec.15) -- best-effort, logged, swallowed.
    try:
        await save_analysis_to_history(db_path, user_id, result)
    except Exception:
        logger.exception("user_id=%s event=history_save_failed", user_id)

    # Guarded for the same reason as the two branches above -- see Phase 15
    # sec.4. If the user has since started a NEWER session (via a
    # concurrent /restart while this analysis was running), leave it alone.
    if sessions.is_current(user_id, session):
        sessions.clear(user_id)
    await chat.answer(HISTORY_OFFER_TEXT, reply_markup=history_entry_keyboard())


async def _send_report(chat: Message, result: AnalysisResult) -> None:
    """Isolated so tests can patch/inspect PDF generation without a full
    Telegram round-trip. Cleans up the temporary PDF unconditionally
    (tempfile.TemporaryDirectory's own __exit__), regardless of whether
    sending succeeds -- no report file survives this function returning or
    raising."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:  # Phase 22: see _send_html_report's docstring
        pdf_path = Path(tmp_dir) / "report.pdf"
        await render_pdf(result, pdf_path)
        await chat.answer_document(FSInputFile(pdf_path), caption=REPORT_CAPTION)


async def _send_html_report(chat: Message, result: AnalysisResult) -> None:
    """Phase 19/20: the standalone HTML report -- now the ONLY document the
    live Telegram flow sends (see _finalize/cb_history_view). Same
    temp-file cleanup shape as the legacy _send_report.

    Phase 22 (found during live testing, unrelated to profile detection):
    `ignore_cleanup_errors=True` -- when chat.answer_document() times out
    mid-upload, Windows can still hold the file handle open for a moment
    after aiohttp cancels the request, so TemporaryDirectory's own __exit__
    (shutil.rmtree) raised PermissionError/NotADirectoryError on top of the
    original network error, burying it in a second, unrelated traceback.
    The temp file is process-scoped OS temp storage, not user data that
    must be deleted synchronously -- worst case a handful of small HTML
    files remain in %TEMP% until the OS cleans it, no different from any
    other program's transient temp-file leak under Windows' own cleanup."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        html_path = Path(tmp_dir) / "report.html"
        await render_html(result, html_path)
        await chat.answer_document(FSInputFile(html_path), caption=HTML_REPORT_CAPTION)


async def _deliver_html_report_by_user_id(bot: Bot, user_id: int, result: AnalysisResult) -> None:
    """Same rendering/cleanup as _send_html_report, for callers that only
    have a bare user_id and a Bot instance -- no Message/CallbackQuery to
    call .answer_document on -- e.g. _poll_payment_and_deliver, which runs
    in a background asyncio task well after the callback that started it
    has already returned. Also used by cb_buy_full_report's admin-whitelist
    bypass, so both a real payment and a free admin unlock get identical
    delivery.

    Monetization: a confirmed purchase re-sends the SAME preview card, this
    time with blurred=False (every category number legible), followed by
    the full HTML document -- the free preview's blurred numbers (see
    _finalize) are the thing being unlocked. result.front_image is the
    embed_images=True photo _finalize already produced (see
    cv_pipeline/analyze.py's embed_images docstring) -- decoded back to BGR
    rather than needing the raw upload array again, which is long gone by
    the time a payment confirms (this runs well after _finalize returned)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        # The card is a bonus on top of the HTML document, which is the
        # actual paid deliverable and must never fail to send because of a
        # problem rendering the card (a corrupt/undecodable embedded photo,
        # a Pillow hiccup) -- swallowed and logged, same posture as
        # _send_photo_instructions' best-effort image send.
        if result.front_image is not None:
            try:
                bot_username = await _get_bot_username(bot)
                front_bgr = decode_embedded_image_bgr(result.front_image)
                card_path = tmp_path / "unlocked.png"
                render_preview_card(result, front_bgr, bot_username, card_path, blurred=False)
                await bot.send_photo(user_id, FSInputFile(card_path), caption=UNLOCKED_CARD_CAPTION)
            except Exception:
                logger.exception("user_id=%s event=unlocked_card_failed", user_id)
        else:
            logger.warning("user_id=%s event=unlocked_card_skipped_no_embedded_photo", user_id)

        html_path = tmp_path / "report.html"
        await render_html(result, html_path)
        await bot.send_document(user_id, FSInputFile(html_path), caption=HTML_REPORT_CAPTION)


async def _send_recommendations_summary(chat: Message, result: AnalysisResult, recommendations: RecommendationResult) -> None:
    """Phase 20 sec.5/18: the short in-chat TEXT summary only -- what
    _finalize/cb_history_view actually call now. The full recommendations
    (title + description for every item) live INSIDE the HTML report
    itself (cv_pipeline/html_report.py::_render_recommendations), so this
    is a quick glance, not the primary delivery mechanism."""
    await chat.answer(_format_recommendations_summary(result, recommendations))


async def _send_recommendations(chat: Message, result: AnalysisResult, recommendations: RecommendationResult) -> None:
    """Legacy PDF-era variant (text summary + recommendations.pdf) -- kept
    defined and tested for compatibility (sec.19: "не удаляй PDF renderer
    без необходимости"), but the live Telegram flow calls
    _send_recommendations_summary instead, never this. Builds on it rather
    than duplicating the text-formatting call."""
    await _send_recommendations_summary(chat, result, recommendations)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:  # Phase 22: see _send_html_report's docstring
        pdf_path = Path(tmp_dir) / "recommendations.pdf"
        await render_recommendations_pdf(result, recommendations, pdf_path)
        await chat.answer_document(FSInputFile(pdf_path), caption=RECOMMENDATIONS_PDF_CAPTION)


# The English bot swaps every Russian text constant above for its English
# counterpart in one place (see telegram_bot/strings_en.py); kept at the very
# bottom so it sees every constant already defined. No-op for the Russian bot.
if IS_EN:
    from telegram_bot import strings_en as _strings_en

    _strings_en.apply_overrides(globals())
