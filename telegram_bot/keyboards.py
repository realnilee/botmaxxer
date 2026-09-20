"""Inline keyboards for the Phase 11/12 UX -- pure presentation, no state
mutation and no cv_pipeline/persistence knowledge lives here. Every
button's callback_data is handled in handlers.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, KeyboardButton, ReplyKeyboardMarkup

from cv_pipeline.lang import t

if TYPE_CHECKING:
    from telegram_bot.history import AnalysisRecord

# Phase 19: persistent main-navigation menu (ReplyKeyboardMarkup, distinct
# from the inline keyboards below -- it stays visible across turns instead
# of being attached to one message) -- the button TEXT strings are the
# single source of truth handlers.py's text-message handlers match against.
# Phase 20 sec.3/8: "анализ" retired as the user-facing noun in favor of the
# neutral "оценка" -- see docs/06_face_engine_redesign.md sec.31.
MENU_NEW_ANALYSIS_TEXT = t("📸 Новая оценка", "📸 New rating")
MENU_HISTORY_TEXT = t("📚 Мои оценки", "📚 My ratings")
MENU_COMPARE_TEXT = t("📊 Сравнить", "📊 Compare")
MENU_HELP_TEXT = t("❓ Помощь", "❓ Help")
MENU_SHOP_TEXT = t("💳 Магазин", "💳 Shop")

# The unit every price in this bot is shown in and charged in: rubles for the
# Russian bot (ЮKassa), Telegram Stars for the English one. All the *_RUB /
# price_rub names below hold an amount in THIS unit -- the names are historical.
CURRENCY = t("₽", "⭐")

# Monetization: single paid product for now (the full HTML report -- see
# CB_BUY_FULL_REPORT below and handlers.py's /shop screen). Reused verbatim
# for the free-preview upsell text, the /shop screen, AND
# handlers.py::cb_buy_full_report's send_invoice call (amount is this value
# * 100, Telegram Payments prices are always in the currency's smallest
# unit -- kopecks for RUB).
PRICE_FULL_REPORT_RUB = 150

# Growth hack: a user's FIRST purchase ever is discounted -- see
# handlers.py::_price_for_user (checked against telegram_bot.history's
# durable `purchases` table, never the /shop screen -- that one stays a
# fixed PRICE_FULL_REPORT_RUB screenshot, see shop_keyboard's docstring).
PRICE_FIRST_PURCHASE_RUB = 50


@dataclass(frozen=True)
class Pack:
    """Prepaid bundle of full reports ("кредиты") -- the more a user buys,
    the lower the per-report price. Prices live ONLY here, so changing a
    bundle's price/size is a one-line edit; every label, discount
    percentage and charged amount below derives from these values."""

    pack_id: str  # goes into callback_data (buy:pack:<id>) -- keep short/ASCII
    credits: int
    price_rub: int


PACKS: tuple[Pack, ...] = (
    Pack("p3", credits=3, price_rub=t(349, 350)),
    Pack("p5", credits=5, price_rub=t(549, 550)),
    Pack("p10", credits=10, price_rub=990),
)
PACKS_BY_ID: dict[str, Pack] = {pack.pack_id: pack for pack in PACKS}


def razbor_word(n: int) -> str:
    """Plural of "разбор" (English bot: "report") for a count -- Russian: 1
    разбор, 2-4 разбора, 5+ разборов; English: 1 report, otherwise reports."""
    if t(False, True):
        return "report" if n == 1 else "reports"
    if n % 10 == 1 and n % 100 != 11:
        return "разбор"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "разбора"
    return "разборов"


def pack_savings_percent(pack: Pack) -> int:
    """Discount vs. buying the same number of reports one by one at the
    regular price."""
    return round((1 - pack.price_rub / (pack.credits * PRICE_FULL_REPORT_RUB)) * 100)


def pack_price_per_report(pack: Pack) -> int:
    return round(pack.price_rub / pack.credits)


CB_BUY_FULL_REPORT = "buy:full_report"
CB_SHOW_PACKS = "shop:packs"
CB_BUY_PACK_PREFIX = "buy:pack:"

CB_CONSENT_AGREE = "consent:agree"

CB_DELETE_ALL_YES = "deleteall:yes"
CB_DELETE_ALL_NO = "deleteall:no"

CB_SEX_MALE = "sex:male"
CB_SEX_FEMALE = "sex:female"

CB_START_ANALYSIS = "start_analysis"
CB_RESUME = "resume"
CB_RESTART = "restart"
CB_ADD_PROFILE = "add_profile"
CB_CONTINUE_FRONT_ONLY = "continue_front_only"
CB_RETRY = "retry"

# Phase 12: compact callback_data prefixes (no JSON, just "action:id"/
# "action:page" -- see Phase 12 sec.9) -- ownership is enforced in
# telegram_bot.history/services regardless of how easy or hard these are
# to guess, so keeping them short is purely a UX/size concern, not a
# security boundary.
CB_HISTORY_OPEN = "history:open"
_CB_HISTORY_PAGE_PREFIX = "history:page:"
_CB_HISTORY_VIEW_PREFIX = "history:view:"
_CB_HISTORY_DELETE_PREFIX = "history:del:"
_CB_HISTORY_DELETE_YES_PREFIX = "history:delyes:"
_CB_HISTORY_DELETE_NO_PREFIX = "history:delno:"

# Phase 13: comparison selection is STATELESS -- no server-side "what did
# they already pick" store (SessionManager stays reserved for the current
# in-progress analysis, see Phase 12 sec.10, and this phase doesn't get a
# parallel session concept either). The "older" id chosen in step 1 is
# carried forward inside step 2's own callback_data/page callback_data
# instead. Prefixes are distinct enough that none is a prefix of another
# (verified by inspection, same style as the history:del:/delyes:/delno:
# check in Phase 12): cmp (exact) / cmp1p: / cmp1: / cmp2p: / cmp2: / cmpcancel (exact).
CB_HISTORY_COMPARE_START = "history:cmp"
CB_HISTORY_COMPARE_CANCEL = "history:cmpcancel"
_CB_HISTORY_COMPARE_PAGE1_PREFIX = "history:cmp1p:"
_CB_HISTORY_COMPARE_PICK_OLDER_PREFIX = "history:cmp1:"
_CB_HISTORY_COMPARE_PAGE2_PREFIX = "history:cmp2p:"
_CB_HISTORY_COMPARE_PICK_NEWER_PREFIX = "history:cmp2:"


def history_compare_page1_callback_data(page: int) -> str:
    return f"{_CB_HISTORY_COMPARE_PAGE1_PREFIX}{page}"


def history_compare_pick_older_callback_data(analysis_id: int) -> str:
    return f"{_CB_HISTORY_COMPARE_PICK_OLDER_PREFIX}{analysis_id}"


def history_compare_page2_callback_data(older_id: int, page: int) -> str:
    return f"{_CB_HISTORY_COMPARE_PAGE2_PREFIX}{older_id}:{page}"


def history_compare_pick_newer_callback_data(older_id: int, newer_id: int) -> str:
    return f"{_CB_HISTORY_COMPARE_PICK_NEWER_PREFIX}{older_id}:{newer_id}"


def history_page_callback_data(page: int) -> str:
    return f"{_CB_HISTORY_PAGE_PREFIX}{page}"


def history_view_callback_data(analysis_id: int) -> str:
    return f"{_CB_HISTORY_VIEW_PREFIX}{analysis_id}"


def history_delete_callback_data(analysis_id: int, page: int) -> str:
    # Phase 20 sec.4: page is threaded through the whole del -> delyes/delno
    # round trip so a successful/cancelled deletion can rebuild the list at
    # the SAME page the user was looking at, without a server-side "what
    # page was this button shown on" store (same statelessness principle
    # already used for the Phase 13 compare flow's older_id threading above).
    return f"{_CB_HISTORY_DELETE_PREFIX}{analysis_id}:{page}"


def history_delete_yes_callback_data(analysis_id: int, page: int) -> str:
    return f"{_CB_HISTORY_DELETE_YES_PREFIX}{analysis_id}:{page}"


def history_delete_no_callback_data(analysis_id: int, page: int) -> str:
    return f"{_CB_HISTORY_DELETE_NO_PREFIX}{analysis_id}:{page}"


def main_menu_keyboard() -> ReplyKeyboardMarkup:
    """Phase 19 sec.2: the persistent bottom-of-screen menu so a user never
    has to know Telegram commands in advance -- reused by cmd_start's
    follow-up message. Every button maps to an EXISTING handler/flow in
    handlers.py, no new business logic (see MENU_*_TEXT handlers there)."""
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=MENU_NEW_ANALYSIS_TEXT), KeyboardButton(text=MENU_HISTORY_TEXT)],
            [KeyboardButton(text=MENU_COMPARE_TEXT), KeyboardButton(text=MENU_HELP_TEXT)],
            [KeyboardButton(text=MENU_SHOP_TEXT)],
        ],
        resize_keyboard=True,
    )


def start_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("📸 Начать оценку", "📸 Start rating"), callback_data=CB_START_ANALYSIS)],
    ])


def consent_keyboard() -> InlineKeyboardMarkup:
    """Pre-launch privacy requirement: shown once per user (per
    policy_version) before the very first sex/photo prompt -- see
    handlers.py's WAITING_FOR_CONSENT flow and telegram_bot.history's
    consent functions. One explicit button, no pre-checked/implicit
    agreement."""
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("✅ Согласен, продолжить", "✅ I agree, continue"), callback_data=CB_CONSENT_AGREE)],
    ])


def delete_all_confirm_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("Да, удалить всё", "Yes, delete everything"), callback_data=CB_DELETE_ALL_YES)],
        [InlineKeyboardButton(text=t("Отмена", "Cancel"), callback_data=CB_DELETE_ALL_NO)],
    ])


def sex_selection_keyboard() -> InlineKeyboardMarkup:
    """Asked once per session, before the first photo -- see
    handlers.py::_prompt_for_state / cb_start_analysis. Replaces the removed
    Phase 27 geometric auto-classifier (cv_pipeline/sex_classification.py):
    a direct question is simpler and more accurate than guessing from face
    geometry, see docs/06_face_engine_redesign.md sec.31-adjacent product
    decision. Two buttons only, no "unspecified" option in the keyboard
    itself -- a user who ignores this prompt and sends a photo anyway
    still gets a full report (see handlers.py's photo-during-WAITING_FOR_SEX
    handling), just with the neutral tier vocabulary."""
    return InlineKeyboardMarkup(inline_keyboard=[
        [
            InlineKeyboardButton(text=t("👨 Мужчина", "👨 Male"), callback_data=CB_SEX_MALE),
            InlineKeyboardButton(text=t("👩 Женщина", "👩 Female"), callback_data=CB_SEX_FEMALE),
        ],
    ])


def resume_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("▶️ Продолжить", "▶️ Continue"), callback_data=CB_RESUME)],
        [InlineKeyboardButton(text=t("🔄 Начать заново", "🔄 Start over"), callback_data=CB_RESTART)],
    ])


def waiting_for_profile_keyboard() -> InlineKeyboardMarkup:
    """Used both right after front is accepted and if the user sends a
    second front-view photo while already WAITING_FOR_PROFILE -- same 3
    options either way, see docs/06_face_engine_redesign.md sec.23."""
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("📸 Добавить профиль", "📸 Add side profile"), callback_data=CB_ADD_PROFILE)],
        [InlineKeyboardButton(text=t("▶️ Продолжить с анфасом", "▶️ Continue with front only"), callback_data=CB_CONTINUE_FRONT_ONLY)],
        [InlineKeyboardButton(text=t("🔄 Начать заново", "🔄 Start over"), callback_data=CB_RESTART)],
    ])


def rejection_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("📸 Попробовать ещё раз", "📸 Try again"), callback_data=CB_RETRY)],
        [InlineKeyboardButton(text=t("🔄 Начать заново", "🔄 Start over"), callback_data=CB_RESTART)],
    ])


def cancel_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("🔄 Новая оценка", "🔄 New rating"), callback_data=CB_RESTART)],
    ])


def history_entry_keyboard() -> InlineKeyboardMarkup:
    """Offered right after a fresh report is sent -- a discoverable way
    into /history without cluttering the main analysis flow."""
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=MENU_HISTORY_TEXT, callback_data=CB_HISTORY_OPEN)],
    ])


def free_preview_keyboard(price: int = PRICE_FULL_REPORT_RUB, credits: int = 0) -> InlineKeyboardMarkup:
    """Shown directly under the free preview card (fully blurred, see
    handlers.py::_format_free_preview/preview_card.py) -- the upsell to the
    paid full report. Same CB_BUY_FULL_REPORT callback either way;
    cb_buy_full_report independently decides whether to spend a prepaid
    credit or start a real payment, and recomputes the price via
    _price_for_user -- `price`/`credits` here only control what the BUTTON
    TEXT shows, never what's actually charged or spent. The second row
    leads to the prepaid bundles (better per-report price)."""
    if credits > 0:
        main_button = InlineKeyboardButton(
            text=t(f"🔓 Открыть разбор (на балансе: {credits})", f"🔓 Unlock report (balance: {credits})"), callback_data=CB_BUY_FULL_REPORT,
        )
    else:
        main_button = InlineKeyboardButton(text=t(f"💳 Купить полный разбор — {price}{CURRENCY}", f"💳 Buy full report — {price}{CURRENCY}"), callback_data=CB_BUY_FULL_REPORT)
    return InlineKeyboardMarkup(inline_keyboard=[
        [main_button],
        [InlineKeyboardButton(text=t("📦 Пакеты разборов — выгоднее", "📦 Report bundles — better value"), callback_data=CB_SHOW_PACKS)],
    ])


def shop_keyboard() -> InlineKeyboardMarkup:
    """The /shop screen's own buy button -- reachable without ever running
    an analysis (see handlers.py::_send_shop_screen), which is the whole
    point: Telegram's payment-provider verification form requires
    screenshots of a product+price+buy-button screen that doesn't depend on
    first completing a flow. The single-report button keeps the fixed
    regular price (see PRICE_FIRST_PURCHASE_RUB's note); the second row
    opens the prepaid bundles."""
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t(f"💳 Купить — {PRICE_FULL_REPORT_RUB}{CURRENCY}", f"💳 Buy — {PRICE_FULL_REPORT_RUB}{CURRENCY}"), callback_data=CB_BUY_FULL_REPORT)],
        [InlineKeyboardButton(text=t("📦 Пакеты разборов — выгоднее", "📦 Report bundles — better value"), callback_data=CB_SHOW_PACKS)],
    ])


def packs_keyboard() -> InlineKeyboardMarkup:
    """One button per Pack: size, total price and the discount vs. buying
    singly -- "the more you buy, the bigger the saving" is the whole pitch,
    so the percentage is on the button itself."""
    rows = []
    for pack in PACKS:
        label = f"{pack.credits} {razbor_word(pack.credits)} — {pack.price_rub}{CURRENCY}  (−{pack_savings_percent(pack)}%)"
        rows.append([InlineKeyboardButton(text=label, callback_data=f"{CB_BUY_PACK_PREFIX}{pack.pack_id}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def payment_link_keyboard(confirmation_url: str) -> InlineKeyboardMarkup:
    """Shown right after cb_buy_full_report creates a real ЮKassa payment
    (direct API integration, see telegram_bot/yookassa_client.py) -- a URL
    button (not a Pay button, which only exists for Telegram's own
    send_invoice flow) to ЮKassa's own hosted checkout page."""
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("💳 Перейти к оплате", "💳 Go to payment"), url=confirmation_url)],
    ])


def history_list_keyboard(records: "list[AnalysisRecord]", *, page: int, total_pages: int, total: int) -> InlineKeyboardMarkup:
    """One row per analysis (open + delete side by side, numbered to match
    the message text's own 1./2./3. listing) plus a back/forward
    navigation row, present only where there IS a previous/next page.
    `total` (not just len(records)) decides whether the compare button
    shows -- comparing needs 2+ analyses ACROSS ALL pages, not just this one."""
    rows = []
    for i, record in enumerate(records, start=1):
        rows.append([
            InlineKeyboardButton(text=t(f"👁 Открыть {i}", f"👁 Open {i}"), callback_data=history_view_callback_data(record.id)),
            InlineKeyboardButton(text=f"🗑 {i}", callback_data=history_delete_callback_data(record.id, page)),
        ])
    nav_row = []
    if page > 0:
        nav_row.append(InlineKeyboardButton(text=t("← Назад", "← Back"), callback_data=history_page_callback_data(page - 1)))
    if page < total_pages - 1:
        nav_row.append(InlineKeyboardButton(text=t("Вперёд →", "Next →"), callback_data=history_page_callback_data(page + 1)))
    if nav_row:
        rows.append(nav_row)
    if total >= 2:
        rows.append([InlineKeyboardButton(text=MENU_COMPARE_TEXT, callback_data=CB_HISTORY_COMPARE_START)])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def history_delete_confirm_keyboard(analysis_id: int, page: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t("Да, удалить", "Yes, delete"), callback_data=history_delete_yes_callback_data(analysis_id, page))],
        [InlineKeyboardButton(text=t("Отмена", "Cancel"), callback_data=history_delete_no_callback_data(analysis_id, page))],
    ])


def history_compare_select_keyboard(
    records: "list[AnalysisRecord]", *, step: int, page: int, total_pages: int, older_id: "int | None" = None,
) -> InlineKeyboardMarkup:
    """Step 1 picks the OLDER analysis (older_id is None); step 2 picks the
    NEWER one, with older_id threaded through every button's callback_data
    (pick AND pagination) since there is no server-side state for this flow
    -- see the CB_HISTORY_COMPARE_* prefixes' docstring above."""
    rows = []
    for i, record in enumerate(records, start=1):
        if step == 1:
            data = history_compare_pick_older_callback_data(record.id)
        else:
            data = history_compare_pick_newer_callback_data(older_id, record.id)
        rows.append([InlineKeyboardButton(text=t(f"Выбрать {i}", f"Select {i}"), callback_data=data)])

    nav_row = []
    if step == 1:
        page_data = history_compare_page1_callback_data
    else:
        page_data = lambda p: history_compare_page2_callback_data(older_id, p)  # noqa: E731
    if page > 0:
        nav_row.append(InlineKeyboardButton(text=t("← Назад", "← Back"), callback_data=page_data(page - 1)))
    if page < total_pages - 1:
        nav_row.append(InlineKeyboardButton(text=t("Вперёд →", "Next →"), callback_data=page_data(page + 1)))
    if nav_row:
        rows.append(nav_row)

    rows.append([InlineKeyboardButton(text=t("❌ Отмена", "❌ Cancel"), callback_data=CB_HISTORY_COMPARE_CANCEL)])
    return InlineKeyboardMarkup(inline_keyboard=rows)
