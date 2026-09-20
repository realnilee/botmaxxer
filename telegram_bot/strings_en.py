"""English versions of handlers.py's module-level user-facing texts.

Loaded ONLY when BOT_LANG=en (see the bottom of handlers.py): every UPPER_CASE
name defined here replaces the same-named Russian constant in handlers.py.
Kept as one file on purpose, so the whole English copy of the bot can be
proofread top to bottom in a single sitting -- the Russian originals stay in
handlers.py untouched, which is what keeps the Russian bot's text unchanged.

Terminology: a "rating" is one face analysis (the Russian "оценка"); the paid
product is the "full report". Prices are in Telegram Stars (see
keyboards.CURRENCY).

Rules for editing: every name here MUST already exist in handlers.py (a typo
fails loudly at startup, see apply_overrides), and a {placeholder} must match
the ones the Russian constant uses.
"""
from __future__ import annotations

from telegram_bot import config as bot_config
from telegram_bot import keyboards as kb

_new = kb.MENU_NEW_ANALYSIS_TEXT
_history = kb.MENU_HISTORY_TEXT
_compare = kb.MENU_COMPARE_TEXT
_help = kb.MENU_HELP_TEXT

SUPPORT_LINE = (
    f"🆘 Support: {bot_config.SUPPORT_USERNAME}\n"
    "If something isn't working or you have questions, message support."
)

START_TEXT = (
    "👋 Welcome to Face Verdict.\n\n"
    "Send a clear, front-facing selfie and I'll measure your face: symmetry, canthal tilt, proportions, "
    "jawline and more. You get a PSL-style score, your tier, and a full breakdown of what's strong and "
    "what's holding you back.\n\n"
    "Honest numbers, no flattery.\n\n"
    "Tap below to start."
)

CONSENT_TEXT = (
    "Before we continue, please confirm a few things 🙏\n\n"
    "By tapping “I agree” you confirm that:\n"
    "1️⃣ you are 18 or older;\n"
    "2️⃣ you are sending your own photos (or you have the right to use them);\n"
    "3️⃣ you explicitly consent to us processing your facial images to calculate your rating — facial images "
    "can count as biometric data, so we ask for this separately;\n"
    "4️⃣ photos are used only to calculate your rating and are NOT stored permanently — they are deleted right "
    "after (at most 20 minutes in temporary memory so you can unlock your report); only the results (score, "
    "metrics, recommendations) are kept, without the original photos;\n"
    "5️⃣ your results are saved in your history — available under “My ratings”;\n"
    "6️⃣ you can withdraw your consent and delete your saved data at any time — see /privacy.\n\n"
    "This is entertainment, not medical or scientific advice.\n\n"
    "Details at any time via /privacy."
)

PRIVACY_TEXT = (
    "🔒 Privacy\n\n"
    "What is NOT stored:\n"
    "• the photos themselves — they are used only at the moment of analysis and for the report you receive "
    "right away; if you have not unlocked the report yet, the photo stays in temporary memory for at most "
    "20 minutes so you can do it, then it is discarded;\n"
    "• your ratings history never contains a photo in any form.\n\n"
    "What IS stored in your history:\n"
    "• rating results — overall score, PSL tier, metrics, categories, recommendations;\n"
    "• the date of the rating and the gender you selected.\n\n"
    "What photos are used for:\n"
    "• only for the current analysis and the report sent to you in this chat.\n\n"
    "How to delete your data:\n"
    "• delete a single rating — the 🗑 button under “My ratings”;\n"
    "• delete your whole history and consent — the /deletemydata command.\n\n"
    f"{SUPPORT_LINE}"
)

DELETE_ALL_CONFIRM_TEXT = (
    "⚠️ This will permanently delete ALL of your saved ratings history.\n\n"
    "Continue?"
)
DELETE_ALL_DONE_TEXT = "Done — your whole history has been deleted."
RATE_LIMITED_TEXT = "Too many requests in a row 🙏\n\nWait a moment and try again."
SEX_PROMPT_TEXT = "Are you male or female?"
MAIN_MENU_HINT_TEXT = (
    f"{_new} · {_history} · {_compare} · {_help}\n\n"
    "The menu below is always at hand — no need to remember commands."
)

HELP_TEXT = (
    "❓ How it works\n\n"
    "The bot analyzes a face photo and calculates an overall score (0–100) and a PSL tier from visual "
    "proportions and metrics. It is product analytics based on a photo, not a scientific assessment of "
    "appearance.\n\n"
    f"{_new} — send a front-facing photo (and optionally a side profile) and get your score, PSL tier, a "
    "breakdown by category and recommendations — all in one HTML report.\n"
    f"{_history} — your history is saved and stays available even after the bot restarts. You can open or "
    "delete any saved rating there.\n"
    f"{_compare} — compare two saved ratings and see what changed.\n"
    "/privacy — what data is stored, what isn't, and how to delete it.\n"
    "/terms — prices, terms, refunds and seller details.\n\n"
    "How to take the photo:\n"
    "• Front — look straight into the camera, whole face in frame, no heavy filters.\n"
    "• Profile — strictly from the side, the cleanest angle possible, no hair over the face.\n"
    "• Good, even lighting.\n"
    "• For the best quality, send the photo as a file 📎 rather than as a regular photo — Telegram may "
    "compress regular photos, which sometimes makes the face (especially in profile) undetectable.\n"
    "• If the profile wasn't recognized, try sending exactly that photo as a file (📎).\n\n"
    f"{SUPPORT_LINE}"
)
RESUME_TEXT = "You already have an unfinished rating."
RESTART_TEXT = "Starting over 🔄"
CANCEL_TEXT = "Rating cancelled.\n\nWhen you want to try again, tap the button below."
FRONT_ACCEPTED_TEXT = (
    "Front photo received ✅\n\n"
    "You can now add a side-profile photo.\n"
    "This increases the number of available measurements.\n\n"
    "💡 It's better to send the profile as a file (📎), not as a regular photo — Telegram may compress photos "
    "sent the regular way, and a face from the side sometimes stops being recognized.\n\n"
    "What would you like to do?"
)
DUPLICATE_FRONT_TEXT = "I've already received your front photo.\n\nYou can:"
WAITING_FOR_PROFILE_HINT = "Waiting for your side-profile photo 📸, or pick one of the options:"
WAITING_FOR_FRONT_HINT = "Send a front-facing photo of your face 📸"

PHOTO_INSTRUCTIONS_CAPTION = (
    "📸 How to take the photo\n\n"
    "Front:\n"
    "• look straight into the camera, no head tilt or turn;\n"
    "• whole face in frame, calm neutral expression;\n"
    "• good, even lighting, no harsh shadows;\n"
    "• no glasses, hair not covering the face.\n\n"
    "Profile:\n"
    "• strictly from the side (not 3/4), camera at eye level;\n"
    "• the outlines of the nose, lips and chin are visible;\n"
    "• hair doesn't cover the face and jawline;\n"
    "• no headphones or headwear.\n\n"
    "A light, even background and good photo quality — no heavy compression or filters."
)

PROGRESS_QUALITY = "🔍 Checking photo quality..."
PROGRESS_ANALYZING = "🧠 Analyzing your face..."
PROGRESS_SCORING = "📊 Calculating metrics..."
PROGRESS_PDF = "🌐 Building your report..."
PROGRESS_DONE = "✅ Done!"
QUEUE_POSITION_TEXT = "⏳ I'm processing other ratings right now. People ahead of you: {n}. Your turn is coming soon!"

REPORT_CAPTION = "📄 Main report"
HTML_REPORT_CAPTION = "🌐 Report"
UNLOCKED_CARD_CAPTION = "🔓 Full report unlocked"
INVALID_CONTENT_TEXT = "Waiting for a photo 📸\n\nSend a front-facing photo of your face."
UNSUPPORTED_DOCUMENT_TEXT = "This file doesn't work 📎\n\nSend a photo in JPG, PNG or WEBP format."
PROFILE_FACE_DETECTION_RETRY_TEXT = (
    "❌ Couldn't detect the profile.\n\n"
    "Most often the cause is Telegram's photo compression. Try:\n"
    "• sending the same photo as a file via 📎 (usually fixes it right away);\n"
    "• or retaking it: strictly from the side, face fully visible, no hair over the face, good lighting."
)
REPORT_ERROR_TEXT = "Couldn't build the report.\n\nPlease try again."
UNEXPECTED_ERROR_TEXT = "Something went wrong. Please try again a bit later."
SKIP_NOT_READY_TEXT = "Send a front-facing photo first."
ALREADY_PROCESSING_TEXT = "I'm still processing your previous photo, please wait 🙏"
HISTORY_OFFER_TEXT = "Want to look at your past ratings?"

HISTORY_EMPTY_TEXT = "📚 My ratings\n\nYou have no saved ratings yet."
HISTORY_LIST_ERROR_TEXT = "Couldn't load your ratings history. Please try again later."
HISTORY_DELETE_PROMPT_TEXT = "Delete this rating?"
HISTORY_DELETE_CANCELLED_TEXT = "Cancelled."
_HISTORY_ERROR_TEXTS = {
    "not_found": "Couldn't open this rating. Please try again later.",
    "corrupted": "Couldn't open this rating. Please try again later.",
    "unsupported_schema": "This old rating can no longer be opened in the current version of the bot.",
}
_HISTORY_GENERIC_ERROR_TEXT = "Couldn't open this rating. Please try again later."

COMPARE_STEP1_HEADER = "📊 Pick the older rating"
COMPARE_STEP2_HEADER = "Now pick the newer rating"
COMPARE_NOT_ENOUGH_TEXT = "Not enough saved ratings to compare — you need at least two."
COMPARISON_GENERATING_TEXT = "📊 Comparing ratings..."
COMPARISON_IDENTICAL_TEXT = "You can't compare a rating with itself.\nPick a different rating."
COMPARISON_CANCELLED_TEXT = "Comparison cancelled."
COMPARISON_REPORT_CAPTION = "✅ Comparison ready 📊"
_COMPARISON_ERROR_TEXTS = {
    "not_found": "This rating isn't available.",
    "corrupted": "Couldn't open one of the ratings.",
    "unsupported_schema": "This old rating can no longer be opened in the current version of the bot.",
}
_COMPARISON_GENERIC_ERROR_TEXT = "Couldn't compare the ratings. Please try again later."

RECOMMENDATIONS_HEADER = "📊 Rating ready"
RECOMMENDATIONS_PRIORITIES_HEADER = "🎯 What to focus on:"
RECOMMENDATIONS_STRENGTHS_HEADER = "💪 Strengths:"
RECOMMENDATIONS_PDF_CAPTION = "🎯 Recommendations"

FREE_PREVIEW_HEADER = "🔒 Rating ready — result hidden"
FREE_PREVIEW_UNLOCK_TEXT = (
    "Your result is already calculated. Buy the full report to unlock:\n"
    "• your PSL score and tier\n"
    "• your Structure, Harmony and Presentation scores\n"
    "• every facial metric annotated on your photo\n"
    "• personalized recommendations on what to improve"
)
FREE_PREVIEW_DISCOUNT_LINE = "🎁 First purchase — {price}⭐ instead of {full}⭐, today only."
FREE_PREVIEW_CREDITS_LINE = "💰 Your balance: {credits} {word} — unlock this one with a single tap."
FREE_PREVIEW_PACKS_LINE = "📦 Buy a bundle — every report gets cheaper, up to −{percent}%."

PAYMENTS_COMING_SOON_TEXT = (
    "Payments will be available soon — we're connecting the payment system. "
    "Please check back later 🙏"
)
PENDING_PURCHASE_EXPIRED_TEXT = (
    "I couldn't find a fresh rating to unlock — send a photo again to get a result "
    "and buy the full report."
)
PAYMENT_LINK_TEXT = "The payment link is ready — after paying, the report will arrive here automatically."
PAYMENT_CREATION_FAILED_TEXT = "Couldn't create the payment. Please try again in a couple of minutes."

CREDIT_SPENT_TEXT = "✅ Report unlocked. Balance left: {left}."
PACK_PAYMENT_LINK_TEXT = "The bundle payment link is ready — your balance will top up automatically after payment."
PACK_PAID_TEXT = (
    "✅ Payment received — {credits} {word} added to your balance.\n"
    "Balance now: {balance}.\n\n"
    "Send a photo (📸 New rating) — the result will unlock with one tap, no payment needed."
)
PACK_PAID_UNLOCKING_TEXT = (
    "✅ Payment received — {credits} {word} added to your balance.\n"
    "Unlocking your report — 1 spent, balance left: {left}."
)
INVALID_CALLBACK_TEXT = "Couldn't process the request. Please try again via /history."

TERMS_REFUND_TEXT = (
    "Refunds and cancellation:\n"
    "• The report is generated automatically and sent to this chat right after payment.\n"
    "• If you paid but the report didn't arrive, or arrived damaged and we couldn't re-send it, we will refund "
    "the full amount. Contact support within 14 days of payment and tell us when you paid.\n"
    "• Reports from a bundle that you haven't opened yet can be refunded: the price of the unused reports is "
    "returned on request within 14 days of buying the bundle.\n"
    "• Once a report has been delivered, the service is considered fully provided and it is not refundable.\n"
    "• Refunds go back to the original payment method (Telegram Stars are returned to your Stars balance) "
    "within 10 business days of approval."
)


def apply_overrides(namespace: dict) -> None:
    """Replace the Russian constants in `namespace` (handlers.py's globals)
    with the English ones above. Only UPPER_CASE names count as overrides
    (helpers here are lower-case). A name that doesn't exist in the target is
    a typo or a stale entry and raises immediately, so it can never silently
    leave a Russian string in the English bot."""
    for name, value in list(globals().items()):
        if not name.lstrip("_").isupper():
            continue
        if name not in namespace:
            raise RuntimeError(f"strings_en.{name} has no counterpart in handlers.py")
        namespace[name] = value
