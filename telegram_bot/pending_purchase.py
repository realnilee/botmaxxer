"""Short-lived, in-memory holding place for a just-produced AnalysisResult
between "free preview sent, Buy button shown" and "payment confirmed" --
NOT a general-purpose cache and NOT part of Session.

Session (telegram_bot/session.py) is explicitly documented as holding
nothing after a report is produced ("nothing here is retained after a
report is produced", SessionManager.clear()'s docstring: "so nothing about
this user's photos survives past the request that needed them") -- an
AnalysisResult with embed_images=True carries the user's own photo as a
base64 data URI (see EmbeddedImage), so storing it indefinitely in Session
would quietly reintroduce the exact privacy issue Phase 12's
_strip_embedded_images was written to close (see services.py).

The paid flow still needs SOMETHING to hand to render_html once payment is
confirmed, without re-running MediaPipe or asking the user to resend their
photo for a purchase made right after seeing their free result. A short TTL
is the compromise: long enough to complete a real payment, short enough
that this is clearly transient request-scoped state, not a second history
store. Once the ЮKassa provider token is wired up, cb_buy_full_report's
successful_payment handler calls pop_if_valid() -- a miss (expired or never
set) means the user is asked to send a photo again rather than silently
producing a broken/empty report.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from cv_pipeline.presentation_types import AnalysisResult

PENDING_PURCHASE_TTL = timedelta(minutes=20)


class PendingPurchaseStore:
    def __init__(self) -> None:
        self._entries: dict[int, tuple["AnalysisResult", datetime]] = {}

    def put(self, user_id: int, result: "AnalysisResult") -> None:
        self._purge_expired()
        self._entries[user_id] = (result, datetime.now() + PENDING_PURCHASE_TTL)

    def pop_if_valid(self, user_id: int) -> Optional["AnalysisResult"]:
        entry = self._entries.pop(user_id, None)
        if entry is None:
            return None
        result, expires_at = entry
        if datetime.now() >= expires_at:
            return None
        return result

    def peek(self, user_id: int) -> Optional["AnalysisResult"]:
        """Same freshness check as pop_if_valid, but does NOT remove the
        entry -- used by cb_buy_full_report to confirm there's something to
        sell BEFORE creating a real ЮKassa payment (charging a card for a
        report that's about to turn out to be gone would be worse than not
        offering to pay at all)."""
        entry = self._entries.get(user_id)
        if entry is None:
            return None
        result, expires_at = entry
        if datetime.now() >= expires_at:
            return None
        return result

    def _purge_expired(self) -> None:
        now = datetime.now()
        expired = [user_id for user_id, (_result, expires_at) in self._entries.items() if now >= expires_at]
        for user_id in expired:
            del self._entries[user_id]
