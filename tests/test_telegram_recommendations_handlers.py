"""Phase 14: handler-level tests for the recommendation summary text + PDF,
both right after a fresh analysis (_finalize) and when reopening a
historical analysis via /history (cb_history_view). See
docs/06_face_engine_redesign.md sec.26.
"""
from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

import telegram_bot.handlers as handlers
import telegram_bot.history as history
import telegram_bot.services as services
from telegram_bot.keyboards import CB_BUY_FULL_REPORT, CB_SHOW_PACKS
from telegram_bot.pending_purchase import PendingPurchaseStore
from telegram_bot.session import SessionManager
from telegram_bot.states import UserState
from tests.test_analysis_schema import _synthetic_full_result
from tests.test_telegram_bot import _last_edit_text, _make_callback, _make_message, _valid_sized_jpeg_bytes


def _accepted_result():
    """_synthetic_full_result() deliberately includes a REJECTED profile
    photo (Phase 8 fixture, used to test rejection handling elsewhere) --
    these tests need a fully-accepted analysis so _finalize reaches
    _send_report/recommendations instead of returning early on the
    rejection branch."""
    result = _synthetic_full_result()
    accepted_profile = dataclasses.replace(result.profile_photo, rejected=False, rejection_stage=None, rejection_reasons=())
    return dataclasses.replace(result, profile_photo=accepted_profile)


@pytest.fixture
def sessions() -> SessionManager:
    return SessionManager()


@pytest.fixture
def extractor_lock() -> asyncio.Lock:
    return asyncio.Lock()


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


@pytest.fixture
def pending_purchases() -> PendingPurchaseStore:
    return PendingPurchaseStore()


def _save(db_path: Path, user_id: int, result=None) -> int:
    return asyncio.run(services.save_analysis_to_history(db_path, user_id, result if result is not None else _synthetic_full_result()))


# ---------------------------------------------------------------------------
# Monetization: the free preview (score + tier + top strengths, text only,
# see _format_free_preview) is now what a fresh analysis sends -- the full
# HTML report (with recommendations rendered inside it, see
# cv_pipeline/html_report.py::_render_recommendations) is the paid product,
# sent only once payment is confirmed (see cb_buy_full_report), not here.
# ---------------------------------------------------------------------------

def test_fresh_analysis_sends_free_preview_with_buy_button_and_no_html_yet(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    fake_result = _accepted_result()
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=fake_result))
    monkeypatch.setattr(handlers, "render_html", AsyncMock(side_effect=lambda result, path: path))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(30)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(30, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(
        message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases,
    ))

    # message.answer was called multiple times: progress, history offer --
    # the free preview itself is now an image (see telegram_bot.preview_card),
    # sent via answer_photo with this text as its caption.
    assert message.answer_photo.await_count == 1
    preview = message.answer_photo.call_args.kwargs["caption"]
    assert preview.startswith(handlers.FREE_PREVIEW_HEADER)
    assert "разблокировать" in preview  # sales copy, not result data

    # the card's blur is the paywall -- the caption must NOT spell out the
    # very result that's being blurred (score, tier, strengths)
    score = fake_result.psl.score_0_100
    assert "Оценка:" not in preview
    assert "PSL:" not in preview
    assert "Сильные стороны" not in preview
    assert f"{score:.1f}" not in preview

    # the free preview came with the Buy button plus the packs entry point
    markup = message.answer_photo.call_args.kwargs.get("reply_markup")
    assert markup is not None
    callbacks = [button.callback_data for row in markup.inline_keyboard for button in row]
    assert CB_BUY_FULL_REPORT in callbacks
    assert CB_SHOW_PACKS in callbacks

    # no document sent for free -- the HTML report is the paid product now
    assert message.answer_document.await_count == 0

    # the result is held for a short-TTL purchase, not lost
    assert pending_purchases.pop_if_valid(30) is fake_result


def test_free_preview_failure_is_reported_not_swallowed(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Unlike the old HTML-is-the-critical-path behavior, building the free
    preview card IS now the critical path -- a failure here must surface to
    the user (REPORT_ERROR_TEXT), not be swallowed the way the old
    best-effort recommendations summary was."""
    fake_result = _accepted_result()
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=fake_result))
    monkeypatch.setattr(handlers, "render_html", AsyncMock(side_effect=lambda result, path: path))
    monkeypatch.setattr(handlers, "render_preview_card", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(31)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(31, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(
        message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases,
    ))

    assert message.answer_document.await_count == 0
    progress = message.answer.return_value
    assert _last_edit_text(progress) == handlers.REPORT_ERROR_TEXT
    assert pending_purchases.pop_if_valid(31) is None  # never reached the put() call


# ---------------------------------------------------------------------------
# Historical reopen: recommendations summary text + HTML report, without
# any CV re-run
# ---------------------------------------------------------------------------

def test_history_view_sends_recommendations_summary_and_html(db_path):
    analysis_id = _save(db_path, 1, _synthetic_full_result())
    callback = _make_callback(1, f"history:view:{analysis_id}")

    asyncio.run(handlers.cb_history_view(callback, db_path))

    answer_texts = [call.args[0] for call in callback.message.answer.call_args_list]
    summary_texts = [t for t in answer_texts if t.startswith(handlers.RECOMMENDATIONS_HEADER)]
    assert len(summary_texts) == 1

    assert callback.message.answer_document.await_count == 1
    assert callback.message.answer_document.call_args_list[0].kwargs.get("caption") == handlers.HTML_REPORT_CAPTION


def test_history_view_recommendations_failure_does_not_break_html(db_path, monkeypatch):
    analysis_id = _save(db_path, 1, _synthetic_full_result())
    callback = _make_callback(1, f"history:view:{analysis_id}")

    async def _fail(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(handlers, "build_saved_recommendations", _fail)

    asyncio.run(handlers.cb_history_view(callback, db_path))

    # the historical HTML report is still sent despite the best-effort
    # in-chat recommendations summary blowing up
    assert callback.message.answer_document.await_count == 1
    assert callback.message.answer_document.call_args_list[0].kwargs.get("caption") == handlers.HTML_REPORT_CAPTION


def test_history_view_recommendations_never_calls_analyze_face(db_path, monkeypatch):
    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called when reopening a saved analysis")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    analysis_id = _save(db_path, 1, _synthetic_full_result())
    callback = _make_callback(1, f"history:view:{analysis_id}")

    asyncio.run(handlers.cb_history_view(callback, db_path))

    assert callback.message.answer_document.await_count == 1
