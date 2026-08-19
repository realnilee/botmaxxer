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
from telegram_bot.session import SessionManager
from telegram_bot.states import UserState
from tests.test_analysis_schema import _synthetic_full_result
from tests.test_telegram_bot import _make_callback, _make_message, _valid_sized_jpeg_bytes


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


def _save(db_path: Path, user_id: int, result=None) -> int:
    return asyncio.run(services.save_analysis_to_history(db_path, user_id, result if result is not None else _synthetic_full_result()))


# ---------------------------------------------------------------------------
# Phase 20 sec.5/18: HTML is the ONLY document sent -- recommendations are
# rendered INSIDE it (cv_pipeline/html_report.py::_render_recommendations);
# the short in-chat text (_send_recommendations_summary) is a quick glance
# only, never a second recommendations PDF.
# ---------------------------------------------------------------------------

def test_fresh_analysis_sends_recommendations_summary_and_html(sessions, extractor_lock, db_path, monkeypatch):
    fake_result = _accepted_result()
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=fake_result))
    monkeypatch.setattr(handlers, "render_html", AsyncMock(side_effect=lambda result, path: path))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(30)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(30, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path))

    # message.answer was called multiple times: progress, recommendations
    # summary text, history offer -- find the recommendations summary among them
    answer_texts = [call.args[0] for call in message.answer.call_args_list]
    summary_texts = [t for t in answer_texts if t.startswith(handlers.RECOMMENDATIONS_HEADER)]
    assert len(summary_texts) == 1
    summary = summary_texts[0]
    assert "Оценка:" in summary
    assert "PSL:" in summary
    assert "Score:" not in summary

    # exactly one document: the HTML report (no PDF, no recommendations PDF)
    assert message.answer_document.await_count == 1
    assert message.answer_document.call_args_list[0].kwargs.get("caption") == handlers.HTML_REPORT_CAPTION


def test_recommendations_failure_does_not_break_html_report_delivery(sessions, extractor_lock, db_path, monkeypatch):
    fake_result = _accepted_result()
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=fake_result))
    monkeypatch.setattr(handlers, "render_html", AsyncMock(side_effect=lambda result, path: path))
    monkeypatch.setattr(handlers, "build_recommendations", lambda result: (_ for _ in ()).throw(RuntimeError("boom")))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(31)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(31, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path))

    # the HTML report is still sent (it's the critical path) even though
    # the best-effort in-chat recommendations summary blew up
    assert message.answer_document.await_count == 1
    assert message.answer_document.call_args_list[0].kwargs.get("caption") == handlers.HTML_REPORT_CAPTION
    assert sessions.get(31) is None  # flow still completed normally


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
