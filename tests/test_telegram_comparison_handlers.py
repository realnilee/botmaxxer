"""Phase 13: handler-level tests for the comparison flow (📊 Сравнить ->
pick older -> pick newer -> summary + PDF, plus cancel/identical/ownership
edge cases) -- exercises the REAL aiogram handler functions against a REAL
SQLite DB, only the Telegram Bot API itself mocked (same style as
tests/test_telegram_history_handlers.py). See
docs/06_face_engine_redesign.md sec.25.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import telegram_bot.handlers as handlers
import telegram_bot.history as history
import telegram_bot.services as services
from tests._presentation_fixtures import empty_result
from tests.test_analysis_schema import _synthetic_full_result
from tests.test_telegram_bot import _make_callback, _make_message


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


def _save(db_path: Path, user_id: int, result=None) -> int:
    return asyncio.run(services.save_analysis_to_history(db_path, user_id, result if result is not None else empty_result()))


def _editable_callback(user_id: int, data: str):
    callback = _make_callback(user_id, data)
    callback.message.edit_text = AsyncMock()
    return callback


# ---------------------------------------------------------------------------
# Entry point: 📊 Сравнить button only appears with 2+ analyses, opens step 1
# ---------------------------------------------------------------------------

def test_compare_button_present_in_history_list_when_two_or_more_analyses(db_path):
    _save(db_path, 1)
    _save(db_path, 1)
    message = _make_message(1)
    asyncio.run(handlers.cmd_history(message, db_path))
    keyboard = message.answer.call_args[1]["reply_markup"]
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    assert "📊 Сравнить" in button_texts


def test_compare_button_absent_with_fewer_than_two_analyses(db_path):
    _save(db_path, 1)
    message = _make_message(1)
    asyncio.run(handlers.cmd_history(message, db_path))
    keyboard = message.answer.call_args[1]["reply_markup"]
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    assert "📊 Сравнить" not in button_texts


def test_open_comparison_shows_step1_selection(db_path):
    _save(db_path, 1)
    _save(db_path, 1)
    callback = _editable_callback(1, handlers.CB_HISTORY_COMPARE_START)
    asyncio.run(handlers.cb_history_compare_start(callback, db_path))
    callback.message.edit_text.assert_awaited_once()
    text = callback.message.edit_text.call_args[0][0]
    assert text.startswith(handlers.COMPARE_STEP1_HEADER)


def test_open_comparison_with_fewer_than_two_shows_not_enough_text(db_path):
    _save(db_path, 1)
    callback = _editable_callback(1, handlers.CB_HISTORY_COMPARE_START)
    asyncio.run(handlers.cb_history_compare_start(callback, db_path))
    text = callback.message.edit_text.call_args[0][0]
    assert text == handlers.COMPARE_NOT_ENOUGH_TEXT


# ---------------------------------------------------------------------------
# Choose old -> choose new -> summary + PDF
# ---------------------------------------------------------------------------

def test_choose_older_then_shows_step2_selection(db_path):
    older_id = _save(db_path, 1)
    _save(db_path, 1)
    callback = _editable_callback(1, f"history:cmp1:{older_id}")
    asyncio.run(handlers.cb_history_compare_pick_older(callback, db_path))
    text = callback.message.edit_text.call_args[0][0]
    assert text.startswith(handlers.COMPARE_STEP2_HEADER)
    keyboard = callback.message.edit_text.call_args[1]["reply_markup"]
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    assert "❌ Отмена" in button_texts


def test_choose_newer_generates_summary_and_sends_pdf(db_path):
    older_id = _save(db_path, 1, _synthetic_full_result())
    newer_id = _save(db_path, 1, _synthetic_full_result())
    callback = _make_callback(1, f"history:cmp2:{older_id}:{newer_id}")

    asyncio.run(handlers.cb_history_compare_finish(callback, db_path))

    # cb_history_compare_finish sends a NEW "Сравниваю..." progress message
    # (callback.message.answer(...)) and then edits THAT message with the
    # summary -- same pattern as handlers._finalize's own progress message,
    # see _make_message's docstring on why .answer.return_value is fixed.
    progress = callback.message.answer.return_value
    summary_text = progress.edit_text.call_args[0][0]
    assert "📊 Сравнение готово" in summary_text
    assert "Оценка:" in summary_text
    assert "PSL:" in summary_text
    assert "Score:" not in summary_text
    callback.message.answer_document.assert_awaited_once()
    assert callback.message.answer_document.call_args.kwargs.get("caption") == handlers.COMPARISON_REPORT_CAPTION


# ---------------------------------------------------------------------------
# Cancel button at each step
# ---------------------------------------------------------------------------

def test_cancel_button_shows_cancelled_text(db_path):
    callback = _editable_callback(1, handlers.CB_HISTORY_COMPARE_CANCEL)
    asyncio.run(handlers.cb_history_compare_cancel(callback))
    callback.message.edit_text.assert_awaited_once()
    assert callback.message.edit_text.call_args[0][0] == handlers.COMPARISON_CANCELLED_TEXT


# ---------------------------------------------------------------------------
# Same analysis chosen twice
# ---------------------------------------------------------------------------

def test_choosing_same_analysis_twice_is_rejected_without_pdf(db_path):
    analysis_id = _save(db_path, 1)
    callback = _make_callback(1, f"history:cmp2:{analysis_id}:{analysis_id}")

    asyncio.run(handlers.cb_history_compare_finish(callback, db_path))

    callback.message.answer_document.assert_not_awaited()
    text = callback.message.answer.call_args[0][0]
    assert text == handlers.COMPARISON_IDENTICAL_TEXT


# ---------------------------------------------------------------------------
# Nonexistent analysis id
# ---------------------------------------------------------------------------

def test_nonexistent_analysis_id_shows_generic_unavailable_message(db_path):
    real_id = _save(db_path, 1)
    callback = _make_callback(1, f"history:cmp2:{real_id}:999999")

    asyncio.run(handlers.cb_history_compare_finish(callback, db_path))

    callback.message.answer_document.assert_not_awaited()
    progress = callback.message.answer.return_value
    text = progress.edit_text.call_args[0][0]
    assert text == handlers._COMPARISON_ERROR_TEXTS["not_found"]


# ---------------------------------------------------------------------------
# Pagination interaction during selection
# ---------------------------------------------------------------------------

def test_compare_step1_pagination_navigates_pages(db_path):
    for _ in range(7):  # page_size=5 -> page0 has 5, page1 (last) has 2
        _save(db_path, 1)
    callback = _editable_callback(1, "history:cmp1p:1")
    asyncio.run(handlers.cb_history_compare_page1(callback, db_path))
    keyboard = callback.message.edit_text.call_args[1]["reply_markup"]
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    assert "← Назад" in button_texts
    assert "Вперёд →" not in button_texts


def test_compare_step2_pagination_preserves_older_id(db_path):
    older_id = _save(db_path, 1)
    for _ in range(7):
        _save(db_path, 1)
    callback = _editable_callback(1, f"history:cmp2p:{older_id}:1")
    asyncio.run(handlers.cb_history_compare_page2(callback, db_path))
    keyboard = callback.message.edit_text.call_args[1]["reply_markup"]
    # every "pick" button on this page must still carry the SAME older_id
    for row in keyboard.inline_keyboard:
        for btn in row:
            if btn.callback_data.startswith("history:cmp2:"):
                assert btn.callback_data.startswith(f"history:cmp2:{older_id}:")


# ---------------------------------------------------------------------------
# History flow remains unchanged after a comparison
# ---------------------------------------------------------------------------

def test_history_list_and_records_unchanged_after_comparison(db_path):
    older_id = _save(db_path, 1, _synthetic_full_result())
    newer_id = _save(db_path, 1, _synthetic_full_result())

    callback = _make_callback(1, f"history:cmp2:{older_id}:{newer_id}")
    asyncio.run(handlers.cb_history_compare_finish(callback, db_path))

    records, total = asyncio.run(services.list_history(db_path, 1, page=0))
    assert total == 2
    assert {r.id for r in records} == {older_id, newer_id}
    # single-analysis open/delete still work exactly as in Phase 12 -- Phase
    # 20 sends exactly one document now (the HTML report), see
    # handlers._send_html_report.
    view_callback = _make_callback(1, f"history:view:{older_id}")
    asyncio.run(handlers.cb_history_view(view_callback, db_path))
    assert view_callback.message.answer_document.await_count == 1


# ---------------------------------------------------------------------------
# Ownership -- defense in depth at the handler level (forged callback_data)
# ---------------------------------------------------------------------------

def test_forged_callback_with_another_users_ids_is_rejected(db_path):
    victim_older = _save(db_path, 1)
    victim_newer = _save(db_path, 1)

    attacker_callback = _make_callback(999, f"history:cmp2:{victim_older}:{victim_newer}")
    asyncio.run(handlers.cb_history_compare_finish(attacker_callback, db_path))

    attacker_callback.message.answer_document.assert_not_awaited()
    progress = attacker_callback.message.answer.return_value
    text = progress.edit_text.call_args[0][0]
    assert text == handlers._COMPARISON_ERROR_TEXTS["not_found"]

    # victim's data untouched
    records, total = asyncio.run(services.list_history(db_path, 1, page=0))
    assert total == 2


def test_forged_callback_mixing_own_and_victim_id_is_rejected(db_path):
    attacker_own_id = _save(db_path, 999)
    victim_id = _save(db_path, 1)

    attacker_callback = _make_callback(999, f"history:cmp2:{attacker_own_id}:{victim_id}")
    asyncio.run(handlers.cb_history_compare_finish(attacker_callback, db_path))

    attacker_callback.message.answer_document.assert_not_awaited()
    progress = attacker_callback.message.answer.return_value
    text = progress.edit_text.call_args[0][0]
    assert text == handlers._COMPARISON_ERROR_TEXTS["not_found"]
