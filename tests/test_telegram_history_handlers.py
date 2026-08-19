"""Phase 12: handler-level tests for the /history flow (list, pagination,
open/view, delete + confirm/cancel) -- these exercise the REAL aiogram
handler functions in telegram_bot/handlers.py against a REAL SQLite DB
(via the db_path fixture), with only the actual Telegram Bot API calls
mocked out (same style as tests/test_telegram_bot.py's message/callback
mocks, reused directly from there). See docs/06_face_engine_redesign.md
sec.24.

Ownership tests here are DEFENSE IN DEPTH on top of the exhaustive
persistence-layer ownership tests in tests/test_history.py and the
service-layer ones in tests/test_history_service.py -- these prove the
same guarantee holds when going through a real callback handler, not just
through history.py/services.py functions called directly.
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
    """_make_callback's message is a plain MagicMock -- edit_text isn't an
    AsyncMock by default (only progress messages built via
    _make_progress_message get that), so callbacks that go through
    handlers._safe_edit need it set explicitly to actually await."""
    callback = _make_callback(user_id, data)
    callback.message.edit_text = AsyncMock()
    return callback


# ---------------------------------------------------------------------------
# /history command + 📚 button: empty / single / multiple entries
# ---------------------------------------------------------------------------

def test_history_command_empty_shows_empty_state(db_path):
    message = _make_message(1)
    asyncio.run(handlers.cmd_history(message, db_path))
    text = message.answer.call_args[0][0]
    assert text == handlers.HISTORY_EMPTY_TEXT
    # Phase 21 sec.16: empty states must offer a next action, not a dead end
    keyboard = message.answer.call_args[1].get("reply_markup")
    assert keyboard is not None
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    assert any("оценк" in t.lower() for t in button_texts)


def test_history_command_single_entry_lists_it(db_path):
    _save(db_path, 1)
    message = _make_message(1)
    asyncio.run(handlers.cmd_history(message, db_path))
    text, kwargs = message.answer.call_args[0][0], message.answer.call_args[1]
    assert "1." in text
    assert "У тебя сохранено: 1" in text
    assert kwargs.get("reply_markup") is not None


def test_history_open_button_shows_first_page(db_path):
    _save(db_path, 1)
    callback = _make_callback(1, handlers.CB_HISTORY_OPEN)
    asyncio.run(handlers.cb_history_open(callback, db_path))
    callback.message.answer.assert_awaited_once()


def test_history_list_shows_two_users_data_separately(db_path):
    _save(db_path, 1)
    _save(db_path, 1)
    _save(db_path, 2)
    m1 = _make_message(1)
    asyncio.run(handlers.cmd_history(m1, db_path))
    assert "У тебя сохранено: 2" in m1.answer.call_args[0][0]

    m2 = _make_message(2)
    asyncio.run(handlers.cmd_history(m2, db_path))
    assert "У тебя сохранено: 1" in m2.answer.call_args[0][0]


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------

def test_history_first_page_has_only_forward_button(db_path):
    for _ in range(12):
        _save(db_path, 1)
    message = _make_message(1)
    asyncio.run(handlers.cmd_history(message, db_path))
    text = message.answer.call_args[0][0]
    assert "12" in text
    keyboard = message.answer.call_args[1]["reply_markup"]
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    assert "Вперёд →" in button_texts
    assert "← Назад" not in button_texts


def test_history_page_callback_navigates_to_last_page(db_path):
    for _ in range(7):  # page_size=5 -> page 0 has 5, page 1 (last) has 2
        _save(db_path, 1)
    callback = _editable_callback(1, "history:page:1")
    asyncio.run(handlers.cb_history_page(callback, db_path))
    callback.message.edit_text.assert_awaited_once()
    keyboard = callback.message.edit_text.call_args[1]["reply_markup"]
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    assert "← Назад" in button_texts
    assert "Вперёд →" not in button_texts


# ---------------------------------------------------------------------------
# Opening (viewing) a saved report
# ---------------------------------------------------------------------------

def test_history_view_success_sends_html(db_path):
    """Phase 20 sec.5: HTML is the only document sent for a reopened
    historical evaluation -- no PDF, no separate recommendations PDF."""
    analysis_id = _save(db_path, 1, _synthetic_full_result())
    callback = _make_callback(1, f"history:view:{analysis_id}")
    asyncio.run(handlers.cb_history_view(callback, db_path))
    assert callback.message.answer_document.await_count == 1
    assert callback.message.answer_document.call_args_list[0].kwargs.get("caption") == handlers.HTML_REPORT_CAPTION


def test_history_view_missing_id_shows_generic_error(db_path):
    callback = _make_callback(1, "history:view:999999")
    asyncio.run(handlers.cb_history_view(callback, db_path))
    callback.message.answer_document.assert_not_awaited()
    assert callback.message.answer.call_args[0][0] == handlers._HISTORY_GENERIC_ERROR_TEXT


def test_history_view_unsupported_schema_shows_distinct_message(db_path):
    analysis_id = history.save_analysis(
        db_path, 1, schema_version="99.0", analysis_engine_version="e", scoring_model_version="s",
        overall_score=50.0, psl_tier="average", front_available=True, profile_available=False,
        result_json='{"schema_version": "99.0", "analysis_engine_version": "e", "scoring_model_version": "s"}',
    )
    callback = _make_callback(1, f"history:view:{analysis_id}")
    asyncio.run(handlers.cb_history_view(callback, db_path))
    text = callback.message.answer.call_args[0][0]
    assert text == handlers._HISTORY_ERROR_TEXTS["unsupported_schema"]
    assert text != handlers._HISTORY_GENERIC_ERROR_TEXT
    callback.message.answer_document.assert_not_awaited()


# ---------------------------------------------------------------------------
# Delete + confirm / cancel
# ---------------------------------------------------------------------------

def test_history_delete_prompt_shows_confirmation_keyboard(db_path):
    analysis_id = _save(db_path, 1)
    callback = _make_callback(1, f"history:del:{analysis_id}:0")
    asyncio.run(handlers.cb_history_delete_prompt(callback))
    callback.message.answer.assert_awaited_once()
    text, kwargs = callback.message.answer.call_args[0][0], callback.message.answer.call_args[1]
    assert text == handlers.HISTORY_DELETE_PROMPT_TEXT
    assert kwargs.get("reply_markup") is not None


def test_history_delete_yes_removes_the_analysis(db_path):
    analysis_id = _save(db_path, 1)
    callback = _editable_callback(1, f"history:delyes:{analysis_id}:0")
    asyncio.run(handlers.cb_history_delete_yes(callback, db_path))

    assert history.get_analysis(db_path, 1, analysis_id) is None
    # Phase 20 sec.4: dynamic update -- the confirmation message is edited
    # into the FRESH list (or the empty state), not a static "deleted" line.
    callback.message.edit_text.assert_awaited_once()
    assert callback.message.edit_text.call_args[0][0] == handlers.HISTORY_EMPTY_TEXT


def test_history_delete_no_cancels_without_deleting(db_path):
    analysis_id = _save(db_path, 1)
    callback = _editable_callback(1, f"history:delno:{analysis_id}:0")
    asyncio.run(handlers.cb_history_delete_no(callback))

    assert history.get_analysis(db_path, 1, analysis_id) is not None
    callback.message.edit_text.assert_awaited_once()
    assert callback.message.edit_text.call_args[0][0] == handlers.HISTORY_DELETE_CANCELLED_TEXT


# ---------------------------------------------------------------------------
# Phase 20 sec.4: dynamic history update after deletion -- the list message
# must show the CURRENT state immediately, without the user re-running
# /history, and must never show a stale (already-deleted) analysis_id.
# ---------------------------------------------------------------------------

def test_delete_first_of_two_updates_list_to_show_only_the_second(db_path):
    first_id = _save(db_path, 1)
    second_id = _save(db_path, 1)

    callback = _editable_callback(1, f"history:delyes:{first_id}:0")
    asyncio.run(handlers.cb_history_delete_yes(callback, db_path))

    assert history.get_analysis(db_path, 1, first_id) is None
    assert history.get_analysis(db_path, 1, second_id) is not None
    text = callback.message.edit_text.call_args[0][0]
    keyboard = callback.message.edit_text.call_args[1]["reply_markup"]
    assert "У тебя сохранено: 1" in text
    callback_datas = [btn.callback_data for row in keyboard.inline_keyboard for btn in row]
    # the deleted id must never appear in the rebuilt keyboard
    assert not any(f":{first_id}:" in cd or cd.endswith(f":{first_id}") for cd in callback_datas)


def test_delete_second_of_two_updates_list_to_show_only_the_first(db_path):
    first_id = _save(db_path, 1)
    second_id = _save(db_path, 1)

    callback = _editable_callback(1, f"history:delyes:{second_id}:0")
    asyncio.run(handlers.cb_history_delete_yes(callback, db_path))

    assert history.get_analysis(db_path, 1, second_id) is None
    assert history.get_analysis(db_path, 1, first_id) is not None
    text = callback.message.edit_text.call_args[0][0]
    assert "У тебя сохранено: 1" in text


def test_delete_last_remaining_shows_empty_state(db_path):
    analysis_id = _save(db_path, 1)

    callback = _editable_callback(1, f"history:delyes:{analysis_id}:0")
    asyncio.run(handlers.cb_history_delete_yes(callback, db_path))

    assert history.get_analysis(db_path, 1, analysis_id) is None
    assert callback.message.edit_text.call_args[0][0] == handlers.HISTORY_EMPTY_TEXT
    # Phase 21 sec.16: the empty state after deleting the last evaluation
    # still offers a next action, not a dead end
    assert callback.message.edit_text.call_args[1].get("reply_markup") is not None


def test_delete_updates_keyboard_numbering_to_match_remaining_records(db_path):
    ids = [_save(db_path, 1) for _ in range(3)]
    callback = _editable_callback(1, f"history:delyes:{ids[0]}:0")
    asyncio.run(handlers.cb_history_delete_yes(callback, db_path))

    records, total = asyncio.run(services.list_history(db_path, 1, page=0))
    assert total == 2
    assert {r.id for r in records} == {ids[1], ids[2]}
    keyboard = callback.message.edit_text.call_args[1]["reply_markup"]
    open_labels = [btn.text for row in keyboard.inline_keyboard for btn in row if "Открыть" in btn.text]
    assert open_labels == ["👁 Открыть 1", "👁 Открыть 2"]  # renumbered, not stale


def test_failed_delete_leaves_list_untouched_not_rebuilt(db_path, monkeypatch):
    analysis_id = _save(db_path, 1)

    async def _boom(*_args, **_kwargs):
        raise RuntimeError("db boom")

    monkeypatch.setattr(handlers, "delete_from_history", _boom)
    callback = _editable_callback(1, f"history:delyes:{analysis_id}:0")
    asyncio.run(handlers.cb_history_delete_yes(callback, db_path))

    assert history.get_analysis(db_path, 1, analysis_id) is not None  # untouched
    assert callback.message.edit_text.call_args[0][0] == handlers._HISTORY_GENERIC_ERROR_TEXT


# ---------------------------------------------------------------------------
# Ownership enforcement -- defense in depth at the handler level
# ---------------------------------------------------------------------------

def test_history_view_cannot_be_used_to_read_another_users_analysis(db_path):
    victim_id = _save(db_path, 1, _synthetic_full_result())

    attacker_callback = _make_callback(999, f"history:view:{victim_id}")
    asyncio.run(handlers.cb_history_view(attacker_callback, db_path))

    attacker_callback.message.answer_document.assert_not_awaited()
    text = attacker_callback.message.answer.call_args[0][0]
    assert text == handlers._HISTORY_GENERIC_ERROR_TEXT  # identical to "not found" -- no distinguishing leak


def test_history_delete_cannot_be_used_to_delete_another_users_analysis(db_path):
    victim_id = _save(db_path, 1)

    attacker_callback = _editable_callback(999, f"history:delyes:{victim_id}:0")
    asyncio.run(handlers.cb_history_delete_yes(attacker_callback, db_path))

    assert history.get_analysis(db_path, 1, victim_id) is not None  # victim's record untouched
    _records, total = asyncio.run(services.list_history(db_path, 1, page=0))
    assert total == 1
    # attacker sees the generic error, never a rebuilt list of the VICTIM's data
    assert attacker_callback.message.edit_text.call_args[0][0] == handlers._HISTORY_GENERIC_ERROR_TEXT


def test_history_list_never_shows_another_users_entries_via_pagination(db_path):
    for _ in range(3):
        _save(db_path, 1)
    for _ in range(9):
        _save(db_path, 2)  # attacker has more pages than the victim

    victim_message = _make_message(1)
    asyncio.run(handlers.cmd_history(victim_message, db_path))
    assert "У тебя сохранено: 3" in victim_message.answer.call_args[0][0]

    victim_page_callback = _editable_callback(1, "history:page:1")
    asyncio.run(handlers.cb_history_page(victim_page_callback, db_path))
    # only 3 total for user 1 -> page 1 doesn't exist, page clamps to whatever
    # list_history legitimately returns for THIS user (empty, never user 2's rows)
    text = victim_page_callback.message.edit_text.call_args[0][0]
    assert "9" not in text
