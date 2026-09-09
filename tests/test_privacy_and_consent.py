"""Pre-launch privacy/consent hardening: dedicated regression coverage for
the guarantees explicitly required before the first public deploy --

  - front_image/profile_image never end up in persisted history;
  - no base64 photo data ever appears in the raw result_json stored in
    SQLite (not just "the field is None on the reconstructed object" --
    the actual stored string is checked too);
  - history stays isolated per telegram_user_id (existing guarantee,
    re-verified here alongside the new privacy behavior it sits next to);
  - "delete my data" (telegram_bot.history.delete_all_analyses/
    delete_consent) actually removes everything for that user;
  - a photo/analysis is refused until consent is recorded;
  - the flow continues correctly immediately after consent is given.

See telegram_bot/services.py's _strip_embedded_images and
telegram_bot/history.py's consent functions for the implementation.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import telegram_bot.handlers as handlers
import telegram_bot.history as history
import telegram_bot.services as services
from cv_pipeline.presentation_types import EmbeddedImage
from telegram_bot.services import save_analysis_to_history
from telegram_bot.session import SessionManager
from telegram_bot.states import UserState
from tests._presentation_fixtures import empty_result
from tests.test_telegram_bot import _give_consent, _make_callback, _make_message, _valid_sized_jpeg_bytes


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


@pytest.fixture
def sessions() -> SessionManager:
    return SessionManager()


@pytest.fixture
def extractor_lock() -> asyncio.Lock:
    return asyncio.Lock()


@pytest.fixture
def pending_purchases():
    from telegram_bot.pending_purchase import PendingPurchaseStore

    return PendingPurchaseStore()


def _result_with_images() -> "services.AnalysisResult":
    front = EmbeddedImage(data_uri="data:image/jpeg;base64,FRONTPAYLOADXYZ", width=100, height=200)
    profile = EmbeddedImage(data_uri="data:image/jpeg;base64,PROFILEPAYLOADXYZ", width=100, height=200)
    return empty_result(front_image=front, profile_image=profile)


# ---------------------------------------------------------------------------
# Images never persist to history
# ---------------------------------------------------------------------------


def test_front_image_not_present_on_reconstructed_history_record(db_path):
    result = _result_with_images()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    record = history.get_analysis(db_path, 1, analysis_id)
    from cv_pipeline.analysis_schema import analysis_result_from_json
    restored = analysis_result_from_json(record.result_json)

    assert restored.front_image is None


def test_profile_image_not_present_on_reconstructed_history_record(db_path):
    result = _result_with_images()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    record = history.get_analysis(db_path, 1, analysis_id)
    from cv_pipeline.analysis_schema import analysis_result_from_json
    restored = analysis_result_from_json(record.result_json)

    assert restored.profile_image is None


def test_no_base64_photo_payload_in_the_raw_stored_result_json(db_path):
    """Stronger than checking the reconstructed object's fields are None --
    this checks the actual TEXT stored in SQLite never contains the
    original data_uri content at all, so there's no way for it to leak via
    a raw DB dump/export either."""
    result = _result_with_images()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    record = history.get_analysis(db_path, 1, analysis_id)

    assert "FRONTPAYLOADXYZ" not in record.result_json
    assert "PROFILEPAYLOADXYZ" not in record.result_json
    assert "base64" not in record.result_json


def test_result_with_no_images_round_trips_unaffected(db_path):
    """_strip_embedded_images is a no-op (returns the same object, not a
    needless copy) when there's nothing to strip -- covered directly since
    it's an easy off-by-one to get wrong (e.g. stripping when only ONE of
    the two images is set)."""
    result = empty_result()  # front_image=None, profile_image=None already
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    record = history.get_analysis(db_path, 1, analysis_id)
    from cv_pipeline.analysis_schema import analysis_result_from_json
    restored = analysis_result_from_json(record.result_json)
    assert restored == result


def test_only_front_image_set_is_still_stripped(db_path):
    front = EmbeddedImage(data_uri="data:image/jpeg;base64,ONLYFRONT", width=1, height=1)
    result = empty_result(front_image=front, profile_image=None)
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    record = history.get_analysis(db_path, 1, analysis_id)
    assert "ONLYFRONT" not in record.result_json


# ---------------------------------------------------------------------------
# Cross-user isolation (re-verified alongside the privacy fix, existing
# ownership guarantee -- see telegram_bot/history.py's module docstring)
# ---------------------------------------------------------------------------


def test_history_isolated_between_users_after_the_privacy_fix(db_path):
    asyncio.run(save_analysis_to_history(db_path, 1, _result_with_images()))
    asyncio.run(save_analysis_to_history(db_path, 2, _result_with_images()))

    user1_records = asyncio.run(services.list_history(db_path, 1, page=0))[0]
    user2_records = asyncio.run(services.list_history(db_path, 2, page=0))[0]

    assert len(user1_records) == 1
    assert len(user2_records) == 1
    assert user1_records[0].id != user2_records[0].id
    # user 2's id must not be openable by user 1
    assert history.get_analysis(db_path, 1, user2_records[0].id) is None


# ---------------------------------------------------------------------------
# Delete-my-data
# ---------------------------------------------------------------------------


def test_delete_all_analyses_removes_every_row_for_that_user(db_path):
    for _ in range(3):
        asyncio.run(save_analysis_to_history(db_path, 10, empty_result()))
    asyncio.run(save_analysis_to_history(db_path, 11, empty_result()))  # different user, must survive

    deleted_count = history.delete_all_analyses(db_path, 10)

    assert deleted_count == 3
    assert history.count_analyses(db_path, 10) == 0
    assert history.count_analyses(db_path, 11) == 1  # untouched


def test_delete_all_analyses_returns_zero_for_a_user_with_no_history(db_path):
    assert history.delete_all_analyses(db_path, 999) == 0


def test_delete_consent_removes_the_consent_record(db_path):
    history.record_consent(db_path, 20, policy_version="1")
    assert history.has_given_consent(db_path, 20, current_policy_version="1")

    deleted = history.delete_consent(db_path, 20)

    assert deleted is True
    assert not history.has_given_consent(db_path, 20, current_policy_version="1")


def test_delete_my_data_button_wipes_history_and_consent_and_resets_session(sessions, db_path):
    for _ in range(2):
        asyncio.run(save_analysis_to_history(db_path, 30, empty_result()))
    history.record_consent(db_path, 30, policy_version=handlers.CONSENT_POLICY_VERSION)
    session = sessions.get_or_create(30)
    session.state = UserState.WAITING_FOR_PROFILE

    callback = _make_callback(30, "deleteall:yes")
    callback.message.edit_text = AsyncMock()
    asyncio.run(handlers.cb_delete_all_yes(callback, sessions, db_path))

    assert history.count_analyses(db_path, 30) == 0
    assert not history.has_given_consent(db_path, 30, current_policy_version=handlers.CONSENT_POLICY_VERSION)
    # session reset back to a fresh (consent-gated) state
    assert sessions.get(30).state == UserState.WAITING_FOR_CONSENT


def test_delete_my_data_cancel_leaves_everything_untouched(sessions, db_path):
    asyncio.run(save_analysis_to_history(db_path, 31, empty_result()))
    history.record_consent(db_path, 31, policy_version=handlers.CONSENT_POLICY_VERSION)

    callback = _make_callback(31, "deleteall:no")
    callback.message.edit_text = AsyncMock()
    asyncio.run(handlers.cb_delete_all_no(callback))

    assert history.count_analyses(db_path, 31) == 1
    assert history.has_given_consent(db_path, 31, current_policy_version=handlers.CONSENT_POLICY_VERSION)


# ---------------------------------------------------------------------------
# Consent required before the first photo/analysis
# ---------------------------------------------------------------------------


def test_fresh_user_cannot_submit_a_photo_before_consent(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    run_analysis_mock = AsyncMock()
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)

    message = _make_message(40, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_not_awaited()
    assert message.answer.call_args[0][0] == handlers.CONSENT_TEXT
    assert sessions.get(40).state == UserState.WAITING_FOR_CONSENT


def test_consent_is_recorded_with_timestamp_and_policy_version(db_path):
    assert history.get_consent(db_path, 41) is None

    history.record_consent(db_path, 41, policy_version="1")

    record = history.get_consent(db_path, 41)
    assert record is not None
    assert record.consent_given is True
    assert record.policy_version == "1"
    assert record.consent_timestamp  # non-empty ISO8601 string


def test_consent_for_an_older_policy_version_does_not_count_as_current(db_path):
    history.record_consent(db_path, 42, policy_version="0")
    assert not history.has_given_consent(db_path, 42, current_policy_version="1")


# ---------------------------------------------------------------------------
# Flow continues correctly right after consent
# ---------------------------------------------------------------------------


def test_flow_continues_to_sex_prompt_immediately_after_consent(sessions, db_path):
    callback = _make_callback(50, "consent:agree")
    asyncio.run(handlers.cb_consent_agree(callback, sessions, db_path))

    assert sessions.get(50).state == UserState.WAITING_FOR_SEX
    assert callback.message.answer.call_args[0][0] == handlers.SEX_PROMPT_TEXT
    assert history.has_given_consent(db_path, 50, current_policy_version=handlers.CONSENT_POLICY_VERSION)


def test_returning_user_with_consent_on_file_skips_straight_to_sex_prompt(sessions, db_path):
    """A user who consented in an EARLIER session (in-memory Session long
    gone, e.g. after a bot restart) must not be asked again -- consent is
    a persisted SQLite fact, not a Session-only one."""
    _give_consent(db_path, 51)

    message = _make_message(51)
    asyncio.run(handlers.cmd_start(message, sessions, db_path))
    callback = _make_callback(51, "start_analysis")
    asyncio.run(handlers.cb_start_analysis(callback, sessions, db_path))

    assert callback.message.answer.call_args[0][0] == handlers.SEX_PROMPT_TEXT
    assert sessions.get(51).state == UserState.WAITING_FOR_SEX
