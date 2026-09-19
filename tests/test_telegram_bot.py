"""Phase 10/11: Telegram integration tests. No real network call to
Telegram is made anywhere in this file -- handlers are plain async
functions and are invoked directly with lightweight mock Message/
CallbackQuery objects (unittest.mock), matching the task's explicit "no
network-dependent test required" instruction. See
docs/06_face_engine_redesign.md sec.22-23.
"""
from __future__ import annotations

import ast
import asyncio
import io
from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import cv2
import numpy as np
import pytest

import telegram_bot.bot
import telegram_bot.config
import telegram_bot.handlers as handlers
import telegram_bot.history as history
import telegram_bot.services as services
from cv_pipeline.presentation_types import EmbeddedImage, PhotoMetadata
from telegram_bot.keyboards import (
    CB_ADD_PROFILE,
    CB_BUY_FULL_REPORT,
    CB_CONTINUE_FRONT_ONLY,
    CB_RESTART,
    CB_RESUME,
    CB_RETRY,
    CB_SEX_FEMALE,
    CB_SEX_MALE,
    CB_START_ANALYSIS,
    PRICE_FIRST_PURCHASE_RUB,
    PRICE_FULL_REPORT_RUB,
)
from telegram_bot.pending_purchase import PendingPurchaseStore
from telegram_bot.session import SessionManager
from telegram_bot.states import UserState
from tests._presentation_fixtures import empty_result


@pytest.fixture(autouse=True)
def _reset_bot_username_cache():
    """handlers._get_bot_username caches the bot's @username module-wide
    (a legitimate one-time optimization in production, where a process only
    ever has one bot token) -- reset it between tests so one test's mocked
    username can never leak into another's assertions."""
    handlers._bot_username_cache = None
    yield
    handlers._bot_username_cache = None


def _give_consent(db_path: Path, user_id: int) -> None:
    """Pre-launch privacy requirement: a fresh session now starts at
    WAITING_FOR_CONSENT, not WAITING_FOR_SEX (see session.py's Session.state
    default) -- tests that exercise behavior PAST the consent gate use this
    to seed an on-file consent record first, exactly like a returning user
    who already agreed in an earlier session."""
    history.record_consent(db_path, user_id, policy_version=handlers.CONSENT_POLICY_VERSION)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


class _RejectingStubExtractor:
    """Same trick used in Phase 7's tests/test_analyze.py -- the quality
    gate inside analyze_face_photo rejects BEFORE ever calling .extract(),
    so a stub that raises on .extract() lets rejection-path tests run
    without the real MediaPipe model."""

    def extract(self, *_args, **_kwargs):
        raise AssertionError(".extract() must not be called for a quality-rejected photo")


def _tiny_black_jpeg_bytes() -> bytes:
    array = np.zeros((10, 10, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", array)
    assert ok
    return buffer.tobytes()


def _valid_sized_jpeg_bytes(width: int = 500, height: int = 500) -> bytes:
    array = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", array)
    assert ok
    return buffer.tobytes()


class _FakeTelegramFile:
    def __init__(self, file_path: str = "photos/file_1.jpg"):
        self.file_path = file_path


def _make_progress_message() -> MagicMock:
    progress = MagicMock()
    progress.edit_text = AsyncMock()
    return progress


def _make_message(user_id: int, *, photo_bytes: Optional[bytes] = None, text: Optional[str] = None) -> MagicMock:
    message = MagicMock()
    message.from_user.id = user_id
    message.text = text
    # _finalize's free-preview card needs the bot's own @username (see
    # handlers._get_bot_username) -- same fake get_me() shape the payment
    # tests already use for callback.bot.get_me.
    message.bot.get_me = AsyncMock(return_value=MagicMock(username="FaceMetricss_bot"))
    if photo_bytes is not None:
        photo_size = MagicMock()
        photo_size.file_id = "fake_file_id"
        message.photo = [photo_size]
        message.bot.get_file = AsyncMock(return_value=_FakeTelegramFile())
        message.bot.download_file = AsyncMock(return_value=io.BytesIO(photo_bytes))
    else:
        message.photo = None
    # answer() returns a "sent message" that itself supports edit_text --
    # matches how handlers.py sends ONE progress message and edits it
    # through the flow (Phase 11 sec.8/9). A FIXED return_value (not a
    # side_effect creating a new mock per call) so message.answer.return_value
    # in a test reliably refers to the SAME object the handler code actually
    # received and edited.
    message.answer = AsyncMock(return_value=_make_progress_message())
    message.answer_document = AsyncMock()
    message.answer_photo = AsyncMock()
    return message


def _make_document_message(
    user_id: int, *, document_bytes: Optional[bytes] = None, mime_type: Optional[str] = "image/jpeg",
    file_name: Optional[str] = "profile.jpg",
) -> MagicMock:
    """Phase 19 sec.13: same shape as _make_message's photo_bytes branch,
    for message.document instead of message.photo."""
    message = MagicMock()
    message.from_user.id = user_id
    message.text = None
    message.photo = None
    if document_bytes is not None:
        document = MagicMock()
        document.file_id = "fake_document_file_id"
        document.mime_type = mime_type
        document.file_name = file_name
        message.document = document
        message.bot.get_file = AsyncMock(return_value=_FakeTelegramFile(file_path="documents/file_1"))
        message.bot.download_file = AsyncMock(return_value=io.BytesIO(document_bytes))
    else:
        message.document = None
    message.answer = AsyncMock(return_value=_make_progress_message())
    message.answer_document = AsyncMock()
    return message


def _make_callback(user_id: int, data: str) -> MagicMock:
    callback = MagicMock()
    callback.from_user.id = user_id
    callback.data = data
    callback.answer = AsyncMock()
    callback.message = _make_message(user_id)
    return callback


def _last_edit_text(progress_mock) -> str:
    return progress_mock.edit_text.call_args[0][0]


def _ok_photo(view: str = "front") -> PhotoMetadata:
    return PhotoMetadata(
        view=view, rejected=False, rejection_stage=None, rejection_reasons=(), roll_degrees=0.5, yaw_degrees=1.0,
        detected_angle_bucket=view, has_facial_hair=False, soft_flags=(), quality_margin=0.9, profile_tilt_degrees=None,
        measurement_coverage=1.0,
    )


def _rejected_photo(view: str, stage: str, reasons: tuple[str, ...]) -> PhotoMetadata:
    return PhotoMetadata(
        view=view, rejected=True, rejection_stage=stage, rejection_reasons=reasons, roll_degrees=None, yaw_degrees=None,
        detected_angle_bucket=None, has_facial_hair=None, soft_flags=(), quality_margin=None, profile_tilt_degrees=None,
        measurement_coverage=None,
    )


def _fake_result(*, front_ok: bool = True, profile_ok: Optional[bool] = None, profile_stage: str = "face_detection", embedded: bool = False):
    front_photo = _ok_photo("front") if front_ok else _rejected_photo("front", "quality", ("image too dark: mean_brightness=10.0 < 40.0",))
    profile_photo = None
    if profile_ok is not None:
        profile_photo = _ok_photo("profile") if profile_ok else _rejected_photo("profile", profile_stage, ("лицо не найдено на фото",))
    front_image = EmbeddedImage(data_uri="data:image/jpeg;base64,AAAA", width=10, height=10) if embedded else None
    return empty_result(front_photo=front_photo, profile_photo=profile_photo, front_image=front_image)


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
def pending_purchases():
    from telegram_bot.pending_purchase import PendingPurchaseStore

    return PendingPurchaseStore()


# ---------------------------------------------------------------------------
# Sex prompt -- replaces the removed Phase 27 geometric auto-classifier
# (cv_pipeline/sex_classification.py) with a direct question asked once per
# session, before the first photo. See cv_pipeline/presentation.py's
# build_analysis_result docstring for the product decision behind this.
# ---------------------------------------------------------------------------

def test_fresh_session_starts_at_waiting_for_consent(sessions):
    """Pre-launch privacy requirement: consent now comes before even the sex
    prompt -- see session.py's Session.state default and
    handlers._consent_or_sex_prompt."""
    assert sessions.get_or_create(200).state == UserState.WAITING_FOR_CONSENT


def test_start_analysis_button_asks_for_consent_when_none_on_file(sessions, db_path):
    callback = _make_callback(201, CB_START_ANALYSIS)
    asyncio.run(handlers.cb_start_analysis(callback, sessions, db_path))

    text, kwargs = callback.message.answer.call_args[0][0], callback.message.answer.call_args[1]
    assert text == handlers.CONSENT_TEXT
    assert kwargs.get("reply_markup") is not None
    assert sessions.get(201).state == UserState.WAITING_FOR_CONSENT


def test_start_analysis_button_skips_consent_when_already_given(sessions, db_path):
    _give_consent(db_path, 2011)
    callback = _make_callback(2011, CB_START_ANALYSIS)
    asyncio.run(handlers.cb_start_analysis(callback, sessions, db_path))

    text, kwargs = callback.message.answer.call_args[0][0], callback.message.answer.call_args[1]
    assert text == handlers.SEX_PROMPT_TEXT
    assert kwargs.get("reply_markup") is not None
    assert sessions.get(2011).state == UserState.WAITING_FOR_SEX


def test_consent_agree_records_consent_and_moves_to_waiting_for_sex(sessions, db_path):
    callback = _make_callback(2012, "consent:agree")
    asyncio.run(handlers.cb_consent_agree(callback, sessions, db_path))

    session = sessions.get(2012)
    assert session.state == UserState.WAITING_FOR_SEX
    assert callback.message.answer.call_args[0][0] == handlers.SEX_PROMPT_TEXT
    assert history.has_given_consent(db_path, 2012, current_policy_version=handlers.CONSENT_POLICY_VERSION)


def test_stale_consent_button_tap_does_not_rewrite_a_past_consent_session(sessions, db_path):
    session = sessions.get_or_create(2013)
    session.state = UserState.WAITING_FOR_SEX  # already past consent

    callback = _make_callback(2013, "consent:agree")
    asyncio.run(handlers.cb_consent_agree(callback, sessions, db_path))

    assert sessions.get(2013).state == UserState.WAITING_FOR_SEX
    callback.message.answer.assert_not_awaited()


def test_cb_sex_male_records_sex_and_moves_to_waiting_for_front(sessions):
    # A fresh session now defaults to WAITING_FOR_CONSENT (pre-launch
    # privacy requirement) -- this test targets the SEX step specifically,
    # so it starts the session past consent, same as a user who already
    # agreed (via cb_consent_agree) earlier in the same conversation.
    sessions.get_or_create(202).state = UserState.WAITING_FOR_SEX
    callback = _make_callback(202, CB_SEX_MALE)
    asyncio.run(handlers.cb_sex_male(callback, sessions))

    session = sessions.get(202)
    assert session.sex == "male"
    assert session.state == UserState.WAITING_FOR_FRONT
    assert callback.message.answer.call_args[0][0] == handlers.WAITING_FOR_FRONT_HINT


def test_sex_selection_sends_photo_instructions_before_the_front_prompt(sessions):
    """Pre-launch UX gap fix: a visual onboarding guide (photo_instructions.png,
    good/bad examples for both anfas and profile) is sent once, right after
    sex selection and before WAITING_FOR_FRONT_HINT -- see
    handlers._send_photo_instructions."""
    callback = _make_callback(2021, CB_SEX_MALE)
    sessions.get_or_create(2021).state = UserState.WAITING_FOR_SEX
    asyncio.run(handlers.cb_sex_male(callback, sessions))

    callback.message.answer_photo.assert_awaited_once()
    call = callback.message.answer_photo.call_args
    assert call.kwargs.get("caption") == handlers.PHOTO_INSTRUCTIONS_CAPTION


def test_photo_instructions_image_file_exists():
    """Regression guard: the onboarding image must actually ship with the
    repo (media/ is not gitignored) -- a missing file would silently
    degrade to the fallback-only text prompt in production without any
    test catching it, since _send_photo_instructions swallows that failure
    by design (see test_photo_instructions_failure_does_not_block_the_front_prompt)."""
    assert handlers.PHOTO_INSTRUCTIONS_IMAGE.exists()
    assert handlers.PHOTO_INSTRUCTIONS_IMAGE.stat().st_size > 0


def test_photo_instructions_failure_does_not_block_the_front_prompt(sessions):
    """A missing/unreadable image file must never block the actual analysis
    flow -- only the instructional nicety on top of it (see
    _send_photo_instructions' own docstring)."""
    callback = _make_callback(2022, CB_SEX_MALE)
    sessions.get_or_create(2022).state = UserState.WAITING_FOR_SEX
    callback.message.answer_photo.side_effect = Exception("boom")
    asyncio.run(handlers.cb_sex_male(callback, sessions))

    assert sessions.get(2022).state == UserState.WAITING_FOR_FRONT
    assert callback.message.answer.call_args[0][0] == handlers.WAITING_FOR_FRONT_HINT


def test_cb_sex_female_records_sex_and_moves_to_waiting_for_front(sessions):
    sessions.get_or_create(203).state = UserState.WAITING_FOR_SEX
    callback = _make_callback(203, CB_SEX_FEMALE)
    asyncio.run(handlers.cb_sex_female(callback, sessions))

    session = sessions.get(203)
    assert session.sex == "female"
    assert session.state == UserState.WAITING_FOR_FRONT


def test_stale_sex_button_tap_does_not_rewrite_an_in_progress_session(sessions):
    """A duplicate/late tap on a sex button (double-click, or a button from
    a session the user has since moved past) must not silently overwrite an
    already-chosen sex or replay the front-photo prompt out of order."""
    session = sessions.get_or_create(204)
    session.state = UserState.WAITING_FOR_PROFILE
    session.sex = "female"
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)

    callback = _make_callback(204, CB_SEX_MALE)
    asyncio.run(handlers.cb_sex_male(callback, sessions))

    session_after = sessions.get(204)
    assert session_after.sex == "female"  # unchanged
    assert session_after.state == UserState.WAITING_FOR_PROFILE  # unchanged
    callback.message.answer.assert_not_awaited()


def test_photo_sent_before_consent_answered_asks_for_consent(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    run_analysis_mock = AsyncMock()
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    message = _make_message(2050, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_not_awaited()
    assert message.answer.call_args[0][0] == handlers.CONSENT_TEXT
    assert sessions.get(2050).state == UserState.WAITING_FOR_CONSENT


def test_photo_sent_before_sex_answered_asks_for_sex_instead_of_processing(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    run_analysis_mock = AsyncMock()
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    sessions.get_or_create(205).state = UserState.WAITING_FOR_SEX
    message = _make_message(205, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_not_awaited()
    assert message.answer.call_args[0][0] == handlers.SEX_PROMPT_TEXT
    assert sessions.get(205).state == UserState.WAITING_FOR_SEX


def test_document_sent_before_sex_answered_asks_for_sex_instead_of_processing(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    run_analysis_mock = AsyncMock()
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    sessions.get_or_create(206).state = UserState.WAITING_FOR_SEX
    message = _make_document_message(206, document_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_not_awaited()
    assert message.answer.call_args[0][0] == handlers.SEX_PROMPT_TEXT
    assert sessions.get(206).state == UserState.WAITING_FOR_SEX


def test_resume_prompt_for_waiting_for_consent_shows_consent_keyboard(sessions):
    session = sessions.get_or_create(2071)
    assert session.state == UserState.WAITING_FOR_CONSENT
    callback = _make_callback(2071, CB_RESUME)

    asyncio.run(handlers.cb_resume(callback, sessions))

    text, kwargs = callback.message.answer.call_args[0][0], callback.message.answer.call_args[1]
    assert text == handlers.CONSENT_TEXT
    assert kwargs.get("reply_markup") is not None


def test_resume_prompt_for_waiting_for_sex_shows_sex_keyboard(sessions):
    session = sessions.get_or_create(207)
    session.state = UserState.WAITING_FOR_SEX
    callback = _make_callback(207, CB_RESUME)

    asyncio.run(handlers.cb_resume(callback, sessions))

    text, kwargs = callback.message.answer.call_args[0][0], callback.message.answer.call_args[1]
    assert text == handlers.SEX_PROMPT_TEXT
    assert kwargs.get("reply_markup") is not None


def test_sex_selected_is_forwarded_into_run_analysis(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """End-to-end wiring check (mocked run_analysis): whatever sex the user
    picked earlier in THIS session must reach run_analysis unchanged when
    the front photo is finally processed."""
    run_analysis_mock = AsyncMock(return_value=_fake_result(front_ok=True))
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)

    sessions.get_or_create(208).state = UserState.WAITING_FOR_SEX
    sex_callback = _make_callback(208, CB_SEX_FEMALE)
    asyncio.run(handlers.cb_sex_female(sex_callback, sessions))

    message = _make_message(208, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_awaited_once()
    assert run_analysis_mock.call_args.kwargs.get("sex") == "female"


# ---------------------------------------------------------------------------
# /start -- greeting, idempotent resume
# ---------------------------------------------------------------------------

def test_start_resets_session_and_sends_greeting(sessions, db_path):
    message = _make_message(1)
    asyncio.run(handlers.cmd_start(message, sessions, db_path))
    # Phase 19: cmd_start now sends a SECOND message carrying the persistent
    # menu keyboard (a single sendMessage can't attach both the inline
    # "Начать анализ" button and a ReplyKeyboardMarkup) -- see
    # handlers.MAIN_MENU_HINT_TEXT's docstring.
    assert message.answer.await_count == 2
    (text,), kwargs = message.answer.call_args_list[0]
    assert "оценить пропорции и визуальные метрики лица" in text
    assert "привлекательность" not in text.lower()
    assert "здоровь" not in text.lower()
    assert kwargs.get("reply_markup") is not None
    menu_text, menu_kwargs = message.answer.call_args_list[1][0][0], message.answer.call_args_list[1][1]
    assert menu_text == handlers.MAIN_MENU_HINT_TEXT
    assert menu_kwargs.get("reply_markup") is not None
    # A fresh session with no on-file consent stays at WAITING_FOR_CONSENT
    # -- cmd_start itself does not advance past the consent gate, that only
    # happens once the user taps "Начать оценку" (cb_start_analysis) --
    # see telegram_bot/session.py's Session.state default.
    assert sessions.get(1).state == UserState.WAITING_FOR_CONSENT


def test_start_is_idempotent_when_front_already_submitted(sessions, db_path):
    session = sessions.get_or_create(2)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)

    message = _make_message(2)
    asyncio.run(handlers.cmd_start(message, sessions, db_path))

    assert message.answer.await_count == 2
    text, kwargs = message.answer.call_args_list[0][0][0], message.answer.call_args_list[0][1]
    assert handlers.RESUME_TEXT in text
    assert kwargs.get("reply_markup") is not None
    # session/front_image NOT discarded by a redundant /start
    assert sessions.get(2).front_image is not None


def test_start_without_front_image_resets_normally(sessions, db_path):
    session = sessions.get_or_create(3)
    session.state = UserState.WAITING_FOR_FRONT  # no front_image yet -- nothing "in progress"
    message = _make_message(3)
    asyncio.run(handlers.cmd_start(message, sessions, db_path))
    assert message.answer.call_args_list[0][0][0] == handlers.START_TEXT


# ---------------------------------------------------------------------------
# Phase 19: /help, /compare, and the persistent main-menu button handlers
# ---------------------------------------------------------------------------

def test_help_command_sends_help_text_without_overpromising():
    message = _make_message(40)
    asyncio.run(handlers.cmd_help(message))
    text = message.answer.call_args[0][0]
    assert text == handlers.HELP_TEXT
    # Phase 20 sec.8: the old medical-consultation disclaimer framing is
    # DROPPED, not reworded -- see cv_pipeline/html_report.py's
    # _render_header docstring for why a narrower claim doesn't need it.
    assert "диагноз" not in text.lower()
    assert "медицинская консультация" not in text.lower()
    assert "гарант" not in text.lower()
    # Phase 20 sec.9: support contact must be present
    assert handlers.SUPPORT_USERNAME in text


def test_menu_help_button_sends_the_same_help_text():
    from telegram_bot.keyboards import MENU_HELP_TEXT

    message = _make_message(41, text=MENU_HELP_TEXT)
    asyncio.run(handlers.menu_help(message))
    assert message.answer.call_args[0][0] == handlers.HELP_TEXT


def test_menu_new_analysis_button_resets_session_like_restart(sessions, db_path):
    from telegram_bot.keyboards import MENU_NEW_ANALYSIS_TEXT

    _give_consent(db_path, 42)
    session = sessions.get_or_create(42)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)

    message = _make_message(42, text=MENU_NEW_ANALYSIS_TEXT)
    asyncio.run(handlers.menu_new_analysis(message, sessions, db_path))

    # cmd_restart now sends RESTART_TEXT followed by the sex prompt -- see
    # handlers.cmd_restart.
    assert message.answer.call_args_list[0][0][0] == handlers.RESTART_TEXT
    assert message.answer.call_args_list[1][0][0] == handlers.SEX_PROMPT_TEXT
    fresh = sessions.get(42)
    assert fresh.state == UserState.WAITING_FOR_SEX
    assert fresh.front_image is None


def test_menu_history_button_shows_history(db_path):
    from telegram_bot.keyboards import MENU_HISTORY_TEXT

    message = _make_message(43, text=MENU_HISTORY_TEXT)
    asyncio.run(handlers.menu_history(message, db_path))
    assert message.answer.call_args[0][0] == handlers.HISTORY_EMPTY_TEXT


def test_compare_command_not_enough_analyses(db_path):
    message = _make_message(44)
    asyncio.run(handlers.cmd_compare(message, db_path))
    assert message.answer.call_args[0][0] == handlers.COMPARE_NOT_ENOUGH_TEXT
    # Phase 21 sec.16: empty/insufficient states must still offer a next action
    assert message.answer.call_args[1].get("reply_markup") is not None


def test_menu_compare_button_shows_step1_with_enough_analyses(db_path, sessions):
    from telegram_bot.keyboards import MENU_COMPARE_TEXT

    asyncio.run(services.save_analysis_to_history(db_path, 45, empty_result()))
    asyncio.run(services.save_analysis_to_history(db_path, 45, empty_result()))

    message = _make_message(45, text=MENU_COMPARE_TEXT)
    asyncio.run(handlers.menu_compare(message, db_path))

    text, kwargs = message.answer.call_args[0][0], message.answer.call_args[1]
    assert text.startswith(handlers.COMPARE_STEP1_HEADER)
    assert kwargs.get("reply_markup") is not None


# ---------------------------------------------------------------------------
# /restart, /cancel
# ---------------------------------------------------------------------------

def test_restart_clears_and_resets_session(sessions, db_path):
    _give_consent(db_path, 4)
    session = sessions.get_or_create(4)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)

    message = _make_message(4)
    asyncio.run(handlers.cmd_restart(message, sessions, db_path))

    assert message.answer.call_args_list[0][0][0] == handlers.RESTART_TEXT
    assert message.answer.call_args_list[1][0][0] == handlers.SEX_PROMPT_TEXT
    fresh = sessions.get(4)
    assert fresh.state == UserState.WAITING_FOR_SEX
    assert fresh.front_image is None


def test_cancel_clears_session_entirely(sessions):
    session = sessions.get_or_create(5)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)

    message = _make_message(5)
    asyncio.run(handlers.cmd_cancel(message, sessions))

    text, kwargs = message.answer.call_args[0][0], message.answer.call_args[1]
    assert handlers.CANCEL_TEXT == text
    assert kwargs.get("reply_markup") is not None
    assert sessions.get(5) is None


# ---------------------------------------------------------------------------
# Inline buttons
# ---------------------------------------------------------------------------

def test_callback_restart_resets_session(sessions, db_path):
    _give_consent(db_path, 6)
    session = sessions.get_or_create(6)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)
    callback = _make_callback(6, CB_RESTART)

    asyncio.run(handlers.cb_restart(callback, sessions, db_path))

    callback.answer.assert_awaited_once()
    assert sessions.get(6).state == UserState.WAITING_FOR_SEX
    assert sessions.get(6).front_image is None


def test_callback_resume_shows_state_specific_prompt(sessions):
    session = sessions.get_or_create(7)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)
    callback = _make_callback(7, CB_RESUME)

    asyncio.run(handlers.cb_resume(callback, sessions))

    text = callback.message.answer.call_args[0][0]
    assert "профиль" in text.lower()


def test_callback_add_profile_sends_hint_without_changing_state(sessions):
    session = sessions.get_or_create(8)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)
    callback = _make_callback(8, CB_ADD_PROFILE)

    asyncio.run(handlers.cb_add_profile(callback, sessions))

    assert sessions.get(8).state == UserState.WAITING_FOR_PROFILE
    assert sessions.get(8).front_image is not None


def test_callback_continue_front_only_triggers_finalize(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(9)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    run_analysis_mock = AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=None))
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    monkeypatch.setattr(handlers, "_send_report", AsyncMock())

    callback = _make_callback(9, CB_CONTINUE_FRONT_ONLY)
    asyncio.run(handlers.cb_continue_front_only(callback, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_awaited_once()
    args, kwargs = run_analysis_mock.call_args
    assert args[0] is front_arr
    assert args[1] is None
    assert sessions.get(9) is None  # cleared after success


# ---------------------------------------------------------------------------
# Front photo accepted / rejected
# ---------------------------------------------------------------------------

def test_front_photo_accepted_moves_to_waiting_for_profile(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True)))
    sessions.get_or_create(10).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_message(10, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    session = sessions.get(10)
    assert session.state == UserState.WAITING_FOR_PROFILE
    assert session.front_image is not None
    progress = message.answer.return_value
    final_text = _last_edit_text(progress)
    assert "профиль" in final_text.lower()


def test_front_rejected_shows_readable_reason_and_stays_waiting(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=False)))
    sessions.get_or_create(11).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_message(11, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    session = sessions.get(11)
    assert session.state == UserState.WAITING_FOR_FRONT
    progress = message.answer.return_value
    text = _last_edit_text(progress)
    assert "Не получилось принять эту фотографию" in text
    assert "слишком тёмное изображение" in text  # friendly-mapped, not the raw English string
    assert "mean_brightness" not in text  # raw technical detail NOT shown to the user
    assert progress.edit_text.call_args[1].get("reply_markup") is not None


def test_front_rejected_via_real_quality_gate_no_mediapipe_needed(db_path, pending_purchases):
    """End-to-end (no monkeypatch) through the REAL cv_pipeline.analyze.analyze_face
    for a guaranteed quality-gate rejection, proving the Telegram layer
    reads real rejection data, not a mock."""
    sessions_local = SessionManager()
    sessions_local.get_or_create(30).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    lock = asyncio.Lock()
    message = _make_message(30, photo_bytes=_tiny_black_jpeg_bytes())

    asyncio.run(handlers.handle_photo(
        message, sessions_local, extractor=_RejectingStubExtractor(), extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases,
    ))

    progress = message.answer.return_value
    text = _last_edit_text(progress)
    assert "Не получилось принять эту фотографию" in text
    assert sessions_local.get(30).state == UserState.WAITING_FOR_FRONT


# ---------------------------------------------------------------------------
# Profile rejected / duplicate-front detection (angle_mismatch)
# ---------------------------------------------------------------------------

def test_profile_rejected_at_face_detection_shows_the_specific_retry_hint(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Phase 19 sec.14: profile face_detection rejection specifically gets
    the actionable retry text (mentions 📎 original-file fallback), not the
    generic format_rejection_message output -- see handlers._rejection_text
    and docs/06_face_engine_redesign.md sec.29."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(12)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=False, profile_stage="face_detection")))
    message = _make_message(12, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    progress = message.answer.return_value
    text = _last_edit_text(progress)
    assert text == handlers.PROFILE_FACE_DETECTION_RETRY_TEXT
    assert "📎" in text
    assert sessions.get(12).state == UserState.WAITING_FOR_PROFILE
    assert sessions.get(12).front_image is not None  # not discarded, user can retry or continue front-only


def test_profile_rejected_at_other_stage_shows_the_generic_message(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """A profile rejection at a stage OTHER than face_detection (e.g.
    excessive_tilt) must keep using the existing generic
    format_rejection_message -- the Phase 19 specialization is scoped to
    face_detection only."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(50)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=False, profile_stage="excessive_tilt")))
    message = _make_message(50, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    progress = message.answer.return_value
    text = _last_edit_text(progress)
    assert "Не получилось принять эту фотографию" in text
    assert text != handlers.PROFILE_FACE_DETECTION_RETRY_TEXT
    assert sessions.get(50).state == UserState.WAITING_FOR_PROFILE


def test_duplicate_front_photo_while_waiting_for_profile_shows_friendly_options(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """A second front-angled photo while WAITING_FOR_PROFILE naturally
    rejects at the angle_mismatch stage (existing pipeline classification,
    not a new heuristic) -- Telegram shows the friendlier duplicate-front
    message instead of a raw rejection."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(13)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=False, profile_stage="angle_mismatch")))
    message = _make_message(13, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    progress = message.answer.return_value
    text = _last_edit_text(progress)
    assert text == handlers.DUPLICATE_FRONT_TEXT
    assert sessions.get(13).state == UserState.WAITING_FOR_PROFILE
    assert sessions.get(13).front_image is not None


# ---------------------------------------------------------------------------
# analyze_face called correctly (front+profile once, front-only via skip/button)
# ---------------------------------------------------------------------------

def test_analyze_face_called_once_with_both_images(monkeypatch, extractor_lock):
    fake_analyze = MagicMock(return_value=_fake_result(front_ok=True, profile_ok=True))
    monkeypatch.setattr(services, "analyze_face", fake_analyze)

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    profile_arr = np.ones((5, 5, 3), dtype=np.uint8)
    extractor = object()

    result = asyncio.run(services.run_analysis(front_arr, profile_arr, extractor=extractor, extractor_lock=extractor_lock, embed_images=True))

    fake_analyze.assert_called_once_with(
        front_arr, profile_arr, extractor=extractor, profile_fallback_extractor=None, embed_images=True, sex=None,
    )
    assert result is fake_analyze.return_value


# ---------------------------------------------------------------------------
# Phase 22: profile_fallback_extractor DI threading (handle_photo/
# handle_document -> ... -> run_analysis) + session integrity across a
# profile rejection that went through the fallback machinery.
# ---------------------------------------------------------------------------

def test_handle_photo_forwards_profile_fallback_extractor_to_run_analysis(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """The bot.py-injected second extractor must reach run_analysis for a
    profile upload via the `photo` path -- see telegram_bot/bot.py's
    dispatcher["profile_fallback_extractor"] wiring."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(70)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    run_analysis_mock = AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True))
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    monkeypatch.setattr(handlers, "_send_html_report", AsyncMock())

    fallback_extractor = object()
    message = _make_message(70, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(
        handlers.handle_photo(
            message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases,
            profile_fallback_extractor=fallback_extractor,
        )
    )

    run_analysis_mock.assert_awaited_once()
    assert run_analysis_mock.call_args.kwargs.get("profile_fallback_extractor") is fallback_extractor


def test_handle_document_forwards_profile_fallback_extractor_to_run_analysis(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Same DI threading, for the 📎 document upload path."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(71)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    run_analysis_mock = AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True))
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    monkeypatch.setattr(handlers, "_send_html_report", AsyncMock())

    fallback_extractor = object()
    message = _make_document_message(71, document_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(
        handlers.handle_document(
            message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases,
            profile_fallback_extractor=fallback_extractor,
        )
    )

    run_analysis_mock.assert_awaited_once()
    assert run_analysis_mock.call_args.kwargs.get("profile_fallback_extractor") is fallback_extractor


def test_handle_photo_profile_fallback_extractor_optional_defaults_to_none(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Backward-compat contract: a caller that doesn't know about the
    Phase 22 parameter (e.g. every pre-Phase-22 test/call site) must still
    work -- run_analysis just receives None, disabling only the
    low-confidence fallback pass, never crashing or requiring the extra arg."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(72)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    run_analysis_mock = AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True))
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    monkeypatch.setattr(handlers, "_send_html_report", AsyncMock())

    message = _make_message(72, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_awaited_once()
    assert run_analysis_mock.call_args.kwargs.get("profile_fallback_extractor") is None


def test_profile_rejection_with_fallback_extractor_wired_does_not_corrupt_session(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Even with the Phase 22 fallback extractor present, a profile that
    genuinely still fails detection (all passes exhausted) must leave the
    session exactly as before: state back to WAITING_FOR_PROFILE, front_image
    preserved so the user can retry or continue front-only -- the fallback
    machinery must never leak into session-management behavior."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(73)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    monkeypatch.setattr(
        handlers, "run_analysis",
        AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=False, profile_stage="face_detection")),
    )
    message = _make_message(73, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(
        handlers.handle_photo(
            message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases,
            profile_fallback_extractor=object(),
        )
    )

    assert sessions.get(73).state == UserState.WAITING_FOR_PROFILE
    assert sessions.get(73).front_image is not None
    progress = message.answer.return_value
    assert _last_edit_text(progress) == handlers.PROFILE_FACE_DETECTION_RETRY_TEXT


def test_skip_command_calls_analyze_face_with_front_only(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(14)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    run_analysis_mock = AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=None))
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    monkeypatch.setattr(handlers, "_send_report", AsyncMock())

    message = _make_message(14)
    asyncio.run(handlers.cmd_skip(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_awaited_once()
    args, kwargs = run_analysis_mock.call_args
    assert args[0] is front_arr
    assert args[1] is None
    assert kwargs.get("embed_images") is True


def test_skip_without_front_asks_for_front_first(sessions, extractor_lock, db_path, pending_purchases):
    message = _make_message(60)
    asyncio.run(handlers.cmd_skip(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))
    assert "анфас" in message.answer.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Report generation / delivery (Phase 20: HTML is the ONLY document sent)
# ---------------------------------------------------------------------------

def test_pending_purchase_receives_the_analysis_result(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Monetization: render_html is no longer called synchronously by the
    live flow (see test_html_report_is_free_no_longer_auto_sent below) --
    what a fresh analysis now hands off is the AnalysisResult itself, held
    in PendingPurchaseStore for a short TTL so a purchase made right after
    seeing the free preview can render the HTML without re-running
    analysis (see telegram_bot/pending_purchase.py)."""
    fake_result = _fake_result(front_ok=True, profile_ok=True)
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=fake_result))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(15)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(15, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert pending_purchases.pop_if_valid(15) is fake_result


def test_html_report_is_free_no_longer_auto_sent(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Monetization: the full HTML report is now the paid product -- a
    fresh analysis sends the free preview CARD (image, with a Buy button)
    and NO document, unlike the old Phase 20 behavior this test used to
    guard. See telegram_bot.preview_card -- the card itself is a branded
    PNG, not text, so what used to be the free-preview MESSAGE is now that
    image's caption."""
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True)))
    monkeypatch.setattr(handlers, "render_html", AsyncMock(side_effect=lambda result, path: path))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(16)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(16, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert message.answer_document.await_count == 0
    assert message.answer_photo.await_count == 1
    caption = message.answer_photo.call_args.kwargs["caption"]
    assert caption.startswith(handlers.FREE_PREVIEW_HEADER)


def test_progress_message_moves_through_expected_states(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True)))
    monkeypatch.setattr(handlers, "render_html", AsyncMock(side_effect=lambda result, path: path))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(17)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(17, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    progress = message.answer.return_value
    seen_texts = [call.args[0] for call in progress.edit_text.call_args_list]
    assert handlers.PROGRESS_ANALYZING in seen_texts
    assert handlers.PROGRESS_SCORING in seen_texts
    assert handlers.PROGRESS_DONE in seen_texts
    # no internal technical names leaked into any progress text
    joined = " ".join(seen_texts).lower()
    for forbidden in ("mediapipe", "scoring_engine", "metric registry", "psl", "facereferencepoints"):
        assert forbidden not in joined


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

def test_unexpected_analysis_exception_gives_safe_message(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(side_effect=RuntimeError("boom -- internal detail")))
    sessions.get_or_create(18).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_message(18, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    progress = message.answer.return_value
    text = _last_edit_text(progress)
    assert text == handlers.UNEXPECTED_ERROR_TEXT
    assert "boom" not in text
    assert "RuntimeError" not in text
    assert sessions.get(18).state == UserState.WAITING_FOR_FRONT


def test_free_preview_generation_exception_gives_safe_message_not_traceback(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Monetization: building the free preview (score/tier/strengths via
    build_recommendations) is now the critical path a failure here must be
    reported through, not render_html (which no longer runs synchronously
    -- see test_html_report_is_free_no_longer_auto_sent)."""
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True)))
    monkeypatch.setattr(handlers, "build_recommendations", lambda result: (_ for _ in ()).throw(OSError("disk full -- internal detail")))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(19)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(19, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    progress = message.answer.return_value
    text = _last_edit_text(progress)
    assert text == handlers.REPORT_ERROR_TEXT
    assert "disk full" not in text


# ---------------------------------------------------------------------------
# Temp files / session cleanup
# ---------------------------------------------------------------------------

def test_temporary_pdf_directory_is_cleaned_up_after_sending(monkeypatch):
    captured_paths: list[Path] = []
    real_render_pdf = services.render_pdf

    async def _spy_render_pdf(result, path):
        captured_paths.append(path)
        return await real_render_pdf(result, path)

    monkeypatch.setattr(handlers, "render_pdf", _spy_render_pdf)
    message = _make_message(20)
    result = _fake_result(front_ok=True)

    asyncio.run(handlers._send_report(message, result))

    assert len(captured_paths) == 1
    assert not captured_paths[0].exists()
    assert not captured_paths[0].parent.exists()
    message.answer_document.assert_awaited_once()


def test_temporary_html_directory_is_cleaned_up_after_sending(monkeypatch):
    """Phase 19: same cleanup guarantee as the PDF path above, for
    _send_html_report / render_html."""
    captured_paths: list[Path] = []
    real_render_html = services.render_html

    async def _spy_render_html(result, path):
        captured_paths.append(path)
        return await real_render_html(result, path)

    monkeypatch.setattr(handlers, "render_html", _spy_render_html)
    message = _make_message(61)
    result = _fake_result(front_ok=True)

    asyncio.run(handlers._send_html_report(message, result))

    assert len(captured_paths) == 1
    assert not captured_paths[0].exists()
    assert not captured_paths[0].parent.exists()
    message.answer_document.assert_awaited_once()
    assert message.answer_document.call_args.kwargs.get("caption") == handlers.HTML_REPORT_CAPTION


@requires_real_assets
def test_html_report_sent_is_real_valid_html_with_no_raw_finding_keys(sessions, extractor_lock, db_path, pending_purchases):
    """End-to-end (real analyze_face + real render_html): the HTML report,
    now the PAID product (see cb_buy_full_report), must still be
    well-formed and must never contain a raw Finding.title_key/
    description_key. A fresh analysis no longer sends this document
    automatically (see test_html_report_is_free_no_longer_auto_sent) --
    this test exercises _send_html_report directly on the real
    AnalysisResult handed off to PendingPurchaseStore, the same function
    cb_buy_full_report will call once payment is confirmed, and the same
    one history's cb_history_view already calls today."""
    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front_bytes = open(PHOTOS_DIR / "front.jpg", "rb").read()
    profile_bytes = open(PHOTOS_DIR / "profile.jpg", "rb").read()
    sessions.get_or_create(62).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario

    with FaceLandmarkExtractor() as extractor:
        m1 = _make_message(62, photo_bytes=front_bytes)
        asyncio.run(handlers.handle_photo(m1, sessions, extractor=extractor, extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

        m2 = _make_message(62, photo_bytes=profile_bytes)
        asyncio.run(handlers.handle_photo(m2, sessions, extractor=extractor, extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    result = pending_purchases.pop_if_valid(62)
    assert result is not None

    captured: dict[str, bytes] = {}

    async def _capture_document(file_input, caption=None):
        captured[caption] = Path(file_input.path).read_bytes()

    m3 = _make_message(62)
    m3.answer_document = AsyncMock(side_effect=_capture_document)
    asyncio.run(handlers._send_html_report(m3, result))

    assert handlers.HTML_REPORT_CAPTION in captured
    html_text = captured[handlers.HTML_REPORT_CAPTION].decode("utf-8")
    assert "<!doctype html>" in html_text.lower()
    assert "</html>" in html_text.lower()
    assert "title_key" not in html_text
    assert "description_key" not in html_text


def test_session_cleared_after_successful_report(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True)))
    monkeypatch.setattr(handlers, "render_pdf", AsyncMock(side_effect=lambda result, path: path))

    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(21)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    message = _make_message(21, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert sessions.get(21) is None


def test_session_cleared_on_unrecoverable_analysis_exception(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    front_arr = np.zeros((5, 5, 3), dtype=np.uint8)
    session = sessions.get_or_create(22)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(side_effect=RuntimeError("boom")))
    message = _make_message(22, photo_bytes=_valid_sized_jpeg_bytes())

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert sessions.get(22) is None


# ---------------------------------------------------------------------------
# Invalid content / concurrency guard
# ---------------------------------------------------------------------------

def test_non_photo_message_gets_friendly_prompt():
    message = _make_message(23, text="hello")
    asyncio.run(handlers.handle_other(message))
    assert message.answer.call_args[0][0] == handlers.INVALID_CONTENT_TEXT


def test_undecodable_photo_bytes_gets_friendly_prompt(sessions, extractor_lock, db_path, pending_purchases):
    sessions.get_or_create(24).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_message(24, photo_bytes=b"this is not an image at all")
    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))
    assert message.answer.call_args[0][0] == handlers.INVALID_CONTENT_TEXT


def test_photo_while_already_processing_is_told_to_wait(sessions, extractor_lock, db_path, pending_purchases):
    session = sessions.get_or_create(25)
    session.state = UserState.PROCESSING
    message = _make_message(25, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))
    assert message.answer.call_args[0][0] == handlers.ALREADY_PROCESSING_TEXT


# ---------------------------------------------------------------------------
# Phase 19 sec.13: 📎 document upload (original-file fallback for the
# confirmed Telegram photo-compression profile face-detection failures)
# ---------------------------------------------------------------------------

def test_document_with_valid_image_is_accepted_as_front(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True)))
    sessions.get_or_create(70).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_document_message(70, document_bytes=_valid_sized_jpeg_bytes(), mime_type="image/jpeg", file_name="original.jpg")

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    session = sessions.get(70)
    assert session.state == UserState.WAITING_FOR_PROFILE
    assert session.front_image is not None


def test_document_accepted_by_extension_when_mime_type_missing(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Some clients omit mime_type on a document -- the file_name extension
    alone must be enough to accept a real image."""
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True)))
    sessions.get_or_create(71).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_document_message(71, document_bytes=_valid_sized_jpeg_bytes(), mime_type=None, file_name="original.JPG")

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert sessions.get(71).state == UserState.WAITING_FOR_PROFILE


def test_document_png_is_accepted(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Phase 20 sec.10 checklist: PNG document."""
    import cv2

    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True)))
    sessions.get_or_create(76).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    array = np.full((500, 500, 3), 128, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", array)
    assert ok
    message = _make_document_message(76, document_bytes=buffer.tobytes(), mime_type="image/png", file_name="original.png")

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert sessions.get(76).state == UserState.WAITING_FOR_PROFILE


def test_document_webp_is_accepted(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """Phase 20 sec.10 checklist: WEBP document."""
    import cv2

    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=_fake_result(front_ok=True)))
    sessions.get_or_create(77).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    array = np.full((500, 500, 3), 128, dtype=np.uint8)
    ok, buffer = cv2.imencode(".webp", array)
    assert ok
    message = _make_document_message(77, document_bytes=buffer.tobytes(), mime_type="image/webp", file_name="original.webp")

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert sessions.get(77).state == UserState.WAITING_FOR_PROFILE


def test_document_too_large_for_telegram_gets_safe_message_not_crash(sessions, extractor_lock, db_path, pending_purchases):
    """Phase 20 sec.10 checklist: 'слишком большой файл' -- Telegram's Bot
    API itself refuses to hand back a file over its own size limit via
    get_file (a real aiogram/Bot-API-level exception, not something this
    code can prevent) -- the existing generic except-Exception branch in
    handle_document must degrade to a safe message, never a raw traceback."""
    sessions.get_or_create(78).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_document_message(78, document_bytes=_valid_sized_jpeg_bytes(), mime_type="image/jpeg", file_name="huge.jpg")
    message.bot.get_file = AsyncMock(side_effect=Exception("file is too big"))

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert message.answer.call_args[0][0] == handlers.UNEXPECTED_ERROR_TEXT
    assert "too big" not in message.answer.call_args[0][0]


def test_document_with_unsupported_type_is_rejected_without_downloading(sessions, extractor_lock, db_path, pending_purchases):
    sessions.get_or_create(72).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_document_message(72, document_bytes=b"%PDF-1.4 not an image", mime_type="application/pdf", file_name="report.pdf")

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert message.answer.call_args[0][0] == handlers.UNSUPPORTED_DOCUMENT_TEXT
    message.bot.get_file.assert_not_awaited()
    assert sessions.get(72) is None or sessions.get(72).front_image is None


def test_document_with_undecodable_bytes_but_valid_extension_gets_friendly_prompt(sessions, extractor_lock, db_path, pending_purchases):
    sessions.get_or_create(73).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_document_message(73, document_bytes=b"this is not an image at all", mime_type="image/jpeg", file_name="broken.jpg")

    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    assert message.answer.call_args[0][0] == handlers.INVALID_CONTENT_TEXT


def test_document_while_already_processing_is_told_to_wait(sessions, extractor_lock, db_path, pending_purchases):
    session = sessions.get_or_create(74)
    session.state = UserState.PROCESSING
    message = _make_document_message(74, document_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))
    assert message.answer.call_args[0][0] == handlers.ALREADY_PROCESSING_TEXT


def test_document_as_profile_reuses_the_same_finalize_path_as_photo(sessions, extractor_lock, db_path, pending_purchases, monkeypatch):
    """The whole point of the 📎 fallback: a document upload for the profile
    step must go through the exact same _finalize/run_analysis call as a
    photo upload -- no separate, duplicated analysis path."""
    front_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    session = sessions.get_or_create(75)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = front_arr

    run_analysis_mock = AsyncMock(return_value=_fake_result(front_ok=True, profile_ok=True))
    monkeypatch.setattr(handlers, "run_analysis", run_analysis_mock)
    monkeypatch.setattr(handlers, "render_html", AsyncMock(side_effect=lambda result, path: path))

    message = _make_document_message(75, document_bytes=_valid_sized_jpeg_bytes(), file_name="profile_original.jpg")
    asyncio.run(handlers.handle_document(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))

    run_analysis_mock.assert_awaited_once()
    args, _kwargs = run_analysis_mock.call_args
    assert args[0] is front_arr
    assert isinstance(args[1], np.ndarray)


# ---------------------------------------------------------------------------
# Static architecture guards
# ---------------------------------------------------------------------------

def _imported_modules(source_path: Path) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
    return imported


TELEGRAM_BOT_DIR = PROJECT_ROOT / "telegram_bot"
# cv_pipeline.landmarks is intentionally NOT banned: FaceLandmarkExtractor
# (a resource/lifecycle class, not a measurement formula) must be importable
# for the explicit extractor-reuse requirement (create once at bot startup,
# reuse for the process lifetime) -- see telegram_bot/bot.py. Everything
# that actually encodes measurement/scoring/geometry logic stays banned.
FORBIDDEN_MODULES = {
    "cv_pipeline.scoring_engine", "cv_pipeline.metric_registry",
    "cv_pipeline.reference_points", "cv_pipeline.annotation", "cv_pipeline.pipeline",
}

# Phase 15 sec.19: glob-based rather than a hardcoded list -- a hardcoded
# tuple silently stops covering new files (this had already drifted: Phase
# 12/13/14 added history.py/comparison.py/comparison_report.py/
# recommendations_report.py, none of which this guard was checking until
# now). "services.py" is excluded here because it's the one module allowed
# to import the CV entry points themselves (analyze/report_renderer) --
# it's covered by its own, separate assertion below instead.
_ALL_TELEGRAM_BOT_FILES = sorted(p.name for p in TELEGRAM_BOT_DIR.glob("*.py") if p.name not in ("services.py", "__init__.py"))


@pytest.mark.parametrize("filename", _ALL_TELEGRAM_BOT_FILES)
def test_telegram_bot_module_does_not_import_measurement_or_scoring_internals(filename):
    imported = _imported_modules(TELEGRAM_BOT_DIR / filename)
    assert not (imported & FORBIDDEN_MODULES), (filename, imported & FORBIDDEN_MODULES)


def test_services_module_does_not_import_measurement_or_scoring_internals_either():
    """services.py is excluded from the parametrized guard above only
    because it's allowed to import cv_pipeline.analyze/report_renderer
    directly -- it must still never reach into scoring/registry/reference
    point/annotation/pipeline internals."""
    imported = _imported_modules(TELEGRAM_BOT_DIR / "services.py")
    assert not (imported & FORBIDDEN_MODULES), imported & FORBIDDEN_MODULES


def test_telegram_bot_only_touches_cv_pipeline_through_the_documented_entry_points():
    """services.py is the ONLY module allowed to import analyze/report_renderer
    -- every other telegram_bot/ module must go through it, never call
    cv_pipeline.analyze or cv_pipeline.report_renderer directly."""
    for filename in _ALL_TELEGRAM_BOT_FILES:
        imported = _imported_modules(TELEGRAM_BOT_DIR / filename)
        assert "cv_pipeline.analyze" not in imported, filename
        assert "cv_pipeline.report_renderer" not in imported, filename
    services_imported = _imported_modules(TELEGRAM_BOT_DIR / "services.py")
    assert "cv_pipeline.analyze" in services_imported
    assert "cv_pipeline.report_renderer" in services_imported


def test_telegram_bot_contains_no_quality_or_scoring_arithmetic():
    """Cheap textual guard across the whole package: none of the
    quality-gate/scoring-formula functions are ever CALLED (name directly
    followed by '(') anywhere in telegram_bot/ -- would indicate
    copy-pasted logic instead of delegation to the existing pipeline.
    Checked as a call pattern (not a bare substring) deliberately --
    services.py's own docstring/comments legitimately NAME
    check_photo_quality/mean_brightness in prose to explain where the
    rejection-reason prefixes it maps come from, without ever invoking them."""
    forbidden_calls = (
        "check_photo_quality(", "compute_category_score(", "compute_facial_aesthetic_score(",
        "compute_psl_result(", "band_score(", "linear_score(", "laplacian_variance(",
    )
    for py_file in TELEGRAM_BOT_DIR.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        for symbol in forbidden_calls:
            assert symbol not in source, (py_file.name, symbol)


def test_telegram_token_never_hardcoded_in_source():
    source = (TELEGRAM_BOT_DIR / "config.py").read_text(encoding="utf-8")
    assert "os.environ" in source or "getenv" in source
    assert "1234567890:" not in source


# ---------------------------------------------------------------------------
# Section 17/18: end-to-end smoke tests (no real Telegram network call)
# ---------------------------------------------------------------------------

@requires_real_assets
def test_end_to_end_smoke_front_and_profile_embeds_images(tmp_path):
    import cv2 as cv2_

    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front_bytes = cv2_.imencode(".jpg", cv2_.imread(str(PHOTOS_DIR / "front.jpg")))[1].tobytes()
    profile_bytes = cv2_.imencode(".jpg", cv2_.imread(str(PHOTOS_DIR / "profile.jpg")))[1].tobytes()

    front_arr = services.decode_photo_bytes(front_bytes)
    profile_arr = services.decode_photo_bytes(profile_bytes)

    with FaceLandmarkExtractor() as extractor:
        lock = asyncio.Lock()
        result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))

        assert result.front_photo is not None and not result.front_photo.rejected
        assert result.profile_photo is not None and not result.profile_photo.rejected
        assert result.psl is not None and result.psl.score_0_100 is not None
        assert len(result.annotations) > 0
        assert result.front_image is not None
        assert result.profile_image is not None

        pdf_path = tmp_path / "e2e.pdf"
        asyncio.run(services.render_pdf(result, pdf_path))
        assert pdf_path.exists() and pdf_path.stat().st_size > 0


@requires_real_assets
def test_full_telegram_conversation_start_to_html(tmp_path, db_path, pending_purchases, monkeypatch):
    """Complete /start -> front -> profile -> free preview -> (paid) HTML
    report conversation through the REAL handlers + REAL cv_pipeline (only
    the Telegram document delivery itself is mocked, since there's no live
    Bot). Monetization: the free preview (no document) is what a fresh
    analysis sends now -- the HTML report is the paid product, generated
    on demand via _send_html_report (what cb_buy_full_report will call
    once payment is confirmed) from the AnalysisResult PendingPurchaseStore
    held onto, not auto-sent."""
    sessions = SessionManager()
    lock = asyncio.Lock()

    from cv_pipeline.landmarks import FaceLandmarkExtractor

    with FaceLandmarkExtractor() as extractor:
        user_id = 777
        m0 = _make_message(user_id)
        asyncio.run(handlers.cmd_start(m0, sessions, db_path))
        assert sessions.get(user_id).state == UserState.WAITING_FOR_CONSENT

        consent_callback = _make_callback(user_id, "consent:agree")
        asyncio.run(handlers.cb_consent_agree(consent_callback, sessions, db_path))
        assert sessions.get(user_id).state == UserState.WAITING_FOR_SEX

        sex_callback = _make_callback(user_id, CB_SEX_MALE)
        asyncio.run(handlers.cb_sex_male(sex_callback, sessions))
        assert sessions.get(user_id).state == UserState.WAITING_FOR_FRONT
        assert sessions.get(user_id).sex == "male"

        front_bytes = open(PHOTOS_DIR / "front.jpg", "rb").read()
        m1 = _make_message(user_id, photo_bytes=front_bytes)
        asyncio.run(handlers.handle_photo(m1, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))
        assert sessions.get(user_id).state == UserState.WAITING_FOR_PROFILE

        profile_bytes = open(PHOTOS_DIR / "profile.jpg", "rb").read()
        m2 = _make_message(user_id, photo_bytes=profile_bytes)
        asyncio.run(handlers.handle_photo(m2, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))

        assert sessions.get(user_id) is None  # cleared
        # no document sent for free -- only the preview card (image + caption)
        assert m2.answer_document.await_count == 0
        assert m2.answer_photo.await_count == 1
        assert m2.answer_photo.call_args.kwargs["caption"].startswith(handlers.FREE_PREVIEW_HEADER)

        # the result is held for a short-TTL purchase -- _send_html_report
        # (what cb_buy_full_report will call once a payment is confirmed)
        # still produces a real, non-empty HTML document from it
        result = pending_purchases.pop_if_valid(user_id)
        assert result is not None

        captured_sizes = []

        async def _capture_document(file_input, caption=None):
            captured_sizes.append(Path(file_input.path).stat().st_size)

        m3 = _make_message(user_id)
        m3.answer_document = AsyncMock(side_effect=_capture_document)
        asyncio.run(handlers._send_html_report(m3, result))

        assert m3.answer_document.await_count == 1
        assert m3.answer_document.call_args_list[0].kwargs.get("caption") == handlers.HTML_REPORT_CAPTION
        assert len(captured_sizes) == 1
        assert all(size > 0 for size in captured_sizes)


# ---------------------------------------------------------------------------
# Monetization: direct ЮKassa API integration (create_payment/
# get_payment_status), NOT Telegram's built-in send_invoice/
# pre_checkout_query/successful_payment -- see telegram_bot/config.py's
# YOOKASSA_SHOP_ID docstring for why. cb_buy_full_report creates a payment
# and returns immediately with a link; _poll_payment_and_deliver (a
# background asyncio task) is what actually notices success/failure and
# delivers the report -- tested directly here rather than via asyncio.sleep,
# by monkeypatching handlers._PAYMENT_POLL_INTERVAL_SECONDS to 0.
# ---------------------------------------------------------------------------

from telegram_bot import yookassa_client as _yookassa_client  # noqa: E402


def _fake_payment_result(payment_id: str = "fake_payment_id", confirmation_url: str = "https://yookassa.ru/checkout/fake"):
    return _yookassa_client.PaymentResult(payment_id=payment_id, status="pending", confirmation_url=confirmation_url)


def test_buy_tapped_without_shop_credentials_shows_coming_soon(monkeypatch, db_path):
    """No YOOKASSA_SHOP_ID/YOOKASSA_SECRET_KEY configured -> the
    pre-payments fallback, never a raw exception or a broken API call."""
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", None)
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", None)
    create_payment_mock = AsyncMock()
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    user_id = 555001
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)

    asyncio.run(handlers.cb_buy_full_report(callback, PendingPurchaseStore(), db_path))

    create_payment_mock.assert_not_called()
    callback.message.answer.assert_awaited_once_with(handlers.PAYMENTS_COMING_SOON_TEXT)


def test_buy_tapped_with_no_pending_analysis_asks_for_new_photo(monkeypatch, db_path):
    """Credentials ARE configured, but this user has no fresh AnalysisResult
    to sell (TTL expired, or /shop tapped with no analysis this session) --
    must never create (and charge for) a payment for a report that can't
    actually be delivered."""
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", "1399480")
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", "fake_secret_key")
    create_payment_mock = AsyncMock()
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    user_id = 555002
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)

    asyncio.run(handlers.cb_buy_full_report(callback, PendingPurchaseStore(), db_path))

    create_payment_mock.assert_not_called()
    callback.message.answer.assert_awaited_once_with(handlers.PENDING_PURCHASE_EXPIRED_TEXT)


def test_buy_tapped_creates_payment_and_sends_link(monkeypatch, pending_purchases, db_path):
    """The core happy path: with credentials configured and a pending
    analysis, tapping Buy must create a real ЮKassa payment (correct
    amount/description/return_url) and show the buyer a link to it. This
    user has never purchased before, so the charged amount is the
    first-purchase discount, not the full price -- see
    test_buy_tapped_charges_full_price_for_a_returning_buyer for the
    other branch."""
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", "1399480")
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", "fake_secret_key")
    user_id = 555003
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    create_payment_mock = AsyncMock(return_value=_fake_payment_result())
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    # background polling task is irrelevant to THIS test -- prevent it from
    # actually sleeping/running by making the interval effectively skip
    monkeypatch.setattr(handlers, "_PAYMENT_POLL_INTERVAL_SECONDS", 999999.0)

    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)
    callback.bot.get_me = AsyncMock(return_value=MagicMock(username="FaceMetricss_bot"))

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    create_payment_mock.assert_awaited_once()
    kwargs = create_payment_mock.call_args.kwargs
    assert kwargs["shop_id"] == "1399480"
    assert kwargs["secret_key"] == "fake_secret_key"
    assert kwargs["amount_rub"] == PRICE_FIRST_PURCHASE_RUB
    assert kwargs["return_url"] == "https://t.me/FaceMetricss_bot"
    callback.message.answer.assert_awaited_once()
    assert callback.message.answer.call_args.args[0] == handlers.PAYMENT_LINK_TEXT


def test_buy_tapped_charges_full_price_for_a_returning_buyer(monkeypatch, pending_purchases, db_path):
    """A user who already has a recorded purchase (history.record_purchase)
    is charged the regular price, not the first-purchase discount -- the
    discount is a one-time thing, not a standing lower price."""
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", "1399480")
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", "fake_secret_key")
    user_id = 555013
    history.record_purchase(db_path, user_id, amount_rub=PRICE_FIRST_PURCHASE_RUB)
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    create_payment_mock = AsyncMock(return_value=_fake_payment_result())
    monkeypatch.setattr(handlers.yookassa_client, "create_payment", create_payment_mock)
    monkeypatch.setattr(handlers, "_PAYMENT_POLL_INTERVAL_SECONDS", 999999.0)

    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)
    callback.bot.get_me = AsyncMock(return_value=MagicMock(username="FaceMetricss_bot"))

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    assert create_payment_mock.call_args.kwargs["amount_rub"] == PRICE_FULL_REPORT_RUB


def test_buy_tapped_with_api_error_shows_creation_failed(monkeypatch, pending_purchases, db_path):
    """ЮKassa's API itself rejects the request (e.g. the merchant account
    isn't fully activated yet) -- must show a friendly error, never crash
    or silently produce a payment link that doesn't work."""
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", "1399480")
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", "fake_secret_key")
    user_id = 555004
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    monkeypatch.setattr(
        handlers.yookassa_client, "create_payment",
        AsyncMock(side_effect=_yookassa_client.YooKassaError(400, "forbidden")),
    )
    callback = _make_callback(user_id, CB_BUY_FULL_REPORT)
    callback.bot.get_me = AsyncMock(return_value=MagicMock(username="FaceMetricss_bot"))

    asyncio.run(handlers.cb_buy_full_report(callback, pending_purchases, db_path))

    callback.message.answer.assert_awaited_once_with(handlers.PAYMENT_CREATION_FAILED_TEXT)


def test_poll_payment_delivers_report_on_success(monkeypatch, pending_purchases, db_path):
    """The core paid path: once ЮKassa reports status="succeeded", the SAME
    AnalysisResult stashed right after the free preview is turned into a
    real HTML document and sent to the buyer directly (bot.send_document,
    since this runs in a background task with no Message/CallbackQuery).
    The purchase is also durably recorded (see history.record_purchase),
    so this same user's NEXT purchase charges full price."""
    monkeypatch.setattr(handlers, "_PAYMENT_POLL_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SHOP_ID", "1399480")
    monkeypatch.setattr(handlers.bot_config, "YOOKASSA_SECRET_KEY", "fake_secret_key")
    user_id = 555005
    result = _fake_result(front_ok=True, embedded=True)
    pending_purchases.put(user_id, result)
    monkeypatch.setattr(handlers.yookassa_client, "get_payment_status", AsyncMock(return_value="succeeded"))

    bot = MagicMock()
    bot.send_document = AsyncMock()
    bot.send_photo = AsyncMock()
    bot.send_message = AsyncMock()

    assert history.has_purchased_before(db_path, user_id) is False
    asyncio.run(handlers._poll_payment_and_deliver(bot, user_id, "fake_payment_id", pending_purchases, db_path, PRICE_FIRST_PURCHASE_RUB))

    assert bot.send_document.await_count == 1
    assert bot.send_document.call_args.kwargs.get("caption") == handlers.HTML_REPORT_CAPTION
    # consumed, not left around for a second delivery
    assert pending_purchases.pop_if_valid(user_id) is None
    assert history.has_purchased_before(db_path, user_id) is True


def test_poll_payment_stops_on_canceled_status(monkeypatch, pending_purchases, db_path):
    """A canceled payment must never deliver a report -- the money never
    actually moved, so the first-purchase discount must NOT be consumed
    either."""
    monkeypatch.setattr(handlers, "_PAYMENT_POLL_INTERVAL_SECONDS", 0.0)
    user_id = 555006
    pending_purchases.put(user_id, _fake_result(front_ok=True, embedded=True))
    monkeypatch.setattr(handlers.yookassa_client, "get_payment_status", AsyncMock(return_value="canceled"))

    bot = MagicMock()
    bot.send_document = AsyncMock()
    bot.send_message = AsyncMock()

    asyncio.run(handlers._poll_payment_and_deliver(bot, user_id, "fake_payment_id", pending_purchases, db_path, PRICE_FIRST_PURCHASE_RUB))

    bot.send_document.assert_not_called()
    # the pending purchase must survive a canceled payment -- the buyer may
    # retry checkout and still needs their analysis available
    assert pending_purchases.pop_if_valid(user_id) is not None
    assert history.has_purchased_before(db_path, user_id) is False


def test_poll_payment_with_expired_pending_purchase_notifies_instead_of_crashing(monkeypatch, db_path):
    """Payment succeeded, but the AnalysisResult's TTL expired in the
    meantime (a slow checkout) -- the money is real and already charged, so
    this must never crash or silently produce a broken report; it notifies
    the buyer instead. The purchase is still recorded -- the charge really
    happened regardless of whether delivery could complete."""
    monkeypatch.setattr(handlers, "_PAYMENT_POLL_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(handlers.yookassa_client, "get_payment_status", AsyncMock(return_value="succeeded"))
    empty_store = PendingPurchaseStore()

    bot = MagicMock()
    bot.send_document = AsyncMock()
    bot.send_message = AsyncMock()

    asyncio.run(handlers._poll_payment_and_deliver(bot, 555007, "fake_payment_id", empty_store, db_path, PRICE_FIRST_PURCHASE_RUB))

    bot.send_document.assert_not_called()
    bot.send_message.assert_awaited_once_with(555007, handlers.PENDING_PURCHASE_EXPIRED_TEXT)
    assert history.has_purchased_before(db_path, 555007) is True
