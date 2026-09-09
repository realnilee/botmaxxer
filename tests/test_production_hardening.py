"""Phase 15: production-readiness hardening tests -- regression coverage
for REAL issues found during the Phase 15 audit (not speculative). Each
group below documents the concrete failure mode it was written against;
see docs/06_face_engine_redesign.md sec.27 for the full audit writeup.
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
from tests._presentation_fixtures import empty_result
from tests.test_analysis_schema import _synthetic_full_result
from tests.test_telegram_bot import _give_consent, _make_callback, _make_message, _valid_sized_jpeg_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def _looks_like_a_pdf(path: Path) -> bool:
    data = path.read_bytes()
    return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]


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


def _save(db_path: Path, user_id: int, result=None) -> int:
    return asyncio.run(services.save_analysis_to_history(db_path, user_id, result if result is not None else _synthetic_full_result()))


def _editable_callback(user_id: int, data: str):
    callback = _make_callback(user_id, data)
    callback.message.edit_text = AsyncMock()
    return callback


# ---------------------------------------------------------------------------
# Section 6: malformed/forged callback_data must never raise inside a
# handler -- found via direct reproduction: `int("not_a_number")` and
# `a, b, c, d = "history:cmp2:abc".split(":")` both raised uncaught
# ValueError before this phase's fix (_parse_callback_int/_parse_callback_two_ints).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "handler_name,data,extra_kwargs",
    [
        ("cb_history_page", "history:page:not_a_number", {"db_path": True}),
        ("cb_history_view", "history:view:xyz", {"db_path": True}),
        ("cb_history_delete_prompt", "history:del:xyz", {}),
        ("cb_history_delete_yes", "history:delyes:xyz", {"db_path": True}),
        ("cb_history_compare_page1", "history:cmp1p:xyz", {"db_path": True}),
        ("cb_history_compare_pick_older", "history:cmp1:xyz", {"db_path": True}),
        ("cb_history_compare_page2", "history:cmp2p:5", {"db_path": True}),  # missing page part
        ("cb_history_compare_finish", "history:cmp2:5", {"db_path": True}),  # missing newer_id part
    ],
)
def test_malformed_callback_data_never_raises(db_path, handler_name, data, extra_kwargs):
    handler = getattr(handlers, handler_name)
    callback = _editable_callback(1, data)
    kwargs = {"db_path": db_path} if extra_kwargs.get("db_path") else {}
    asyncio.run(handler(callback, **kwargs))  # must not raise


def test_malformed_callback_shows_a_friendly_message_not_silence(db_path):
    callback = _editable_callback(1, "history:view:not_a_number")
    asyncio.run(handlers.cb_history_view(callback, db_path))
    assert callback.message.answer.call_args[0][0] == handlers.INVALID_CALLBACK_TEXT


def test_empty_trailing_id_does_not_crash(db_path):
    callback = _editable_callback(1, "history:view:")
    asyncio.run(handlers.cb_history_view(callback, db_path))  # must not raise


def test_extremely_large_numeric_id_does_not_crash(db_path):
    """A syntactically valid (all-digit) but astronomically large id passes
    int() fine but overflows SQLite's 64-bit INTEGER binding -- verified to
    raise OverflowError from sqlite3 directly; confirmed already caught by
    the existing broad except-Exception handlers, this test locks that in."""
    huge = "9" * 40
    callback = _make_callback(1, f"history:view:{huge}")
    asyncio.run(handlers.cb_history_view(callback, db_path))  # must not raise
    callback.message.answer_document.assert_not_awaited()


# ---------------------------------------------------------------------------
# Section 4: session lifecycle -- a concurrent /restart while a PREVIOUS
# analysis is still processing in the background must not let the stale
# analysis wipe out the user's newer session once it finally finishes.
# Reproduced directly before the fix (SessionManager.is_current); this test
# proves the fix holds.
# ---------------------------------------------------------------------------

def _ok_photo(view):
    from cv_pipeline.presentation_types import PhotoMetadata
    return PhotoMetadata(
        view=view, rejected=False, rejection_stage=None, rejection_reasons=(), roll_degrees=0.0, yaw_degrees=0.0,
        detected_angle_bucket=view, has_facial_hair=False, soft_flags=(), quality_margin=0.9,
        profile_tilt_degrees=None, measurement_coverage=1.0,
    )


def test_restart_during_inflight_analysis_does_not_wipe_newer_session(sessions, extractor_lock, monkeypatch, db_path, pending_purchases):
    user_id = 900
    _give_consent(db_path, user_id)
    session = sessions.get_or_create(user_id)
    session.state = UserState.WAITING_FOR_PROFILE
    session.front_image = np.zeros((5, 5, 3), dtype=np.uint8)

    started = asyncio.Event()
    finish = asyncio.Event()

    async def slow_run_analysis(*_args, **_kwargs):
        started.set()
        await finish.wait()
        return empty_result(front_photo=_ok_photo("front"), profile_photo=_ok_photo("profile"))

    monkeypatch.setattr(handlers, "run_analysis", slow_run_analysis)
    monkeypatch.setattr(handlers, "render_pdf", AsyncMock(side_effect=lambda result, path: path))
    monkeypatch.setattr(handlers, "save_analysis_to_history", AsyncMock(side_effect=Exception("no real db")))
    monkeypatch.setattr(handlers, "build_recommendations", lambda result: (_ for _ in ()).throw(Exception("skip")))

    async def scenario():
        chat = _make_message(user_id)
        finalize_task = asyncio.create_task(
            handlers._finalize(
                user_id, chat, sessions, session.front_image, np.zeros((5, 5, 3), dtype=np.uint8),
                extractor=object(), extractor_lock=extractor_lock, db_path="irrelevant.db", pending_purchases=pending_purchases,
            )
        )
        await started.wait()

        # concurrent /restart for the SAME user while the above is still running
        restart_msg = _make_message(user_id)
        await handlers.cmd_restart(restart_msg, sessions, db_path)
        new_session = sessions.get(user_id)
        new_session.front_image = np.ones((5, 5, 3), dtype=np.uint8)
        new_session.state = UserState.WAITING_FOR_PROFILE

        finish.set()
        await finalize_task
        return new_session

    new_session = asyncio.run(scenario())

    final_session = sessions.get(user_id)
    assert final_session is not None, "the user's newer session must survive the stale analysis finishing"
    assert final_session is new_session
    assert final_session.state == UserState.WAITING_FOR_PROFILE


def test_weird_sequence_start_photo_restart_photo_cancel_photo_start(sessions, extractor_lock, monkeypatch, db_path, pending_purchases):
    """/start -> photo -> /restart -> photo -> /cancel -> photo -> /start,
    per Phase 15 sec.4's explicit example -- must never crash and must
    leave the session in a sane, non-stale state at every step."""
    user_id = 901
    _give_consent(db_path, user_id)
    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=empty_result(front_photo=_ok_photo("front"))))

    m1 = _make_message(user_id)
    asyncio.run(handlers.cmd_start(m1, sessions, db_path))
    # cmd_start itself only greets + resets -- it does not check consent
    # (that happens once the user taps "Начать оценку", cb_start_analysis,
    # or /restart's _consent_or_sex_prompt) -- see session.py's
    # Session.state default.
    assert sessions.get(user_id).state == UserState.WAITING_FOR_CONSENT

    consent_cb1 = _make_callback(user_id, "consent:agree")
    asyncio.run(handlers.cb_consent_agree(consent_cb1, sessions, db_path))
    assert sessions.get(user_id).state == UserState.WAITING_FOR_SEX

    sex_cb1 = _make_callback(user_id, "sex:male")
    asyncio.run(handlers.cb_sex_male(sex_cb1, sessions))
    assert sessions.get(user_id).state == UserState.WAITING_FOR_FRONT

    m2 = _make_message(user_id, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_photo(m2, sessions, extractor=object(), extractor_lock=extractor_lock, db_path="irrelevant.db", pending_purchases=pending_purchases))
    assert sessions.get(user_id).state == UserState.WAITING_FOR_PROFILE

    m3 = _make_message(user_id)
    asyncio.run(handlers.cmd_restart(m3, sessions, db_path))
    assert sessions.get(user_id).state == UserState.WAITING_FOR_SEX
    assert sessions.get(user_id).front_image is None

    sex_cb2 = _make_callback(user_id, "sex:male")
    asyncio.run(handlers.cb_sex_male(sex_cb2, sessions))
    assert sessions.get(user_id).state == UserState.WAITING_FOR_FRONT

    m4 = _make_message(user_id, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_photo(m4, sessions, extractor=object(), extractor_lock=extractor_lock, db_path="irrelevant.db", pending_purchases=pending_purchases))
    assert sessions.get(user_id).state == UserState.WAITING_FOR_PROFILE

    m5 = _make_message(user_id)
    asyncio.run(handlers.cmd_cancel(m5, sessions))
    assert sessions.get(user_id) is None

    m6 = _make_message(user_id, photo_bytes=_valid_sized_jpeg_bytes())
    # A brand-new (post-/cancel) session defaults to WAITING_FOR_CONSENT,
    # but this user's consent is already on file in db_path (given via
    # _give_consent above) -- handle_photo's fast-forward check (see
    # handlers._fast_forward_past_consent_if_already_given) advances it
    # straight to WAITING_FOR_SEX without a real DB, "irrelevant.db" no
    # longer works here now that the consent check is real.
    asyncio.run(handlers.handle_photo(m6, sessions, extractor=object(), extractor_lock=extractor_lock, db_path=db_path, pending_purchases=pending_purchases))
    # a brand-new session (post-/cancel) asks for sex first, same as any fresh session
    assert sessions.get(user_id).state == UserState.WAITING_FOR_SEX

    sex_cb3 = _make_callback(user_id, "sex:male")
    asyncio.run(handlers.cb_sex_male(sex_cb3, sessions))
    m6b = _make_message(user_id, photo_bytes=_valid_sized_jpeg_bytes())
    asyncio.run(handlers.handle_photo(m6b, sessions, extractor=object(), extractor_lock=extractor_lock, db_path="irrelevant.db", pending_purchases=pending_purchases))
    assert sessions.get(user_id).state == UserState.WAITING_FOR_PROFILE  # treated as a fresh front photo

    m7 = _make_message(user_id)
    asyncio.run(handlers.cmd_start(m7, sessions, db_path))
    # idempotent /start with a front_image already present -> resume prompt, no data lost
    assert sessions.get(user_id).front_image is not None
    # Phase 19: cmd_start now sends a second message with the persistent
    # menu keyboard -- the resume prompt is still the FIRST message.
    assert m7.answer.call_args_list[0][0][0] == handlers.RESUME_TEXT


# ---------------------------------------------------------------------------
# Section 13/14: pagination boundary -- negative/huge page numbers (only
# reachable via a forged callback_data, normal buttons never produce them)
# must degrade to a real page, not crash or show a permanently-empty page.
# ---------------------------------------------------------------------------

def test_negative_page_clamps_to_first_page(db_path):
    for _ in range(3):
        _save(db_path, 1)
    callback = _editable_callback(1, "history:page:-1")
    asyncio.run(handlers.cb_history_page(callback, db_path))
    text = callback.message.edit_text.call_args[0][0]
    assert "1." in text  # first record shown, not a negative index


def test_huge_page_clamps_to_last_page(db_path):
    for _ in range(7):  # page_size=5 -> last real page is index 1
        _save(db_path, 1)
    callback = _editable_callback(1, "history:page:99999")
    asyncio.run(handlers.cb_history_page(callback, db_path))
    keyboard = callback.message.edit_text.call_args[1]["reply_markup"]
    button_texts = [btn.text for row in keyboard.inline_keyboard for btn in row]
    # the last real page (index 1 of 2) has a Back button but no Forward
    assert "← Назад" in button_texts
    assert "Вперёд →" not in button_texts


def test_negative_page_clamps_in_compare_step_too(db_path):
    for _ in range(3):
        _save(db_path, 1)
    callback = _editable_callback(1, "history:cmp1p:-5")
    asyncio.run(handlers.cb_history_compare_page1(callback, db_path))  # must not raise
    text = callback.message.edit_text.call_args[0][0]
    assert text != handlers.COMPARE_NOT_ENOUGH_TEXT


# ---------------------------------------------------------------------------
# Section 3/7: corrupted/unusable SQLite file -- must degrade to a friendly
# message at every DB-touching handler, never a raw traceback to the user.
# ---------------------------------------------------------------------------

def test_corrupted_db_file_history_view_gives_friendly_message(tmp_path):
    corrupted = tmp_path / "corrupted.sqlite3"
    corrupted.write_bytes(b"not a sqlite database")
    callback = _make_callback(1, "history:view:1")
    asyncio.run(handlers.cb_history_view(callback, corrupted))  # must not raise
    assert callback.message.answer.call_args[0][0] == handlers._HISTORY_GENERIC_ERROR_TEXT


def test_corrupted_db_file_cmd_history_gives_friendly_message(tmp_path):
    corrupted = tmp_path / "corrupted.sqlite3"
    corrupted.write_bytes(b"not a sqlite database")
    message = _make_message(1)
    asyncio.run(handlers.cmd_history(message, corrupted))  # must not raise
    assert message.answer.call_args[0][0] == handlers.HISTORY_LIST_ERROR_TEXT


def test_corrupted_db_file_compare_gives_friendly_message(tmp_path):
    corrupted = tmp_path / "corrupted.sqlite3"
    corrupted.write_bytes(b"not a sqlite database")
    callback = _editable_callback(1, "history:cmp2:1:2")
    asyncio.run(handlers.cb_history_compare_finish(callback, corrupted))  # must not raise


# ---------------------------------------------------------------------------
# Section 5: Telegram input hardening -- non-photo content types must never
# reach handle_photo and must always get the same friendly prompt.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["sticker", "document", "animation", "video", "voice", "text"])
def test_non_photo_content_types_get_friendly_prompt(field):
    message = _make_message(1)
    message.photo = None
    asyncio.run(handlers.handle_other(message))
    assert message.answer.call_args[0][0] == handlers.INVALID_CONTENT_TEXT


def test_multiple_photo_sizes_uses_the_largest(sessions, extractor_lock, monkeypatch, pending_purchases):
    """Telegram sends several PhotoSize entries per photo (thumbnail ...
    full resolution) -- handle_photo must pick the LAST (highest-resolution)
    one, per its own documented convention."""
    captured_file_ids = []

    async def fake_get_file(file_id):
        captured_file_ids.append(file_id)
        return type("F", (), {"file_path": "photos/f.jpg"})()

    sessions.get_or_create(1).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_message(1, photo_bytes=_valid_sized_jpeg_bytes())
    small = type("P", (), {"file_id": "small"})()
    medium = type("P", (), {"file_id": "medium"})()
    large = type("P", (), {"file_id": "large"})()
    message.photo = [small, medium, large]
    message.bot.get_file = fake_get_file

    monkeypatch.setattr(handlers, "run_analysis", AsyncMock(return_value=empty_result(front_photo=_ok_photo("front"))))

    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path="irrelevant.db", pending_purchases=pending_purchases))

    assert captured_file_ids == ["large"]


def test_undecodable_bytes_disguised_as_photo_gives_friendly_prompt(sessions, extractor_lock, pending_purchases):
    sessions.get_or_create(1).state = UserState.WAITING_FOR_FRONT  # sex already answered in this scenario
    message = _make_message(1, photo_bytes=b"\xff\xd8\xff this is not really a valid jpeg stream at all")
    asyncio.run(handlers.handle_photo(message, sessions, extractor=object(), extractor_lock=extractor_lock, db_path="irrelevant.db", pending_purchases=pending_purchases))
    assert message.answer.call_args[0][0] == handlers.INVALID_CONTENT_TEXT


# ---------------------------------------------------------------------------
# Section 16: end-to-end regression -- full lifecycle through real handlers,
# proving analyze_face is NEVER invoked for history reopen / recommendations
# / comparison, only for the original fresh analysis.
# ---------------------------------------------------------------------------

def test_full_lifecycle_never_reruns_cv_for_history_or_comparison_or_recommendations(db_path, monkeypatch):
    older_id = _save(db_path, 1, _synthetic_full_result())
    newer_id = _save(db_path, 1, dataclasses.replace(_synthetic_full_result()))

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called anywhere in the history/compare/recommendations reopen path")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    # open old analysis (+ its recommendations summary text, wired since
    # Phase 14) -- Phase 20 sends exactly one document, the HTML report.
    view_cb = _make_callback(1, f"history:view:{older_id}")
    asyncio.run(handlers.cb_history_view(view_cb, db_path))
    assert view_cb.message.answer_document.await_count == 1

    # compare the two
    compare_cb = _make_callback(1, f"history:cmp2:{older_id}:{newer_id}")
    asyncio.run(handlers.cb_history_compare_finish(compare_cb, db_path))
    compare_cb.message.answer_document.assert_awaited_once()


# ---------------------------------------------------------------------------
# Section 17: the single most realistic real-photo integration smoke test --
# decode -> analyze -> PDF -> recommendations -> SQLite -> reload -> PDF ->
# recommendations -> second analysis -> comparison PDF, all in one chain.
# Individual pieces are already covered in isolation by
# tests/test_history_service.py, tests/test_comparison_service.py, and
# tests/test_recommendations_service.py's own real-photo tests -- this one
# proves the FULL chain works together, per Phase 15 sec.17's explicit ask.
# ---------------------------------------------------------------------------

@requires_real_assets
def test_real_photo_full_chain_analyze_history_recommendations_comparison(db_path, tmp_path):
    import cv2

    from cv_pipeline.landmarks import FaceLandmarkExtractor
    from cv_pipeline.recommendations import generate_recommendations
    from telegram_bot.services import build_comparison, build_saved_recommendations, render_comparison_pdf, render_recommendations_pdf

    front_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "front.jpg")))[1].tobytes()
    profile_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "profile.jpg")))[1].tobytes()
    front_arr = services.decode_photo_bytes(front_bytes)
    profile_arr = services.decode_photo_bytes(profile_bytes)

    with FaceLandmarkExtractor() as extractor:
        lock = asyncio.Lock()

        # 1) decode -> analyze (real MediaPipe + scoring)
        result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))
        assert result.front_photo is not None and not result.front_photo.rejected
        assert result.profile_photo is not None and not result.profile_photo.rejected
        assert result.psl is not None and result.psl.score_0_100 is not None
        assert result.psl.tier_label is not None
        assert len(result.annotations) > 0
        assert result.front_image is not None and result.profile_image is not None

        # 2) main PDF
        main_pdf = tmp_path / "main.pdf"
        asyncio.run(services.render_pdf(result, main_pdf))
        assert main_pdf.exists() and main_pdf.stat().st_size > 0 and _looks_like_a_pdf(main_pdf)

        # 3) recommendations for the FRESH result
        fresh_recommendations = generate_recommendations(result)
        assert fresh_recommendations.priorities or fresh_recommendations.strengths
        fresh_rec_pdf = tmp_path / "fresh_recommendations.pdf"
        asyncio.run(render_recommendations_pdf(result, fresh_recommendations, fresh_rec_pdf))
        assert fresh_rec_pdf.exists() and fresh_rec_pdf.stat().st_size > 0 and _looks_like_a_pdf(fresh_rec_pdf)

        # 4) SQLite: save this as the OLDER analysis
        older_id = asyncio.run(services.save_analysis_to_history(db_path, 555, result))
        record = history.get_analysis(db_path, 555, older_id)
        assert record is not None
        assert record.overall_score == result.psl.score_0_100

        # second analysis (SAME photos -- no new fixtures needed -- as the
        # NEWER side of the comparison, per Phase 15 sec.17)
        second_result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))
        newer_id = asyncio.run(services.save_analysis_to_history(db_path, 555, second_result))

        # from here on, analyze_face must NEVER be called again
        def _fail_if_called(*_args, **_kwargs):
            raise AssertionError("analyze_face must not be called for reload/recommendations/comparison")

        real_analyze_face = services.analyze_face
        services.analyze_face = _fail_if_called
        try:
            # 5) reload -> PDF (no re-analysis)
            reload_pdf = tmp_path / "reload.pdf"
            asyncio.run(services.render_saved_analysis(db_path, 555, older_id, reload_pdf))
            assert reload_pdf.exists() and reload_pdf.stat().st_size > 0 and _looks_like_a_pdf(reload_pdf)

            # 6) reload -> recommendations (no re-analysis)
            reloaded_result, reloaded_recommendations = asyncio.run(build_saved_recommendations(db_path, 555, older_id))
            # Pre-launch privacy fix: save_analysis_to_history strips
            # front_image/profile_image before persisting (see
            # services._strip_embedded_images) -- the reloaded result is
            # otherwise identical to the fresh in-memory `result`, just
            # without the embedded photos.
            assert dataclasses.replace(reloaded_result, front_image=result.front_image, profile_image=result.profile_image) == result
            assert reloaded_result.front_image is None
            assert reloaded_result.profile_image is None
            assert reloaded_recommendations == fresh_recommendations
            reload_rec_pdf = tmp_path / "reload_recommendations.pdf"
            asyncio.run(render_recommendations_pdf(reloaded_result, reloaded_recommendations, reload_rec_pdf))
            assert reload_rec_pdf.exists() and reload_rec_pdf.stat().st_size > 0 and _looks_like_a_pdf(reload_rec_pdf)

            # 7) comparison between the two saved analyses (no re-analysis)
            comparison, older_record, newer_record, older_result, newer_result = asyncio.run(
                build_comparison(db_path, 555, older_id, newer_id)
            )
            assert comparison.score_delta == 0.0  # identical photos -> identical scores
            assert len(comparison.metric_changes) > 0
            comparison_pdf = tmp_path / "comparison.pdf"
            asyncio.run(render_comparison_pdf(
                comparison, older_result, newer_result, older_record.created_at, newer_record.created_at, comparison_pdf,
            ))
            assert comparison_pdf.exists() and comparison_pdf.stat().st_size > 0 and _looks_like_a_pdf(comparison_pdf)
        finally:
            services.analyze_face = real_analyze_face
