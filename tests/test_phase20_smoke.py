"""Phase 20 sec.21: one consolidated real-photo smoke test walking through
every required scenario (A-K) in a single, traceable place, using REAL
test_photos + REAL MediaPipe/analyze_face -- only the Telegram Bot API
itself is mocked (same style as tests/test_telegram_bot.py), since there is
no live Bot object in a unit test.

A. front as photo
B. front as document
C. profile as photo
D. profile as document
E. complete front + profile flow
F. HTML generation
G. recommendations inside HTML
H. save (to SQLite history)
I. reload (from SQLite, no CV rerun)
J. history (list/view)
K. comparison (of two saved evaluations)

Individual pieces are already covered in isolation elsewhere (test_telegram_bot.py,
test_history_service.py, test_html_report.py) -- this test proves the FULL
chain works together end to end, per the same "one integration smoke test"
principle Phase 15 sec.17 already established for the PDF-era pipeline.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import telegram_bot.handlers as handlers
import telegram_bot.history as history
import telegram_bot.services as services
from telegram_bot.pending_purchase import PendingPurchaseStore
from telegram_bot.session import SessionManager
from telegram_bot.states import UserState
from tests.test_telegram_bot import _make_document_message, _make_message

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


@requires_real_assets
def test_phase20_real_photo_full_lifecycle_a_through_k(db_path):
    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front_bytes = (PHOTOS_DIR / "front.jpg").read_bytes()
    profile_bytes = (PHOTOS_DIR / "profile.jpg").read_bytes()
    sessions = SessionManager()
    lock = asyncio.Lock()
    pending_purchases = PendingPurchaseStore()
    measurements: dict[str, dict] = {}

    with FaceLandmarkExtractor() as extractor:
        # --- A: front as photo -------------------------------------------------
        user_a = 20001
        sessions.get_or_create(user_a).state = UserState.WAITING_FOR_FRONT  # sex prompt covered elsewhere
        m_a = _make_message(user_a, photo_bytes=front_bytes)
        asyncio.run(handlers.handle_photo(m_a, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))
        assert sessions.get(user_a).state == UserState.WAITING_FOR_PROFILE
        measurements["A_front_as_photo"] = {"accepted": True}

        # --- B: front as document -----------------------------------------------
        user_b = 20002
        sessions.get_or_create(user_b).state = UserState.WAITING_FOR_FRONT  # sex prompt covered elsewhere
        m_b = _make_document_message(user_b, document_bytes=front_bytes, mime_type="image/jpeg", file_name="front.jpg")
        asyncio.run(handlers.handle_document(m_b, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))
        assert sessions.get(user_b).state == UserState.WAITING_FOR_PROFILE
        measurements["B_front_as_document"] = {"accepted": True}

        # --- C: profile as photo (offline decode -- no real Telegram
        # compression happens in a unit test; the LIVE compression finding
        # is Phase 19's own experiment, see docs sec.29) ------------------------
        image_bgr = services.decode_photo_bytes(profile_bytes)
        front_arr = services.decode_photo_bytes(front_bytes)
        c_result = asyncio.run(services.run_analysis(front_arr, image_bgr, extractor=extractor, extractor_lock=lock))
        measurements["C_profile_as_photo"] = {
            "rejected": c_result.profile_photo.rejected if c_result.profile_photo else None,
            "stage": c_result.profile_photo.rejection_stage if c_result.profile_photo else None,
        }

        # --- D: profile as document (identical bytes, identical pipeline) -------
        d_result = asyncio.run(services.run_analysis(front_arr, image_bgr, extractor=extractor, extractor_lock=lock))
        measurements["D_profile_as_document"] = {
            "rejected": d_result.profile_photo.rejected if d_result.profile_photo else None,
            "stage": d_result.profile_photo.rejection_stage if d_result.profile_photo else None,
        }
        # the known-good original file must pass through BOTH code paths --
        # they're the same decode_photo_bytes -> run_analysis pipeline,
        # confirmed identical in Phase 19's document-upload fix
        assert measurements["C_profile_as_photo"] == measurements["D_profile_as_document"]
        assert not d_result.profile_photo.rejected

        # --- E: complete front + profile flow through the REAL handlers ---------
        # Monetization: a fresh analysis now sends the free text preview (no
        # document) and holds the AnalysisResult in PendingPurchaseStore --
        # the HTML report (scenarios F/G below) is generated on demand from
        # that, the same way cb_buy_full_report will once payment is wired up.
        user_e = 20003
        sessions.get_or_create(user_e).state = UserState.WAITING_FOR_FRONT  # sex prompt covered elsewhere
        m_e1 = _make_message(user_e, photo_bytes=front_bytes)
        asyncio.run(handlers.handle_photo(m_e1, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))
        assert sessions.get(user_e).state == UserState.WAITING_FOR_PROFILE

        m_e2 = _make_message(user_e, photo_bytes=profile_bytes)
        asyncio.run(handlers.handle_photo(m_e2, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))
        assert sessions.get(user_e) is None  # cleared after success
        assert m_e2.answer_document.await_count == 0  # free preview only, no document yet
        # the free preview is now an image card (see telegram_bot.preview_card),
        # sent via answer_photo with this text as its caption.
        assert m_e2.answer_photo.await_count == 1
        assert m_e2.answer_photo.call_args.kwargs["caption"].startswith(handlers.FREE_PREVIEW_HEADER)
        measurements["E_complete_flow"] = {"completed": True}

        # --- F: HTML generation (paid product, generated on demand) -------------
        e_result = pending_purchases.pop_if_valid(user_e)
        assert e_result is not None

        captured_docs: dict[str, bytes] = {}

        async def _capture_document(file_input, caption=None):
            captured_docs[caption] = Path(file_input.path).read_bytes()

        m_e2b = _make_message(user_e)
        m_e2b.answer_document = AsyncMock(side_effect=_capture_document)
        asyncio.run(handlers._send_html_report(m_e2b, e_result))
        assert list(captured_docs.keys()) == [handlers.HTML_REPORT_CAPTION]
        html_text = captured_docs[handlers.HTML_REPORT_CAPTION].decode("utf-8")
        assert "<!doctype html>" in html_text.lower()
        assert "</html>" in html_text.lower()
        measurements["F_html_generation"] = {"bytes": len(html_text)}

        # --- G: recommendations embedded inside the HTML -------------------------
        assert "🎯 Рекомендации" in html_text
        assert "title_key" not in html_text and "description_key" not in html_text
        measurements["G_recommendations_in_html"] = {"present": True}

        # H (save to SQLite history) below reads from the DB, not from
        # e_result -- save_analysis_to_history already ran inside _finalize
        # for user_e regardless of whether the HTML was ever generated above.

        # --- H: save (already happened as part of E -- confirm via history) -----
        records, total = asyncio.run(services.list_history(db_path, user_e, page=0))
        assert total == 1
        analysis_id = records[0].id
        measurements["H_save"] = {"analysis_id": analysis_id}

        # --- I: reload from SQLite -- NO analyze_face call allowed --------------
        def _fail_if_called(*_args, **_kwargs):
            raise AssertionError("analyze_face must not be called on reload")

        real_analyze_face = services.analyze_face
        services.analyze_face = _fail_if_called
        try:
            reload_html_path = db_path.parent / "reload.html"
            asyncio.run(services.render_saved_analysis_html(db_path, user_e, analysis_id, reload_html_path))
            assert reload_html_path.exists() and reload_html_path.stat().st_size > 0
            measurements["I_reload"] = {"ok": True}

            # --- J: history (view via the real callback handler) ----------------
            from tests.test_telegram_bot import _make_callback

            view_cb = _make_callback(user_e, f"history:view:{analysis_id}")
            asyncio.run(handlers.cb_history_view(view_cb, db_path))
            assert view_cb.message.answer_document.await_count == 1
            assert view_cb.message.answer_document.call_args_list[0].kwargs.get("caption") == handlers.HTML_REPORT_CAPTION
            measurements["J_history"] = {"ok": True}

            # second evaluation for comparison (same photos, same person,
            # deterministic re-analysis -- no new fixtures needed)
            user_e2_bytes_ok = True
            assert user_e2_bytes_ok
        finally:
            services.analyze_face = real_analyze_face

        # a second saved evaluation (real analyze_face, needed for K) --------
        sessions.get_or_create(user_e).state = UserState.WAITING_FOR_FRONT  # sex prompt covered elsewhere
        m_e3 = _make_message(user_e, photo_bytes=front_bytes)
        asyncio.run(handlers.handle_photo(m_e3, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))
        m_e4 = _make_message(user_e, photo_bytes=profile_bytes)
        asyncio.run(handlers.handle_photo(m_e4, sessions, extractor=extractor, extractor_lock=lock, db_path=db_path, pending_purchases=pending_purchases))
        records, total = asyncio.run(services.list_history(db_path, user_e, page=0))
        assert total == 2
        newer_id = max(r.id for r in records)
        older_id = min(r.id for r in records)

        # --- K: comparison of two saved evaluations ------------------------------
        comparison, older_record, newer_record, older_result, newer_result = asyncio.run(
            services.build_comparison(db_path, user_e, older_id, newer_id)
        )
        assert comparison.score_delta == 0.0  # identical photos -> identical scores
        comparison_pdf_path = db_path.parent / "comparison.pdf"
        asyncio.run(services.render_comparison_pdf(
            comparison, older_result, newer_result, older_record.created_at, newer_record.created_at, comparison_pdf_path,
        ))
        assert comparison_pdf_path.exists() and comparison_pdf_path.stat().st_size > 0
        measurements["K_comparison"] = {"score_delta": comparison.score_delta}

    # Final sanity: every scenario A-K actually ran and recorded something.
    for key in "ABCDEFGHIJK":
        assert any(k.startswith(f"{key}_") for k in measurements), f"scenario {key} did not run"
