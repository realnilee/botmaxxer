"""Phase 13: tests for telegram_bot.services' comparison functions --
the boundary between telegram_bot.comparison's pure domain logic,
telegram_bot.history's ownership-scoped SQL, and
telegram_bot.comparison_report's PDF adapter. See
docs/06_face_engine_redesign.md sec.25.

Reuses tests/test_analysis_schema.py's `_synthetic_full_result()` (a
maximally-complete AnalysisResult with PSL/metrics/annotations/photos)
the same way tests/test_history_service.py already does.
"""
from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import pytest

import telegram_bot.history as history
import telegram_bot.services as services
from telegram_bot.services import (
    IdenticalAnalysesError,
    SavedAnalysisUnavailableError,
    build_comparison,
    render_saved_comparison,
    save_analysis_to_history,
)
from tests._presentation_fixtures import empty_result
from tests.test_analysis_schema import _synthetic_full_result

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


def _without_images(result):
    """Pre-launch privacy fix: save_analysis_to_history always strips
    front_image/profile_image before persisting -- see
    telegram_bot.services._strip_embedded_images."""
    return dataclasses.replace(result, front_image=None, profile_image=None)


def _looks_like_a_pdf(path: Path) -> bool:
    data = path.read_bytes()
    return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]


def _save(db_path: Path, user_id: int, result=None) -> int:
    return asyncio.run(save_analysis_to_history(db_path, user_id, result if result is not None else _synthetic_full_result()))


# ---------------------------------------------------------------------------
# build_comparison: happy path
# ---------------------------------------------------------------------------

def test_build_comparison_uses_saved_results(db_path):
    older_result = _synthetic_full_result()
    newer_result = dataclasses.replace(older_result)  # identical content, distinct DB rows
    older_id = _save(db_path, 1, older_result)
    newer_id = _save(db_path, 1, newer_result)

    comparison, older_record, newer_record, loaded_older, loaded_newer = asyncio.run(
        build_comparison(db_path, 1, older_id, newer_id)
    )

    assert comparison.older_analysis_id == older_id
    assert comparison.newer_analysis_id == newer_id
    assert comparison.score_delta == 0.0  # identical content -> no change
    assert older_record.id == older_id
    assert newer_record.id == newer_id
    assert loaded_older == _without_images(older_result)
    assert loaded_newer == _without_images(newer_result)


# ---------------------------------------------------------------------------
# Identical analysis_id -- rejected before any DB lookup, no PDF
# ---------------------------------------------------------------------------

def test_build_comparison_rejects_identical_ids(db_path):
    analysis_id = _save(db_path, 1)
    with pytest.raises(IdenticalAnalysesError):
        asyncio.run(build_comparison(db_path, 1, analysis_id, analysis_id))


def test_render_saved_comparison_rejects_identical_ids_without_writing_a_pdf(db_path, tmp_path):
    analysis_id = _save(db_path, 1)
    output_path = tmp_path / "comparison.pdf"
    with pytest.raises(IdenticalAnalysesError):
        asyncio.run(render_saved_comparison(db_path, 1, analysis_id, analysis_id, output_path))
    assert not output_path.exists()


# ---------------------------------------------------------------------------
# Ownership -- defense in depth on top of tests/test_history.py's exhaustive
# persistence-layer ownership tests
# ---------------------------------------------------------------------------

def test_build_comparison_denies_when_older_belongs_to_another_user(db_path):
    victim_older_id = _save(db_path, 1)
    attacker_newer_id = _save(db_path, 999)

    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_comparison(db_path, 999, victim_older_id, attacker_newer_id))
    assert exc_info.value.reason == "not_found"


def test_build_comparison_denies_when_newer_belongs_to_another_user(db_path):
    attacker_older_id = _save(db_path, 999)
    victim_newer_id = _save(db_path, 1)

    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_comparison(db_path, 999, attacker_older_id, victim_newer_id))
    assert exc_info.value.reason == "not_found"


def test_build_comparison_forged_ids_both_belonging_to_victim_are_rejected(db_path, tmp_path):
    victim_id_1 = _save(db_path, 1)
    victim_id_2 = _save(db_path, 1)
    output_path = tmp_path / "comparison.pdf"

    with pytest.raises(SavedAnalysisUnavailableError):
        asyncio.run(render_saved_comparison(db_path, 999, victim_id_1, victim_id_2, output_path))
    assert not output_path.exists()


def test_build_comparison_nonexistent_id_does_not_raise_unexpected_exception(db_path):
    real_id = _save(db_path, 1)
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_comparison(db_path, 1, real_id, 999999))
    assert exc_info.value.reason == "not_found"


# ---------------------------------------------------------------------------
# Schema errors -- reuse Phase 12's mechanism, not duplicated here
# ---------------------------------------------------------------------------

def test_build_comparison_unsupported_schema_on_either_side(db_path):
    good_id = _save(db_path, 1)
    bad_id = history.save_analysis(
        db_path, 1, schema_version="99.0", analysis_engine_version="e", scoring_model_version="s",
        overall_score=50.0, psl_tier="average", front_available=True, profile_available=False,
        result_json='{"schema_version": "99.0", "analysis_engine_version": "e", "scoring_model_version": "s"}',
    )
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_comparison(db_path, 1, good_id, bad_id))
    assert exc_info.value.reason == "unsupported_schema"


def test_build_comparison_corrupted_json_on_either_side(db_path):
    good_id = _save(db_path, 1)
    bad_id = history.save_analysis(
        db_path, 1, schema_version="1.0", analysis_engine_version="e", scoring_model_version="s",
        overall_score=50.0, psl_tier="average", front_available=True, profile_available=False,
        result_json="{not valid json at all",
    )
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_comparison(db_path, 1, bad_id, good_id))
    assert exc_info.value.reason == "corrupted"


# ---------------------------------------------------------------------------
# PDF generation
# ---------------------------------------------------------------------------

def test_render_saved_comparison_produces_a_valid_pdf(db_path, tmp_path):
    older_id = _save(db_path, 1, _synthetic_full_result())
    newer_id = _save(db_path, 1, dataclasses.replace(_synthetic_full_result()))
    output_path = tmp_path / "comparison.pdf"

    returned = asyncio.run(render_saved_comparison(db_path, 1, older_id, newer_id, output_path))

    assert returned == output_path
    assert output_path.exists() and output_path.stat().st_size > 0
    assert _looks_like_a_pdf(output_path)


def test_render_saved_comparison_works_without_embedded_images(db_path, tmp_path):
    older_id = _save(db_path, 1, empty_result())
    newer_id = _save(db_path, 1, empty_result())
    output_path = tmp_path / "comparison.pdf"

    asyncio.run(render_saved_comparison(db_path, 1, older_id, newer_id, output_path))

    assert output_path.exists() and output_path.stat().st_size > 0
    assert _looks_like_a_pdf(output_path)


# ---------------------------------------------------------------------------
# Phase 13 sec.14: the most important test -- comparison never re-runs CV
# ---------------------------------------------------------------------------

def test_render_saved_comparison_never_calls_analyze_face(db_path, tmp_path, monkeypatch):
    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called when comparing SAVED analyses")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    older_id = _save(db_path, 1, _synthetic_full_result())
    newer_id = _save(db_path, 1, dataclasses.replace(_synthetic_full_result()))
    output_path = tmp_path / "comparison.pdf"

    asyncio.run(render_saved_comparison(db_path, 1, older_id, newer_id, output_path))

    assert output_path.exists() and output_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Comparison is never persisted as its own table/row (Phase 13 sec.13) --
# the DB only ever gains the two `analyses` rows this test itself saved.
# ---------------------------------------------------------------------------

def test_comparison_does_not_create_new_rows_in_the_database(db_path, tmp_path):
    older_id = _save(db_path, 1)
    newer_id = _save(db_path, 1)
    before = history.count_analyses(db_path, 1)

    asyncio.run(render_saved_comparison(db_path, 1, older_id, newer_id, tmp_path / "comparison.pdf"))

    after = history.count_analyses(db_path, 1)
    assert after == before == 2


# ---------------------------------------------------------------------------
# Phase 13 sec.16 / real-photo smoke test
# ---------------------------------------------------------------------------

@requires_real_assets
def test_real_photo_two_saved_analyses_compare_and_render_pdf(db_path, tmp_path):
    import cv2

    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "front.jpg")))[1].tobytes()
    profile_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "profile.jpg")))[1].tobytes()
    front_arr = services.decode_photo_bytes(front_bytes)
    profile_arr = services.decode_photo_bytes(profile_bytes)

    with FaceLandmarkExtractor() as extractor:
        lock = asyncio.Lock()
        older_result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))
        # a second "analysis" from the SAME photos (no new photos available in
        # the test fixtures) still exercises the full real pipeline twice and
        # produces two independently-saved, independently-reloaded rows
        newer_result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))

        older_id = asyncio.run(save_analysis_to_history(db_path, 777, older_result))
        newer_id = asyncio.run(save_analysis_to_history(db_path, 777, newer_result))

        output_path = tmp_path / "real_comparison.pdf"

        def _fail_if_analyze_face_called(*_args, **_kwargs):
            raise AssertionError("analyze_face must not be called during comparison")

        real_analyze_face = services.analyze_face
        services.analyze_face = _fail_if_analyze_face_called
        try:
            comparison, older_record, newer_record, loaded_older, loaded_newer = asyncio.run(
                build_comparison(db_path, 777, older_id, newer_id)
            )
            asyncio.run(services.render_comparison_pdf(
                comparison, loaded_older, loaded_newer, older_record.created_at, newer_record.created_at, output_path,
            ))
        finally:
            services.analyze_face = real_analyze_face

    assert output_path.exists() and output_path.stat().st_size > 0
    assert _looks_like_a_pdf(output_path)
    assert comparison.score_delta == 0.0  # same photos -> identical scores
    assert len(comparison.metric_changes) > 0
    # Pre-launch privacy fix: analyses loaded FROM HISTORY (as loaded_older/
    # loaded_newer are here) never carry embedded photos -- see
    # telegram_bot.services._strip_embedded_images. The comparison PDF
    # still renders fine from the schematic fallback (see
    # cv_pipeline/html_report.py's EmbeddedImage docstring).
    assert loaded_older.front_image is None and loaded_newer.front_image is None
