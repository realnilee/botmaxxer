"""Phase 14: tests for telegram_bot.services' recommendation functions --
the boundary between cv_pipeline.recommendations' pure domain logic and
Phase 12's ownership-scoped history loader. See
docs/06_face_engine_redesign.md sec.26.

Reuses tests/test_analysis_schema.py's `_synthetic_full_result()`, the same
way tests/test_history_service.py and tests/test_comparison_service.py
already do.
"""
from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import pytest

import telegram_bot.history as history
import telegram_bot.services as services
from cv_pipeline.recommendations import RecommendationResult
from telegram_bot.services import (
    SavedAnalysisUnavailableError,
    build_recommendations,
    build_saved_recommendations,
    render_recommendations_pdf,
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


def _looks_like_a_pdf(path: Path) -> bool:
    data = path.read_bytes()
    return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]


def _save(db_path: Path, user_id: int, result=None) -> int:
    return asyncio.run(save_analysis_to_history(db_path, user_id, result if result is not None else empty_result()))


# ---------------------------------------------------------------------------
# build_recommendations -- thin pass-through
# ---------------------------------------------------------------------------

def test_build_recommendations_returns_recommendation_result():
    result = _synthetic_full_result()
    recommendations = build_recommendations(result)
    assert isinstance(recommendations, RecommendationResult)


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------

def test_render_recommendations_pdf_produces_a_valid_pdf(tmp_path):
    result = _synthetic_full_result()
    recommendations = build_recommendations(result)
    output_path = tmp_path / "recommendations.pdf"

    returned = asyncio.run(render_recommendations_pdf(result, recommendations, output_path))

    assert returned == output_path
    assert output_path.exists() and output_path.stat().st_size > 0
    assert _looks_like_a_pdf(output_path)


def test_render_recommendations_pdf_works_with_no_priorities_or_strengths(tmp_path):
    result = empty_result()
    recommendations = build_recommendations(result)
    assert recommendations.priorities == () and recommendations.strengths == ()

    output_path = tmp_path / "recommendations.pdf"
    asyncio.run(render_recommendations_pdf(result, recommendations, output_path))
    assert output_path.exists() and output_path.stat().st_size > 0
    assert _looks_like_a_pdf(output_path)


# ---------------------------------------------------------------------------
# Historical analysis: ownership + schema error mapping (reused from Phase 12)
# ---------------------------------------------------------------------------

def test_build_saved_recommendations_returns_result_and_recommendations(db_path):
    original = _synthetic_full_result()
    analysis_id = _save(db_path, 1, original)

    restored_result, recommendations = asyncio.run(build_saved_recommendations(db_path, 1, analysis_id))

    # Pre-launch privacy fix: save_analysis_to_history strips front_image/
    # profile_image before persisting -- see
    # telegram_bot.services._strip_embedded_images. Everything else
    # round-trips exactly.
    assert restored_result == dataclasses.replace(original, front_image=None, profile_image=None)
    assert isinstance(recommendations, RecommendationResult)


def test_build_saved_recommendations_denies_wrong_owner(db_path):
    analysis_id = _save(db_path, 1, _synthetic_full_result())
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_saved_recommendations(db_path, 999, analysis_id))
    assert exc_info.value.reason == "not_found"


def test_build_saved_recommendations_missing_id(db_path):
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_saved_recommendations(db_path, 1, 999999))
    assert exc_info.value.reason == "not_found"


def test_build_saved_recommendations_unsupported_schema(db_path):
    analysis_id = history.save_analysis(
        db_path, 1, schema_version="99.0", analysis_engine_version="e", scoring_model_version="s",
        overall_score=50.0, psl_tier="average", front_available=True, profile_available=False,
        result_json='{"schema_version": "99.0", "analysis_engine_version": "e", "scoring_model_version": "s"}',
    )
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_saved_recommendations(db_path, 1, analysis_id))
    assert exc_info.value.reason == "unsupported_schema"


def test_build_saved_recommendations_corrupted_json(db_path):
    analysis_id = history.save_analysis(
        db_path, 1, schema_version="1.0", analysis_engine_version="e", scoring_model_version="s",
        overall_score=50.0, psl_tier="average", front_available=True, profile_available=False,
        result_json="{not valid json at all",
    )
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(build_saved_recommendations(db_path, 1, analysis_id))
    assert exc_info.value.reason == "corrupted"


# ---------------------------------------------------------------------------
# Phase 14 sec.23: the most important test -- recommendations for a
# historical analysis never re-run CV
# ---------------------------------------------------------------------------

def test_build_saved_recommendations_never_calls_analyze_face(db_path, monkeypatch):
    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called when building recommendations for a SAVED analysis")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    analysis_id = _save(db_path, 1, _synthetic_full_result())
    result, recommendations = asyncio.run(build_saved_recommendations(db_path, 1, analysis_id))

    assert result is not None
    assert isinstance(recommendations, RecommendationResult)


def test_recommendations_result_not_persisted_as_new_rows(db_path):
    analysis_id = _save(db_path, 1, _synthetic_full_result())
    before = history.count_analyses(db_path, 1)

    asyncio.run(build_saved_recommendations(db_path, 1, analysis_id))

    after = history.count_analyses(db_path, 1)
    assert after == before == 1


# ---------------------------------------------------------------------------
# Determinism across the DB round trip
# ---------------------------------------------------------------------------

def test_recommendations_identical_across_repeated_historical_loads(db_path):
    analysis_id = _save(db_path, 1, _synthetic_full_result())
    _result_a, rec_a = asyncio.run(build_saved_recommendations(db_path, 1, analysis_id))
    _result_b, rec_b = asyncio.run(build_saved_recommendations(db_path, 1, analysis_id))
    assert rec_a == rec_b


# ---------------------------------------------------------------------------
# Phase 14 sec.24: real-photo smoke test
# ---------------------------------------------------------------------------

@requires_real_assets
def test_real_photo_analyze_generate_recommendations_and_render_pdf(db_path, tmp_path):
    import cv2

    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "front.jpg")))[1].tobytes()
    profile_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "profile.jpg")))[1].tobytes()
    front_arr = services.decode_photo_bytes(front_bytes)
    profile_arr = services.decode_photo_bytes(profile_bytes)

    with FaceLandmarkExtractor() as extractor:
        lock = asyncio.Lock()
        result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))

        # snapshot the fields recommendations must never touch
        original_score = result.psl.score_0_100
        original_tier = result.psl.tier_label
        original_metrics = result.metrics

        recommendations = build_recommendations(result)

        # existing score/PSL/metrics unchanged by generating recommendations
        assert result.psl.score_0_100 == original_score
        assert result.psl.tier_label == original_tier
        assert result.metrics == original_metrics

        assert recommendations.total_priority_candidates + recommendations.total_strength_candidates > 0 or (
            recommendations.priorities == () and recommendations.strengths == ()
        )
        # at least one list should be populated for a real, varied photo
        assert recommendations.priorities or recommendations.strengths

        output_path = tmp_path / "recommendations.pdf"
        asyncio.run(render_recommendations_pdf(result, recommendations, output_path))

    assert output_path.exists() and output_path.stat().st_size > 0
    assert _looks_like_a_pdf(output_path)
