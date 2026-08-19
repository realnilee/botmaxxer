"""Phase 4: general scoring_engine.py smoke/integration tests -- merge
behavior and end-to-end sanity on both synthetic fixtures and real photos."""
from pathlib import Path

import pytest

from cv_pipeline.metric_types import Confidence, MetricStatus
from cv_pipeline.scoring_engine import compute_facial_aesthetic_score, compute_psl_result, merge_metric_results
from tests._scoring_fixtures import average_profile, make_result, not_applicable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


# ---------------------------------------------------------------------------
# merge_metric_results
# ---------------------------------------------------------------------------

def test_merge_prefers_non_not_applicable():
    front_list = [make_result("facial_symmetry", 80.0), not_applicable("gonial_angle")]
    profile_list = [not_applicable("facial_symmetry"), make_result("gonial_angle", 60.0)]
    merged = merge_metric_results(front_list, profile_list)
    by_id = {r.metric_id: r for r in merged}
    assert by_id["facial_symmetry"].score_0_100 == 80.0
    assert by_id["facial_symmetry"].status == MetricStatus.OK
    assert by_id["gonial_angle"].score_0_100 == 60.0
    assert by_id["gonial_angle"].status == MetricStatus.OK


def test_merge_keeps_not_applicable_if_never_resolved_elsewhere():
    merged = merge_metric_results([not_applicable("gonial_angle")])
    assert merged[0].status == MetricStatus.NOT_APPLICABLE


def test_merge_handles_metric_absent_from_all_lists():
    merged = merge_metric_results([make_result("facial_symmetry", 80.0)], [])
    assert len(merged) == 1


def test_merge_of_zero_lists_is_empty():
    assert merge_metric_results() == []


# ---------------------------------------------------------------------------
# basic end-to-end sanity
# ---------------------------------------------------------------------------

def test_facial_aesthetic_score_on_uniform_average_profile_is_near_input():
    result = compute_facial_aesthetic_score(average_profile())
    assert result.score_0_100 is not None
    assert 45.0 < result.score_0_100 < 65.0
    assert result.status == "ok"


def test_psl_result_score_matches_facial_aesthetic_score():
    metrics = average_profile()
    psl = compute_psl_result(metrics, analysis_engine_version="test", scoring_model_version="test")
    facial = compute_facial_aesthetic_score(metrics)
    assert psl.score_0_100 == facial.score_0_100
    assert psl.confidence == facial.confidence


def test_psl_result_carries_versions():
    psl = compute_psl_result(average_profile(), analysis_engine_version="9.9.9", scoring_model_version="1.2.3")
    assert psl.analysis_engine_version == "9.9.9"
    assert psl.scoring_model_version == "1.2.3"


@requires_real_assets
class TestOnRealPhotos:
    @pytest.fixture(scope="class")
    def merged_metrics(self):
        import cv2

        from cv_pipeline.image_io import load_image_bgr
        from cv_pipeline.landmarks import FaceLandmarkExtractor
        from cv_pipeline.pipeline import analyze_face_photo

        with FaceLandmarkExtractor() as extractor:
            front = analyze_face_photo(load_image_bgr(PHOTOS_DIR / "front.jpg"), "front", extractor)
            profile = analyze_face_photo(load_image_bgr(PHOTOS_DIR / "profile.jpg"), "profile", extractor)
        return merge_metric_results(front.analysis.metrics, profile.analysis.metrics)

    def test_real_photo_pair_produces_a_full_score(self, merged_metrics):
        result = compute_facial_aesthetic_score(merged_metrics)
        assert result.score_0_100 is not None
        assert 0.0 <= result.score_0_100 <= 100.0
        assert result.status == "ok"
        assert all(cs.status == "ok" for cs in result.category_scores)

    def test_real_photo_presentation_compensation_within_cap(self, merged_metrics):
        from cv_pipeline.config import DEFAULT_CONFIG

        result = compute_facial_aesthetic_score(merged_metrics)
        cap = DEFAULT_CONFIG.max_presentation_compensation_fraction * 100.0
        assert abs(result.presentation_compensation_applied) <= cap + 1e-6
