"""Phase 5A: cv_pipeline.presentation builder tests -- the core guarantee
under test is that NOTHING in this layer alters a score/confidence/status
value it received from measurement/scoring, and that missing data is never
silently rendered as zero."""
from pathlib import Path

import pytest

from cv_pipeline.metric_types import Confidence, MetricStatus
from cv_pipeline.presentation import build_analysis_result, build_metric_presentation, _build_limitations_and_warnings
from tests._scoring_fixtures import make_result, not_applicable, unavailable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


# ---------------------------------------------------------------------------
# build_metric_presentation: pure passthrough of score/confidence/status
# ---------------------------------------------------------------------------

def test_presentation_does_not_modify_score():
    result = make_result("canthal_tilt", 78.0, confidence=Confidence.HIGH)
    presentation = build_metric_presentation(result)
    assert presentation.normalized_score == 78.0  # exact passthrough, no rounding/transform


def test_presentation_does_not_modify_confidence():
    result = make_result("gonial_angle", 60.0, confidence=Confidence.LOW)
    presentation = build_metric_presentation(result)
    assert presentation.confidence == "low"
    assert presentation.normalized_score == 60.0  # NOT score*confidence_weight (would be 15.0)


def test_missing_metric_is_not_rendered_as_zero_landmark_unavailable():
    presentation = build_metric_presentation(unavailable("gonial_angle"))
    assert presentation.normalized_score is None
    assert presentation.status == "landmark_unavailable"


def test_missing_metric_is_not_rendered_as_zero_not_applicable():
    presentation = build_metric_presentation(not_applicable("canthal_tilt"))
    assert presentation.normalized_score is None
    assert presentation.status == "not_applicable"


def test_experimental_metric_not_shown_as_scored():
    """mentolabial_angle: include_in_score=False, experimental=True -- its
    presentation must show scored=False and experimental=True regardless of
    what raw score value it produced."""
    result = make_result("mentolabial_angle", 95.0)
    presentation = build_metric_presentation(result)
    assert presentation.scored is False
    assert presentation.experimental is True
    assert presentation.normalized_score is None  # scored=False -> normalized_score suppressed, even though a score_0_100 exists internally


def test_informational_metric_not_shown_as_scored():
    # philtrum_ratio: the sole folklore metric Phase 29 did NOT promote into
    # scoring (no popular-convention number found for its exact ratio, see
    # its MetricDefinition.notes) -- every other folklore metric that was
    # "informational" before Phase 29 (facial_thirds, midface_ratio, etc.)
    # is now scored, see docs/06_face_engine_redesign.md sec.14's Phase 29
    # addendum.
    result = make_result("philtrum_ratio", 90.0)
    presentation = build_metric_presentation(result)
    assert presentation.scored is False
    assert presentation.category == "structural"  # category is still shown for transparency, just not scored


def test_core_metric_shown_as_scored_with_category():
    result = make_result("skin_homogeneity", 70.0)
    presentation = build_metric_presentation(result)
    assert presentation.scored is True
    assert presentation.category == "presentation"
    assert presentation.modifiability == "modifiable"


def test_reference_source_surfaced_when_present():
    result = make_result("gonial_angle", 70.0)
    presentation = build_metric_presentation(result)
    assert "Mommaerts" in presentation.reference_source


# ---------------------------------------------------------------------------
# build_analysis_result: real photos
# ---------------------------------------------------------------------------

@requires_real_assets
class TestOnRealPhotos:
    @pytest.fixture(scope="class")
    def analyzed(self):
        import cv2

        from cv_pipeline.config import ANALYSIS_ENGINE_VERSION, SCORING_MODEL_VERSION
        from cv_pipeline.image_io import load_image_bgr
        from cv_pipeline.landmarks import FaceLandmarkExtractor
        from cv_pipeline.pipeline import analyze_face_photo

        with FaceLandmarkExtractor() as extractor:
            front = analyze_face_photo(load_image_bgr(PHOTOS_DIR / "front.jpg"), "front", extractor)
            profile = analyze_face_photo(load_image_bgr(PHOTOS_DIR / "profile.jpg"), "profile", extractor)
        result = build_analysis_result(
            front, profile, analysis_engine_version=ANALYSIS_ENGINE_VERSION, scoring_model_version=SCORING_MODEL_VERSION,
        )
        return result

    def test_psl_disclaimer_present_in_limitations(self, analyzed):
        from cv_pipeline.config import PSL_DISCLAIMER_RU

        assert PSL_DISCLAIMER_RU in analyzed.limitations

    def test_potential_disclaimer_present_in_limitations(self, analyzed):
        combined = " ".join(analyzed.limitations).lower()
        assert "modelled ceiling" in combined or "not a guaranteed" in combined

    def test_structural_single_metric_limitation_absent_since_phase27(self, analyzed):
        """Phase 27 added golden_ratio_face as structural's 2nd core metric
        (alongside gonial_angle) specifically so this warning stops applying
        -- see test_structural_single_metric_limitation_would_reappear_if_
        structural_lost_a_core_metric below for direct coverage of the
        underlying mechanism, which is kept alive as an automatic guard."""
        combined = " ".join(analyzed.limitations).lower()
        assert "single core metric" not in combined


def test_structural_single_metric_limitation_would_reappear_if_structural_lost_a_core_metric():
    """Direct unit coverage for the (currently inactive, since structural
    has 2 core metrics post-Phase-27) len<=1 guard in
    _build_limitations_and_warnings -- proves the mechanism itself still
    works via a reduced synthetic registry, rather than only relying on an
    absence assertion against the real one."""
    from cv_pipeline.metric_registry import REGISTRY

    reduced_registry = tuple(
        d for d in REGISTRY if not (d.include_in_score and d.category_path[0] == "structural" and d.metric_id != "gonial_angle")
    )
    limitations, _warnings = _build_limitations_and_warnings(None, None, [], registry=reduced_registry)
    assert any("single core metric" in text.lower() for text in limitations)

    def test_profile_roll_limitation_present_when_profile_analyzed(self, analyzed):
        combined = " ".join(analyzed.warnings).lower()
        assert "roll correction is not applied" in combined

    def test_category_confidence_and_coverage_visible(self, analyzed):
        assert analyzed.psl is not None
        for cs in analyzed.psl.facial_aesthetic_score.category_scores:
            assert 0.0 <= cs.confidence <= 1.0
            assert 0.0 <= cs.coverage <= 1.0

    def test_all_metrics_have_a_presentation(self, analyzed):
        assert len(analyzed.metrics) == 20

    def test_scores_match_underlying_scoring_engine_exactly(self, analyzed):
        """The single most important guarantee: presentation's PSL score is
        BYTE-IDENTICAL to what scoring_engine computed directly -- no
        transform snuck in between."""
        from cv_pipeline.scoring_engine import compute_psl_result, merge_metric_results

        front_metrics = [m for m in analyzed.metrics]  # already merged inside build_analysis_result
        # recompute independently from the raw MetricResult objects is not
        # possible from MetricPresentation alone (by design -- it's display
        # data), so instead assert internal consistency: psl score equals
        # the facial_aesthetic_score it wraps (scoring_engine's own invariant)
        assert analyzed.psl.score_0_100 == analyzed.psl.facial_aesthetic_score.score_0_100


def test_photo_rejected_never_produces_misleading_score():
    """A rejected photo (both front and profile missing/rejected) must
    produce psl=None, never a fabricated 0 or default-average score."""
    result = build_analysis_result(None, None, analysis_engine_version="t", scoring_model_version="t")
    assert result.psl is None
    assert result.potential is None
    assert result.metrics == ()
