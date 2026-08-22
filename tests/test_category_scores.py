"""Phase 4: cv_pipeline.scoring_engine.compute_category_score tests."""
import pytest

from cv_pipeline.metric_types import Confidence, MetricStatus
from cv_pipeline.scoring_engine import compute_category_score
from tests._scoring_fixtures import make_result, not_applicable, unavailable


def test_structural_category_has_seven_core_metrics_since_phase29():
    """Phase 4 originally documented Structural as resting on a SINGLE core
    metric (a real, flagged limitation). Phase 27 added golden_ratio_face as
    a 2nd structural core metric. Phase 29 (explicit product instruction:
    popular looksmax conventions should be scored, not withheld -- this is
    an informational/community product, not a scientific one) added 5 more:
    facial_thirds, midface_ratio, jaw_to_face_width_ratio, chin_height_ratio,
    lower_face_ratio -- see docs/06_face_engine_redesign.md sec.14's Phase 29
    addendum. A photo that only resolves gonial_angle now shows much lower
    coverage (1/7) -- see test_structural_full_coverage_with_all_core_metrics
    below for the complementary all-present case."""
    result = compute_category_score("structural", [make_result("gonial_angle", 75.0)])
    assert result.contributing_metric_ids == ("gonial_angle",)
    assert result.coverage == pytest.approx(1 / 7)


def test_structural_full_coverage_with_all_core_metrics():
    metrics = [
        make_result("gonial_angle", 75.0), make_result("golden_ratio_face", 80.0),
        make_result("facial_thirds", 80.0), make_result("midface_ratio", 80.0),
        make_result("jaw_to_face_width_ratio", 80.0), make_result("chin_height_ratio", 80.0),
        make_result("lower_face_ratio", 80.0),
    ]
    result = compute_category_score("structural", metrics)
    assert set(result.contributing_metric_ids) == {
        "gonial_angle", "golden_ratio_face", "facial_thirds", "midface_ratio",
        "jaw_to_face_width_ratio", "chin_height_ratio", "lower_face_ratio",
    }
    assert result.coverage == pytest.approx(1.0)


def test_structural_folklore_only_still_scores_since_phase29():
    """Phase 27 introduced a guard here that excluded a category from the
    PSL blend entirely if ALL its contributing metrics were folklore-tier
    (triggered once: golden_ratio_face alone swung Structural by -25
    points/2 tiers on a real front-only photo). Phase 29 REMOVED that guard
    by explicit product instruction -- popular-convention (folklore-tier)
    metrics are now scored on their own terms, including categories/photos
    where they're the only contributors. Coverage-based status still
    applies normally: 1/7 clears neither the insufficient-data (0.34) nor
    partial (0.67) threshold on its own, so a SINGLE folklore metric still
    reports insufficient_data here -- but because of low COVERAGE, not
    because it's folklore."""
    result = compute_category_score("structural", [make_result("golden_ratio_face", 20.0)])
    assert result.coverage == pytest.approx(1 / 7)
    assert result.status == "insufficient_data"  # coverage-driven, not a folklore-specific guard anymore
    assert result.score_0_100 is None

    # with enough folklore-only coverage to clear the partial threshold, a
    # score IS now reported (the Phase 27 guard would have blocked this)
    folklore_metrics = [
        make_result("golden_ratio_face", 20.0), make_result("facial_thirds", 20.0),
        make_result("midface_ratio", 20.0), make_result("jaw_to_face_width_ratio", 20.0),
        make_result("chin_height_ratio", 20.0),
    ]
    folklore_only = compute_category_score("structural", folklore_metrics)
    assert folklore_only.coverage == pytest.approx(5 / 7)
    assert folklore_only.status != "insufficient_data"
    assert folklore_only.score_0_100 == pytest.approx(20.0)


def test_structural_golden_ratio_genuinely_but_proportionately_influences_score_when_combined():
    """Once a REAL (non-folklore) structural metric is present alongside
    golden_ratio_face (gonial_angle, from a profile photo), the blend pulls
    toward golden_ratio_face -- but only by its own low (folklore, weight
    0.15 vs gonial_angle's moderate 0.7) share, never overriding
    gonial_angle's much larger vote. coverage's denominator is the FULL set
    of structural core metrics in REGISTRY (7 since Phase 29) regardless of
    how many results are passed in -- NOT_APPLICABLE results don't raise
    coverage, they just don't count as excluded-for-a-different-reason, so
    the other 5 structural core metrics are given real (not not_applicable)
    results here purely to clear the reporting threshold; this test is
    about the WEIGHTED BLEND math among CONTRIBUTING metrics, not coverage
    itself."""
    other_core = [
        make_result("facial_thirds", 70.0), make_result("midface_ratio", 70.0),
        make_result("jaw_to_face_width_ratio", 70.0), make_result("chin_height_ratio", 70.0),
        make_result("lower_face_ratio", 70.0),
    ]
    gonial_only = compute_category_score("structural", [make_result("gonial_angle", 100.0)] + other_core)
    both = compute_category_score(
        "structural", [make_result("gonial_angle", 100.0), make_result("golden_ratio_face", 0.0)] + other_core,
    )
    assert both.status != "insufficient_data"
    assert both.score_0_100 is not None
    # both now blend gonial_angle/golden_ratio_face (same dependency group,
    # see test_annotation.py's Phase 29 note) together with the 5 other
    # independent core metrics at 70.0 -- golden_ratio_face's 0.0 still
    # measurably pulls the combined group down relative to gonial-only,
    # without erasing the other groups' contribution.
    assert both.score_0_100 < gonial_only.score_0_100


def test_harmony_category_has_eight_core_metrics_since_phase29():
    """Phase 29 added eye_spacing_ratio, lip_ratio, nose_mouth_width_ratio
    (all folklore, popular looksmax conventions) alongside the original 5
    scored harmony metrics -- see docs/06_face_engine_redesign.md sec.14's
    Phase 29 addendum."""
    metrics = [
        make_result("facial_symmetry", 80.0), make_result("canthal_tilt", 80.0),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0),
        make_result("e_line_lower_lip", 80.0), make_result("eye_spacing_ratio", 80.0),
        make_result("lip_ratio", 80.0), make_result("nose_mouth_width_ratio", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert set(result.contributing_metric_ids) == {
        "facial_symmetry", "canthal_tilt", "nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip",
        "eye_spacing_ratio", "lip_ratio", "nose_mouth_width_ratio",
    }
    assert result.coverage == pytest.approx(1.0)


def test_presentation_category_has_exactly_skin_homogeneity():
    result = compute_category_score("presentation", [make_result("skin_homogeneity", 60.0)])
    assert result.contributing_metric_ids == ("skin_homogeneity",)


def test_category_score_excludes_informational_and_experimental_metrics():
    """facial_convexity_angle (informational) and mentolabial_angle
    (experimental) both live under 'structural'/'chin' category_path
    branches but must NEVER contribute, per explicit product instruction.
    coverage's denominator is REGISTRY's full structural core-metric count
    (7 since Phase 29) regardless of how many results are passed in, so
    NOT_APPLICABLE results for the other 5 don't help clear the reporting
    threshold here -- this test only needs to prove exclusion correctness,
    which doesn't require a non-None score_0_100."""
    metrics = [
        make_result("gonial_angle", 75.0),
        make_result("facial_convexity_angle", 95.0),  # would inflate the category if it leaked in
        make_result("mentolabial_angle", 95.0),
    ]
    result = compute_category_score("structural", metrics)
    assert result.contributing_metric_ids == ("gonial_angle",)
    assert "facial_convexity_angle" in result.excluded_metric_ids
    assert "mentolabial_angle" in result.excluded_metric_ids


def test_category_score_none_when_nothing_usable():
    result = compute_category_score("presentation", [unavailable("skin_homogeneity")])
    assert result.score_0_100 is None
    assert result.status == "insufficient_data"
    assert result.coverage == pytest.approx(0.0)


def test_category_score_not_applicable_excluded_from_denominator_correctly():
    """NOT_APPLICABLE still counts against coverage at this (multi-photo,
    per-person) layer -- see Phase 4 report sec. D for why this differs
    from metric_registry.measurement_coverage()'s per-photo semantics.
    All 8 harmony core metrics (Phase 29: eye_spacing_ratio/lip_ratio/
    nose_mouth_width_ratio added alongside the original 5) are given an
    explicit result here so coverage is independent of REGISTRY's exact
    core-metric count -- 5 usable out of 8."""
    metrics = [
        not_applicable("facial_symmetry"), not_applicable("canthal_tilt"),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0), make_result("e_line_lower_lip", 80.0),
        make_result("eye_spacing_ratio", 80.0), make_result("lip_ratio", 80.0), make_result("nose_mouth_width_ratio", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert result.coverage == pytest.approx(6 / 8)


def test_category_status_partial_between_thresholds():
    from cv_pipeline.config import DEFAULT_CONFIG

    # 5/8 = 0.625, between insufficient (0.34) and partial-cutoff (0.67)
    metrics = [
        not_applicable("facial_symmetry"), not_applicable("canthal_tilt"), not_applicable("eye_spacing_ratio"),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0), make_result("e_line_lower_lip", 80.0),
        make_result("lip_ratio", 80.0), make_result("nose_mouth_width_ratio", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert DEFAULT_CONFIG.category_insufficient_data_coverage <= result.coverage < DEFAULT_CONFIG.category_partial_coverage
    assert result.status == "partial"
    assert result.score_0_100 is not None  # partial still reports a number, just flagged


def test_category_status_insufficient_data_below_threshold():
    # 2/8 = 0.25, below the 0.34 insufficient-data threshold
    metrics = [
        not_applicable("facial_symmetry"), not_applicable("canthal_tilt"),
        not_applicable("nasolabial_angle"), not_applicable("e_line_upper_lip"),
        not_applicable("eye_spacing_ratio"), not_applicable("lip_ratio"),
        make_result("e_line_lower_lip", 80.0), make_result("nose_mouth_width_ratio", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert result.coverage == pytest.approx(2 / 8)
    assert result.status == "insufficient_data"
    assert result.score_0_100 is None


def test_category_status_ok_above_partial_threshold():
    metrics = [
        make_result("facial_symmetry", 80.0), make_result("canthal_tilt", 80.0),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0), make_result("e_line_lower_lip", 80.0),
        make_result("eye_spacing_ratio", 80.0), make_result("lip_ratio", 80.0), make_result("nose_mouth_width_ratio", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert result.status == "ok"


def test_category_score_clamped_to_0_100_range():
    result = compute_category_score("presentation", [make_result("skin_homogeneity", 100.0)])
    assert 0.0 <= result.score_0_100 <= 100.0
