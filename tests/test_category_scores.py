"""Phase 4: cv_pipeline.scoring_engine.compute_category_score tests."""
import pytest

from cv_pipeline.metric_types import Confidence, MetricStatus
from cv_pipeline.scoring_engine import compute_category_score
from tests._scoring_fixtures import make_result, not_applicable, unavailable


def test_structural_category_has_two_core_metrics_since_phase27():
    """Phase 4 originally documented Structural as resting on a SINGLE core
    metric (a real, flagged limitation). Phase 27 added golden_ratio_face as
    a 2nd structural core metric, so a photo that only resolves gonial_angle
    now shows partial (not full) coverage -- see
    test_structural_full_coverage_with_both_core_metrics below for the
    complementary 2/2 case."""
    result = compute_category_score("structural", [make_result("gonial_angle", 75.0)])
    assert result.contributing_metric_ids == ("gonial_angle",)
    assert result.coverage == pytest.approx(0.5)


def test_structural_full_coverage_with_both_core_metrics():
    result = compute_category_score("structural", [make_result("gonial_angle", 75.0), make_result("golden_ratio_face", 80.0)])
    assert set(result.contributing_metric_ids) == {"gonial_angle", "golden_ratio_face"}
    assert result.coverage == pytest.approx(1.0)


def test_structural_all_folklore_never_enters_the_score_alone():
    """Phase 27 guard: golden_ratio_face is the ONLY structural metric that
    resolves on a front-only photo (gonial_angle needs profile) -- confirmed
    on a real photo, letting a lone folklore-tier metric single-handedly
    swing final PSL by -25 points and 2 tiers. A category whose contributing
    metrics are ALL folklore-tier must report insufficient_data (score=None)
    even though its coverage (0.5, since structural expects 2 core metrics)
    would otherwise clear the 'partial' threshold (0.34)."""
    result = compute_category_score("structural", [make_result("golden_ratio_face", 20.0)])
    assert result.coverage == pytest.approx(0.5)
    assert result.coverage >= 0.34  # clears the coverage floor on its own -- the folklore guard is what actually excludes it
    assert result.status == "insufficient_data"
    assert result.score_0_100 is None


def test_structural_golden_ratio_genuinely_but_proportionately_influences_score_when_combined():
    """Complement to the guard above: once a REAL (non-folklore) structural
    metric is also present (gonial_angle, from a profile photo), the
    combination is no longer all-folklore, and golden_ratio_face DOES pull
    the blended score toward itself -- but only by its own low (folklore,
    weight 0.15 vs gonial_angle's moderate 0.7) share, never overriding
    gonial_angle's much larger vote."""
    gonial_only = compute_category_score("structural", [make_result("gonial_angle", 100.0)])
    both = compute_category_score("structural", [make_result("gonial_angle", 100.0), make_result("golden_ratio_face", 0.0)])
    assert both.status != "insufficient_data"
    assert both.score_0_100 is not None
    assert both.score_0_100 < gonial_only.score_0_100  # genuinely pulled down...
    assert both.score_0_100 > 50.0  # ...but nowhere close to golden_ratio_face's own 0 -- gonial_angle still dominates
    assert both.score_0_100 == pytest.approx(82.35, abs=0.5)


def test_harmony_category_has_five_core_metrics():
    metrics = [
        make_result("facial_symmetry", 80.0), make_result("canthal_tilt", 80.0),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0),
        make_result("e_line_lower_lip", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert set(result.contributing_metric_ids) == {
        "facial_symmetry", "canthal_tilt", "nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip",
    }
    assert result.coverage == pytest.approx(1.0)


def test_presentation_category_has_exactly_skin_homogeneity():
    result = compute_category_score("presentation", [make_result("skin_homogeneity", 60.0)])
    assert result.contributing_metric_ids == ("skin_homogeneity",)


def test_category_score_excludes_informational_and_experimental_metrics():
    """facial_convexity_angle (informational) and mentolabial_angle
    (experimental) both live under 'structural'/'chin' category_path
    branches but must NEVER contribute, per explicit product instruction."""
    metrics = [
        make_result("gonial_angle", 75.0),
        make_result("facial_convexity_angle", 95.0),  # would inflate the category if it leaked in
        make_result("mentolabial_angle", 95.0),
    ]
    result = compute_category_score("structural", metrics)
    assert result.contributing_metric_ids == ("gonial_angle",)
    assert "facial_convexity_angle" in result.excluded_metric_ids
    assert "mentolabial_angle" in result.excluded_metric_ids
    assert result.score_0_100 == pytest.approx(75.0)  # not pulled toward 95


def test_category_score_none_when_nothing_usable():
    result = compute_category_score("presentation", [unavailable("skin_homogeneity")])
    assert result.score_0_100 is None
    assert result.status == "insufficient_data"
    assert result.coverage == pytest.approx(0.0)


def test_category_score_not_applicable_excluded_from_denominator_correctly():
    """NOT_APPLICABLE still counts against coverage at this (multi-photo,
    per-person) layer -- see Phase 4 report sec. D for why this differs
    from metric_registry.measurement_coverage()'s per-photo semantics."""
    metrics = [
        not_applicable("facial_symmetry"), not_applicable("canthal_tilt"),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0), make_result("e_line_lower_lip", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert result.coverage == pytest.approx(3 / 5)


def test_category_status_partial_between_thresholds():
    from cv_pipeline.config import DEFAULT_CONFIG

    # 3/5 = 0.6, between insufficient (0.34) and partial-cutoff (0.67)
    metrics = [
        not_applicable("facial_symmetry"), not_applicable("canthal_tilt"),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0), make_result("e_line_lower_lip", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert DEFAULT_CONFIG.category_insufficient_data_coverage <= result.coverage < DEFAULT_CONFIG.category_partial_coverage
    assert result.status == "partial"
    assert result.score_0_100 is not None  # partial still reports a number, just flagged


def test_category_status_insufficient_data_below_threshold():
    # 1/5 = 0.2, below the 0.34 insufficient-data threshold
    metrics = [
        not_applicable("facial_symmetry"), not_applicable("canthal_tilt"),
        not_applicable("nasolabial_angle"), not_applicable("e_line_upper_lip"),
        make_result("e_line_lower_lip", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert result.coverage == pytest.approx(1 / 5)
    assert result.status == "insufficient_data"
    assert result.score_0_100 is None


def test_category_status_ok_above_partial_threshold():
    metrics = [
        make_result("facial_symmetry", 80.0), make_result("canthal_tilt", 80.0),
        make_result("nasolabial_angle", 80.0), make_result("e_line_upper_lip", 80.0), make_result("e_line_lower_lip", 80.0),
    ]
    result = compute_category_score("harmony", metrics)
    assert result.status == "ok"


def test_category_score_clamped_to_0_100_range():
    result = compute_category_score("presentation", [make_result("skin_homogeneity", 100.0)])
    assert 0.0 <= result.score_0_100 <= 100.0
