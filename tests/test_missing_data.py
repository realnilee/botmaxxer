"""Phase 4: explicit missing-data / status handling tests -- OK,
LOW_CONFIDENCE, OCCLUDED, EXPERIMENTAL, LANDMARK_UNAVAILABLE, NOT_APPLICABLE,
PHOTO_INVALID must never silently become a score of 0, and coverage/status
must honestly reflect how much was actually measured."""
import pytest

from cv_pipeline.metric_types import Confidence, MetricStatus
from cv_pipeline.scoring_engine import compute_facial_aesthetic_score, compute_psl_result
from tests._scoring_fixtures import all_unavailable, make_result, not_applicable, only_front_view, only_profile_view, unavailable


def test_unavailable_metric_does_not_become_zero():
    """A metric with LANDMARK_UNAVAILABLE status must be EXCLUDED from the
    computation, never silently treated as score=0 -- a person with one
    unmeasurable metric must not be penalized as if it scored the worst
    possible value."""
    metrics = [
        make_result("facial_symmetry", 90.0), make_result("canthal_tilt", 90.0),
        make_result("nasolabial_angle", 90.0), make_result("e_line_upper_lip", 90.0), make_result("e_line_lower_lip", 90.0),
        unavailable("gonial_angle"),  # entire structural category unmeasurable
        make_result("skin_homogeneity", 90.0),
    ]
    result = compute_facial_aesthetic_score(metrics)
    structural = next(cs for cs in result.category_scores if cs.category == "structural")
    assert structural.score_0_100 is None
    assert structural.status == "insufficient_data"
    # the overall score must still reflect the genuinely strong Harmony/Presentation readings,
    # not collapse toward 0 because Structural had nothing usable
    assert result.score_0_100 is not None
    assert result.score_0_100 > 60.0


def test_all_metrics_unavailable_yields_no_psl_not_zero_psl():
    result = compute_facial_aesthetic_score(all_unavailable())
    assert result.score_0_100 is None
    assert result.status == "insufficient_data"
    assert result.confidence == 0.0

    psl = compute_psl_result(all_unavailable(), analysis_engine_version="t", scoring_model_version="t")
    assert psl.score_0_100 is None
    assert psl.tier_label is None
    assert psl.community_tier_label is None


def test_only_front_view_gives_partial_result_with_lower_confidence():
    """Edge case from the spec: only front photo analyzed -> profile-
    dependent metrics (gonial/nasolabial/E-line) are NOT_APPLICABLE ->
    Structural and part of Harmony are impacted, but front-only metrics
    still produce a usable (if partial/lower-confidence) result."""
    full = compute_facial_aesthetic_score(_all_at_70())
    front_only = compute_facial_aesthetic_score(only_front_view())
    assert front_only.score_0_100 is not None
    assert front_only.status in ("partial", "insufficient_data")
    assert front_only.confidence < full.confidence


def _all_at_70():
    from tests._scoring_fixtures import CORE_METRIC_IDS, make_result

    return [make_result(m, 70.0) for m in CORE_METRIC_IDS]


def test_only_profile_view_gives_partial_result():
    result = compute_facial_aesthetic_score(only_profile_view())
    structural = next(cs for cs in result.category_scores if cs.category == "structural")
    presentation = next(cs for cs in result.category_scores if cs.category == "presentation")
    assert structural.status == "ok"  # structural's only core metric (gonial_angle) IS profile-based
    assert presentation.status == "insufficient_data"  # skin_homogeneity is front-only


def test_occluded_status_metric_still_contributes_but_with_reduced_confidence():
    high_trust = compute_facial_aesthetic_score(_all_at_70())
    occluded_metrics = _all_at_70_but_gonial_occluded()
    occluded_result = compute_facial_aesthetic_score(occluded_metrics)
    assert occluded_result.score_0_100 is not None  # OCCLUDED still contributes a value
    assert occluded_result.confidence < high_trust.confidence


def _all_at_70_but_gonial_occluded():
    from tests._scoring_fixtures import CORE_METRIC_IDS, make_result

    return [
        make_result(m, 70.0, confidence=Confidence.MEDIUM, status=MetricStatus.OCCLUDED) if m == "gonial_angle" else make_result(m, 70.0)
        for m in CORE_METRIC_IDS
    ]


def test_nan_score_never_propagates():
    """'metric score NaN -> never propagate NaN' -- a NaN-scored metric must
    be excluded (treated as unusable), never allowed to poison the
    aggregate via float NaN contagion (any arithmetic involving NaN yields
    NaN, which would otherwise silently NaN-out the whole category)."""
    metrics = [
        make_result("facial_symmetry", float("nan")),
        make_result("canthal_tilt", 70.0), make_result("nasolabial_angle", 70.0),
        make_result("e_line_upper_lip", 70.0), make_result("e_line_lower_lip", 70.0),
    ]
    result = compute_facial_aesthetic_score(metrics)
    harmony = next(cs for cs in result.category_scores if cs.category == "harmony")
    assert "facial_symmetry" in harmony.excluded_metric_ids
    assert harmony.score_0_100 is not None
    import math

    assert math.isfinite(harmony.score_0_100)
    assert result.score_0_100 is not None and math.isfinite(result.score_0_100)


def test_infinite_raw_value_score_never_propagates():
    """'infinite raw value -> invalid measurement' -- same treatment as NaN:
    excluded, not propagated."""
    metrics = [
        make_result("gonial_angle", float("inf"), raw_value=float("inf")),
    ]
    result = compute_facial_aesthetic_score(metrics)
    structural = next(cs for cs in result.category_scores if cs.category == "structural")
    assert structural.score_0_100 is None
    assert structural.status == "insufficient_data"


def test_out_of_range_score_is_clamped_not_rejected():
    """A synthetic out-of-range score (should never happen given
    band_score/linear_score already clip to [0,100], but defensively
    guarded at the aggregation layer too) must be CLAMPED into range, never
    allowed to silently produce an out-of-range category/facial score."""
    metrics = [make_result("skin_homogeneity", 150.0)]  # out of the valid 0-100 range
    result = compute_facial_aesthetic_score(metrics)
    presentation = next(cs for cs in result.category_scores if cs.category == "presentation")
    assert presentation.score_0_100 is not None
    assert 0.0 <= presentation.score_0_100 <= 100.0


def test_negative_score_is_clamped_not_rejected():
    metrics = [make_result("skin_homogeneity", -30.0)]
    result = compute_facial_aesthetic_score(metrics)
    presentation = next(cs for cs in result.category_scores if cs.category == "presentation")
    assert presentation.score_0_100 is not None
    assert 0.0 <= presentation.score_0_100 <= 100.0


def test_low_data_facial_score_never_claims_high_confidence():
    """'Не выдавай PSL 8.4 если реально измерено только 40%' -- the
    confidence number itself must reflect a sparse measurement, not just
    the status label."""
    metrics = [
        make_result("facial_symmetry", 85.0),
        not_applicable("canthal_tilt"), not_applicable("nasolabial_angle"),
        not_applicable("e_line_upper_lip"), not_applicable("e_line_lower_lip"),
        not_applicable("gonial_angle"), not_applicable("skin_homogeneity"),
    ]
    result = compute_facial_aesthetic_score(metrics)
    if result.score_0_100 is not None:
        assert result.confidence < 0.5
