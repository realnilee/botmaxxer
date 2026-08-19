"""Phase 13: unit tests for telegram_bot.comparison -- pure domain logic
over two already-computed AnalysisResult objects, no I/O, no persistence,
no CV. See docs/06_face_engine_redesign.md sec.25.
"""
from __future__ import annotations

from typing import Optional

from cv_pipeline.presentation_types import AnalysisResult
from cv_pipeline.scoring_types import FacialAestheticScore, PSLResult
from telegram_bot.comparison import (
    STATUS_IMPROVED,
    STATUS_UNAVAILABLE,
    STATUS_UNCHANGED,
    STATUS_WORSENED,
    compare_analysis_results,
)
from tests._presentation_fixtures import empty_result, make_metric


def _psl(score: Optional[float], tier: Optional[str]) -> Optional[PSLResult]:
    if score is None and tier is None:
        return None
    facial_aesthetic = FacialAestheticScore(
        score_0_100=score, confidence=0.8, status="ok", category_scores=(), presentation_compensation_applied=0.0,
    )
    return PSLResult(
        score_0_100=score, tier_label=tier, community_tier_label=tier, confidence=0.8,
        facial_aesthetic_score=facial_aesthetic, analysis_engine_version="t", scoring_model_version="t",
    )


def _result(*, metrics=(), score: Optional[float] = None, tier: Optional[str] = None) -> AnalysisResult:
    return empty_result(metrics=tuple(metrics), psl=_psl(score, tier))


# ---------------------------------------------------------------------------
# Score delta / PSL change
# ---------------------------------------------------------------------------

def test_score_delta_is_new_minus_old():
    older = _result(score=68.9, tier="high")
    newer = _result(score=71.4, tier="high")
    comparison = compare_analysis_results(1, older, 2, newer)
    assert comparison.old_score == 68.9
    assert comparison.new_score == 71.4
    assert round(comparison.score_delta, 1) == 2.5


def test_psl_tier_change_is_reported_as_is():
    older = _result(score=60.0, tier="medium")
    newer = _result(score=75.0, tier="high")
    comparison = compare_analysis_results(1, older, 2, newer)
    assert comparison.old_psl_tier == "medium"
    assert comparison.new_psl_tier == "high"


def test_score_delta_none_when_either_side_has_no_psl():
    older = _result(score=None, tier=None)
    newer = _result(score=71.4, tier="high")
    comparison = compare_analysis_results(1, older, 2, newer)
    assert comparison.old_score is None
    assert comparison.score_delta is None


# ---------------------------------------------------------------------------
# Identical results
# ---------------------------------------------------------------------------

def test_identical_results_are_all_unchanged_with_zero_delta():
    metrics = (
        make_metric(metric_id="canthal_tilt", raw_value=7.4, normalized_score=81.0),
        make_metric(metric_id="jaw_angle", raw_value=121.2, normalized_score=60.0),
    )
    result = _result(metrics=metrics, score=70.0, tier="high")
    comparison = compare_analysis_results(1, result, 2, result)

    assert comparison.score_delta == 0.0
    assert comparison.old_psl_tier == comparison.new_psl_tier == "high"
    assert comparison.improved_count == 0
    assert comparison.worsened_count == 0
    assert comparison.unchanged_count == 2
    for change in comparison.metric_changes:
        assert change.status == STATUS_UNCHANGED
        assert change.raw_delta == 0.0


# ---------------------------------------------------------------------------
# Direction: normalized_score (NOT raw_value) decides improved/worsened
# ---------------------------------------------------------------------------

def test_positive_normalized_delta_is_improved_even_if_raw_value_decreased():
    """canthal_tilt has 'lower raw value is better' scoring in cv_pipeline --
    this test picks a metric where raw_value goes DOWN but normalized_score
    goes UP, and asserts the classification follows normalized_score, not
    the naive 'delta > 0' rule Phase 13 explicitly forbids."""
    old_m = make_metric(metric_id="m", raw_value=10.0, normalized_score=40.0)
    new_m = make_metric(metric_id="m", raw_value=6.0, normalized_score=85.0)
    older = _result(metrics=(old_m,))
    newer = _result(metrics=(new_m,))
    comparison = compare_analysis_results(1, older, 2, newer)

    assert comparison.metric_changes[0].status == STATUS_IMPROVED
    assert comparison.metric_changes[0].raw_delta == -4.0  # raw went down
    assert comparison.improved_count == 1


def test_negative_normalized_delta_is_worsened_even_if_raw_value_increased():
    old_m = make_metric(metric_id="m", raw_value=6.0, normalized_score=85.0)
    new_m = make_metric(metric_id="m", raw_value=10.0, normalized_score=40.0)
    older = _result(metrics=(old_m,))
    newer = _result(metrics=(new_m,))
    comparison = compare_analysis_results(1, older, 2, newer)

    assert comparison.metric_changes[0].status == STATUS_WORSENED
    assert comparison.metric_changes[0].raw_delta == 4.0  # raw went up
    assert comparison.worsened_count == 1


def test_tiny_normalized_delta_rounds_to_unchanged():
    old_m = make_metric(metric_id="m", raw_value=1.0, normalized_score=50.04)
    new_m = make_metric(metric_id="m", raw_value=1.0, normalized_score=50.05)
    comparison = compare_analysis_results(1, _result(metrics=(old_m,)), 2, _result(metrics=(new_m,)))
    assert comparison.metric_changes[0].status == STATUS_UNCHANGED


# ---------------------------------------------------------------------------
# Missing / one-sided / malformed metrics -- must not crash
# ---------------------------------------------------------------------------

def test_metric_only_in_old_is_unavailable_not_a_crash():
    old_m = make_metric(metric_id="only_old", raw_value=5.0, normalized_score=60.0)
    comparison = compare_analysis_results(1, _result(metrics=(old_m,)), 2, _result(metrics=()))
    assert len(comparison.metric_changes) == 1
    change = comparison.metric_changes[0]
    assert change.metric_id == "only_old"
    assert change.status == STATUS_UNAVAILABLE
    assert change.old_raw_value == 5.0
    assert change.new_raw_value is None
    assert change.raw_delta is None


def test_metric_only_in_new_is_unavailable_not_a_crash():
    new_m = make_metric(metric_id="only_new", raw_value=5.0, normalized_score=60.0)
    comparison = compare_analysis_results(1, _result(metrics=()), 2, _result(metrics=(new_m,)))
    assert len(comparison.metric_changes) == 1
    change = comparison.metric_changes[0]
    assert change.metric_id == "only_new"
    assert change.status == STATUS_UNAVAILABLE
    assert change.old_raw_value is None
    assert change.new_raw_value == 5.0


def test_metric_present_both_sides_but_not_scored_is_unavailable():
    """normalized_score is None for informational/experimental metrics --
    direction cannot be determined, must not be silently treated as
    'unchanged' or invent an improvement."""
    old_m = make_metric(metric_id="informational", raw_value=1.5, normalized_score=None)
    new_m = make_metric(metric_id="informational", raw_value=1.8, normalized_score=None)
    comparison = compare_analysis_results(1, _result(metrics=(old_m,)), 2, _result(metrics=(new_m,)))
    change = comparison.metric_changes[0]
    assert change.status == STATUS_UNAVAILABLE
    assert change.raw_delta == 0.30000000000000004 or round(change.raw_delta, 2) == 0.3  # still shown, just not classified


def test_missing_raw_value_does_not_crash_delta_computation():
    old_m = make_metric(metric_id="m", raw_value=None, normalized_score=50.0)
    new_m = make_metric(metric_id="m", raw_value=7.0, normalized_score=80.0)
    comparison = compare_analysis_results(1, _result(metrics=(old_m,)), 2, _result(metrics=(new_m,)))
    change = comparison.metric_changes[0]
    assert change.raw_delta is None  # can't diff None against a number
    assert change.status == STATUS_IMPROVED  # normalized_score comparison is still possible


def test_empty_metrics_on_both_sides_yields_no_metric_changes():
    comparison = compare_analysis_results(1, _result(metrics=()), 2, _result(metrics=()))
    assert comparison.metric_changes == ()
    assert comparison.improved_count == comparison.unchanged_count == comparison.worsened_count == comparison.unavailable_count == 0


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_output_is_deterministic_across_repeated_calls():
    metrics_a = (
        make_metric(metric_id="zzz_metric", raw_value=1.0, normalized_score=50.0),
        make_metric(metric_id="aaa_metric", raw_value=2.0, normalized_score=60.0),
    )
    metrics_b = (
        make_metric(metric_id="zzz_metric", raw_value=1.5, normalized_score=55.0),
        make_metric(metric_id="aaa_metric", raw_value=2.5, normalized_score=65.0),
    )
    older, newer = _result(metrics=metrics_a, score=50.0, tier="medium"), _result(metrics=metrics_b, score=60.0, tier="high")

    first = compare_analysis_results(1, older, 2, newer)
    second = compare_analysis_results(1, older, 2, newer)
    assert first == second


def test_metric_changes_are_sorted_by_metric_id_regardless_of_input_order():
    metrics_older = (
        make_metric(metric_id="zzz", raw_value=1.0, normalized_score=50.0),
        make_metric(metric_id="aaa", raw_value=1.0, normalized_score=50.0),
        make_metric(metric_id="mmm", raw_value=1.0, normalized_score=50.0),
    )
    metrics_newer = (
        make_metric(metric_id="mmm", raw_value=1.0, normalized_score=50.0),
        make_metric(metric_id="zzz", raw_value=1.0, normalized_score=50.0),
        make_metric(metric_id="aaa", raw_value=1.0, normalized_score=50.0),
    )
    comparison = compare_analysis_results(1, _result(metrics=metrics_older), 2, _result(metrics=metrics_newer))
    assert [c.metric_id for c in comparison.metric_changes] == ["aaa", "mmm", "zzz"]
