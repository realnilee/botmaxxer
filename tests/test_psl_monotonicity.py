"""Phase 4: monotonicity tests -- explicit product requirement: 'если metric
A улучшается, общий score не должен ухудшаться.' Uses synthetic low/average/
high/extreme fixtures, deliberately NOT tied to the one real test photo
(explicit requirement: 'Scoring Engine должен быть независим от одного
fixture')."""
import pytest

from cv_pipeline.scoring_engine import compute_facial_aesthetic_score, compute_psl_result
from tests._scoring_fixtures import (
    average_profile,
    extreme_high_profile,
    extreme_low_profile,
    high_profile,
    low_profile,
    make_result,
)


def test_low_average_high_extreme_are_strictly_ordered():
    low = compute_facial_aesthetic_score(low_profile()).score_0_100
    avg = compute_facial_aesthetic_score(average_profile()).score_0_100
    high = compute_facial_aesthetic_score(high_profile()).score_0_100
    ext_low = compute_facial_aesthetic_score(extreme_low_profile()).score_0_100
    ext_high = compute_facial_aesthetic_score(extreme_high_profile()).score_0_100
    assert ext_low <= low < avg < high <= ext_high


def test_psl_score_ordering_matches_facial_score_ordering():
    scores = {}
    for name, fixture in [("low", low_profile), ("avg", average_profile), ("high", high_profile)]:
        scores[name] = compute_psl_result(fixture(), analysis_engine_version="t", scoring_model_version="t").score_0_100
    assert scores["low"] < scores["avg"] < scores["high"]


@pytest.mark.parametrize("metric_id", ["facial_symmetry", "canthal_tilt", "gonial_angle", "nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip", "skin_homogeneity"])
def test_improving_a_single_metric_never_decreases_overall_score(metric_id):
    baseline = average_profile()
    improved = [
        make_result(m.metric_id, 95.0 if m.metric_id == metric_id else m.score_0_100, confidence=m.confidence)
        for m in baseline
    ]
    baseline_score = compute_facial_aesthetic_score(baseline).score_0_100
    improved_score = compute_facial_aesthetic_score(improved).score_0_100
    assert improved_score >= baseline_score - 1e-6


@pytest.mark.parametrize("metric_id", ["facial_symmetry", "canthal_tilt", "gonial_angle", "nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip", "skin_homogeneity"])
def test_worsening_a_single_metric_never_increases_overall_score(metric_id):
    baseline = average_profile()
    worsened = [
        make_result(m.metric_id, 5.0 if m.metric_id == metric_id else m.score_0_100, confidence=m.confidence)
        for m in baseline
    ]
    baseline_score = compute_facial_aesthetic_score(baseline).score_0_100
    worsened_score = compute_facial_aesthetic_score(worsened).score_0_100
    assert worsened_score <= baseline_score + 1e-6


def test_monotonicity_holds_across_full_score_sweep_for_skin_homogeneity():
    """A finer-grained sweep (not just 3 points) for one representative
    metric, to catch any non-monotonic step introduced by the dependency-
    group capping or the presentation compensation clamp."""
    scores = []
    for value in range(0, 101, 10):
        metrics = [make_result(m.metric_id, m.score_0_100) for m in average_profile() if m.metric_id != "skin_homogeneity"]
        metrics.append(make_result("skin_homogeneity", float(value)))
        scores.append(compute_facial_aesthetic_score(metrics).score_0_100)
    assert scores == sorted(scores)


def test_monotonicity_holds_for_gonial_angle_sweep():
    scores = []
    for value in range(0, 101, 10):
        metrics = [make_result(m.metric_id, m.score_0_100) for m in average_profile() if m.metric_id != "gonial_angle"]
        metrics.append(make_result("gonial_angle", float(value)))
        scores.append(compute_facial_aesthetic_score(metrics).score_0_100)
    assert scores == sorted(scores)
