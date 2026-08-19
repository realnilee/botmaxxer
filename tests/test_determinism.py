"""Phase 4: determinism tests -- 'один AnalysisResult -> всегда одинаковый
scoring result.' No randomness anywhere in the aggregation path (dict
iteration order is insertion-order-stable in Python 3.7+, but connected-
components/group ordering is independently verified deterministic here)."""
from cv_pipeline.interpretation import build_findings
from cv_pipeline.scoring_engine import compute_facial_aesthetic_score, compute_potential_score, compute_psl_result
from tests._scoring_fixtures import average_profile, mixed_confidence


def test_facial_aesthetic_score_is_deterministic():
    metrics = average_profile()
    first = compute_facial_aesthetic_score(metrics)
    second = compute_facial_aesthetic_score(metrics)
    assert first.score_0_100 == second.score_0_100
    assert first.confidence == second.confidence
    assert first.status == second.status


def test_facial_aesthetic_score_deterministic_across_many_repeats():
    metrics = mixed_confidence()
    results = [compute_facial_aesthetic_score(metrics).score_0_100 for _ in range(20)]
    assert len(set(results)) == 1


def test_category_score_dependency_group_ordering_is_deterministic():
    metrics = average_profile()
    first = compute_facial_aesthetic_score(metrics)
    second = compute_facial_aesthetic_score(metrics)
    for cs1, cs2 in zip(first.category_scores, second.category_scores):
        assert [g.metric_ids for g in cs1.dependency_groups] == [g.metric_ids for g in cs2.dependency_groups]


def test_psl_result_is_deterministic():
    metrics = average_profile()
    first = compute_psl_result(metrics, analysis_engine_version="t", scoring_model_version="t")
    second = compute_psl_result(metrics, analysis_engine_version="t", scoring_model_version="t")
    assert first == second


def test_potential_score_is_deterministic():
    metrics = average_profile()
    first = compute_potential_score(metrics)
    second = compute_potential_score(metrics)
    assert first == second


def test_findings_are_deterministic_across_repeats():
    metrics = average_profile()
    results = [tuple(f.title_key for f in build_findings(metrics)) for _ in range(10)]
    assert len(set(results)) == 1


def test_input_order_does_not_affect_facial_score():
    """Shuffling the input MetricResult list must not change the result --
    the aggregation groups/sums by metric_id, not by position."""
    metrics = average_profile()
    reversed_metrics = list(reversed(metrics))
    original = compute_facial_aesthetic_score(metrics)
    shuffled = compute_facial_aesthetic_score(reversed_metrics)
    assert original.score_0_100 == shuffled.score_0_100
    assert original.confidence == shuffled.confidence
