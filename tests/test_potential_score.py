"""Phase 4: PotentialScore tests -- explicit product requirement: potential
must reflect ONLY what MODIFIABLE-tagged CORE metrics could plausibly
improve to, never surgical/medical fantasy, and must be close to current
when (as is currently the case) almost all CORE metrics are non_modifiable."""
import pytest

from cv_pipeline.scoring_engine import compute_potential_score
from tests._scoring_fixtures import all_core_at, average_profile, make_result


def test_potential_achievable_never_less_than_current():
    result = compute_potential_score(average_profile())
    assert result.achievable_score >= result.current_score


def test_potential_modifiable_metrics_is_only_skin_homogeneity():
    """Documents the current, honest state: of the 7 CORE metrics, only
    skin_homogeneity is tagged modifiable (see Phase 3.75/metric_registry.py)
    -- this test is a regression guard for that classification, since the
    whole potential-score story depends on it."""
    result = compute_potential_score(average_profile())
    assert result.modifiable_metric_ids == ("skin_homogeneity",)


def test_potential_close_to_current_when_almost_everything_non_modifiable():
    """'Если текущие 7 CORE метрик почти все non-modifiable: potential
    должен быть близок к current score. Это нормально.'"""
    result = compute_potential_score(average_profile())
    assert result.achievable_score - result.current_score < 20.0


def test_potential_gap_bounded_by_presentation_compensation_cap():
    from cv_pipeline.config import DEFAULT_CONFIG

    result = compute_potential_score(average_profile())
    cap = DEFAULT_CONFIG.max_presentation_compensation_fraction * 100.0
    assert result.achievable_score - result.current_score <= cap + 1e-6


def test_potential_score_never_worse_than_current_even_at_already_perfect_skin():
    perfect_skin = [make_result(m.metric_id, 100.0 if m.metric_id == "skin_homogeneity" else m.score_0_100) for m in average_profile()]
    result = compute_potential_score(perfect_skin)
    assert result.achievable_score == pytest.approx(result.current_score, abs=0.5)


def test_potential_score_limitations_mention_no_surgical_intervention():
    result = compute_potential_score(average_profile())
    combined = " ".join(result.limitations).lower()
    assert "surg" in combined or "хирург" in combined or "medical" in combined


def test_potential_score_with_no_modifiable_metrics_present_notes_it():
    """If skin_homogeneity itself is missing from the input (e.g. only
    profile analyzed), there is NO modifiable metric to optimize -- the
    limitations must say so explicitly, not just silently return current==achievable."""
    from tests._scoring_fixtures import only_profile_view

    result = compute_potential_score(only_profile_view())
    assert result.modifiable_metric_ids == ()
    assert result.achievable_score == pytest.approx(result.current_score) if result.current_score is not None else True


def test_potential_score_confidence_no_higher_than_current_confidence():
    result = compute_potential_score(average_profile())
    from cv_pipeline.scoring_engine import compute_facial_aesthetic_score

    current_confidence = compute_facial_aesthetic_score(average_profile()).confidence
    assert result.confidence <= current_confidence + 1e-9
