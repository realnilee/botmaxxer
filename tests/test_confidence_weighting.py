"""Phase 4: confidence propagation through the aggregation pipeline. Core
principle under test: a LOW confidence metric must never carry the same
weight as a HIGH confidence one, and the aggregate confidence value itself
must faithfully reflect that -- confidence and score are tracked
separately, never silently folded into one number by multiplying score by
confidence (explicit product instruction)."""
import pytest

from cv_pipeline.config import CONFIDENCE_WEIGHT
from cv_pipeline.metric_types import Confidence
from cv_pipeline.scoring_engine import compute_category_score, compute_facial_aesthetic_score
from tests._scoring_fixtures import all_core_at, all_low_confidence, average_profile, make_result, mixed_confidence


def test_confidence_weight_ordering_is_monotonic():
    assert CONFIDENCE_WEIGHT[Confidence.LOW] < CONFIDENCE_WEIGHT[Confidence.MEDIUM] < CONFIDENCE_WEIGHT[Confidence.HIGH]


def test_high_confidence_category_reports_higher_confidence_than_low():
    high = compute_category_score("presentation", [make_result("skin_homogeneity", 60.0, confidence=Confidence.HIGH)])
    low = compute_category_score("presentation", [make_result("skin_homogeneity", 60.0, confidence=Confidence.LOW)])
    assert high.confidence > low.confidence
    # same score, different trust -- score itself must not be altered by confidence
    assert high.score_0_100 == pytest.approx(low.score_0_100)


def test_low_confidence_metric_pulled_less_toward_its_own_score_in_a_group():
    """Within a dependency group, a LOW confidence member should influence
    the blended value less than a HIGH confidence member with the same
    evidence tier -- see e_line_upper/lower, both 'weak' tier."""
    strong_partner = [
        make_result("nasolabial_angle", 50.0, confidence=Confidence.HIGH),
        make_result("e_line_upper_lip", 90.0, confidence=Confidence.HIGH),
        make_result("e_line_lower_lip", 10.0, confidence=Confidence.LOW),  # same tier as e_line_upper, but LOW confidence
    ]
    result = compute_category_score("harmony", strong_partner)
    group = next(g for g in result.dependency_groups if len(g.metric_ids) > 1)
    # the LOW-confidence e_line_lower_lip (score 10) should pull the blend
    # LESS than the HIGH-confidence e_line_upper_lip (score 90) would if
    # both were equally trusted -- blended value should sit above the
    # simple unweighted average of 90 and 10 (i.e. above 50, biased toward
    # nasolabial=50 and e_line_upper=90, away from the low-trust 10).
    assert group.blended_value > 50.0


def test_facial_aesthetic_score_confidence_reflects_mixed_inputs():
    result = compute_facial_aesthetic_score(mixed_confidence())
    assert 0.0 < result.confidence < 1.0


def test_all_high_confidence_yields_higher_overall_confidence_than_all_low():
    high_result = compute_facial_aesthetic_score(all_core_at(60.0, confidence=Confidence.HIGH))
    low_result = compute_facial_aesthetic_score(all_low_confidence(60.0))
    assert high_result.confidence > low_result.confidence


def test_score_and_confidence_are_never_conflated():
    """A LOW-confidence perfect score must still read as score=100, NOT as
    some discounted 'effective' score like 25 -- confidence is reported
    SEPARATELY, exactly the explicit product requirement ('НЕ делай простое:
    score x confidence')."""
    result = compute_category_score("presentation", [make_result("skin_homogeneity", 100.0, confidence=Confidence.LOW)])
    assert result.score_0_100 == pytest.approx(100.0)
    assert result.confidence < 1.0
