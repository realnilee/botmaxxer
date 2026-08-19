"""Phase 4 anti-double-counting tests -- explicit product requirement:

  A: all 7 CORE metrics independent
  B: E-line upper/lower equally good
  C: E-line upper/lower equally bad
  D: one E-line good, one bad

Core assertion running through all of these: the E-line upper/lower +
nasolabial_angle correlated group (they share nose_tip/chin_pogonion/
lip_top, see metric_registry.metric_correlation_pairs) must never be able
to out-weigh what a single independent metric of comparable evidence would
contribute -- confirmed by comparing the group's `effective_weight` against
`raw_weight_sum` (the naive, uncapped sum) and against canthal_tilt's own
weight (an independent 'moderate' tier metric in the same Harmony category).
"""
import pytest

from cv_pipeline.config import CONFIDENCE_WEIGHT, EVIDENCE_WEIGHTS
from cv_pipeline.metric_types import Confidence
from cv_pipeline.scoring_engine import compute_category_score
from tests._scoring_fixtures import make_result

# nasolabial_angle is 'moderate' tier, e_line_upper/lower are 'weak' tier --
# canthal_tilt ('moderate') is the natural same-category yardstick.
_CANTHAL_WEIGHT_HIGH = EVIDENCE_WEIGHTS["moderate"] * CONFIDENCE_WEIGHT[Confidence.HIGH]


def _harmony_metrics(nasolabial=70.0, e_upper=70.0, e_lower=70.0, canthal=70.0, symmetry=70.0,
                      nasolabial_conf=Confidence.HIGH, e_upper_conf=Confidence.HIGH, e_lower_conf=Confidence.HIGH):
    return [
        make_result("facial_symmetry", symmetry),
        make_result("canthal_tilt", canthal),
        make_result("nasolabial_angle", nasolabial, confidence=nasolabial_conf),
        make_result("e_line_upper_lip", e_upper, confidence=e_upper_conf),
        make_result("e_line_lower_lip", e_lower, confidence=e_lower_conf),
    ]


def _correlated_group(category_score):
    return next(g for g in category_score.dependency_groups if len(g.metric_ids) > 1)


# ---------------------------------------------------------------------------
# A: all 7 CORE metrics independent (no correlated group spans categories;
# within Harmony, canthal_tilt and facial_symmetry are their own groups)
# ---------------------------------------------------------------------------

def test_a_independent_metrics_form_singleton_groups():
    result = compute_category_score("harmony", _harmony_metrics())
    singleton_ids = {g.metric_ids[0] for g in result.dependency_groups if len(g.metric_ids) == 1}
    assert singleton_ids == {"facial_symmetry", "canthal_tilt"}


def test_a_singleton_group_effective_weight_equals_raw_weight():
    result = compute_category_score("harmony", _harmony_metrics())
    canthal_group = next(g for g in result.dependency_groups if g.metric_ids == ("canthal_tilt",))
    assert canthal_group.effective_weight == pytest.approx(canthal_group.raw_weight_sum)
    assert canthal_group.effective_weight == pytest.approx(_CANTHAL_WEIGHT_HIGH)


# ---------------------------------------------------------------------------
# B: E-line upper/lower equally good
# ---------------------------------------------------------------------------

def test_b_correlated_group_capped_below_naive_sum():
    result = compute_category_score("harmony", _harmony_metrics(nasolabial=70.0, e_upper=85.0, e_lower=85.0))
    group = _correlated_group(result)
    assert set(group.metric_ids) == {"nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip"}
    assert group.effective_weight < group.raw_weight_sum
    # never more than the group's single best-evidenced member alone would contribute
    assert group.effective_weight <= EVIDENCE_WEIGHTS["moderate"] * CONFIDENCE_WEIGHT[Confidence.HIGH] + 1e-9


def test_b_group_does_not_dominate_category_versus_two_independent_metrics():
    """The 3-member correlated group must not out-weigh the 2 independent
    singleton metrics (symmetry + canthal_tilt) combined, even though 3 > 2
    in raw metric count -- this is the concrete 'two E-line metrics cannot
    together dominate the category' check."""
    result = compute_category_score("harmony", _harmony_metrics())
    group_weight = _correlated_group(result).effective_weight
    singleton_weight_sum = sum(g.effective_weight for g in result.dependency_groups if len(g.metric_ids) == 1)
    assert group_weight < singleton_weight_sum


# ---------------------------------------------------------------------------
# C: E-line upper/lower equally bad
# ---------------------------------------------------------------------------

def test_c_correlated_group_bad_scores_still_capped_and_reflected_in_value():
    result = compute_category_score("harmony", _harmony_metrics(nasolabial=20.0, e_upper=15.0, e_lower=15.0))
    group = _correlated_group(result)
    assert group.blended_value < 25.0  # reflects the genuinely poor readings
    assert group.effective_weight < group.raw_weight_sum  # still capped, same as the good case


def test_c_bad_correlated_group_pulls_category_score_down():
    good = compute_category_score("harmony", _harmony_metrics(nasolabial=85.0, e_upper=85.0, e_lower=85.0))
    bad = compute_category_score("harmony", _harmony_metrics(nasolabial=15.0, e_upper=15.0, e_lower=15.0))
    assert bad.score_0_100 < good.score_0_100


# ---------------------------------------------------------------------------
# D: one E-line good, one bad
# ---------------------------------------------------------------------------

def test_d_mixed_group_blended_value_between_extremes():
    result = compute_category_score("harmony", _harmony_metrics(nasolabial=70.0, e_upper=95.0, e_lower=10.0))
    group = _correlated_group(result)
    assert 10.0 < group.blended_value < 95.0


def test_d_group_still_capped_regardless_of_internal_spread():
    result = compute_category_score("harmony", _harmony_metrics(nasolabial=70.0, e_upper=95.0, e_lower=10.0))
    group = _correlated_group(result)
    assert group.effective_weight < group.raw_weight_sum


def test_d_low_confidence_bad_member_does_not_fully_drag_down_high_confidence_good_member():
    """One E-line HIGH-confidence + good, the other LOW-confidence + bad --
    the group's blended value should lean toward the trustworthy reading,
    not split 50/50 with an unreliable one."""
    result = compute_category_score(
        "harmony",
        _harmony_metrics(nasolabial=70.0, e_upper=90.0, e_lower=10.0, e_upper_conf=Confidence.HIGH, e_lower_conf=Confidence.LOW),
    )
    group = _correlated_group(result)
    unweighted_midpoint = (90.0 + 10.0 + 70.0) / 3
    assert group.blended_value > unweighted_midpoint


# ---------------------------------------------------------------------------
# cross-cutting: group weight never exceeds an independent metric's own ceiling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "e_upper,e_lower,nasolabial",
    [(85.0, 85.0, 70.0), (15.0, 15.0, 20.0), (95.0, 10.0, 70.0), (50.0, 50.0, 50.0)],
)
def test_group_weight_never_exceeds_best_member_weight(e_upper, e_lower, nasolabial):
    result = compute_category_score("harmony", _harmony_metrics(nasolabial=nasolabial, e_upper=e_upper, e_lower=e_lower))
    group = _correlated_group(result)
    best_member_weight = max(
        EVIDENCE_WEIGHTS["moderate"] * CONFIDENCE_WEIGHT[Confidence.HIGH],  # nasolabial_angle
        EVIDENCE_WEIGHTS["weak"] * CONFIDENCE_WEIGHT[Confidence.HIGH],  # e_line_*
    )
    assert group.effective_weight <= best_member_weight + 1e-9
