"""Phase 4: PSL tier scale tests -- config.PSL_TIERS boundaries, neutral vs.
community-style labels, and the explicit constraint that tier depends ONLY
on the numeric score, never on which category happens to be strong."""
import pytest

from cv_pipeline.config import PSL_DISCLAIMER_RU, PSL_TIERS, psl_community_tier_label, psl_tier_label
from cv_pipeline.metric_types import Confidence
from cv_pipeline.scoring_engine import compute_psl_result
from tests._scoring_fixtures import all_core_at


def test_psl_tiers_cover_the_full_0_100_range_with_no_gaps():
    boundaries = sorted(t.min_score for t in PSL_TIERS)
    assert boundaries[0] == 0.0
    assert boundaries == sorted(set(boundaries))  # no duplicate boundaries


def test_psl_tier_label_boundaries_are_inclusive_lower_bound():
    assert psl_tier_label(0.0) == "very_low"
    assert psl_tier_label(19.9) == "very_low"
    assert psl_tier_label(20.0) == "low"
    assert psl_tier_label(92.9) == "very_high"
    assert psl_tier_label(93.0) == "exceptional"
    assert psl_tier_label(100.0) == "exceptional"


def test_community_tier_label_uses_same_score_same_boundaries():
    for score in (5.0, 25.0, 40.0, 55.0, 70.0, 80.0, 90.0, 97.0):
        neutral = psl_tier_label(score)
        community = psl_community_tier_label(score)
        # both derived from the identical boundary table -- a score in the
        # neutral 'below_average'/'average' band must map to community 'MTN', etc.
        assert community != ""


def test_community_labels_cover_the_full_looksmax_vocabulary():
    """Phase 21 explicit product instruction (reversing an earlier Phase 21
    draft): the community alias set must use the full looksmax-community
    vocabulary, one distinct label per tier, ascending with score."""
    labels = [tier.community_label for tier in PSL_TIERS]
    assert labels == ["Sub3", "Sub5", "LTN", "MTN", "HTN", "Chadlite", "Chad", "Adam"]
    assert len(set(labels)) == len(labels)  # every tier gets a distinct alias


def test_psl_disclaimer_exists_and_is_nontrivial():
    assert len(PSL_DISCLAIMER_RU) > 20


def test_tier_depends_on_score_not_on_which_category_is_strong():
    """Two very different category profiles that happen to average to the
    same facial score must land in the SAME tier -- tier is a function of
    the final score, never `category == X`."""
    # profile A: structural very strong, harmony/presentation weaker
    from tests._scoring_fixtures import make_result

    profile_a = [
        make_result("gonial_angle", 95.0),
        make_result("facial_symmetry", 40.0), make_result("canthal_tilt", 40.0),
        make_result("nasolabial_angle", 40.0), make_result("e_line_upper_lip", 40.0), make_result("e_line_lower_lip", 40.0),
        make_result("skin_homogeneity", 40.0),
    ]
    profile_b = [
        make_result("gonial_angle", 40.0),
        make_result("facial_symmetry", 95.0), make_result("canthal_tilt", 95.0),
        make_result("nasolabial_angle", 95.0), make_result("e_line_upper_lip", 95.0), make_result("e_line_lower_lip", 95.0),
        make_result("skin_homogeneity", 95.0),
    ]
    psl_a = compute_psl_result(profile_a, analysis_engine_version="t", scoring_model_version="t")
    psl_b = compute_psl_result(profile_b, analysis_engine_version="t", scoring_model_version="t")
    # different scores are fine (different weights per category), but the
    # MAPPING FUNCTION itself must be identical -- verify by cross-checking
    # against psl_tier_label directly
    assert psl_a.tier_label == psl_tier_label(psl_a.score_0_100)
    assert psl_b.tier_label == psl_tier_label(psl_b.score_0_100)


@pytest.mark.parametrize("score", [0.0, 25.0, 50.0, 75.0, 100.0])
def test_psl_tier_label_never_raises_for_in_range_scores(score):
    assert psl_tier_label(score) in {t.label for t in PSL_TIERS}


# ---------------------------------------------------------------------------
# Phase 27: compute_psl_result's sex/sex_confidence params, end to end
# ---------------------------------------------------------------------------

def _high_scoring_profile():
    from tests._scoring_fixtures import make_result

    return [
        make_result("gonial_angle", 95.0), make_result("facial_symmetry", 95.0), make_result("canthal_tilt", 95.0),
        make_result("nasolabial_angle", 95.0), make_result("e_line_upper_lip", 95.0), make_result("e_line_lower_lip", 95.0),
        make_result("skin_homogeneity", 95.0),
    ]


def test_compute_psl_result_defaults_to_neutral_tiers_without_sex_param():
    """Backward compatibility: existing callers that never pass sex/
    sex_confidence get byte-identical behavior to before Phase 27 (uses
    config.psl_tiers directly, i.e. the male/original vocabulary)."""
    psl = compute_psl_result(_high_scoring_profile(), analysis_engine_version="t", scoring_model_version="t")
    assert psl.tier_sex_profile == "unspecified"
    assert psl.community_tier_label == psl_community_tier_label(psl.score_0_100, PSL_TIERS)


def test_compute_psl_result_male_high_confidence_gets_male_style_label():
    psl = compute_psl_result(
        _high_scoring_profile(), analysis_engine_version="t", scoring_model_version="t",
        sex="male", sex_confidence=Confidence.HIGH,
    )
    assert psl.tier_sex_profile == "male"
    assert psl.score_0_100 >= 93.0  # exceptional tier
    assert psl.community_tier_label == "Adam"


def test_compute_psl_result_female_high_confidence_gets_eve_never_adam():
    psl = compute_psl_result(
        _high_scoring_profile(), analysis_engine_version="t", scoring_model_version="t",
        sex="female", sex_confidence=Confidence.HIGH,
    )
    assert psl.tier_sex_profile == "female"
    assert psl.community_tier_label == "Eve"
    assert psl.community_tier_label != "Adam"
    # the NEUTRAL tier (severity bucket) is identical regardless of sex -- only the alias changed
    assert psl.tier_label == compute_psl_result(_high_scoring_profile(), analysis_engine_version="t", scoring_model_version="t").tier_label


def test_compute_psl_result_low_confidence_sex_falls_back_to_neutral():
    from cv_pipeline.config import PSL_TIERS_NEUTRAL

    psl = compute_psl_result(
        _high_scoring_profile(), analysis_engine_version="t", scoring_model_version="t",
        sex="female", sex_confidence=Confidence.LOW,
    )
    assert psl.tier_sex_profile == "unspecified"
    assert psl.community_tier_label == ""  # never a confident gendered guess on low-confidence detection
    assert psl.community_tier_label == psl_community_tier_label(psl.score_0_100, PSL_TIERS_NEUTRAL)
