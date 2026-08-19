"""Phase 27: cv_pipeline.sex_classification + config.psl_tiers_for_sex tests.

Explicit DoD coverage: male scoring, female scoring, uncertain/low-confidence
sex, and the hard requirement that a female-classified face never receives
the male "Chad"-style tier vocabulary (and vice versa)."""
import numpy as np
import pytest

from cv_pipeline.config import PSL_TIERS, PSL_TIERS_FEMALE, PSL_TIERS_NEUTRAL, psl_tiers_for_sex
from cv_pipeline.metric_types import Confidence
from cv_pipeline.sex_classification import classify_sex


def _points(jaw_w: float, cheek_w: float, face_h: float, view: str = "front"):
    class _Points:
        pass

    p = _Points()
    p.view = view
    p.jaw_left = np.array([-jaw_w / 2, 0.0])
    p.jaw_right = np.array([jaw_w / 2, 0.0])
    p.cheekbone_left = np.array([-cheek_w / 2, 0.0])
    p.cheekbone_right = np.array([cheek_w / 2, 0.0])
    p.brow_left = np.array([0.0, -face_h / 2])
    p.brow_right = np.array([0.0, -face_h / 2])
    p.chin_menton = np.array([0.0, face_h / 2])
    return p


# ---------------------------------------------------------------------------
# classify_sex
# ---------------------------------------------------------------------------

def test_classify_sex_requires_front_view():
    with pytest.raises(ValueError):
        classify_sex(_points(70, 100, 100, view="profile"))


def test_classify_sex_wide_jaw_and_face_leans_male():
    # jaw/cheek and cheek/height both well above the dataset-median centers
    # (0.677, 1.003) -- see sex_classification.py's docstring for those
    # constants' derivation.
    result = classify_sex(_points(jaw_w=90, cheek_w=100, face_h=90))
    assert result.sex == "male"
    assert result.jaw_cheekbone_ratio == pytest.approx(0.9)
    assert result.face_width_height_ratio == pytest.approx(100 / 90)


def test_classify_sex_narrow_jaw_and_face_leans_female():
    result = classify_sex(_points(jaw_w=55, cheek_w=100, face_h=130))
    assert result.sex == "female"
    assert result.jaw_cheekbone_ratio == pytest.approx(0.55)


def test_classify_sex_confidence_never_exceeds_medium():
    """Explicit product instruction: this is an unvalidated geometric
    heuristic, never a trained/validated classifier -- HIGH confidence would
    overclaim a capability that does not exist (see module docstring)."""
    for jaw_w, cheek_w, face_h in [(90, 100, 90), (55, 100, 130), (68, 100, 100), (100, 100, 60)]:
        result = classify_sex(_points(jaw_w, cheek_w, face_h))
        assert result.confidence in (Confidence.LOW, Confidence.MEDIUM)


def test_classify_sex_near_the_center_is_low_confidence():
    # jaw/cheek == 0.677, cheek/height == 1.003 -- exactly the dataset medians
    result = classify_sex(_points(jaw_w=67.7, cheek_w=100, face_h=100 / 1.003))
    assert result.confidence == Confidence.LOW


def test_classify_sex_degenerate_measurements_raise_not_silently_return_garbage():
    with pytest.raises(ValueError):
        classify_sex(_points(jaw_w=70, cheek_w=0, face_h=100))
    with pytest.raises(ValueError):
        classify_sex(_points(jaw_w=70, cheek_w=100, face_h=0))


# ---------------------------------------------------------------------------
# config.psl_tiers_for_sex -- the tier VOCABULARY selector
# ---------------------------------------------------------------------------

def test_male_high_confidence_gets_male_community_labels():
    tiers = psl_tiers_for_sex("male", Confidence.HIGH)
    assert tiers is PSL_TIERS
    labels = {t.community_label for t in tiers}
    assert "Chad" in labels
    assert "Stacy" not in labels


def test_female_high_confidence_gets_female_community_labels_never_chad():
    """The DoD's explicit hard requirement: 'female scoring не использует
    мужской Chad profile'."""
    tiers = psl_tiers_for_sex("female", Confidence.HIGH)
    assert tiers is PSL_TIERS_FEMALE
    labels = {t.community_label for t in tiers}
    assert "Chad" not in labels
    assert "Adam" not in labels
    assert "Stacy" in labels


def test_female_and_male_tiers_share_identical_numeric_boundaries():
    """Explicit product instruction: architecture first, NOT invented
    per-sex numeric thresholds this phase -- only the label vocabulary
    differs."""
    male_bounds = [t.min_score for t in PSL_TIERS]
    female_bounds = [t.min_score for t in PSL_TIERS_FEMALE]
    assert male_bounds == female_bounds
    male_labels = [t.label for t in PSL_TIERS]
    female_labels = [t.label for t in PSL_TIERS_FEMALE]
    assert male_labels == female_labels  # neutral label identical too -- only community_label differs


@pytest.mark.parametrize("sex", ["male", "female"])
def test_low_confidence_never_uses_a_gendered_community_label(sex):
    """Explicit product instruction: low confidence -> neutral/uncertain
    state, never a confident-sounding gendered label."""
    tiers = psl_tiers_for_sex(sex, Confidence.LOW)
    assert tiers is PSL_TIERS_NEUTRAL
    assert all(t.community_label == "" for t in tiers)


def test_unspecified_sex_always_neutral_regardless_of_confidence():
    tiers = psl_tiers_for_sex("unspecified", Confidence.HIGH)
    assert tiers is PSL_TIERS_NEUTRAL


def test_medium_confidence_is_enough_to_use_the_gendered_vocabulary():
    """MEDIUM (this heuristic's ceiling, see classify_sex) should still be
    usable -- only LOW is treated as 'too uncertain to act on'."""
    tiers = psl_tiers_for_sex("female", Confidence.MEDIUM)
    assert tiers is PSL_TIERS_FEMALE
