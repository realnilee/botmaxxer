import pytest

from cv_pipeline.scoring import (
    EVIDENCE_WEIGHTS,
    CompositeScore,
    SubScore,
    compute_composite_score,
    score_craniovertebral_angle,
    score_eye_spacing,
    score_facial_thirds,
    score_fwhr,
    score_golden_ratio_face,
    score_gonial_angle,
    score_jaw_to_face_width,
    score_lip_ratio,
    score_midface_ratio,
    score_nasolabial_angle,
    score_nose_mouth_ratio,
    score_skin_homogeneity,
    score_symmetry,
    score_tilt_symmetry,
    verdict_text_ru,
)


def test_skin_homogeneity_endpoints():
    assert score_skin_homogeneity(15.0) == pytest.approx(100.0)
    assert score_skin_homogeneity(60.0) == pytest.approx(0.0)
    assert score_skin_homogeneity(37.5) == pytest.approx(50.0)


def test_skin_homogeneity_clips_beyond_range():
    assert score_skin_homogeneity(5.0) == pytest.approx(100.0)
    assert score_skin_homogeneity(100.0) == pytest.approx(0.0)


def test_symmetry_endpoints():
    assert score_symmetry(0.0) == pytest.approx(100.0)
    assert score_symmetry(0.15) == pytest.approx(0.0)


def test_gonial_angle_band_and_falloff():
    assert score_gonial_angle(130.0) == pytest.approx(100.0)  # dead center
    assert score_gonial_angle(127.0) == pytest.approx(100.0)  # inside +/-5 band
    assert score_gonial_angle(100.0) == pytest.approx(0.0)  # 25 deg past the band edge (125)


def test_nasolabial_angle_band_and_falloff():
    assert score_nasolabial_angle(105.0) == pytest.approx(100.0)
    assert score_nasolabial_angle(70.0) == pytest.approx(0.0)  # 20 deg below the 90 edge


def test_tilt_symmetry_zero_is_perfect():
    assert score_tilt_symmetry(0.0) == pytest.approx(100.0)
    assert score_tilt_symmetry(16.0, falloff=15.0) == pytest.approx(0.0)


def test_craniovertebral_angle_endpoints():
    assert score_craniovertebral_angle(75.0) == pytest.approx(100.0)
    assert score_craniovertebral_angle(45.0) == pytest.approx(0.0)
    assert score_craniovertebral_angle(60.0) == pytest.approx(50.0)


def test_composite_score_weighted_average():
    scores = [
        SubScore("a", "A", 100.0, "strong"),  # weight 1.0
        SubScore("b", "B", 0.0, "weak"),  # weight 0.3
    ]
    result = compute_composite_score(scores)
    expected = (100.0 * 1.0 + 0.0 * 0.3) / (1.0 + 0.3)
    assert result.overall_0_100 == pytest.approx(expected)


def test_composite_score_empty_returns_none():
    result = compute_composite_score([])
    assert result.overall_0_100 is None
    assert isinstance(result, CompositeScore)


def test_verdict_text_varies_by_band():
    texts = {verdict_text_ru(v) for v in (90, 60, 40, 10)}
    assert len(texts) == 4  # each band gives distinct copy
    for t in texts:
        assert len(t) > 20


def test_folklore_weight_is_lower_than_all_evidence_tiers():
    assert 0 < EVIDENCE_WEIGHTS["folklore"] < EVIDENCE_WEIGHTS["weak"] < EVIDENCE_WEIGHTS["moderate"] < EVIDENCE_WEIGHTS["strong"]


def test_popular_ratio_scorers_inside_band_give_100():
    assert score_golden_ratio_face(1.2) == pytest.approx(100.0)
    assert score_facial_thirds(1.0) == pytest.approx(100.0)
    assert score_midface_ratio(2.0) == pytest.approx(100.0)
    assert score_fwhr(1.9) == pytest.approx(100.0)
    assert score_eye_spacing(1.0) == pytest.approx(100.0)
    assert score_nose_mouth_ratio(1.5) == pytest.approx(100.0)
    assert score_jaw_to_face_width(0.8) == pytest.approx(100.0)
    assert score_lip_ratio(1.6) == pytest.approx(100.0)


def test_popular_ratio_scorers_far_outside_band_give_zero():
    assert score_golden_ratio_face(3.0) == pytest.approx(0.0)
    assert score_lip_ratio(0.0) == pytest.approx(0.0)


def test_composite_score_includes_folklore_at_reduced_weight():
    scores = [
        SubScore("a", "A", 100.0, "strong"),
        SubScore("b", "B", 0.0, "folklore"),
    ]
    result = compute_composite_score(scores)
    expected = (100.0 * EVIDENCE_WEIGHTS["strong"] + 0.0 * EVIDENCE_WEIGHTS["folklore"]) / (
        EVIDENCE_WEIGHTS["strong"] + EVIDENCE_WEIGHTS["folklore"]
    )
    assert result.overall_0_100 == pytest.approx(expected)
    assert result.overall_0_100 < 100.0  # folklore score still pulls it down some, not ignored
