import numpy as np
import pytest

from cv_pipeline.metric_registry import (
    REGISTRY,
    band_score,
    dependency_report,
    evaluate_metric,
    evaluate_registry,
    linear_score,
    measurement_coverage,
    metric_correlation_pairs,
    score_e_line_lower,
    score_facial_convexity,
    score_mentolabial_angle,
)
from cv_pipeline.metric_types import Confidence, MetricDefinition, MetricResult, MetricStatus, ReferenceRange
from cv_pipeline.reference_points import resolve_reference_points


# ---------------------------------------------------------------------------
# generic score shapes
# ---------------------------------------------------------------------------

def test_band_score_full_inside_band():
    assert band_score(10.0, low=5.0, high=15.0, falloff=10.0) == 100.0


def test_band_score_zero_at_falloff_edge():
    assert band_score(25.0, low=5.0, high=15.0, falloff=10.0) == pytest.approx(0.0)


def test_linear_score_clips_to_0_100():
    assert linear_score(-5.0, worst=0.0, best=10.0) == 0.0
    assert linear_score(15.0, worst=0.0, best=10.0) == 100.0


def test_score_mentolabial_angle_peaks_in_ideal_band():
    assert score_mentolabial_angle(112.0) == pytest.approx(95.0)
    assert score_mentolabial_angle(60.0) < score_mentolabial_angle(112.0)
    assert score_mentolabial_angle(170.0) < score_mentolabial_angle(112.0)


def test_score_facial_convexity_band():
    assert score_facial_convexity(165.0) == 100.0
    assert score_facial_convexity(100.0) < 50.0


def test_score_e_line_lower_ideal_near_zero():
    assert score_e_line_lower(-0.02) == 100.0


# ---------------------------------------------------------------------------
# evaluate_metric status handling
# ---------------------------------------------------------------------------

def _dummy_points():
    """A minimal object exposing only the attributes evaluate_metric's
    dependency check reads via getattr -- avoids needing a full real photo
    just to test status branching."""

    class _Points:
        pass

    p = _Points()
    p.some_point = np.array([1.0, 2.0])
    p.missing_point = None
    return p


def test_evaluate_metric_not_applicable_for_wrong_view():
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "x", "dummy"), view="profile",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front")
    assert result.status == MetricStatus.NOT_APPLICABLE
    assert result.raw_value is None


def test_evaluate_metric_landmark_unavailable_when_dependency_missing():
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "x", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=("missing_point",), raw_fn=lambda p, lm, img: 1.0,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front")
    assert result.status == MetricStatus.LANDMARK_UNAVAILABLE


def test_evaluate_metric_ok_when_dependency_present():
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "x", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=("some_point",), raw_fn=lambda p, lm, img: 42.0, score_fn=lambda v: 50.0,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front")
    assert result.status == MetricStatus.OK
    assert result.confidence == Confidence.HIGH
    assert result.raw_value == 42.0
    assert result.score_0_100 == 50.0


def test_evaluate_metric_downgrades_confidence_for_facial_hair():
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "jaw", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0, requires_no_facial_hair=True,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front", has_facial_hair=True)
    assert result.confidence == Confidence.MEDIUM


def test_evaluate_metric_experimental_and_facial_hair_stack_to_low():
    """Confidence reflects the TOTAL number of stacked problems (here: two),
    but the reported status is the single most SPECIFIC/actionable reason
    (OCCLUDED outranks the generic EXPERIMENTAL/LOW_CONFIDENCE ones) -- see
    metric_registry._OCCLUDED_PRIORITY and friends."""
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "chin", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0, requires_no_facial_hair=True, experimental=True,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front", has_facial_hair=True)
    assert result.confidence == Confidence.LOW
    assert result.status == MetricStatus.OCCLUDED


def test_evaluate_metric_landmark_unavailable_on_degenerate_geometry():
    def _raises(p, lm, img):
        raise ValueError("degenerate")

    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "x", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=_raises,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front")
    assert result.status == MetricStatus.LANDMARK_UNAVAILABLE


# ---------------------------------------------------------------------------
# registry-level: dependency report, coverage
# ---------------------------------------------------------------------------

def test_dependency_report_groups_by_point():
    report = dependency_report()
    assert "chin_pogonion" in report
    # chin_pogonion feeds multiple metrics -- exactly the double-counting
    # visibility this report exists to provide.
    assert len(report["chin_pogonion"]) >= 2


def test_dependency_report_no_single_point_dominates_scored_metrics():
    """Loose regression guard against re-introducing the pre-Phase-2 problem
    (chin/subnasale independently re-derived in 6+ places): no single
    reference point should feed a majority of the SCORED registry metrics."""
    scored_ids = {d.metric_id for d in REGISTRY if d.include_in_score}
    report = dependency_report()
    for point, metric_ids in report.items():
        scored_hits = [m for m in metric_ids if m in scored_ids]
        assert len(scored_hits) <= len(scored_ids) // 2 + 1, (point, scored_hits)


def test_measurement_coverage_excludes_not_applicable():
    results = [
        MetricResult("a", "A", 1.0, "u", 50.0, None, "weak", True, Confidence.HIGH, MetricStatus.OK),
        MetricResult("b", "B", None, "u", None, None, "weak", True, Confidence.LOW, MetricStatus.NOT_APPLICABLE),
        MetricResult("c", "C", None, "u", None, None, "weak", True, Confidence.LOW, MetricStatus.LANDMARK_UNAVAILABLE),
    ]
    # applicable = a, c (b excluded) -> usable = a only -> 1/2
    assert measurement_coverage(results) == pytest.approx(0.5)


def test_measurement_coverage_all_not_applicable_returns_zero():
    results = [
        MetricResult("a", "A", None, "u", None, None, "weak", True, Confidence.LOW, MetricStatus.NOT_APPLICABLE),
    ]
    assert measurement_coverage(results) == 0.0


def test_measurement_coverage_is_confidence_weighted_not_a_raw_count():
    """Phase 3.5 requirement: '10 easily-measured but low-quality metrics'
    must NOT read as 100% coverage. Two OK-status results at different
    confidence must produce different coverage, and a LOW-confidence OK
    result must count for less than a HIGH-confidence one."""
    high_conf = [MetricResult("a", "A", 1.0, "u", 50.0, None, "weak", True, Confidence.HIGH, MetricStatus.OK)]
    low_conf = [MetricResult("a", "A", 1.0, "u", 50.0, None, "weak", True, Confidence.LOW, MetricStatus.LOW_CONFIDENCE)]
    assert measurement_coverage(high_conf) == pytest.approx(1.0)
    assert measurement_coverage(low_conf) < measurement_coverage(high_conf)
    assert measurement_coverage(low_conf) == pytest.approx(0.25)


def test_measurement_coverage_occluded_and_experimental_get_partial_credit():
    results = [MetricResult("a", "A", 1.0, "u", 50.0, None, "weak", True, Confidence.MEDIUM, MetricStatus.OCCLUDED)]
    assert 0.0 < measurement_coverage(results) < 1.0


# ---------------------------------------------------------------------------
# Phase 3.5: status priority (OCCLUDED / EXPERIMENTAL / NOT_APPLICABLE-by-yaw)
# ---------------------------------------------------------------------------

def test_evaluate_metric_experimental_alone_sets_experimental_status():
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "chin", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=False,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0, experimental=True,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front")
    assert result.status == MetricStatus.EXPERIMENTAL
    assert result.confidence == Confidence.MEDIUM


def test_evaluate_metric_occluded_outranks_experimental_in_status():
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "chin", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=False,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0, experimental=True, requires_no_facial_hair=True,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front", has_facial_hair=True)
    assert result.status == MetricStatus.OCCLUDED


def test_evaluate_metric_metric_specific_yaw_tolerance_beats_gate_tolerance():
    """A metric can declare a stricter yaw tolerance than the photo-level
    angle-bucket gate already enforced -- must become NOT_APPLICABLE, not a
    quietly-computed number, when the photo is within the gate's bucket but
    outside the metric's own tolerance (Phase 3.5 hardening, e.g.
    facial_symmetry's max_yaw_degrees=10 vs. the front gate's 15)."""
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("harmony", "symmetry", "dummy"), view="front",
        unit="ratio", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0, max_yaw_degrees=10.0,
    )
    result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front", yaw_degrees=13.0)
    assert result.status == MetricStatus.NOT_APPLICABLE
    assert result.raw_value is None

    ok_result = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front", yaw_degrees=5.0)
    assert ok_result.status == MetricStatus.OK


def test_evaluate_metric_excessive_profile_tilt_downgrades_confidence():
    """Phase 3.75: profile_tilt_degrees is a DETECTOR-only signal (see
    alignment.estimate_profile_tilt_degrees) -- it must degrade confidence
    like roll_degrees does for front, but is a separate parameter with its
    own (looser) threshold since it is a noisier, unvalidated signal."""
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "x", "dummy"), view="profile",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0,
    )
    fine = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "profile", profile_tilt_degrees=5.0, profile_tilt_confidence_threshold=20.0)
    tilted = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "profile", profile_tilt_degrees=28.0, profile_tilt_confidence_threshold=20.0)
    assert fine.confidence == Confidence.HIGH
    assert tilted.confidence == Confidence.MEDIUM
    assert tilted.status == MetricStatus.LOW_CONFIDENCE


def test_evaluate_metric_low_quality_margin_downgrades_confidence():
    definition = MetricDefinition(
        metric_id="dummy", label_ru="Dummy", category_path=("structural", "x", "dummy"), view="front",
        unit="deg", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=lambda p, lm, img: 1.0,
    )
    good = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front", quality_margin=0.9)
    borderline = evaluate_metric(definition, _dummy_points(), np.zeros((5, 3)), "front", quality_margin=0.1)
    assert good.confidence == Confidence.HIGH
    assert borderline.confidence == Confidence.MEDIUM
    assert borderline.status == MetricStatus.LOW_CONFIDENCE


# ---------------------------------------------------------------------------
# Phase 3.5: correlation-pairs hook (architectural, not an aggregator)
# ---------------------------------------------------------------------------

def test_metric_correlation_pairs_flags_shared_chin_pogonion_dependency():
    pairs = metric_correlation_pairs()
    matches = [(a, b, shared) for a, b, shared in pairs if "chin_pogonion" in shared]
    assert matches, "expected at least one scored-metric pair sharing chin_pogonion"
    ids = {m for a, b, _ in matches for m in (a, b)}
    assert "e_line_upper_lip" in ids and "e_line_lower_lip" in ids


def test_metric_correlation_pairs_only_covers_scored_metrics():
    scored_ids = {d.metric_id for d in REGISTRY if d.include_in_score}
    for a, b, _ in metric_correlation_pairs():
        assert a in scored_ids and b in scored_ids


# ---------------------------------------------------------------------------
# Phase 3.5: mentolabial_angle / facial_convexity_angle demoted to informational
# ---------------------------------------------------------------------------

def test_mentolabial_angle_is_not_scored():
    definition = next(d for d in REGISTRY if d.metric_id == "mentolabial_angle")
    assert definition.include_in_score is False
    assert definition.experimental is True


def test_facial_convexity_angle_is_not_scored():
    definition = next(d for d in REGISTRY if d.metric_id == "facial_convexity_angle")
    assert definition.include_in_score is False


def test_facial_convexity_angle_has_honest_user_facing_description():
    """Phase 3.75 Part 3 explicit requirement: a demoted metric must get a
    plain-language description of what/why/limits, never dismissive
    ('useless') language."""
    definition = next(d for d in REGISTRY if d.metric_id == "facial_convexity_angle")
    assert definition.user_facing_description
    assert "бесполезн" not in definition.user_facing_description.lower()


def test_every_metric_declares_modifiability():
    for d in REGISTRY:
        assert d.modifiability in ("non_modifiable", "partially_modifiable", "modifiable")


# ---------------------------------------------------------------------------
# Phase 3.75: product_classification derives from existing flags, no drift possible
# ---------------------------------------------------------------------------

def test_product_classification_derives_from_existing_flags():
    from cv_pipeline.metric_registry import product_classification

    mentolabial = next(d for d in REGISTRY if d.metric_id == "mentolabial_angle")
    facial_convexity = next(d for d in REGISTRY if d.metric_id == "facial_convexity_angle")
    gonial = next(d for d in REGISTRY if d.metric_id == "gonial_angle")
    facial_thirds = next(d for d in REGISTRY if d.metric_id == "facial_thirds")
    golden_ratio = next(d for d in REGISTRY if d.metric_id == "golden_ratio_face")

    assert product_classification(mentolabial) == "experimental"
    assert product_classification(facial_convexity) == "informational"
    assert product_classification(gonial) == "core"
    # Phase 29: facial_thirds was promoted into scoring alongside 7 other
    # popular-convention folklore metrics (explicit product instruction --
    # see docs/06_face_engine_redesign.md sec.14's Phase 29 addendum), so it
    # now classifies as core too.
    assert product_classification(facial_thirds) == "core"
    # Phase 27: golden_ratio_face was promoted into scoring (include_in_score=True),
    # so it now classifies as core too -- classification derives purely from
    # that flag, same as gonial_angle, with no special-casing for evidence tier.
    assert product_classification(golden_ratio) == "core"


def test_product_classification_covers_every_registry_metric():
    from cv_pipeline.metric_registry import product_classification

    for d in REGISTRY:
        assert product_classification(d) in ("core", "informational", "experimental")


# ---------------------------------------------------------------------------
# Phase 26: e_line_upper_lip / e_line_lower_lip sign-convention bugfix.
#
# _signed_offset_ratio's 2D cross product encodes chirality: mirroring a
# profile photo horizontally negates it exactly (ab.x/ap.x flip sign,
# ab.y/ap.y don't), even though "does this lip sit in front of or behind the
# E-line" is a physical property of the face that must not depend on which
# way the person happened to turn for the photo. Confirmed on a real photo
# (94646029667583361.jpeg): mirroring flipped e_line_upper_lip from -0.0086
# (score 85.8) to +0.0434 (score 20.8) for the SAME face. Fixed by applying
# the same nose_tip-vs-midline_x orientation convention _raw_gonial_angle
# already uses (Phase 23) to normalize onto one consistent sign.
# ---------------------------------------------------------------------------

def _profile_points(nose_tip, chin_pogonion, lip_top, lip_bottom, midline_x):
    class _Points:
        pass

    p = _Points()
    p.nose_tip = np.array(nose_tip, dtype=float)
    p.chin_pogonion = np.array(chin_pogonion, dtype=float)
    p.lip_top = np.array(lip_top, dtype=float)
    p.lip_bottom = np.array(lip_bottom, dtype=float)
    p.midline_x = midline_x
    return p


def _mirror_profile_points(points, axis_x: float):
    """Mirrors every point horizontally around axis_x -- geometrically
    identical to cv2.flip(image, 1) on the source photo, without the
    landmark-re-detection noise a real re-run would add, so this isolates
    the FORMULA's mirror-invariance from detector jitter."""

    def mirror(pt):
        return np.array([2 * axis_x - pt[0], pt[1]])

    return _profile_points(
        mirror(points.nose_tip), mirror(points.chin_pogonion),
        mirror(points.lip_top), mirror(points.lip_bottom),
        2 * axis_x - points.midline_x,
    )


def test_e_line_upper_lip_is_mirror_invariant():
    """The SAME anatomical lip position (recessed behind the E-line) must
    score identically whether the profile faces left or right in the photo
    -- before the Phase 26 fix this flipped sign under mirroring."""
    e_line_upper = next(d for d in REGISTRY if d.metric_id == "e_line_upper_lip")
    points = _profile_points(
        nose_tip=(100, 50), chin_pogonion=(80, 150), lip_top=(85, 100), lip_bottom=(83, 120), midline_x=90,
    )
    mirrored = _mirror_profile_points(points, axis_x=90)

    raw = e_line_upper.raw_fn(points, None, None)
    raw_mirrored = e_line_upper.raw_fn(mirrored, None, None)
    assert raw == pytest.approx(raw_mirrored, abs=1e-9)


def test_e_line_lower_lip_is_mirror_invariant():
    e_line_lower = next(d for d in REGISTRY if d.metric_id == "e_line_lower_lip")
    points = _profile_points(
        nose_tip=(100, 50), chin_pogonion=(80, 150), lip_top=(85, 100), lip_bottom=(83, 120), midline_x=90,
    )
    mirrored = _mirror_profile_points(points, axis_x=90)

    raw = e_line_lower.raw_fn(points, None, None)
    raw_mirrored = e_line_lower.raw_fn(mirrored, None, None)
    assert raw == pytest.approx(raw_mirrored, abs=1e-9)


def test_e_line_upper_lip_sign_matches_recessed_vs_protruding_regardless_of_facing_direction():
    """A lip RECESSED behind the E-line and a lip PROTRUDING past it must
    score on opposite sides of the reference band consistently, whether the
    profile faces left (nose_tip.x < midline_x) or right (nose_tip.x >
    midline_x) -- the sign must track anatomy, not photo orientation."""
    e_line_upper = next(d for d in REGISTRY if d.metric_id == "e_line_upper_lip")

    # left-facing: nose_tip.x(100) < midline_x(95)
    left_facing_recessed = _profile_points(
        nose_tip=(100, 50), chin_pogonion=(120, 150), lip_top=(115, 100), lip_bottom=(115, 120), midline_x=95,
    )
    left_facing_protruding = _profile_points(
        nose_tip=(100, 50), chin_pogonion=(120, 150), lip_top=(105, 100), lip_bottom=(105, 120), midline_x=95,
    )
    # right-facing mirror image of the same two anatomies (axis_x=110)
    right_facing_recessed = _mirror_profile_points(left_facing_recessed, axis_x=110)
    right_facing_protruding = _mirror_profile_points(left_facing_protruding, axis_x=110)

    raw_left_recessed = e_line_upper.raw_fn(left_facing_recessed, None, None)
    raw_left_protruding = e_line_upper.raw_fn(left_facing_protruding, None, None)
    raw_right_recessed = e_line_upper.raw_fn(right_facing_recessed, None, None)
    raw_right_protruding = e_line_upper.raw_fn(right_facing_protruding, None, None)

    assert raw_left_recessed == pytest.approx(raw_right_recessed, abs=1e-9)
    assert raw_left_protruding == pytest.approx(raw_right_protruding, abs=1e-9)
    # recessed and protruding must land on opposite sides of zero -- and that
    # separation must survive regardless of which way the face is turned
    assert (raw_left_recessed > 0) != (raw_left_protruding > 0)
    assert (raw_right_recessed > 0) != (raw_right_protruding > 0)


def test_reference_range_rejects_test_photo_calibrated_scientific_claim():
    with pytest.raises(ValueError):
        ReferenceRange(
            low=0.0, high=1.0, falloff=0.1, reference_type="scientific_anatomical", source="x", unit="u",
            calibration_status="test_photo_calibrated",
        )
