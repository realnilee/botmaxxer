"""Phase 6A: migration of 9 of the 11 legacy popular_ratios.py-wired
informational metrics onto FaceReferencePoints -- see the audit in
docs/06_face_engine_redesign.md sec.18.

Covers, per the phase's explicit test requirements: dependency correctness,
numeric equivalence with the legacy formula (within a robustness-fix
tolerance), annotation creation/non-emptiness/determinism, "no raw
MediaPipe index in presentation code", annotation geometry matching the
actual raw_fn formula, graceful missing-point handling, HTML/PDF rendering,
and an explicit regression guard that the metric found NOT safe to migrate
(nose_mouth_width_ratio) was deliberately left alone.

Phase 27 update: golden_ratio_face -- the OTHER metric this file originally
documented as "not safe to migrate" -- was migrated after all (see that
phase's report): the missing global-oval-extreme points were added to
FaceReferencePoints, and the metric was additionally promoted into scoring.
It is deliberately kept OUT of MIGRATED_ALL below (which asserts "migrated
metrics stay informational") and covered by its own dedicated tests instead.
"""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

import cv_pipeline.popular_ratios as pr
from cv_pipeline.annotation import build_annotation, build_annotations
from cv_pipeline.metric_registry import REGISTRY, evaluate_metric
from cv_pipeline.metric_types import MetricStatus
from cv_pipeline.reference_points import resolve_reference_points

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)

MIGRATED_FRONT = ["facial_thirds", "midface_ratio", "fwhr", "eye_spacing_ratio", "jaw_to_face_width_ratio", "lip_ratio"]
MIGRATED_PROFILE = ["philtrum_ratio", "chin_height_ratio", "lower_face_ratio"]
MIGRATED_ALL = MIGRATED_FRONT + MIGRATED_PROFILE
# golden_ratio_face was migrated in this same Phase 6A sense (real
# dependencies + real annotation) but is deliberately NOT in MIGRATED_ALL --
# unlike these 9, Phase 27 also promoted it into scoring (include_in_score
# =True), so every "migrated metrics stay informational" assertion below
# would be wrong for it. It gets its own dedicated tests instead (see
# "Phase 27: golden_ratio_face" section).
NOT_MIGRATED = ["nose_mouth_width_ratio"]

_DEFINITIONS = {d.metric_id: d for d in REGISTRY}

_VALID_FIELD_NAMES = {
    "midline_x", "eye_left_inner", "eye_left_outer", "eye_right_inner", "eye_right_outer",
    "eye_left_center", "eye_right_center", "brow_left", "brow_right", "glabella", "nasion",
    "nose_tip", "subnasale", "mouth_left", "mouth_right", "lip_top", "lip_bottom", "lip_seam_y",
    "chin_menton", "chin_pogonion", "labiomental_sulcus", "gonion_left", "gonion_right",
    "ramus_ref_left", "ramus_ref_right", "jaw_left", "jaw_right", "cheekbone_left", "cheekbone_right",
    "forehead_left", "forehead_right",
    # Phase 27: global (unrestricted) oval extremes, added for golden_ratio_face.
    "oval_top", "oval_left", "oval_right",
    # Phase 23: legitimate SYNTHETIC annotation points (not FaceReferencePoints
    # fields themselves, but well-named, geometrically-derived from real
    # fields, and documented in annotation.py's _POINT_LABEL_RU) -- the same
    # category facial_symmetry's midline_top/midline_bottom already were,
    # this set was just never exercised against them because facial_symmetry
    # isn't in MIGRATED_ALL. Still never a raw index, which is this test's
    # actual guard (see the isdigit() assertion right below).
    "lip_seam_center", "e_line_foot_upper", "e_line_foot_lower",
}


# ---------------------------------------------------------------------------
# 1. Dependency correctness -- declared, non-empty, real field names only
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metric_id", MIGRATED_ALL)
def test_migrated_metric_declares_nonempty_dependencies_on_real_fields(metric_id):
    definition = _DEFINITIONS[metric_id]
    assert definition.dependencies, f"{metric_id} should declare dependencies after migration"
    for dep in definition.dependencies:
        assert dep in _VALID_FIELD_NAMES, f"{metric_id}: '{dep}' is not a real FaceReferencePoints field"


@pytest.mark.parametrize("metric_id", NOT_MIGRATED)
def test_not_migrated_metric_keeps_empty_dependencies(metric_id):
    """golden_ratio_face / nose_mouth_width_ratio: the Phase 6A audit found a
    genuine gap (no matching named point) for these two -- they must stay on
    the legacy landmarks_px path with dependencies=(), not silently gain a
    fake dependency."""
    definition = _DEFINITIONS[metric_id]
    assert definition.dependencies == ()


def test_core_scored_metric_count_still_seven_plus_golden_ratio_plus_phase29():
    """Phase 6A constraint was 'stays exactly 7' (that phase only touched
    informational metrics). Phase 27 deliberately added an 8th: golden_ratio_face
    (see its MetricDefinition.notes). Phase 29 (explicit product instruction:
    this is an informational/community product, not a scientific one --
    popular looksmax conventions should be scored, not withheld) added 8 more:
    6 of MIGRATED_FRONT (all but fwhr, which keeps its perceived-dominance-
    not-attractiveness distinction and stays informational) plus 2 of
    MIGRATED_PROFILE (chin_height_ratio/lower_face_ratio, both with formulas
    REDEFINED to match real popular-convention numbers -- see their raw_fn
    docstrings; philtrum_ratio stays informational, no popular convention
    found for its exact ratio) -- so the guard now is 16, not a silent
    drift back to 8."""
    scored = [d for d in REGISTRY if d.include_in_score]
    assert len(scored) == 16
    assert "golden_ratio_face" in {d.metric_id for d in scored}


def test_migrated_metrics_scored_status_matches_phase29_decision():
    """Phase 29 promoted 7 of the 9 MIGRATED_ALL metrics into scoring using
    real popular-convention numbers (see docs/06_face_engine_redesign.md
    sec.14's Phase 29 addendum / each REF_* ReferenceRange's source).
    Two holdouts stay informational: philtrum_ratio (no popular convention
    found for its exact ratio, see its MetricDefinition.notes) and fwhr
    (strong evidence for PERCEIVED DOMINANCE specifically, weak/contradictory
    for attractiveness -- a genuine scientific distinction, not a missing
    popular-convention number, so Phase 29's 'score popular conventions'
    instruction doesn't apply to it the same way)."""
    still_informational = {"philtrum_ratio", "fwhr"}
    for metric_id in MIGRATED_ALL:
        expected = metric_id not in still_informational
        assert _DEFINITIONS[metric_id].include_in_score is expected, metric_id


def test_no_migrated_metric_evidence_tier_changed():
    """'Annotation availability != scientific validity' -- migrating must
    never bump a folklore/weak metric's evidence tier."""
    expected = {
        "facial_thirds": "folklore", "midface_ratio": "folklore", "fwhr": "weak",
        "eye_spacing_ratio": "folklore", "jaw_to_face_width_ratio": "folklore", "lip_ratio": "folklore",
        "philtrum_ratio": "folklore", "chin_height_ratio": "folklore", "lower_face_ratio": "folklore",
    }
    for metric_id, tier in expected.items():
        assert _DEFINITIONS[metric_id].evidence_tier == tier


# ---------------------------------------------------------------------------
# Phase 27: golden_ratio_face -- migrated onto FaceReferencePoints AND
# promoted into scoring (unlike MIGRATED_ALL's 9, which stayed informational).
# ---------------------------------------------------------------------------

def test_golden_ratio_face_has_real_dependencies_and_is_scored():
    d = _DEFINITIONS["golden_ratio_face"]
    assert d.dependencies == ("oval_top", "chin_menton", "oval_left", "oval_right")
    assert d.include_in_score is True
    assert d.score_fn is not None
    assert d.reference is not None


def test_golden_ratio_face_evidence_tier_stays_folklore():
    """Promoting into scoring must not manufacture evidence that doesn't
    exist -- the phi=1.618 premise is debunked (docs/01_research_dossier.md),
    so evidence_tier stays the system's lowest ('folklore', weight 0.15) even
    though the metric is now scored. See MetricDefinition.notes for the full
    reasoning."""
    d = _DEFINITIONS["golden_ratio_face"]
    assert d.evidence_tier == "folklore"
    assert d.reference.calibration_status == "test_photo_calibrated"


def test_golden_ratio_face_presentation_wires_annotation_id():
    """Regression: _VISUALIZATION_TYPE_BY_METRIC (presentation.py) must know
    about golden_ratio_face, or MetricPresentation.annotation_id silently
    stays None even though a real Annotation object exists -- caught during
    Phase 27 development because the dict update was easy to miss."""
    from cv_pipeline.presentation import build_metric_presentation
    from tests._scoring_fixtures import make_result

    result = make_result("golden_ratio_face", 80.0)
    presentation = build_metric_presentation(result)
    assert presentation.visualization_type == "ratio"
    assert presentation.annotation_id == "annotation:golden_ratio_face"


@requires_real_assets
def test_golden_ratio_face_gets_a_ratio_annotation_on_real_photo():
    import cv2

    from cv_pipeline.landmarks import FaceLandmarkExtractor
    from cv_pipeline.metric_registry import evaluate_registry

    with FaceLandmarkExtractor() as extractor:
        image_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        detection = extractor.extract(rgb)
    landmarks_px = detection.pixel_coords()
    points = resolve_reference_points(landmarks_px, view="front")
    metrics = evaluate_registry(points, landmarks_px, "front", image_bgr=image_bgr)
    result = next(m for m in metrics if m.metric_id == "golden_ratio_face")
    assert result.score_0_100 is not None

    annotation = build_annotation("golden_ratio_face", result, points, landmarks_px)
    assert annotation is not None
    assert annotation.visualization_type == "ratio"
    point_names = {p.name for p in annotation.points}
    assert {"oval_top", "chin_menton", "oval_left", "oval_right"} <= point_names
    for p in annotation.points:
        assert p.name in _VALID_FIELD_NAMES


# ---------------------------------------------------------------------------
# 2. Numeric equivalence with the legacy formula on real photos -- migrating
# must not change WHAT is measured, only stabilize (robust_extreme_point)
# WHICH landmark feeds it -- so values should land in the same ballpark, not
# be bit-identical. The tolerance below (20%) is deliberately loose: these
# are RATIOS of two already-small quantities (e.g. philtrum_ratio's
# numerator is a small lip-to-nose distance), so even the few-pixel shift
# top-3 averaging introduces on a small, sparsely-sampled point cloud (a
# y-band typically holds only 5-8 face-oval points) gets proportionally
# amplified -- an already-established, deliberate Phase 3.5 tradeoff (see
# reference_points.py's docstring), not something new to this migration.
# What this test DOES catch: a real methodology bug. It caught one during
# this phase's own development -- see docs/06_face_engine_redesign.md
# sec.14 ("found and fixed bugs"): a band with too few points on one side
# let robust_extreme_point's top-k average pull in a point from the WRONG
# side of the face, producing 25-40%+ errors, comfortably outside this
# tolerance and now fixed in reference_points._band_extreme_points.
# ---------------------------------------------------------------------------

_LEGACY_EQUIVALENCE_TOLERANCE = 0.20

@requires_real_assets
class TestNumericEquivalenceOnRealPhotos:
    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    def _landmarks(self, extractor, name: str) -> np.ndarray:
        import cv2

        image_bgr = cv2.imread(str(PHOTOS_DIR / name))
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = extractor.extract(rgb)
        assert result is not None
        return result.pixel_coords()

    @pytest.mark.parametrize("metric_id,legacy_fn_name", [
        ("facial_thirds", "facial_thirds_ratio"),
        ("midface_ratio", "midface_ratio"),
        ("fwhr", "fwhr"),
        ("eye_spacing_ratio", "eye_spacing_ratio"),
        ("jaw_to_face_width_ratio", "jaw_to_face_width_ratio"),
        ("lip_ratio", "lip_ratio"),
    ])
    def test_front_metric_matches_legacy_within_tolerance(self, extractor, metric_id, legacy_fn_name):
        lm = self._landmarks(extractor, "front.jpg")
        points = resolve_reference_points(lm, view="front")
        legacy_value = getattr(pr, legacy_fn_name)(lm)
        new_value = _DEFINITIONS[metric_id].raw_fn(points, lm, None)
        assert new_value == pytest.approx(legacy_value, rel=_LEGACY_EQUIVALENCE_TOLERANCE), (metric_id, legacy_value, new_value)

    @pytest.mark.parametrize("metric_id,legacy_fn_name", [
        ("philtrum_ratio", "philtrum_ratio"),
        # chin_height_ratio/lower_face_ratio deliberately EXCLUDED here since
        # Phase 29: their formulas were intentionally redefined to match real
        # popular-convention ratios (chin-to-philtrum / hairline-based lower
        # third) and are no longer expected to match the legacy popular_ratios.py
        # formula at all -- see TestPhase29RedefinedMetrics below instead.
    ])
    def test_profile_metric_matches_legacy_within_tolerance(self, extractor, metric_id, legacy_fn_name):
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        legacy_value = getattr(pr, legacy_fn_name)(lm)
        new_value = _DEFINITIONS[metric_id].raw_fn(points, lm, None)
        assert new_value == pytest.approx(legacy_value, rel=_LEGACY_EQUIVALENCE_TOLERANCE), (metric_id, legacy_value, new_value)


@requires_real_assets
class TestPhase29RedefinedMetrics:
    """chin_height_ratio and lower_face_ratio got NEW formulas in Phase 29
    (see metric_registry._raw_chin_height_ratio/_raw_lower_face_ratio
    docstrings) -- these tests check the NEW formula's actual behavior on
    real photos, not equivalence with the pre-Phase-29 legacy formula
    (which TestNumericEquivalenceOnRealPhotos above deliberately no longer
    checks for these two)."""

    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    def _landmarks(self, extractor, name: str) -> np.ndarray:
        image_bgr = cv2.imread(str(PHOTOS_DIR / name))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = extractor.extract(image_rgb)
        assert result is not None
        return result.pixel_coords()

    def test_chin_height_ratio_matches_chin_over_philtrum_directly(self, extractor):
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        philtrum_len = float(np.linalg.norm(points.subnasale - points.lip_top))
        chin_h = float(np.linalg.norm(points.chin_menton - points.lip_bottom))
        expected = chin_h / philtrum_len
        new_value = _DEFINITIONS["chin_height_ratio"].raw_fn(points, lm, None)
        assert new_value == pytest.approx(expected, rel=1e-6)

    def test_lower_face_ratio_requires_image_bgr_for_hairline_segmentation(self, extractor):
        """Unlike every other metric in this registry (except
        skin_homogeneity), lower_face_ratio's new formula genuinely needs
        image_bgr -- passing None must fail explicitly, not silently
        degrade to a wrong number."""
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        with pytest.raises(ValueError, match="image_bgr required"):
            _DEFINITIONS["lower_face_ratio"].raw_fn(points, lm, None)

    def test_lower_face_ratio_on_real_photo_with_hairline_segmentation(self, extractor):
        image_bgr = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = extractor.extract(image_rgb)
        points = resolve_reference_points(result.pixel_coords(), view="profile")
        new_value = _DEFINITIONS["lower_face_ratio"].raw_fn(points, result.pixel_coords(), image_bgr)
        # sanity range, not a tight assertion -- a real lower-third-of-face
        # ratio should land somewhere plausible (not degenerate/negative/huge)
        assert 0.15 < new_value < 0.75


# ---------------------------------------------------------------------------
# 3-8: annotation existence / non-emptiness / determinism / no-raw-index,
# on real front + profile photos.
# ---------------------------------------------------------------------------

@requires_real_assets
class TestAnnotationsOnRealPhotos:
    @pytest.fixture(scope="class")
    def front_data(self):
        import cv2

        from cv_pipeline.landmarks import FaceLandmarkExtractor
        from cv_pipeline.pipeline import analyze_face_photo

        with FaceLandmarkExtractor() as extractor:
            image_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
            result = analyze_face_photo(image_bgr, "front", extractor)
        # Use the SAME (roll-aligned) reference_points the pipeline actually
        # measured against -- a second, independent extract() call would be
        # on UNALIGNED landmarks and could disagree with result.raw_value by
        # a few pixels' worth of roll correction, which is not what the
        # geometry-matches-formula tests below want to detect.
        assert result.status == "ok"
        return result.analysis.metrics, result.analysis.reference_points, None

    @pytest.fixture(scope="class")
    def profile_data(self):
        import cv2

        from cv_pipeline.landmarks import FaceLandmarkExtractor
        from cv_pipeline.pipeline import analyze_face_photo

        with FaceLandmarkExtractor() as extractor:
            image_bgr = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
            result = analyze_face_photo(image_bgr, "profile", extractor)
        assert result.status == "ok"
        return result.analysis.metrics, result.analysis.reference_points, None

    def _get(self, data, metric_id):
        metrics, points, landmarks_px = data
        result = next(m for m in metrics if m.metric_id == metric_id)
        return result, points, landmarks_px

    @pytest.mark.parametrize("metric_id", MIGRATED_FRONT)
    def test_front_migrated_metric_gets_a_ratio_annotation(self, front_data, metric_id):
        result, points, landmarks_px = self._get(front_data, metric_id)
        annotation = build_annotation(metric_id, result, points, landmarks_px)
        assert annotation is not None
        assert annotation.points
        assert annotation.lines
        assert annotation.visualization_type == "ratio"
        assert annotation.view == "front"

    @pytest.mark.parametrize("metric_id", MIGRATED_PROFILE)
    def test_profile_migrated_metric_gets_a_ratio_annotation(self, profile_data, metric_id):
        result, points, landmarks_px = self._get(profile_data, metric_id)
        annotation = build_annotation(metric_id, result, points, landmarks_px)
        assert annotation is not None
        assert annotation.points
        assert annotation.lines
        assert annotation.visualization_type == "ratio"
        assert annotation.view == "profile"

    @pytest.mark.parametrize("metric_id", MIGRATED_ALL)
    def test_annotation_points_are_named_reference_fields_never_raw_indices(self, front_data, profile_data, metric_id):
        data = front_data if metric_id in MIGRATED_FRONT else profile_data
        result, points, landmarks_px = self._get(data, metric_id)
        annotation = build_annotation(metric_id, result, points, landmarks_px)
        assert annotation is not None
        for p in annotation.points:
            assert p.name in _VALID_FIELD_NAMES, f"{metric_id}: unexpected annotation point name {p.name!r}"
            assert not p.name.lstrip("-").isdigit(), f"{metric_id}: annotation point {p.name!r} looks like a raw index"

    @pytest.mark.parametrize("metric_id", MIGRATED_ALL)
    def test_annotation_lines_only_connect_declared_points(self, front_data, profile_data, metric_id):
        data = front_data if metric_id in MIGRATED_FRONT else profile_data
        result, points, landmarks_px = self._get(data, metric_id)
        annotation = build_annotation(metric_id, result, points, landmarks_px)
        point_names = {p.name for p in annotation.points}
        assert annotation.lines
        for a, b in annotation.lines:
            assert a in point_names and b in point_names

    @pytest.mark.parametrize("metric_id", MIGRATED_ALL)
    def test_annotation_build_is_deterministic(self, front_data, profile_data, metric_id):
        data = front_data if metric_id in MIGRATED_FRONT else profile_data
        result, points, landmarks_px = self._get(data, metric_id)
        a1 = build_annotation(metric_id, result, points, landmarks_px)
        a2 = build_annotation(metric_id, result, points, landmarks_px)
        assert a1 == a2

    def test_not_migrated_metrics_still_get_no_annotation_on_real_photo(self, front_data):
        metrics, points, landmarks_px = front_data
        for metric_id in NOT_MIGRATED:
            result = next(m for m in metrics if m.metric_id == metric_id)
            assert build_annotation(metric_id, result, points, landmarks_px) is None

    def test_build_annotations_includes_all_migrated_front_metrics(self, front_data):
        metrics, points, landmarks_px = front_data
        ids = {a.metric_id for a in build_annotations(metrics, points, landmarks_px)}
        for metric_id in MIGRATED_FRONT:
            assert metric_id in ids
        for metric_id in NOT_MIGRATED:
            assert metric_id not in ids

    def test_build_annotations_includes_all_migrated_profile_metrics(self, profile_data):
        metrics, points, landmarks_px = profile_data
        ids = {a.metric_id for a in build_annotations(metrics, points, landmarks_px)}
        for metric_id in MIGRATED_PROFILE:
            assert metric_id in ids

    def test_core_annotation_ids_unaffected_by_migration(self, front_data, profile_data):
        """Regression guard: the pre-existing 9 CORE/facial_convexity/
        mentolabial annotations must still be exactly the metrics they were
        before Phase 6A -- migration must only ADD to the informational set."""
        front_metrics, front_points, front_lm = front_data
        profile_metrics, profile_points, profile_lm = profile_data
        front_ids = {a.metric_id for a in build_annotations(front_metrics, front_points, front_lm)}
        profile_ids = {a.metric_id for a in build_annotations(profile_metrics, profile_points, profile_lm)}
        assert {"facial_symmetry", "canthal_tilt", "skin_homogeneity"} <= front_ids
        assert {"gonial_angle", "nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip", "facial_convexity_angle", "mentolabial_angle"} <= profile_ids

    # -- geometry matches the actual formula (explicit per-metric, since each formula differs) --

    def test_facial_thirds_annotation_geometry_matches_formula(self, front_data):
        from cv_pipeline.metric_registry import brow_top_field

        result, points, landmarks_px = self._get(front_data, "facial_thirds")
        annotation = build_annotation("facial_thirds", result, points, landmarks_px)
        brow_field = brow_top_field(points)
        assert (brow_field, "subnasale") in annotation.lines
        assert ("subnasale", "chin_menton") in annotation.lines
        upper = abs(points.subnasale[1] - getattr(points, brow_field)[1])
        lower = abs(points.chin_menton[1] - points.subnasale[1])
        assert result.raw_value == pytest.approx(upper / lower, rel=1e-6)

    def test_midface_ratio_annotation_geometry_matches_formula(self, front_data):
        from cv_pipeline.metric_registry import brow_top_field

        result, points, landmarks_px = self._get(front_data, "midface_ratio")
        annotation = build_annotation("midface_ratio", result, points, landmarks_px)
        brow_field = brow_top_field(points)
        assert (brow_field, "subnasale") in annotation.lines
        assert ("cheekbone_left", "cheekbone_right") in annotation.lines
        width = float(np.linalg.norm(points.cheekbone_left - points.cheekbone_right))
        height = abs(points.subnasale[1] - getattr(points, brow_field)[1])
        assert result.raw_value == pytest.approx(width / height, rel=1e-6)

    def test_fwhr_annotation_geometry_matches_formula(self, front_data):
        from cv_pipeline.metric_registry import brow_top_field

        result, points, landmarks_px = self._get(front_data, "fwhr")
        annotation = build_annotation("fwhr", result, points, landmarks_px)
        brow_field = brow_top_field(points)
        assert (brow_field, "lip_top") in annotation.lines
        assert ("cheekbone_left", "cheekbone_right") in annotation.lines
        width = float(np.linalg.norm(points.cheekbone_left - points.cheekbone_right))
        height = abs(points.lip_top[1] - getattr(points, brow_field)[1])
        assert result.raw_value == pytest.approx(width / height, rel=1e-6)

    def test_eye_spacing_ratio_annotation_geometry_matches_formula(self, front_data):
        result, points, landmarks_px = self._get(front_data, "eye_spacing_ratio")
        annotation = build_annotation("eye_spacing_ratio", result, points, landmarks_px)
        assert ("eye_left_inner", "eye_right_inner") in annotation.lines
        assert ("eye_left_inner", "eye_left_outer") in annotation.lines
        assert ("eye_right_inner", "eye_right_outer") in annotation.lines
        gap = float(np.linalg.norm(points.eye_left_inner - points.eye_right_inner))
        left_w = float(np.linalg.norm(points.eye_left_inner - points.eye_left_outer))
        right_w = float(np.linalg.norm(points.eye_right_inner - points.eye_right_outer))
        assert result.raw_value == pytest.approx(gap / ((left_w + right_w) / 2), rel=1e-6)

    def test_jaw_to_face_width_ratio_annotation_geometry_matches_formula(self, front_data):
        result, points, landmarks_px = self._get(front_data, "jaw_to_face_width_ratio")
        annotation = build_annotation("jaw_to_face_width_ratio", result, points, landmarks_px)
        assert ("jaw_left", "jaw_right") in annotation.lines
        assert ("cheekbone_left", "cheekbone_right") in annotation.lines
        jaw_w = float(np.linalg.norm(points.jaw_left - points.jaw_right))
        cheek_w = float(np.linalg.norm(points.cheekbone_left - points.cheekbone_right))
        assert result.raw_value == pytest.approx(jaw_w / cheek_w, rel=1e-6)

    def test_lip_ratio_annotation_geometry_matches_formula(self, front_data):
        """Phase 23 fix: the OLD annotation drew mouth_left-to-mouth_right
        (mouth WIDTH), which has nothing to do with what _raw_lip_ratio
        actually measures (upper lip height vs lower lip height, both
        relative to lip_seam_y) -- this test previously asserted the old,
        mismatched line pair while separately computing the formula from
        entirely different points, so it never actually caught the
        mismatch. Now asserts the line pair the formula really uses, via
        the synthetic lip_seam_center point (same pattern facial_symmetry
        already uses for its own synthetic midline points)."""
        result, points, landmarks_px = self._get(front_data, "lip_ratio")
        annotation = build_annotation("lip_ratio", result, points, landmarks_px)
        assert ("lip_top", "lip_seam_center") in annotation.lines
        assert ("lip_seam_center", "lip_bottom") in annotation.lines
        seam_point = next(p for p in annotation.points if p.name == "lip_seam_center")
        assert seam_point.y == pytest.approx(points.lip_seam_y, rel=1e-6)
        upper = abs(points.lip_seam_y - points.lip_top[1])
        lower = abs(points.lip_bottom[1] - points.lip_seam_y)
        assert result.raw_value == pytest.approx(lower / upper, rel=1e-6)

    def test_philtrum_ratio_annotation_geometry_matches_formula(self, profile_data):
        result, points, landmarks_px = self._get(profile_data, "philtrum_ratio")
        annotation = build_annotation("philtrum_ratio", result, points, landmarks_px)
        assert ("subnasale", "lip_top") in annotation.lines
        assert ("nose_tip", "chin_menton") in annotation.lines
        face_h = float(np.linalg.norm(points.nose_tip - points.chin_menton))
        num = float(np.linalg.norm(points.lip_top - points.subnasale))
        assert result.raw_value == pytest.approx(num / face_h, rel=1e-6)

    def test_chin_height_ratio_annotation_geometry_matches_formula(self, profile_data):
        """Phase 29: formula redefined to chin-height/philtrum-length -- the
        denominator line changed from (nose_tip, chin_menton) to
        (subnasale, lip_top) to match, see annotation.py's updated
        _RATIO_LINE_PAIRS entry."""
        result, points, landmarks_px = self._get(profile_data, "chin_height_ratio")
        annotation = build_annotation("chin_height_ratio", result, points, landmarks_px)
        assert ("lip_bottom", "chin_menton") in annotation.lines
        assert ("subnasale", "lip_top") in annotation.lines
        philtrum_len = float(np.linalg.norm(points.subnasale - points.lip_top))
        num = float(np.linalg.norm(points.chin_menton - points.lip_bottom))
        assert result.raw_value == pytest.approx(num / philtrum_len, rel=1e-6)

    def test_lower_face_ratio_annotation_geometry_matches_formula(self, profile_data):
        """Phase 29: formula redefined to subnasale-to-chin/hairline-to-chin
        -- the annotation can only draw the NUMERATOR (hairline has no
        named FaceReferencePoints field, see annotation.py's dedicated
        lower_face_ratio branch), so this only checks the primary line and
        that raw_value lands in a plausible range, not an exact formula
        match against annotation geometry alone (the denominator isn't
        drawable to compare against)."""
        result, points, landmarks_px = self._get(profile_data, "lower_face_ratio")
        annotation = build_annotation("lower_face_ratio", result, points, landmarks_px)
        assert ("subnasale", "chin_menton") in annotation.lines
        assert result.raw_value is not None
        assert 0.15 < result.raw_value < 0.75


# ---------------------------------------------------------------------------
# 9. Missing point -> graceful "unavailable", never a crash or fake value
# ---------------------------------------------------------------------------

@requires_real_assets
class TestMissingPointGracefulHandling:
    @pytest.fixture(scope="class")
    def front_points(self):
        import cv2

        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as extractor:
            image_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            detection = extractor.extract(rgb)
        lm = detection.pixel_coords()
        return resolve_reference_points(lm, view="front"), lm

    @pytest.fixture(scope="class")
    def profile_points(self):
        import cv2

        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as extractor:
            image_bgr = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            detection = extractor.extract(rgb)
        lm = detection.pixel_coords()
        return resolve_reference_points(lm, view="profile"), lm

    @pytest.mark.parametrize("metric_id,missing_dep", [
        ("facial_thirds", "subnasale"),
        ("midface_ratio", "cheekbone_left"),
        ("fwhr", "lip_top"),
        ("eye_spacing_ratio", "eye_left_outer"),
        ("jaw_to_face_width_ratio", "jaw_right"),
        ("lip_ratio", "mouth_left"),
    ])
    def test_front_metric_missing_dependency_is_landmark_unavailable_not_a_crash(self, front_points, metric_id, missing_dep):
        points, lm = front_points
        degraded = replace(points, **{missing_dep: None})
        definition = _DEFINITIONS[metric_id]
        result = evaluate_metric(definition, degraded, lm, "front")
        assert result.status == MetricStatus.LANDMARK_UNAVAILABLE
        assert result.raw_value is None
        annotation = build_annotation(metric_id, result, degraded, lm)
        assert annotation is None

    @pytest.mark.parametrize("metric_id,missing_dep", [
        ("philtrum_ratio", "subnasale"),
        ("chin_height_ratio", "lip_bottom"),
        ("lower_face_ratio", "subnasale"),
    ])
    def test_profile_metric_missing_dependency_is_landmark_unavailable_not_a_crash(self, profile_points, metric_id, missing_dep):
        points, lm = profile_points
        degraded = replace(points, **{missing_dep: None})
        definition = _DEFINITIONS[metric_id]
        result = evaluate_metric(definition, degraded, lm, "profile")
        assert result.status == MetricStatus.LANDMARK_UNAVAILABLE
        assert result.raw_value is None
        annotation = build_annotation(metric_id, result, degraded, lm)
        assert annotation is None


# ---------------------------------------------------------------------------
# 10. HTML renderer displays new annotations; PDF renderer keeps working
# ---------------------------------------------------------------------------

@requires_real_assets
class TestRenderingOnRealPhotos:
    @pytest.fixture(scope="class")
    def analysis_result(self):
        import cv2

        from cv_pipeline.landmarks import FaceLandmarkExtractor
        from cv_pipeline.pipeline import analyze_face_photo
        from cv_pipeline.presentation import build_analysis_result

        with FaceLandmarkExtractor() as extractor:
            front_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
            profile_bgr = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
            front_result = analyze_face_photo(front_bgr, "front", extractor)
            profile_result = analyze_face_photo(profile_bgr, "profile", extractor)

        return build_analysis_result(
            front_result, profile_result,
            analysis_engine_version="test", scoring_model_version="test",
        )

    def test_analysis_result_carries_migrated_annotations(self, analysis_result):
        ids = {a.metric_id for a in analysis_result.annotations}
        for metric_id in MIGRATED_ALL:
            assert metric_id in ids
        for metric_id in NOT_MIGRATED:
            assert metric_id not in ids

    def test_html_report_renders_migrated_metric_cards_with_svg_not_unavailable(self, analysis_result):
        from cv_pipeline.html_report import build_html

        html = build_html(analysis_result)
        assert "<!doctype html>" in html.lower()
        for metric_id in MIGRATED_ALL:
            heading_anchor = f'id="metric-{metric_id}-heading"'
            assert heading_anchor in html, f"{metric_id} card missing from HTML"
        # every migrated metric's card must show a real SVG, not the
        # "unavailable" fallback -- can't isolate per-card substrings from
        # the flat HTML string, so assert the unavailable count is small
        # enough that it can only be the 2 genuinely-unmigrated metrics
        # (golden_ratio_face, nose_mouth_width_ratio) plus any experimental/
        # low-confidence metric that failed to resolve on this photo.
        unavailable_count = html.count("Визуальная аннотация недоступна")
        svg_count = html.count('class="annotation-svg"')
        assert svg_count >= len(MIGRATED_ALL)
        assert unavailable_count <= len(NOT_MIGRATED) + 3  # small slack for unrelated unresolved metrics

    def test_html_still_labels_informational_metrics_as_not_scored(self, analysis_result):
        from cv_pipeline.html_report import build_html

        html = build_html(analysis_result)
        assert "Дополнительные показатели" in html
        assert "Не входят в итоговую оценку" in html

    def test_pdf_renderer_still_works_with_new_annotations_present(self, analysis_result, tmp_path):
        from cv_pipeline.report_renderer import PdfReportRenderer

        output_path = tmp_path / "phase6a_report.pdf"
        rendered = PdfReportRenderer().render(analysis_result, output_path)
        assert rendered.format == "pdf"
        assert output_path.exists()
        assert output_path.stat().st_size > 0
