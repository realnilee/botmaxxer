"""Phase 24: front-view geometry calibration & annotation accuracy audit.

Mirrors the audit discipline Phase 23 applied to profile: for every front
metric, verify (A) the formula measures what it claims, (B) the reference
points sit anatomically where they should, and (C) the annotation draws
EXACTLY the geometry the formula uses -- never "looks plausible" accepted
on faith. See docs/06_face_engine_redesign.md sec.34 for the full audit
(mirror-invariance, roll-stability, and real headless-Chrome screenshots
that caught and confirmed the fix for the eye-corner label collision bug
this file also guards against).
"""
from pathlib import Path

import numpy as np
import pytest

from cv_pipeline.annotation import build_annotation, build_annotations
from cv_pipeline.reference_points import resolve_reference_points

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)

_FRONT_SCORED = ("facial_symmetry", "canthal_tilt", "skin_homogeneity")
_FRONT_INFORMATIONAL_ANNOTATED = (
    "facial_thirds", "midface_ratio", "fwhr", "eye_spacing_ratio", "jaw_to_face_width_ratio", "lip_ratio",
)
_FRONT_INFORMATIONAL_NO_ANNOTATION = ("nose_mouth_width_ratio",)
# Phase 27: promoted into scoring AND given a real annotation (see the Phase
# 27 report) -- no longer belongs in either tuple above.
_FRONT_GOLDEN_RATIO = ("golden_ratio_face",)


@requires_real_assets
class TestFrontOnRealPhoto:
    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    @pytest.fixture(scope="class")
    def front_data(self, extractor):
        import cv2

        from cv_pipeline.image_io import load_image_bgr
        from cv_pipeline.pipeline import analyze_face_photo

        image_bgr = load_image_bgr(PHOTOS_DIR / "front.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        detection = extractor.extract(rgb)
        result = analyze_face_photo(image_bgr, "front", extractor)
        landmarks_px = detection.pixel_coords()
        points = resolve_reference_points(landmarks_px, view="front")
        return result.analysis.metrics, points, landmarks_px

    # -----------------------------------------------------------------
    # 1. Real-photo smoke test through the full production chain
    # -----------------------------------------------------------------

    def test_front_photo_passes_full_production_chain(self, extractor):
        """REAL PHOTO (test_photos/front.jpg): decode -> quality gate ->
        landmarks -> reference points -> measurements -> scoring ->
        annotation -> HTML, exactly the chain a live Telegram upload goes
        through."""
        from cv_pipeline.analyze import analyze_face
        from cv_pipeline.html_report import build_html
        from cv_pipeline.image_io import load_image_bgr

        front = load_image_bgr(PHOTOS_DIR / "front.jpg")
        result = analyze_face(front, None, extractor=extractor)
        assert result.front_photo is not None and not result.front_photo.rejected
        assert result.psl is not None and result.psl.score_0_100 is not None
        html_text = build_html(result)
        assert "<svg" in html_text
        assert "annotation-zoom-trigger" in html_text

    # -----------------------------------------------------------------
    # 2. Reference-point anatomical sanity (A+B: formula target + point location)
    # -----------------------------------------------------------------

    def test_eye_left_is_the_subjects_own_left_eye_not_image_left(self, front_data):
        """MediaPipe's own LEFT_EYE_INDICES convention is anatomical
        (subject's own left), which for a front-facing selfie is the
        IMAGE-RIGHT side. Confirmed on the real photo, not assumed."""
        _metrics, points, _lm = front_data
        assert points.eye_left_inner[0] > points.midline_x
        assert points.eye_right_inner[0] < points.midline_x

    def test_inner_canthus_is_closer_to_midline_than_outer_canthus(self, front_data):
        """Anatomical sanity: the INNER corner of each eye must be closer
        to the facial midline than the OUTER corner -- if these were
        swapped, canthal_tilt/eye_spacing_ratio would measure backwards."""
        _metrics, points, _lm = front_data
        assert abs(points.eye_left_inner[0] - points.midline_x) < abs(points.eye_left_outer[0] - points.midline_x)
        assert abs(points.eye_right_inner[0] - points.midline_x) < abs(points.eye_right_outer[0] - points.midline_x)

    def test_chin_menton_sits_below_mouth_and_brow_sits_above_eyes(self, front_data):
        """Coarse but real anatomical sanity check (y grows downward)."""
        _metrics, points, _lm = front_data
        assert points.chin_menton[1] > points.lip_bottom[1] > points.lip_top[1]
        assert points.brow_left[1] < points.eye_left_inner[1]
        assert points.brow_right[1] < points.eye_right_inner[1]

    def test_jaw_points_sit_on_the_lower_face_not_inside_the_cheek(self, front_data):
        """Phase 24 sec.13: jaw_left/right must be in the LOWER portion of
        the face (below the eyes, at/below cheekbone height), not floating
        somewhere mid-cheek."""
        _metrics, points, _lm = front_data
        assert points.jaw_left[1] > points.eye_left_inner[1]
        assert points.jaw_right[1] > points.eye_right_inner[1]
        assert points.jaw_left[1] > points.cheekbone_left[1]
        assert points.jaw_right[1] > points.cheekbone_right[1]

    def test_cheekbone_sits_below_the_eye_not_at_temple_height(self, front_data):
        """Phase 30 regression guard: cheekbone_left/right used to be
        resolved via a band-extreme search on the sparse FACE_OVAL_INDICES
        contour (0.35-0.55 of face height), which on real user-uploaded
        photos was found to land near the temple/outer-eye-corner instead
        of the true zygomatic prominence -- see reference_points.py's
        CHEEKBONE_LEFT_INDEX/CHEEKBONE_RIGHT_INDEX docstring for the fix
        (fixed mesh landmarks 116/345, verified as an exact mirror pair via
        MediaPipe's own canonical_face_model.obj topology). This test
        locks in the anatomical ordering that was previously violated:
        the cheekbone must sit clearly BELOW the eye's lower rim, not
        level with or above it."""
        _metrics, points, _lm = front_data
        eye_left_bottom_y = max(points.eye_left_inner[1], points.eye_left_outer[1])
        eye_right_bottom_y = max(points.eye_right_inner[1], points.eye_right_outer[1])
        assert points.cheekbone_left[1] > eye_left_bottom_y
        assert points.cheekbone_right[1] > eye_right_bottom_y
        # and it must still sit clearly above the jaw -- the two points
        # collapsing together would be the OTHER failure mode this phase's
        # bug report described.
        assert points.cheekbone_left[1] < points.jaw_left[1]
        assert points.cheekbone_right[1] < points.jaw_right[1]

    # -----------------------------------------------------------------
    # 3. Mirror invariance (symmetry) + left/right swap
    # -----------------------------------------------------------------

    def test_symmetric_front_ratios_are_mirror_invariant(self, extractor):
        """SYNTHETIC VARIANT (horizontal mirror of the real front.jpg):
        every front metric that compares a left/right pair must produce
        the mathematically identical value on the mirrored image -- a
        real difference would mean the formula has a hidden left/right
        bias, not a genuine face asymmetry (mirroring removes any real
        asymmetry's directionality but not its magnitude)."""
        import cv2

        from cv_pipeline.image_io import load_image_bgr
        from cv_pipeline.metric_registry import (
            _raw_canthal_tilt, _raw_eye_spacing_ratio, _raw_facial_thirds,
            _raw_fwhr, _raw_jaw_to_face_width_ratio, _raw_lip_ratio, _raw_midface_ratio,
        )

        image_bgr = load_image_bgr(PHOTOS_DIR / "front.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        lm = extractor.extract(rgb).pixel_coords()
        mirrored = lm.copy()
        axis_x = float(lm[:, 0].mean())
        mirrored[:, 0] = 2 * axis_x - lm[:, 0]

        points_orig = resolve_reference_points(lm, view="front")
        points_mirror = resolve_reference_points(mirrored, view="front")

        for fn in (_raw_canthal_tilt, _raw_eye_spacing_ratio, _raw_jaw_to_face_width_ratio,
                   _raw_lip_ratio, _raw_facial_thirds, _raw_midface_ratio, _raw_fwhr):
            v_orig = fn(points_orig, lm, image_bgr)
            v_mirror = fn(points_mirror, mirrored, image_bgr)
            assert v_orig == pytest.approx(v_mirror, abs=1e-6), f"{fn.__name__} is not mirror-invariant"

    def test_eye_sides_swap_correctly_under_mirroring(self, extractor):
        """SYNTHETIC VARIANT: after a horizontal mirror, eye_left_inner
        must land where eye_right_inner used to be (sides genuinely swap,
        not just get relabeled) -- proves the left/right assignment is
        derived from actual geometry each time, not cached/hardcoded."""
        import cv2

        from cv_pipeline.image_io import load_image_bgr

        image_bgr = load_image_bgr(PHOTOS_DIR / "front.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        lm = extractor.extract(rgb).pixel_coords()
        mirrored = lm.copy()
        axis_x = float(lm[:, 0].mean())
        mirrored[:, 0] = 2 * axis_x - lm[:, 0]

        points_orig = resolve_reference_points(lm, view="front")
        points_mirror = resolve_reference_points(mirrored, view="front")
        assert points_orig.eye_left_inner[0] > points_orig.midline_x
        assert points_mirror.eye_left_inner[0] < points_mirror.midline_x

    # -----------------------------------------------------------------
    # 4. Roll stability (no discrete jumps)
    # -----------------------------------------------------------------

    @pytest.mark.parametrize("degrees", [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    def test_front_metrics_stable_under_small_roll(self, extractor, degrees):
        """SYNTHETIC VARIANT (±1-3 deg rotation of the real front.jpg):
        front reference points go through align_roll BEFORE resolution
        (unlike profile, which deliberately skips it -- see pipeline.py),
        so front should be near-perfectly stable, not just "not radically
        different". Verified empirically at ~0.0000 delta before locking
        in this tolerance -- not a guess."""
        from cv_pipeline.alignment import align_roll, rotation_matrix_2d
        from cv_pipeline.metric_registry import _raw_canthal_tilt, _raw_facial_thirds, _raw_midface_ratio

        import cv2

        from cv_pipeline.image_io import load_image_bgr

        image_bgr = load_image_bgr(PHOTOS_DIR / "front.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        lm = extractor.extract(rgb).pixel_coords()
        center = lm[:, :2].mean(axis=0)

        base_points = resolve_reference_points(align_roll(lm).landmarks_px, view="front")
        base_canthal = _raw_canthal_tilt(base_points, lm, image_bgr)
        base_thirds = _raw_facial_thirds(base_points, lm, image_bgr)
        base_midface = _raw_midface_ratio(base_points, lm, image_bgr)

        rot = rotation_matrix_2d(degrees)
        rotated = lm.copy()
        rotated[:, :2] = (lm[:, :2] - center) @ rot.T + center
        aligned = align_roll(rotated).landmarks_px
        points = resolve_reference_points(aligned, view="front")

        assert _raw_canthal_tilt(points, rotated, image_bgr) == pytest.approx(base_canthal, abs=0.05)
        assert _raw_facial_thirds(points, rotated, image_bgr) == pytest.approx(base_thirds, abs=0.01)
        assert _raw_midface_ratio(points, rotated, image_bgr) == pytest.approx(base_midface, abs=0.01)

    def test_jaw_and_cheekbone_points_do_not_jump_under_small_roll(self, extractor):
        """Same pattern as the profile ramus_ref/gonion stability guard
        (Phase 23) -- front's band-based points (jaw/cheekbone/forehead)
        must not discretely jump for a 2-degree roll, now that they go
        through align_roll first."""
        from cv_pipeline.alignment import align_roll, rotation_matrix_2d

        import cv2

        from cv_pipeline.image_io import load_image_bgr

        image_bgr = load_image_bgr(PHOTOS_DIR / "front.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        lm = extractor.extract(rgb).pixel_coords()
        center = lm[:, :2].mean(axis=0)

        base_points = resolve_reference_points(align_roll(lm).landmarks_px, view="front")
        rot = rotation_matrix_2d(2.0)
        rotated = lm.copy()
        rotated[:, :2] = (lm[:, :2] - center) @ rot.T + center
        points = resolve_reference_points(align_roll(rotated).landmarks_px, view="front")

        for name in ("jaw_left", "jaw_right", "cheekbone_left", "cheekbone_right", "forehead_left", "forehead_right"):
            shift = float(np.linalg.norm(getattr(points, name) - getattr(base_points, name)))
            assert shift < 20.0, f"{name} jumped {shift:.1f}px under a 2-degree rotation"

    # -----------------------------------------------------------------
    # 5. Annotation <-> formula consistency (C)
    # -----------------------------------------------------------------

    @pytest.mark.parametrize("metric_id", _FRONT_SCORED + _FRONT_INFORMATIONAL_ANNOTATED + _FRONT_GOLDEN_RATIO)
    def test_front_metric_gets_an_annotation_with_matching_points(self, front_data, metric_id):
        metrics, points, landmarks_px = front_data
        metric = next((m for m in metrics if m.metric_id == metric_id), None)
        assert metric is not None, f"{metric_id} produced no MetricResult on the front test photo"
        annotation = build_annotation(metric_id, metric, points, landmarks_px)
        assert annotation is not None, f"{metric_id} should have a resolvable annotation"
        assert annotation.points or annotation.region_points

    def test_canthal_tilt_annotation_draws_exactly_the_two_eye_lines_the_formula_uses(self, front_data):
        metrics, points, landmarks_px = front_data
        metric = next(m for m in metrics if m.metric_id == "canthal_tilt")
        annotation = build_annotation("canthal_tilt", metric, points, landmarks_px)
        assert set(annotation.lines) == {("eye_left_inner", "eye_left_outer"), ("eye_right_inner", "eye_right_outer")}
        assert annotation.line_roles == ("primary", "primary")

    def test_eye_spacing_ratio_annotation_shows_gap_and_both_eye_widths(self, front_data):
        """ratio = gap / avg(eye widths) -- the annotation must show the
        gap segment AND both denominator segments, not just one."""
        metrics, points, landmarks_px = front_data
        metric = next(m for m in metrics if m.metric_id == "eye_spacing_ratio")
        annotation = build_annotation("eye_spacing_ratio", metric, points, landmarks_px)
        assert ("eye_left_inner", "eye_right_inner") in annotation.lines  # the gap (numerator)
        assert ("eye_left_inner", "eye_left_outer") in annotation.lines  # left eye width (denominator component)
        assert ("eye_right_inner", "eye_right_outer") in annotation.lines  # right eye width (denominator component)
        assert annotation.line_roles[0] == "primary"
        assert annotation.line_roles[1] == "reference" and annotation.line_roles[2] == "reference"

    def test_facial_thirds_annotation_matches_the_two_segments_the_formula_compares(self, front_data):
        """_raw_facial_thirds computes upper=|subnasale.y-brow.y| /
        lower=|chin_menton.y-subnasale.y| -- the annotation must show
        EXACTLY those two segments (brow->subnasale, subnasale->chin),
        via the SAME brow_top_field() side selection the formula uses."""
        from cv_pipeline.metric_registry import brow_top_field

        metrics, points, landmarks_px = front_data
        metric = next(m for m in metrics if m.metric_id == "facial_thirds")
        annotation = build_annotation("facial_thirds", metric, points, landmarks_px)
        brow_field = brow_top_field(points)
        assert (brow_field, "subnasale") in annotation.lines
        assert ("subnasale", "chin_menton") in annotation.lines

    def test_midface_ratio_annotation_matches_width_and_height_segments(self, front_data):
        """_raw_midface_ratio = width(cheekbone L-R) / height(subnasale-brow)."""
        from cv_pipeline.metric_registry import brow_top_field

        metrics, points, landmarks_px = front_data
        metric = next(m for m in metrics if m.metric_id == "midface_ratio")
        annotation = build_annotation("midface_ratio", metric, points, landmarks_px)
        brow_field = brow_top_field(points)
        assert ("cheekbone_left", "cheekbone_right") in annotation.lines
        assert (brow_field, "subnasale") in annotation.lines

    def test_jaw_to_face_width_ratio_annotation_matches_both_widths(self, front_data):
        metrics, points, landmarks_px = front_data
        metric = next(m for m in metrics if m.metric_id == "jaw_to_face_width_ratio")
        annotation = build_annotation("jaw_to_face_width_ratio", metric, points, landmarks_px)
        assert ("jaw_left", "jaw_right") in annotation.lines
        assert ("cheekbone_left", "cheekbone_right") in annotation.lines

    def test_lip_ratio_annotation_uses_lip_seam_not_mouth_width(self, front_data):
        """Regression guard for the Phase 23 fix (found on a profile
        fixture but the bug/fix applies identically to front, since
        lip_ratio is a front-view metric) -- must never regress back to
        drawing mouth_left<->mouth_right."""
        metrics, points, landmarks_px = front_data
        metric = next(m for m in metrics if m.metric_id == "lip_ratio")
        annotation = build_annotation("lip_ratio", metric, points, landmarks_px)
        assert ("mouth_left", "mouth_right") not in annotation.lines
        assert ("lip_top", "lip_seam_center") in annotation.lines
        assert ("lip_seam_center", "lip_bottom") in annotation.lines

    def test_nose_mouth_ratio_correctly_gets_no_annotation(self, front_data):
        """Phase 6A product decision (still true for this one metric):
        nose_mouth_width_ratio needs a point concept with no honest
        FaceReferencePoints equivalent -- must stay annotation-less, never a
        fake/approximate one. golden_ratio_face used to be in this same
        bucket but was migrated in Phase 27 -- see test_front_metric_gets_an_
        annotation_with_matching_points[golden_ratio_face] instead."""
        metrics, points, landmarks_px = front_data
        for metric_id in _FRONT_INFORMATIONAL_NO_ANNOTATION:
            metric = next(m for m in metrics if m.metric_id == metric_id)
            assert build_annotation(metric_id, metric, points, landmarks_px) is None

    # -----------------------------------------------------------------
    # 6. Labels: no raw internal identifiers, real Russian anatomy terms
    # -----------------------------------------------------------------

    def test_no_front_annotation_point_shows_a_raw_internal_name_as_its_label(self, front_data):
        metrics, points, landmarks_px = front_data
        annotations = build_annotations(metrics, points, landmarks_px)
        front_annotations = [a for a in annotations if a.view == "front"]
        assert front_annotations, "expected at least one front annotation on the real photo"
        checked_any_point = False
        for annotation in front_annotations:
            for p in annotation.points:
                checked_any_point = True
                assert p.label_ru, f"{annotation.metric_id}: point {p.name!r} has no Russian label"
                assert p.label_ru != p.name
                assert "_" not in p.label_ru, f"{annotation.metric_id}: label {p.label_ru!r} looks like a raw identifier"
        assert checked_any_point


# ---------------------------------------------------------------------------
# 7. Informational-metric UX wording (Phase 23 fix, re-verified for front)
# ---------------------------------------------------------------------------


def test_front_informational_metric_shows_explanatory_badge_not_bare_not_scored():
    from cv_pipeline.html_report import build_html
    from tests._presentation_fixtures import empty_result, make_metric

    result = empty_result(metrics=(
        make_metric(metric_id="midface_ratio", display_name="Мидфейс", scored=False, normalized_score=None, category="structural", annotation_id=None),
    ))
    html_text = build_html(result)
    assert "Информационный показатель" in html_text
    assert "не оценивается" not in html_text


# ---------------------------------------------------------------------------
# 8. Historical-analysis + no-mutation + no-profile-regression guards
# ---------------------------------------------------------------------------


def test_front_annotation_survives_historical_deserialization():
    """Same forward-compat guarantee Phase 23 verified for profile
    (gonial_angle) -- must also hold for a front metric's stored record."""
    from cv_pipeline.analysis_schema import _reconstruct
    from cv_pipeline.presentation_types import Annotation

    old_shape_dict = {
        "annotation_id": "annotation:canthal_tilt", "metric_id": "canthal_tilt", "view": "front",
        "points": [
            {"name": "eye_left_inner", "x": 10.0, "y": 20.0},
            {"name": "eye_left_outer", "x": 40.0, "y": 22.0},
        ],
        "lines": [["eye_left_inner", "eye_left_outer"]], "region_indices": [],
        "label": "Кантальный тилт", "visualization_type": "angle", "confidence": "high", "dependency_group_id": None,
    }
    rebuilt = _reconstruct(old_shape_dict, Annotation, path="Annotation")
    assert rebuilt.points[0].label_ru == ""
    assert rebuilt.line_roles == ()


@requires_real_assets
def test_build_annotation_does_not_mutate_reference_points(front_data=None):
    """FaceReferencePoints is a frozen dataclass -- build_annotation must
    never attempt to write to it (would raise FrozenInstanceError if it
    tried, but assert the object identity/equality holds as an explicit
    guard)."""
    import cv2

    from cv_pipeline.image_io import load_image_bgr
    from cv_pipeline.landmarks import FaceLandmarkExtractor
    from cv_pipeline.pipeline import analyze_face_photo

    with FaceLandmarkExtractor() as extractor:
        image_bgr = load_image_bgr(PHOTOS_DIR / "front.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        detection = extractor.extract(rgb)
        result = analyze_face_photo(image_bgr, "front", extractor)
    landmarks_px = detection.pixel_coords()
    points_before = resolve_reference_points(landmarks_px, view="front")
    points_reference = resolve_reference_points(landmarks_px, view="front")
    build_annotations(result.analysis.metrics, points_before, landmarks_px)
    assert np.array_equal(points_before.eye_left_inner, points_reference.eye_left_inner)
    assert np.array_equal(points_before.chin_menton, points_reference.chin_menton)


@requires_real_assets
def test_profile_gonial_angle_geometry_unaffected_by_this_phase():
    """Regression guard: Phase 24 touched html_report.py's label-placement
    code (shared by front AND profile annotations) -- confirm the Phase 23
    gonial_angle fix (single real side, ramus above gonion) still holds."""
    import cv2

    from cv_pipeline.image_io import load_image_bgr
    from cv_pipeline.landmarks import FaceLandmarkExtractor
    from cv_pipeline.metric_registry import _raw_gonial_angle

    with FaceLandmarkExtractor(model_path=MODEL_PATH) as extractor:
        image_bgr = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        lm = extractor.extract(rgb).pixel_coords()
    points = resolve_reference_points(lm, view="profile")
    posterior_is_left = points.nose_tip[0] > points.midline_x
    ramus = points.ramus_ref_left if posterior_is_left else points.ramus_ref_right
    gonion = points.gonion_left if posterior_is_left else points.gonion_right
    assert ramus[1] < gonion[1]
    angle = _raw_gonial_angle(points, lm, image_bgr)
    assert 100.0 < angle < 140.0  # sane jaw-angle range, not a degenerate/garbage value
