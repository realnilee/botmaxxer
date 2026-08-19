from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_pipeline.reference_points import resolve_reference_points

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


@requires_real_assets
class TestOnRealPhotos:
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

    def test_front_basic_layout(self, extractor):
        lm = self._landmarks(extractor, "front.jpg")
        points = resolve_reference_points(lm, view="front")
        assert points.eye_left_center[0] != points.eye_right_center[0]
        assert points.mouth_left[0] < points.mouth_right[0]
        # chin sits below the brows in image coordinates (y grows downward)
        assert points.chin_menton[1] > points.brow_left[1]
        assert points.chin_menton[1] > points.brow_right[1]

    def test_profile_menton_and_pogonion_are_different_points(self, extractor):
        """Regression test for the Phase 2 finding: the pre-redesign code
        used a single 'chin = oval max-y' point for both vertical-proportion
        AND projection metrics. Empirically (see docs/06_face_engine_redesign.md
        sec.3 / chat history) these are different landmarks on a real profile
        photo -- this test guards against silently collapsing them back into
        one point in a future edit."""
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        assert points.chin_pogonion is not None
        dist = np.linalg.norm(points.chin_menton - points.chin_pogonion)
        assert dist > 20.0  # meaningfully different points, not just float noise

    def test_profile_glabella_sits_above_subnasale(self, extractor):
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        assert points.glabella[1] < points.subnasale[1]
        assert points.nasion[1] < points.subnasale[1]

    def test_lip_and_nose_points_do_not_jump_under_small_roll(self, extractor):
        """Regression test for a Phase 3.5 finding: lip_top/nose_tip/subnasale
        used raw argmin/argmax point selection, which could DISCONTINUOUSLY
        jump to a different landmark under a tiny synthetic roll perturbation
        (confirmed on the real profile photo: lip_top jumped 29px for a
        2-degree rotation that should move any single rigid point ~2-3px at
        that radius, producing a ~49-degree nasolabial_angle artifact). Fixed
        by switching these points to robust_extreme_point (top-3 mean). This
        test asserts the fix: a small rotation must move these points only a
        physically-plausible small amount, not jump discontinuously."""
        from cv_pipeline.alignment import rotation_matrix_2d

        lm = self._landmarks(extractor, "profile.jpg")
        center = lm[:, :2].mean(axis=0)
        rot = rotation_matrix_2d(2.0)
        rotated = lm.copy()
        rotated[:, :2] = (lm[:, :2] - center) @ rot.T + center

        before = resolve_reference_points(lm, view="profile")
        after = resolve_reference_points(rotated, view="profile")

        for name in ("nose_tip", "subnasale", "lip_top", "lip_bottom", "mouth_left", "mouth_right"):
            p0 = getattr(before, name)
            p1 = getattr(after, name)
            radius = float(np.linalg.norm(p0 - center))
            expected_max_shift = radius * np.sin(np.radians(2.0)) * 3.0  # generous slack over the pure-rotation shift
            actual_shift = float(np.linalg.norm(p1 - p0))
            assert actual_shift < expected_max_shift + 5.0, f"{name} jumped {actual_shift:.1f}px (expected <~{expected_max_shift:.1f}px) under a 2-degree rotation"

    def test_profile_reference_points_are_direction_invariant(self, extractor):
        """A profile photo mirrored left-to-right is still a valid profile of
        the same face facing the other way -- pogonion/labiomental_sulcus
        resolution must not silently assume 'anterior = increasing x'."""
        lm = self._landmarks(extractor, "profile.jpg")
        mirrored = lm.copy()
        axis_x = float(lm[:, 0].mean())
        mirrored[:, 0] = 2 * axis_x - lm[:, 0]

        original = resolve_reference_points(lm, view="profile")
        flipped = resolve_reference_points(mirrored, view="profile")

        assert original.chin_pogonion is not None and flipped.chin_pogonion is not None
        # the anterior-most point should still sit on the SAME side as the
        # (now-mirrored) nose tip relative to the oval center, in both cases
        orig_oval_center_x = (original.forehead_left[0] + original.forehead_right[0]) / 2
        flip_oval_center_x = (flipped.forehead_left[0] + flipped.forehead_right[0]) / 2
        orig_nose_side = np.sign(original.nose_tip[0] - orig_oval_center_x)
        orig_pogonion_side = np.sign(original.chin_pogonion[0] - orig_oval_center_x)
        flip_nose_side = np.sign(flipped.nose_tip[0] - flip_oval_center_x)
        flip_pogonion_side = np.sign(flipped.chin_pogonion[0] - flip_oval_center_x)
        assert orig_nose_side == orig_pogonion_side
        assert flip_nose_side == flip_pogonion_side
        assert orig_nose_side == -flip_nose_side

    # -----------------------------------------------------------------
    # Phase 23 (docs/06_face_engine_redesign.md sec.33): gonion/ramus_ref
    # geometry fix -- see cv_pipeline/reference_points.py's own docstring
    # for the diagnostic (a real profile photo's ramus_ref, under the old
    # "closest to a fixed 35%-down eye-level height" rule, landed at
    # brow/upper-cheek height, nowhere near the ear/ramus region).
    # -----------------------------------------------------------------

    def test_ramus_ref_sits_above_gonion_on_the_real_side(self, extractor):
        """The side actually used by the score (see
        metric_registry._raw_gonial_angle) must have its ramus_ref ABOVE
        gonion (closer to the ear) -- not at a fixed fraction of face
        height that happens to land at brow level."""
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        posterior_is_left = points.nose_tip[0] > points.midline_x
        ramus = points.ramus_ref_left if posterior_is_left else points.ramus_ref_right
        gonion = points.gonion_left if posterior_is_left else points.gonion_right
        assert ramus[1] < gonion[1]

    def test_gonion_and_ramus_ref_are_never_the_same_point(self, extractor):
        """Regression guard for a degenerate case found while fixing this:
        if the ramus band has no candidates, a naive fallback to 'the whole
        side' could re-select gonion's own point, making the ramus arm of
        the gonial angle a zero-length vector (angle_at_vertex raises)."""
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        for side in ("left", "right"):
            ramus = getattr(points, f"ramus_ref_{side}")
            gonion = getattr(points, f"gonion_{side}")
            assert not np.array_equal(ramus, gonion), f"ramus_ref_{side} degenerated to gonion_{side}"

    def test_gonial_angle_geometry_is_stable_under_small_roll(self, extractor):
        """Same pattern as test_lip_and_nose_points_do_not_jump_under_small_roll
        above, applied to gonion/ramus_ref.

        HONEST LIMITATION (found while writing this test, see the k=8
        comment in reference_points.py's _gonion): with only ~10 oval
        points in the candidate pool for these two, a hard pass/fail on
        "physically-plausible pure-rotation shift" (the
        tolerance the lip_top/nose_tip version of this test uses) is not
        achievable -- points near the band-mask boundary can still cross
        in/out of the candidate pool itself as the face rolls, which no
        amount of top-k averaging fixes. Raising k from 3 to 8 measurably
        HALVED the jump on the side that's actually used (was 87-95px, now
        capped well under 60px) -- this test locks in that improvement and
        documents the honest remaining ceiling, rather than asserting a
        tighter bound the geometry can't actually meet.

        Only the POSTERIOR side (the one _raw_gonial_angle and the
        annotation actually use, see that function's docstring) is
        checked -- the anterior side's gonion/ramus_ref land on the
        occluded far side's collapsed-mesh artifacts (confirmed: a
        22-degree gap between the two sides' angles), so their stability
        is not meaningful and was never tuned for."""
        from cv_pipeline.alignment import rotation_matrix_2d

        lm = self._landmarks(extractor, "profile.jpg")
        center = lm[:, :2].mean(axis=0)
        rot = rotation_matrix_2d(2.0)
        rotated = lm.copy()
        rotated[:, :2] = (lm[:, :2] - center) @ rot.T + center

        before = resolve_reference_points(lm, view="profile")
        after = resolve_reference_points(rotated, view="profile")
        posterior_is_left = before.nose_tip[0] > before.midline_x
        suffix = "left" if posterior_is_left else "right"

        for name in (f"gonion_{suffix}", f"ramus_ref_{suffix}"):
            p0, p1 = getattr(before, name), getattr(after, name)
            actual_shift = float(np.linalg.norm(p1 - p0))
            assert actual_shift < 60.0, f"{name} jumped {actual_shift:.1f}px under a 2-degree rotation (k=8 ceiling is ~50px on the real test photo)"

    def test_gonial_angle_mirrors_correctly_for_the_opposite_facing_direction(self, extractor):
        """A profile mirrored left-to-right is a valid profile facing the
        other way -- metric_registry._raw_gonial_angle's side selection
        (nose_tip vs midline_x) must produce the mathematically identical
        angle either way, not silently assume one facing direction."""
        from cv_pipeline.metric_registry import _raw_gonial_angle

        lm = self._landmarks(extractor, "profile.jpg")
        mirrored = lm.copy()
        axis_x = float(lm[:, 0].mean())
        mirrored[:, 0] = 2 * axis_x - lm[:, 0]

        original = resolve_reference_points(lm, view="profile")
        flipped = resolve_reference_points(mirrored, view="profile")
        angle_original = _raw_gonial_angle(original, lm, None)
        angle_flipped = _raw_gonial_angle(flipped, mirrored, None)
        assert angle_original == pytest.approx(angle_flipped, abs=1e-6)


def test_resolve_reference_points_smoke_on_synthetic_front_face():
    """Coarse synthetic sanity check (no real model needed) -- mainly guards
    against a crash/exception on a well-formed, if geometrically crude,
    front-facing landmark cloud."""
    from cv_pipeline.landmarks import (
        FACE_OVAL_INDICES,
        LEFT_EYE_INDICES,
        LEFT_EYEBROW_INDICES,
        LIPS_INDICES,
        NOSE_INDICES,
        RIGHT_EYE_INDICES,
        RIGHT_EYEBROW_INDICES,
    )

    max_idx = max(
        FACE_OVAL_INDICES + LEFT_EYE_INDICES + RIGHT_EYE_INDICES + LEFT_EYEBROW_INDICES
        + RIGHT_EYEBROW_INDICES + NOSE_INDICES + LIPS_INDICES
    )
    lm = np.zeros((max_idx + 1, 3))

    n = len(FACE_OVAL_INDICES)
    for i, idx in enumerate(FACE_OVAL_INDICES):
        angle = 2 * np.pi * i / n
        lm[idx] = [200 + 150 * np.cos(angle), 250 + 200 * np.sin(angle), 0]

    for idx in LEFT_EYEBROW_INDICES:
        lm[idx] = [140, 150, 0]
    for idx in RIGHT_EYEBROW_INDICES:
        lm[idx] = [260, 150, 0]
    for idx in LEFT_EYE_INDICES:
        lm[idx] = [140, 180, 0]
    for idx in RIGHT_EYE_INDICES:
        lm[idx] = [260, 180, 0]
    for i, idx in enumerate(NOSE_INDICES):
        lm[idx] = [200 + (i % 3), 220 + i * 3, 0]
    for i, idx in enumerate(LIPS_INDICES):
        lm[idx] = [180 + (i % 20) * 2, 340 + (i % 5), 0]

    points = resolve_reference_points(lm, view="front")
    assert points.eye_left_center is not None
    assert points.chin_menton[1] > points.eye_left_center[1]
