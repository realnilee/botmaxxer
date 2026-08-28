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

    def test_profile_brow_uses_fixed_landmarks_not_the_front_view_method(self, extractor):
        """Phase 31 (71/75-photo human-annotation ground truth, same as
        gonion's fix): brow_left/right on PROFILE used to be
        argmin(y)-over-eyebrow-arch (no top-k averaging, same instability
        class Phase 3.5 already fixed for lip_top) -- median error 16.2%
        of face height vs. a human's click, systematically too anterior
        (toward the nose). Landmark 52/282 (BROW_ANTERIOR_INDEX/
        BROW_POSTERIOR_INDEX) reduced this to 10.4%. This checks the fixed
        landmarks are actually being read on profile view, not silently
        falling back to the old eyebrow-arch method."""
        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        from cv_pipeline.reference_points import BROW_ANTERIOR_INDEX, BROW_POSTERIOR_INDEX

        expected_anterior = lm[BROW_ANTERIOR_INDEX, :2]
        expected_posterior = lm[BROW_POSTERIOR_INDEX, :2]
        actual_points = {tuple(points.brow_left), tuple(points.brow_right)}
        expected_points = {tuple(expected_anterior), tuple(expected_posterior)}
        assert actual_points == expected_points, (
            "profile-view brow_left/brow_right must be exactly landmarks "
            f"{BROW_ANTERIOR_INDEX}/{BROW_POSTERIOR_INDEX}, not derived from "
            "LEFT_EYEBROW_INDICES/RIGHT_EYEBROW_INDICES (that's the front-view-only method)"
        )

    def test_profile_brow_side_assignment_matches_anterior_sign(self, extractor):
        """The specific side assignment (which of brow_left/brow_right gets
        the anterior landmark) must track anterior_sign, mirroring nose_tip
        -- not a fixed image-space convention. Verified 100% accurate
        against human clicks on all 75 annotated photos (see git history
        for the calibration script) -- this locks in the direction so a
        future refactor can't silently flip it back (a real bug caught
        during this same calibration pass: the first implementation had
        the assignment backwards)."""
        from cv_pipeline.reference_points import BROW_ANTERIOR_INDEX

        lm = self._landmarks(extractor, "profile.jpg")
        points = resolve_reference_points(lm, view="profile")
        anterior_landmark = lm[BROW_ANTERIOR_INDEX, :2]

        nose_tip_x = float(points.nose_tip[0])
        midline_x = points.midline_x
        if nose_tip_x > midline_x:
            assert np.array_equal(points.brow_right, anterior_landmark)
        else:
            assert np.array_equal(points.brow_left, anterior_landmark)

    def test_front_brow_still_uses_the_per_side_eyebrow_arch_method(self, extractor):
        """FRONT view must be completely unaffected by the profile-only
        fixed-landmark fix -- both brows are independently visible and
        meaningful on a front photo (facial_thirds/midface_ratio/fwhr all
        depend on both simultaneously, view="front" in metric_registry.py),
        so brow_left/right there must still come from LEFT_EYEBROW_INDICES/
        RIGHT_EYEBROW_INDICES, not the profile-only BROW_ANTERIOR_INDEX/
        BROW_POSTERIOR_INDEX pair (which represents "whichever brow the
        camera can see", a concept that doesn't apply when both are visible)."""
        from cv_pipeline.reference_points import BROW_ANTERIOR_INDEX, BROW_POSTERIOR_INDEX

        lm = self._landmarks(extractor, "front.jpg")
        points = resolve_reference_points(lm, view="front")
        fixed_landmark_points = {tuple(lm[BROW_ANTERIOR_INDEX, :2]), tuple(lm[BROW_POSTERIOR_INDEX, :2])}
        actual_points = {tuple(points.brow_left), tuple(points.brow_right)}
        assert actual_points != fixed_landmark_points, (
            "front-view brow_left/brow_right must come from the per-side "
            "eyebrow-arch argmin(y) method, not the profile-only fixed landmarks"
        )

    def test_profile_labiomental_sulcus_correction_is_direction_invariant(self, extractor):
        """Phase 31 (same 74-photo human-annotation ground truth as gonion/
        brow): the raw 'most concave point in the lip-to-chin band' search
        found a point that was correct in y (median dy=+1.4% of face
        height) but consistently too far POSTERIOR in x -- median dx=-10.8%
        of face height on ALL 74 photos, no exceptions. A fixed anterior
        correction of 0.13*face_width (see
        _LABIOMENTAL_SULCUS_ANTERIOR_CORRECTION_FRACTION) cut the median
        error to 5.0%.

        Like test_profile_reference_points_are_direction_invariant above,
        this guards against the correction silently assuming 'anterior =
        increasing x': mirroring the photo left-to-right must flip which
        way (in x) the correction shifts the point relative to the
        uncorrected search result."""
        import cv_pipeline.reference_points as rp

        lm = self._landmarks(extractor, "profile.jpg")
        mirrored = lm.copy()
        axis_x = float(lm[:, 0].mean())
        mirrored[:, 0] = 2 * axis_x - lm[:, 0]

        def corrected_and_raw(landmarks):
            points = resolve_reference_points(landmarks, view="profile")
            assert points.labiomental_sulcus is not None
            corrected = points.labiomental_sulcus
            nose_tip_x = float(points.nose_tip[0])
            anterior_sign = 1.0 if nose_tip_x > points.midline_x else -1.0

            original_fraction = rp._LABIOMENTAL_SULCUS_ANTERIOR_CORRECTION_FRACTION
            rp._LABIOMENTAL_SULCUS_ANTERIOR_CORRECTION_FRACTION = 0.0
            try:
                raw_points = resolve_reference_points(landmarks, view="profile")
            finally:
                rp._LABIOMENTAL_SULCUS_ANTERIOR_CORRECTION_FRACTION = original_fraction
            return corrected, raw_points.labiomental_sulcus, anterior_sign

        orig_corrected, orig_raw, orig_anterior_sign = corrected_and_raw(lm)
        flip_corrected, flip_raw, flip_anterior_sign = corrected_and_raw(mirrored)

        assert orig_anterior_sign == -flip_anterior_sign

        # the correction must shift the point TOWARD the anterior side
        # relative to the raw (uncorrected) search result, in both photos
        orig_shift = orig_anterior_sign * (orig_corrected[0] - orig_raw[0])
        flip_shift = flip_anterior_sign * (flip_corrected[0] - flip_raw[0])
        assert orig_shift > 0
        assert flip_shift > 0

    def test_gonial_angle_geometry_is_stable_under_small_roll(self, extractor):
        """Same pattern as test_lip_and_nose_points_do_not_jump_under_small_roll
        above, applied to gonion/ramus_ref.

        HONEST LIMITATION (unchanged from the original k=8-era version of
        this test, see reference_points.py's _gonion docstring): with only
        ~10 oval points in the candidate pool, points near the band-mask
        boundary can still cross in/out of the candidate pool as the face
        rolls, which no amount of top-k averaging fixes -- a tight bound
        like the lip_top/nose_tip version of this test uses is not
        achievable here.

        Phase 28 (2026-08-21/22) replaced k=8 with k=2 -- see
        reference_points.py's updated comment for the full rationale
        (k=8's stability gain over k=1 was marginal while its offset from
        the true jaw-corner extremum was severe, ~94px median on 100 real
        front-view faces, visually confirmed to collapse toward the mouth
        corner instead of sitting at the visible jaw angle). Re-verified
        specifically for THIS test's roll-jitter scenario on a much larger
        sample (109 real side-facing photos, VGGFace2, |yaw|>=30deg,
        218 gonion/ramus_ref measurements): k=2's median jitter (8.7px) is
        nearly identical to k=1 (8.8px) and only ~2px worse than k=8
        (6.6px) -- i.e. on the geometry that's ACTUALLY used for score
        (profile view), k barely matters at all; the front-view offset
        problem was the real, systematic issue k=8 caused.

        This project's own single profile.jpg test photo is a documented
        OUTLIER within that distribution -- k=2 jumps 93.7px on it
        specifically (a top-k rank-swap artifact: two oval vertices sit
        almost identically in x but ~100px apart in y near this photo's
        jaw-corner region, see git history for the diagnostic), which is
        why this assertion uses the aggregate 109-photo statistic as its
        bound rather than re-deriving a number from this one photo the way
        the original k=8-era version did -- asserting a tight bound from
        a single photo is exactly the kind of test that silently breaks
        the next time someone re-tunes k for a real reason.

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

        # 110px: this project's own profile.jpg test photo is a confirmed
        # outlier (93.7px) within the 109-real-photo distribution whose
        # p95 is ~17px -- the bound here is deliberately loose enough to
        # tolerate that one photo's rank-swap artifact while still
        # catching a genuine regression (e.g. reverting to no averaging
        # at all, or a band-mask logic error), not a tight statistical
        # claim about typical behavior (see docstring above for that).
        for name in (f"gonion_{suffix}", f"ramus_ref_{suffix}"):
            p0, p1 = getattr(before, name), getattr(after, name)
            actual_shift = float(np.linalg.norm(p1 - p0))
            assert actual_shift < 110.0, (
                f"{name} jumped {actual_shift:.1f}px under a 2-degree rotation "
                "(this project's profile.jpg is a documented outlier at k=2, "
                "see docstring -- 109-real-photo median is 8.7px)"
            )

    def test_front_gonion_sits_near_the_true_widest_point_not_pulled_toward_center(self, extractor):
        """Phase 28 regression guard: k=8 (the pre-Phase-28 value) was found
        to pull gonion_left/right toward the band's geometric center on
        front-view faces -- visually confirmed on multiple real photos to
        collapse toward the mouth-corner/beard region instead of the
        visible jaw angle near the ear (2026-08-21/22 audit, FFHQ sample,
        see reference_points.py's updated _gonion comment). This asserts
        the CURRENT k=2 stays close to the true single-point extremum
        (k=1) on this project's own front.jpg -- a future k change that
        reintroduces a large center-pull would fail this, without needing
        a second dataset to catch the regression.

        Phase 31 note: _gonion now also applies a DELIBERATE, calibrated
        posterior-direction correction (_GONION_POSTERIOR_CORRECTION_FRACTION,
        0.16x face width -- see reference_points.py's Phase 31 comment) on
        top of the raw k=2 extremum, found from 71 real human-annotated
        PROFILE photos. gonial_angle (the only metric that reads gonion_
        left/right at all) is view="profile"-only (see metric_registry.py)
        -- front-view gonion is otherwise unused by any scored metric, so
        this correction has zero product effect on front-view results, but
        it DOES mean this test's "close to k=1" check must account for the
        known, intentional offset rather than treating it as a bug -- the
        correction is subtracted back out before comparing to the k=1
        extremum, so this test still catches a REAL k-related regression.
        """
        from cv_pipeline.geometry import robust_extreme_point
        from cv_pipeline.landmarks import FACE_OVAL_INDICES
        from cv_pipeline.reference_points import _anterior_sign
        from cv_pipeline.landmarks import NOSE_INDICES

        lm = self._landmarks(extractor, "front.jpg")
        oval = lm[FACE_OVAL_INDICES, :2]
        midline_x = float(oval[:, 0].mean())
        face_length = float(oval[:, 1].max() - oval[:, 1].min())
        y_min = float(oval[:, 1].min())
        # Phase 31: threshold moved from 0.5 to 0.73 -- see
        # reference_points.py's gonion_band_mask comment for the 71-photo
        # calibration this is based on.
        gonion_band_mask = oval[:, 1] > (y_min + face_length * 0.73)

        # Normalized by face width, not raw pixels: this project's own
        # front.jpg is much higher-resolution (1919x2560) than the 512px
        # FFHQ sample the k=1/k=2/k=8 offset audit used, so raw-pixel
        # offsets aren't directly comparable across the two -- a
        # scale-invariant ratio is the honest comparison.
        face_width = float(oval[:, 0].max() - oval[:, 0].min())
        oval_center_x = float(oval[:, 0].mean())
        anterior_sign = _anterior_sign(lm, NOSE_INDICES, oval_center_x)
        posterior_correction = 0.16 * face_width  # matches _GONION_POSTERIOR_CORRECTION_FRACTION

        points = resolve_reference_points(lm, view="front")
        for side, gonion_point in (("left", points.gonion_left), ("right", points.gonion_right)):
            side_mask = oval[:, 0] < midline_x if side == "left" else oval[:, 0] > midline_x
            candidates = oval[side_mask & gonion_band_mask]
            true_extremum = robust_extreme_point(candidates, np.abs(candidates[:, 0] - midline_x), k=1)
            # undo the known, intentional Phase 31 correction before
            # comparing to the raw k=1 extremum -- this test is about k's
            # behavior, not about re-litigating the calibrated offset.
            uncorrected_point = gonion_point.copy()
            uncorrected_point[0] += anterior_sign * posterior_correction
            offset_ratio = float(np.linalg.norm(uncorrected_point - true_extremum)) / face_width
            # 0.06x face width: generous relative to k=2's typical offset
            # (~0.03x face width, from the ~16px/~550px-wide-face FFHQ
            # audit) -- catches a reversion toward k=8-style behavior
            # (~94px on a similarly-scaled face, i.e. ~0.17x) without being
            # a tight bound on one specific photo.
            assert offset_ratio < 0.06, (
                f"gonion_{side} sits {offset_ratio:.3f}x face-width from the true "
                "widest-point extremum (k=1) -- expected close agreement at k=2, "
                "this magnitude of offset is what k=8 caused (see docstring)"
            )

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
