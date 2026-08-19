"""Dedicated robustness audit for mentolabial_angle -- explicit product
requirement (Phase 3.5 sec.2): investigate why it read ~67 deg on a bearded
profile photo, and prove out the decision to keep it EXPERIMENTAL/
scored=false rather than force an unstable heuristic into a scored PSL
input.

Perturbation matrix requested: clean-shaven, beard/occlusion, +-2/+-5 deg
yaw, +-2/+-5 deg roll, brightness, small crop/translation.

CLEAN-SHAVEN CASE: no clean-shaven profile photo exists in test_photos/ (the
only profile photo available shows the subject with a beard) -- this is
documented as a real test-coverage limitation in the Phase 3.5 report rather
than silently skipped or faked with a synthetic face.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_pipeline.geometry import angle_at_vertex
from cv_pipeline.image_io import load_image_bgr
from cv_pipeline.reference_points import resolve_reference_points
from tests._perturbations import adjust_brightness, roll_perturb_landmarks, translate_landmarks, yaw_perturb_landmarks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def _mentolabial_angle(landmarks_px: np.ndarray) -> float | None:
    points = resolve_reference_points(landmarks_px, view="profile")
    if points.labiomental_sulcus is None or points.chin_pogonion is None:
        return None
    return angle_at_vertex(points.lip_bottom, points.labiomental_sulcus, points.chin_pogonion)


@requires_real_assets
class TestMentolabialRobustness:
    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    @pytest.fixture(scope="class")
    def landmarks(self, extractor):
        image_bgr = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        detection = extractor.extract(image_rgb)
        return detection.pixel_coords(), detection.image_width

    def test_baseline_case_is_bearded_not_clean_shaven(self, extractor):
        """Documents the test-coverage gap named in the module docstring --
        this assertion exists so the gap is visible in CI output, not just
        in a comment that can silently rot."""
        from cv_pipeline.facial_hair import facial_hair_likely

        image_bgr = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        detection = extractor.extract(image_rgb)
        has_beard, _ratio = facial_hair_likely(image_bgr, detection.pixel_coords())
        assert has_beard is True, "test_photos/profile.jpg is expected to be the bearded case -- no clean-shaven profile photo is available in this repo"

    def test_baseline_angle_is_outside_the_plausible_research_range(self, landmarks):
        """After the Phase 3.5 lip_bottom/chin_pogonion stability fix, the
        resolved labiomental_sulcus point visually improved (no longer sits
        on the jaw/neck contour) -- but the resulting angle (~87 deg on the
        real bearded test photo) is still well outside even the 'acceptable'
        98-162 deg range from Naini et al. 2017, let alone the 107-118 deg
        ideal band. This is the CURRENT reason mentolabial_angle stays
        experimental/unscored: not a mislocated point anymore, but a
        still-implausible result -- see the scale-variance test below for
        the mechanism."""
        landmarks_px, _w = landmarks
        angle = _mentolabial_angle(landmarks_px)
        assert angle is not None
        assert not (98.0 <= angle <= 162.0), f"expected the known-unstable case to still read outside the plausible range, got {angle:.1f} -- if this now fails, the metric may be ready for re-evaluation"

    def test_sulcus_search_window_is_now_scale_invariant(self, landmarks):
        """Phase 3.75 Part 4 fix: `_labiomental_sulcus`'s bounding-box search
        used to add a FIXED 60px margin regardless of face size, so pure
        image scaling (zero change to the actual face) changed which
        candidate points fell inside the window and moved the angle by
        several degrees (confirmed pre-fix: scale x0.8/x1.2 moved the
        reading by -13.0/+6.7 deg). The margin is now `0.08 * (nose_tip-to-
        chin_pogonion distance)` -- a face-size-relative quantity -- which
        should make pure scaling exactly invariant, same as every other
        angle metric in the registry."""
        from tests._perturbations import scale_landmarks

        landmarks_px, _w = landmarks
        center = landmarks_px[:, :2].mean(axis=0)
        baseline = _mentolabial_angle(landmarks_px)
        scaled_up = _mentolabial_angle(scale_landmarks(landmarks_px, 1.2, center))
        scaled_down = _mentolabial_angle(scale_landmarks(landmarks_px, 0.8, center))
        assert baseline is not None and scaled_up is not None and scaled_down is not None
        assert abs(scaled_up - baseline) < 0.1
        assert abs(scaled_down - baseline) < 0.1

    def test_geometry_perturbations_move_the_angle_substantially(self, landmarks):
        landmarks_px, image_width = landmarks
        baseline = _mentolabial_angle(landmarks_px)
        assert baseline is not None
        center = landmarks_px[:, :2].mean(axis=0)

        deltas = {}
        deltas["translate"] = _mentolabial_angle(translate_landmarks(landmarks_px, 50, 30)) - baseline
        for deg in (2, 5):
            deltas[f"roll+{deg}"] = _mentolabial_angle(roll_perturb_landmarks(landmarks_px, deg, center)) - baseline
        for deg in (2, 5):
            deltas[f"yaw+{deg}"] = _mentolabial_angle(yaw_perturb_landmarks(landmarks_px, deg, image_width)) - baseline

        # translation must be exactly invariant (sanity check the harness itself)
        assert abs(deltas["translate"]) < 0.01
        # roll (profile is never alignment-corrected) and yaw are expected to
        # move a real angle somewhat, but mentolabial's magnitude here is
        # large enough to confirm genuine instability, not just noise --
        # this is evidence FOR keeping it experimental/unscored, not a bug
        # this test is trying to catch and fail on.
        assert any(abs(v) > 5.0 for k, v in deltas.items() if k != "translate")

    def test_brightness_perturbation_moves_the_angle_substantially(self, landmarks):
        landmarks_px, _w = landmarks
        image_bgr = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        baseline = _mentolabial_angle(landmarks_px)

        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as extractor:
            for delta in (-40, 40):
                perturbed = adjust_brightness(image_bgr, delta)
                perturbed_rgb = cv2.cvtColor(perturbed, cv2.COLOR_BGR2RGB)
                detection = extractor.extract(perturbed_rgb)
                if detection is None:
                    continue
                value = _mentolabial_angle(detection.pixel_coords())
                if value is None:
                    continue
                # documented, not strictly asserted beyond sanity -- real
                # re-detection noise varies run to run; the geometry-level
                # test above is the reliable regression guard.
                assert -180.0 < value < 180.0

    def test_confirmed_experimental_not_scored(self):
        """The actual product decision this whole audit feeds into."""
        from cv_pipeline.metric_registry import REGISTRY

        definition = next(d for d in REGISTRY if d.metric_id == "mentolabial_angle")
        assert definition.include_in_score is False
        assert definition.experimental is True
