"""Roll-perturbation robustness tests -- see docs/06_face_engine_redesign.md
sec.15 testing strategy: synthetically rotate real extracted landmarks by
+-2/+-5/+-10 degrees (simulating camera/head tilt at photo time) and verify
that angle-sensitive metrics stay stable AFTER alignment, in contrast to the
same metric computed on the unaligned rotated landmarks (which should drift
roughly with the rotation, proving the perturbation is real and alignment is
doing actual work, not a no-op).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_pipeline.alignment import align_roll, rotation_matrix_2d
from cv_pipeline.metric_registry import _raw_canthal_tilt, _raw_symmetry
from cv_pipeline.reference_points import resolve_reference_points

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)

PERTURBATIONS_DEGREES = [-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0]


def _rotate_landmarks(landmarks_px: np.ndarray, degrees: float, center: np.ndarray) -> np.ndarray:
    rot = rotation_matrix_2d(degrees)
    out = landmarks_px.copy()
    xy = landmarks_px[:, :2] - center
    out[:, :2] = xy @ rot.T + center
    return out


@requires_real_assets
class TestRollRobustness:
    @pytest.fixture(scope="class")
    def front_landmarks(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        image_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with FaceLandmarkExtractor() as extractor:
            result = extractor.extract(image_rgb)
        return result.pixel_coords()

    def test_canthal_tilt_stable_after_alignment_across_perturbations(self, front_landmarks):
        """NOTE on what this test can and can't prove: `canthal_tilt`
        averages the left- and right-eye tilt, and that formula's
        deliberate |dx| sign-correction (see metrics_face.canthal_tilt_degrees
        docstring -- unchanged this phase, it's a KEEP-tier metric) makes the
        two eyes' rotation-induced drift cancel in the average EVEN WITHOUT
        alignment -- confirmed empirically on the real test photo: per-eye
        tilt shifted by the full injected rotation in opposite directions,
        leaving the average exactly constant. So this test can only assert
        the aligned value stays stable, not that alignment is what makes it
        so for THIS specific averaged metric -- see
        test_single_eye_tilt_drifts_without_alignment_but_not_with_it below
        for a metric shape that actually demonstrates alignment's effect.
        """
        oval_center = front_landmarks[:, :2].mean(axis=0)
        baseline_points = resolve_reference_points(align_roll(front_landmarks).landmarks_px, view="front")
        baseline = _raw_canthal_tilt(baseline_points, None, None)

        for degrees in PERTURBATIONS_DEGREES:
            rotated = _rotate_landmarks(front_landmarks, degrees, oval_center)
            aligned = align_roll(rotated).landmarks_px
            aligned_points = resolve_reference_points(aligned, view="front")
            value = _raw_canthal_tilt(aligned_points, None, None)
            assert abs(value - baseline) < 1.5, f"aligned canthal_tilt drifted {value - baseline:.2f} deg at perturbation {degrees}"

    def test_single_eye_tilt_drifts_without_alignment_but_not_with_it(self, front_landmarks):
        """A non-averaged angle reading (single eye, signed dx) does NOT have
        canthal_tilt's cross-eye cancellation property, so it's a fair
        demonstration of what alignment actually buys: without correction
        the reading drifts almost 1:1 with injected roll; with correction it
        stays close to the unperturbed baseline."""
        oval_center = front_landmarks[:, :2].mean(axis=0)

        def left_eye_signed_tilt(landmarks_px: np.ndarray) -> float:
            points = resolve_reference_points(landmarks_px, view="front")
            dy = points.eye_left_inner[1] - points.eye_left_outer[1]
            dx = points.eye_left_outer[0] - points.eye_left_inner[0]
            return float(np.degrees(np.arctan2(dy, dx)))

        baseline = left_eye_signed_tilt(align_roll(front_landmarks).landmarks_px)

        degrees = 10.0
        rotated = _rotate_landmarks(front_landmarks, degrees, oval_center)
        unaligned_drift = abs(left_eye_signed_tilt(rotated) - baseline)
        aligned_drift = abs(left_eye_signed_tilt(align_roll(rotated).landmarks_px) - baseline)

        assert unaligned_drift > degrees - 1.5  # tracks the injected rotation almost 1:1
        assert aligned_drift < 1.5

    def test_symmetry_stable_after_alignment_across_perturbations(self, front_landmarks):
        oval_center = front_landmarks[:, :2].mean(axis=0)
        baseline = _raw_symmetry(None, align_roll(front_landmarks).landmarks_px, None)

        for degrees in PERTURBATIONS_DEGREES:
            rotated = _rotate_landmarks(front_landmarks, degrees, oval_center)
            aligned = align_roll(rotated).landmarks_px
            value = _raw_symmetry(None, aligned, None)
            assert abs(value - baseline) < 0.01, f"aligned symmetry drifted {value - baseline:.4f} at perturbation {degrees}"

    def test_roll_estimate_tracks_synthetic_perturbation(self, front_landmarks):
        """estimate_roll_degrees on a rotated photo should recover
        approximately the injected rotation (relative to the original
        photo's own small baseline roll)."""
        from cv_pipeline.alignment import estimate_roll_degrees

        oval_center = front_landmarks[:, :2].mean(axis=0)
        baseline_roll = estimate_roll_degrees(front_landmarks)
        for degrees in (2.0, 5.0, 10.0):
            rotated = _rotate_landmarks(front_landmarks, degrees, oval_center)
            measured = estimate_roll_degrees(rotated)
            assert abs((measured - baseline_roll) - degrees) < 0.5
