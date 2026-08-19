import numpy as np
import pytest

from cv_pipeline.alignment import (
    align_roll,
    estimate_profile_tilt_degrees,
    estimate_roll_degrees,
    eye_centers,
    interpupillary_distance,
    normalize_scale,
)
from cv_pipeline.landmarks import FACE_OVAL_INDICES, LEFT_EYE_INDICES, RIGHT_EYE_INDICES

MAX_IDX = max(LEFT_EYE_INDICES + RIGHT_EYE_INDICES)


def _landmarks_with_eyes(left_center: tuple[float, float], right_center: tuple[float, float]) -> np.ndarray:
    """All LEFT_EYE_INDICES points collapsed onto `left_center` (and same for
    right) -- eye_centers() averages them, so a uniform cluster reproduces an
    exact centroid for a controlled synthetic test."""
    landmarks = np.zeros((MAX_IDX + 1, 3))
    for idx in LEFT_EYE_INDICES:
        landmarks[idx, :2] = left_center
    for idx in RIGHT_EYE_INDICES:
        landmarks[idx, :2] = right_center
    return landmarks


def test_estimate_roll_near_zero_for_level_eyes():
    # subject's right eye (image-left, smaller x), subject's left eye (image-right, larger x)
    landmarks = _landmarks_with_eyes(left_center=(300, 100), right_center=(100, 100))
    assert estimate_roll_degrees(landmarks) == pytest.approx(0.0, abs=1e-6)


def test_estimate_roll_normalized_not_near_180():
    """Regression test for the Phase 2 bug: raw atan2 on (right - left) for
    level, upright eyes landed near +-180 deg (subject's right eye sits on
    the image's LEFT side, so the naive difference vector points backwards).
    Confirmed on a real front-facing test photo before the fix (-178.8 deg
    raw). The normalized estimate must stay within (-90, 90]."""
    landmarks = _landmarks_with_eyes(left_center=(300, 100), right_center=(100, 100))
    roll = estimate_roll_degrees(landmarks)
    assert -90.0 < roll <= 90.0


def test_estimate_roll_matches_known_tilt():
    # right eye lower than left eye by tan(10deg)*200 -> roll ~ -10 or 10 depending on convention
    dx = 200.0
    dy = dx * np.tan(np.radians(10.0))
    landmarks = _landmarks_with_eyes(left_center=(300, 100), right_center=(100, 100 + dy))
    roll = estimate_roll_degrees(landmarks)
    assert abs(abs(roll) - 10.0) < 0.5


def test_align_roll_makes_eye_line_horizontal():
    dx = 200.0
    dy = dx * np.tan(np.radians(15.0))
    landmarks = _landmarks_with_eyes(left_center=(300, 100), right_center=(100, 100 + dy))
    result = align_roll(landmarks)
    left, right = eye_centers(result.landmarks_px)
    assert abs(left[1] - right[1]) < 1e-6


def test_align_roll_is_identity_for_already_level_eyes():
    landmarks = _landmarks_with_eyes(left_center=(300, 100), right_center=(100, 100))
    result = align_roll(landmarks)
    np.testing.assert_allclose(result.landmarks_px[:, :2], landmarks[:, :2], atol=1e-6)


def test_interpupillary_distance():
    landmarks = _landmarks_with_eyes(left_center=(300, 100), right_center=(100, 100))
    assert interpupillary_distance(landmarks) == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# estimate_profile_tilt_degrees -- Phase 3.75: DETECTOR only, never a
# corrector (see the function's docstring for why profile roll cannot be
# reliably corrected from a single 2D photo).
# ---------------------------------------------------------------------------

MAX_OVAL_IDX = max(FACE_OVAL_INDICES)


def _vertical_oval_landmarks(tilt_degrees: float = 0.0) -> np.ndarray:
    """A synthetic, vertically-elongated ellipse of points on FACE_OVAL_INDICES
    (taller than wide, like a real face-oval silhouette), optionally
    pre-rotated by `tilt_degrees`."""
    n = len(FACE_OVAL_INDICES)
    landmarks = np.zeros((MAX_OVAL_IDX + 1, 3))
    theta = np.radians(tilt_degrees)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    for i, idx in enumerate(FACE_OVAL_INDICES):
        angle = 2 * np.pi * i / n
        point = np.array([80 * np.cos(angle), 150 * np.sin(angle)])  # taller than wide
        rotated = rot @ point
        landmarks[idx, :2] = rotated + np.array([500, 500])
    return landmarks


def test_estimate_profile_tilt_near_zero_for_upright_oval():
    landmarks = _vertical_oval_landmarks(0.0)
    assert abs(estimate_profile_tilt_degrees(landmarks)) < 1.0


def test_estimate_profile_tilt_tracks_synthetic_rotation():
    baseline = estimate_profile_tilt_degrees(_vertical_oval_landmarks(0.0))
    for deg in (2.0, 5.0, 10.0, -10.0):
        measured = estimate_profile_tilt_degrees(_vertical_oval_landmarks(deg))
        assert abs((measured - baseline) - deg) < 0.5


def test_estimate_profile_tilt_invariant_to_scale_and_translation():
    landmarks = _vertical_oval_landmarks(7.0)
    baseline = estimate_profile_tilt_degrees(landmarks)

    scaled = landmarks.copy()
    scaled[:, :2] *= 1.5
    assert estimate_profile_tilt_degrees(scaled) == pytest.approx(baseline, abs=1e-6)

    translated = landmarks.copy()
    translated[:, 0] += 200
    translated[:, 1] -= 80
    assert estimate_profile_tilt_degrees(translated) == pytest.approx(baseline, abs=1e-6)


def test_normalize_scale_sets_target_ipd():
    landmarks = _landmarks_with_eyes(left_center=(300, 100), right_center=(100, 100))
    scaled, factor = normalize_scale(landmarks, reference_ipd=50.0)
    assert interpupillary_distance(scaled) == pytest.approx(50.0)
    assert factor == pytest.approx(0.25)
