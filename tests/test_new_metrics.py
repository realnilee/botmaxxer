import numpy as np
import pytest

from cv_pipeline.metrics_body import (
    arm_length_symmetry,
    forearm_to_upperarm_ratio,
    knee_plumb_offset,
    standing_lean_angle,
)
from cv_pipeline.metrics_face import facial_convexity_angle
from cv_pipeline.pose import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from cv_pipeline.popular_ratios import chin_height_ratio, lower_face_ratio, philtrum_ratio


def _blank_pose(visibility: float = 1.0) -> np.ndarray:
    arr = np.zeros((33, 4))
    arr[:, 3] = visibility
    return arr


# ---------------------------------------------------------------------------
# Arm symmetry / proportions
# ---------------------------------------------------------------------------

def test_arm_length_symmetry_zero_for_identical_arms():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [-50, 0]
    pose[LEFT_ELBOW, :2] = [-50, 100]
    pose[LEFT_WRIST, :2] = [-50, 200]
    pose[RIGHT_SHOULDER, :2] = [50, 0]
    pose[RIGHT_ELBOW, :2] = [50, 100]
    pose[RIGHT_WRIST, :2] = [50, 200]
    assert arm_length_symmetry(pose) == pytest.approx(0.0)


def test_arm_length_symmetry_positive_for_different_arms():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [-50, 0]
    pose[LEFT_ELBOW, :2] = [-50, 100]
    pose[LEFT_WRIST, :2] = [-50, 200]
    pose[RIGHT_SHOULDER, :2] = [50, 0]
    pose[RIGHT_ELBOW, :2] = [50, 100]
    pose[RIGHT_WRIST, :2] = [50, 150]  # shorter right forearm
    assert arm_length_symmetry(pose) > 0


def test_arm_length_symmetry_raises_when_not_visible():
    pose = _blank_pose(visibility=0.1)
    with pytest.raises(ValueError):
        arm_length_symmetry(pose)


def test_forearm_to_upperarm_ratio():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [0, 0]
    pose[LEFT_ELBOW, :2] = [0, 100]  # upper arm = 100
    pose[LEFT_WRIST, :2] = [0, 250]  # forearm = 150
    assert forearm_to_upperarm_ratio(pose, side="left") == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Posture: standing lean, knee plumb offset
# ---------------------------------------------------------------------------

def test_standing_lean_angle_zero_when_plumb():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [100, 0]
    pose[LEFT_ANKLE, :2] = [100, 300]
    assert standing_lean_angle(pose) == pytest.approx(0.0)


def test_standing_lean_angle_positive_when_leaning_forward():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [130, 0]
    pose[LEFT_ANKLE, :2] = [100, 300]
    assert standing_lean_angle(pose) > 0


def test_standing_lean_angle_raises_when_ankle_not_visible():
    pose = _blank_pose(visibility=0.0)
    with pytest.raises(ValueError):
        standing_lean_angle(pose)


def test_knee_plumb_offset_zero_when_knee_on_line():
    pose = _blank_pose()
    pose[LEFT_HIP, :2] = [100, 0]
    pose[LEFT_KNEE, :2] = [100, 150]
    pose[LEFT_ANKLE, :2] = [100, 300]
    assert knee_plumb_offset(pose) == pytest.approx(0.0, abs=1e-9)


def test_knee_plumb_offset_nonzero_when_knee_offset():
    pose = _blank_pose()
    pose[LEFT_HIP, :2] = [100, 0]
    pose[LEFT_KNEE, :2] = [130, 150]  # knee pushed forward
    pose[LEFT_ANKLE, :2] = [100, 300]
    assert knee_plumb_offset(pose) != pytest.approx(0.0, abs=1e-9)


def test_knee_plumb_offset_raises_when_legs_out_of_frame():
    pose = _blank_pose(visibility=0.05)
    with pytest.raises(ValueError):
        knee_plumb_offset(pose)


# ---------------------------------------------------------------------------
# Facial convexity (profile face metric)
# ---------------------------------------------------------------------------

def test_facial_convexity_angle_plausible_range():
    from cv_pipeline.landmarks import FACE_OVAL_INDICES, LEFT_EYEBROW_INDICES, NOSE_INDICES, RIGHT_EYEBROW_INDICES

    max_idx = max(FACE_OVAL_INDICES + LEFT_EYEBROW_INDICES + RIGHT_EYEBROW_INDICES + NOSE_INDICES)
    landmarks = np.zeros((max_idx + 1, 3))
    for idx in LEFT_EYEBROW_INDICES + RIGHT_EYEBROW_INDICES:
        landmarks[idx] = [0, -100, 0]  # brow
    for idx in NOSE_INDICES:
        landmarks[idx] = [40, 0, 0]  # subnasale-ish (max y among nose pts)
    for idx in FACE_OVAL_INDICES:
        landmarks[idx] = [0, 100, 0]
    landmarks[FACE_OVAL_INDICES[0]] = [-10, 200, 0]  # ensure a clear max-y "chin"

    angle = facial_convexity_angle(landmarks)
    assert 0 < angle < 180


# ---------------------------------------------------------------------------
# Profile popular ratios: philtrum / chin height / lower face
# ---------------------------------------------------------------------------

def _profile_face_landmarks():
    from cv_pipeline.landmarks import FACE_OVAL_INDICES, LIPS_INDICES, NOSE_INDICES

    max_idx = max(FACE_OVAL_INDICES + LIPS_INDICES + NOSE_INDICES)
    landmarks = np.zeros((max_idx + 1, 3))
    # nose points: spread so protrusion-extremum finds a tip, max-y finds subnasale
    for i, idx in enumerate(NOSE_INDICES):
        landmarks[idx] = [200 + (i % 3) * 5, 100 + i, 0]
    # face oval: circle so bottom-most point is a clean "chin"
    n = len(FACE_OVAL_INDICES)
    for i, idx in enumerate(FACE_OVAL_INDICES):
        angle = 2 * np.pi * i / n
        landmarks[idx] = [150 + 80 * np.cos(angle), 150 + 120 * np.sin(angle), 0]
    for i, idx in enumerate(LIPS_INDICES):
        landmarks[idx] = [150 + (i % 5), 200 + i, 0]
    return landmarks


def test_philtrum_ratio_positive():
    landmarks = _profile_face_landmarks()
    assert philtrum_ratio(landmarks) > 0


def test_chin_height_ratio_positive():
    landmarks = _profile_face_landmarks()
    assert chin_height_ratio(landmarks) > 0


def test_lower_face_ratio_positive():
    landmarks = _profile_face_landmarks()
    assert lower_face_ratio(landmarks) > 0
