import numpy as np
import pytest

from cv_pipeline.metrics_body import (
    craniovertebral_angle_degrees,
    leg_to_torso_ratio,
    pelvic_tilt_degrees,
    shoulder_tilt_degrees,
    shoulder_to_hip_width_ratio,
)
from cv_pipeline.pose import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)


def _blank_pose(visibility: float = 1.0) -> np.ndarray:
    arr = np.zeros((33, 4))
    arr[:, 3] = visibility
    return arr


def test_shoulder_to_hip_ratio_wide_shoulders():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [-50, 0]
    pose[RIGHT_SHOULDER, :2] = [50, 0]
    pose[LEFT_HIP, :2] = [-25, 100]
    pose[RIGHT_HIP, :2] = [25, 100]
    ratio = shoulder_to_hip_width_ratio(pose)
    assert ratio == pytest.approx(2.0)


def test_shoulder_to_hip_ratio_raises_when_not_visible():
    pose = _blank_pose(visibility=0.1)
    pose[LEFT_SHOULDER, :2] = [-50, 0]
    pose[RIGHT_SHOULDER, :2] = [50, 0]
    pose[LEFT_HIP, :2] = [-25, 100]
    pose[RIGHT_HIP, :2] = [25, 100]
    with pytest.raises(ValueError):
        shoulder_to_hip_width_ratio(pose)


def test_leg_to_torso_ratio():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [-50, 0]
    pose[RIGHT_SHOULDER, :2] = [50, 0]
    pose[LEFT_HIP, :2] = [-25, 100]
    pose[RIGHT_HIP, :2] = [25, 100]
    pose[LEFT_ANKLE, :2] = [-25, 300]
    pose[RIGHT_ANKLE, :2] = [25, 300]
    ratio = leg_to_torso_ratio(pose)
    assert ratio == pytest.approx(2.0)


def test_leg_to_torso_ratio_raises_when_ankles_out_of_frame():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [-50, 0]
    pose[RIGHT_SHOULDER, :2] = [50, 0]
    pose[LEFT_HIP, :2] = [-25, 100]
    pose[RIGHT_HIP, :2] = [25, 100]
    pose[LEFT_ANKLE, 3] = 0.05  # low visibility -> ankles effectively not in frame
    pose[RIGHT_ANKLE, 3] = 0.05
    with pytest.raises(ValueError):
        leg_to_torso_ratio(pose)


def test_shoulder_tilt_zero_when_level():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [-50, 10]
    pose[RIGHT_SHOULDER, :2] = [50, 10]
    assert shoulder_tilt_degrees(pose) == pytest.approx(0.0)


def test_shoulder_tilt_positive_when_right_higher():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [-50, 20]  # lower (larger y)
    pose[RIGHT_SHOULDER, :2] = [50, 10]  # higher (smaller y)
    assert shoulder_tilt_degrees(pose) > 0


def test_pelvic_tilt_positive_when_right_higher():
    pose = _blank_pose()
    pose[LEFT_HIP, :2] = [-25, 20]
    pose[RIGHT_HIP, :2] = [25, 10]
    assert pelvic_tilt_degrees(pose) > 0


def test_craniovertebral_angle_upright_gives_high_angle():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [0, 100]
    pose[RIGHT_SHOULDER, 3] = 0.0  # only left shoulder visible (true side view)
    pose[LEFT_EAR, :2] = [2, 0]  # almost directly above shoulder -> upright
    pose[RIGHT_EAR, 3] = 0.0

    angle = craniovertebral_angle_degrees(pose)
    assert angle > 80


def test_craniovertebral_angle_forward_head_gives_lower_angle():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [0, 100]
    pose[RIGHT_SHOULDER, 3] = 0.0
    pose[LEFT_EAR, :2] = [60, 20]  # far forward and only slightly up -> forward head
    pose[RIGHT_EAR, 3] = 0.0

    angle = craniovertebral_angle_degrees(pose)
    assert angle < 60


def test_craniovertebral_angle_picks_ear_with_larger_offset():
    pose = _blank_pose()
    pose[LEFT_SHOULDER, :2] = [0, 100]
    pose[RIGHT_SHOULDER, 3] = 0.0
    # both ears "visible" per MediaPipe (confirmed to happen on real side photos),
    # function should pick the one with the larger horizontal offset
    pose[LEFT_EAR, :2] = [5, 10]
    pose[RIGHT_EAR, :2] = [55, 30]
    angle = craniovertebral_angle_degrees(pose)
    expected = float(np.degrees(np.arctan2(100 - 30, abs(55 - 0))))
    assert angle == pytest.approx(expected)
