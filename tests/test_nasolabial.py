import numpy as np
import pytest

from cv_pipeline.metrics_face import nasolabial_angle_estimate, nasolabial_angle_points


def test_nasolabial_point_selection():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1]
    landmarks[0] = [-50, 0, 0]
    landmarks[1] = [50, 0, 0]  # ref_x (oval mean) = 0

    nose_indices = [2, 3, 4]
    landmarks[2] = [80, -20, 0]  # farthest from ref_x=0 -> nose tip
    landmarks[3] = [40, 0, 0]
    landmarks[4] = [30, 10, 0]  # max y among nose points -> subnasale

    lips_indices = [5, 6]
    landmarks[5] = [35, 15, 0]  # min y among lips -> upper lip point
    landmarks[6] = [30, 40, 0]

    tip, subnasale, upper_lip = nasolabial_angle_points(landmarks, nose_indices, lips_indices, face_oval)
    assert list(tip) == [80, -20]
    assert list(subnasale) == [30, 10]
    assert list(upper_lip) == [35, 15]


def test_nasolabial_angle_is_plausible_degrees_range():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1]
    landmarks[0] = [-50, 0, 0]
    landmarks[1] = [50, 0, 0]

    nose_indices = [2, 3]
    landmarks[2] = [80, -20, 0]
    landmarks[3] = [30, 10, 0]

    lips_indices = [4]
    landmarks[4] = [35, 15, 0]

    angle = nasolabial_angle_estimate(landmarks, nose_indices, lips_indices, face_oval)
    assert 0 < angle < 180


def test_nasolabial_angle_raises_on_degenerate_geometry():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1]
    landmarks[0] = [-50, 0, 0]
    landmarks[1] = [50, 0, 0]
    nose_indices = [2, 3]
    landmarks[2] = [10, 5, 0]
    landmarks[3] = [10, 5, 0]  # tied on both protrusion and y -> nose_tip == subnasale -> zero vector
    lips_indices = [4]
    landmarks[4] = [8, 20, 0]
    with pytest.raises(ValueError):
        nasolabial_angle_estimate(landmarks, nose_indices, lips_indices, face_oval)
