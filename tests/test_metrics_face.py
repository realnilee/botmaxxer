import numpy as np
import pytest

from cv_pipeline.landmarks import FACE_OVAL_INDICES, LEFT_EYE_INDICES, LIPS_INDICES, RIGHT_EYE_INDICES
from cv_pipeline.metrics_face import (
    averageness_distance,
    canthal_tilt_degrees,
    facial_symmetry_asymmetry_score,
    gonial_angle_estimate,
    procrustes_align,
    skin_homogeneity_score,
)


# ---------------------------------------------------------------------------
# Symmetry
# ---------------------------------------------------------------------------

def test_symmetry_score_increases_with_asymmetry():
    base = np.zeros((10, 3))
    face_oval = [0, 1, 2, 3]
    base[0] = [-50, 0, 0]
    base[1] = [50, 0, 0]
    base[2] = [-30, 10, 0]
    base[3] = [30, 10, 0]
    base[4] = [-20, 20, 0]

    symmetric = base.copy()
    symmetric[5] = [20, 20, 0]  # mirrors point 4 exactly

    asymmetric = base.copy()
    asymmetric[5] = [35, 5, 0]  # no mirror partner nearby

    symmetric_score = facial_symmetry_asymmetry_score(symmetric, face_oval_indices=face_oval)
    asymmetric_score = facial_symmetry_asymmetry_score(asymmetric, face_oval_indices=face_oval)

    assert symmetric_score == pytest.approx(0.0, abs=1e-6)
    assert asymmetric_score > symmetric_score


# ---------------------------------------------------------------------------
# Canthal tilt
# ---------------------------------------------------------------------------

def test_canthal_tilt_positive_when_outer_corner_higher():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1]
    landmarks[0] = [-50, 0, 0]
    landmarks[1] = [50, 0, 0]  # midline_x = 0
    eye_indices = [2, 3, 4]
    landmarks[2] = [10, 5, 0]  # closer to midline -> inner corner
    landmarks[3] = [20, 0, 0]  # farther from midline, smaller y -> outer, higher
    landmarks[4] = [15, 3, 0]

    tilt = canthal_tilt_degrees(landmarks, eye_indices, face_oval_indices=face_oval)
    assert tilt > 0


def test_canthal_tilt_negative_when_outer_corner_lower():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1]
    landmarks[0] = [-50, 0, 0]
    landmarks[1] = [50, 0, 0]
    eye_indices = [2, 3, 4]
    landmarks[2] = [10, 0, 0]  # inner corner, higher
    landmarks[3] = [20, 5, 0]  # outer corner, lower (larger y)
    landmarks[4] = [15, 2, 0]

    tilt = canthal_tilt_degrees(landmarks, eye_indices, face_oval_indices=face_oval)
    assert tilt < 0


# ---------------------------------------------------------------------------
# Gonial angle (approximation -- see module docstring)
# ---------------------------------------------------------------------------

def test_gonial_angle_estimate_plausible_range():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1, 2, 3, 4]
    landmarks[0] = [10, 8, 0]  # right, lower half -> gonion candidate
    landmarks[1] = [8, 2, 0]  # right, near eye level -> ramus reference
    landmarks[2] = [0, 10, 0]  # chin (lowest point, near midline)
    landmarks[3] = [-10, 8, 0]  # mirror points for a realistic oval shape
    landmarks[4] = [-8, 2, 0]

    angle = gonial_angle_estimate(landmarks, face_oval_indices=face_oval, side="right")
    assert 60 < angle < 130


def test_gonial_angle_estimate_raises_on_degenerate_geometry():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1, 2]
    landmarks[0] = [-10, 8, 0]
    landmarks[1] = [-8, 2, 0]
    landmarks[2] = [0, 10, 0]
    with pytest.raises(ValueError):
        gonial_angle_estimate(landmarks, face_oval_indices=face_oval, side="right")


# ---------------------------------------------------------------------------
# Procrustes / averageness
# ---------------------------------------------------------------------------

def test_procrustes_align_recovers_identical_shape():
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(15, 2)) * 10 + np.array([100, 100])
    theta = np.radians(30)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    transformed = (reference - reference.mean(axis=0)) @ rot * 1.5 + np.array([50, -20])

    aligned = procrustes_align(transformed, reference)
    assert np.allclose(aligned, reference, atol=1e-6)


def test_averageness_distance_zero_for_identical_shape():
    rng = np.random.default_rng(2)
    reference = rng.normal(size=(15, 2)) * 10 + np.array([100, 100])
    dist = averageness_distance(reference, reference)
    assert dist == pytest.approx(0.0, abs=1e-6)


def test_averageness_distance_positive_for_distorted_shape():
    rng = np.random.default_rng(3)
    reference = rng.normal(size=(15, 2)) * 10 + np.array([100, 100])
    distorted = reference.copy()
    distorted[0] += np.array([50, 50])
    dist = averageness_distance(distorted, reference)
    assert dist > 0.05


# ---------------------------------------------------------------------------
# Skin homogeneity
# ---------------------------------------------------------------------------

def test_skin_homogeneity_lower_for_uniform_region():
    size = 300
    n_points = max(FACE_OVAL_INDICES + LEFT_EYE_INDICES + RIGHT_EYE_INDICES + LIPS_INDICES) + 1
    landmarks = np.full((n_points, 3), [150.0, 150.0, 0.0])

    center = np.array([150, 150])
    n_oval = len(FACE_OVAL_INDICES)
    for i, idx in enumerate(FACE_OVAL_INDICES):
        angle = 2 * np.pi * i / n_oval
        landmarks[idx] = [center[0] + 100 * np.cos(angle), center[1] + 100 * np.sin(angle), 0]

    rng = np.random.default_rng(42)
    for idx in LEFT_EYE_INDICES:
        landmarks[idx] = [120 + rng.normal(scale=3), 130 + rng.normal(scale=3), 0]
    for idx in RIGHT_EYE_INDICES:
        landmarks[idx] = [180 + rng.normal(scale=3), 130 + rng.normal(scale=3), 0]
    for idx in LIPS_INDICES:
        landmarks[idx] = [150 + rng.normal(scale=5), 190 + rng.normal(scale=5), 0]

    uniform_img = np.full((size, size, 3), 150, dtype=np.uint8)
    noise_rng = np.random.default_rng(0)
    noisy_img = np.clip(150 + noise_rng.normal(scale=40, size=(size, size, 3)), 0, 255).astype(np.uint8)

    uniform_score = skin_homogeneity_score(uniform_img, landmarks)
    noisy_score = skin_homogeneity_score(noisy_img, landmarks)

    assert uniform_score < noisy_score
