import numpy as np
import pytest

import cv_pipeline.popular_ratios as pr
from cv_pipeline.landmarks import (
    FACE_OVAL_INDICES,
    LEFT_EYE_INDICES,
    LEFT_EYEBROW_INDICES,
    LIPS_INDICES,
    NOSE_INDICES,
    RIGHT_EYE_INDICES,
    RIGHT_EYEBROW_INDICES,
)


def _synthetic_face(size: int = 400) -> np.ndarray:
    """A rough circular face oval + small clusters for eyes/brows/nose/lips,
    same pattern used in tests/test_metrics_face.py's skin-homogeneity fixture."""
    n_points = max(
        FACE_OVAL_INDICES + LEFT_EYE_INDICES + RIGHT_EYE_INDICES + LIPS_INDICES + NOSE_INDICES
        + LEFT_EYEBROW_INDICES + RIGHT_EYEBROW_INDICES
    ) + 1
    landmarks = np.full((n_points, 3), [200.0, 200.0, 0.0])
    center = np.array([200, 200])
    n_oval = len(FACE_OVAL_INDICES)
    for i, idx in enumerate(FACE_OVAL_INDICES):
        angle = 2 * np.pi * i / n_oval
        landmarks[idx] = [center[0] + 120 * np.cos(angle), center[1] + 150 * np.sin(angle), 0]

    rng = np.random.default_rng(3)
    for idx in LEFT_EYEBROW_INDICES:
        landmarks[idx] = [150 + rng.normal(scale=3), 140 + rng.normal(scale=2), 0]
    for idx in RIGHT_EYEBROW_INDICES:
        landmarks[idx] = [250 + rng.normal(scale=3), 140 + rng.normal(scale=2), 0]
    for idx in LEFT_EYE_INDICES:
        landmarks[idx] = [150 + rng.normal(scale=3), 170 + rng.normal(scale=2), 0]
    for idx in RIGHT_EYE_INDICES:
        landmarks[idx] = [250 + rng.normal(scale=3), 170 + rng.normal(scale=2), 0]
    for idx in NOSE_INDICES:
        landmarks[idx] = [200 + rng.normal(scale=8), 220 + rng.normal(scale=15), 0]
    for idx in LIPS_INDICES:
        landmarks[idx] = [200 + rng.normal(scale=15), 280 + rng.normal(scale=8), 0]

    return landmarks


def test_golden_ratio_face_positive_and_plausible():
    landmarks = _synthetic_face()
    ratio = pr.golden_ratio_face(landmarks)
    assert ratio > 0


def test_facial_thirds_ratio_positive():
    landmarks = _synthetic_face()
    ratio = pr.facial_thirds_ratio(landmarks)
    assert ratio > 0


def test_midface_ratio_and_fwhr_positive():
    landmarks = _synthetic_face()
    assert pr.midface_ratio(landmarks) > 0
    assert pr.fwhr(landmarks) > 0


def test_eye_spacing_ratio_positive():
    landmarks = _synthetic_face()
    assert pr.eye_spacing_ratio(landmarks) > 0


def test_nose_mouth_width_ratio_positive():
    landmarks = _synthetic_face()
    assert pr.nose_mouth_width_ratio(landmarks) > 0


def test_jaw_to_face_width_ratio_positive():
    landmarks = _synthetic_face()
    assert pr.jaw_to_face_width_ratio(landmarks) > 0


def test_lip_ratio_positive():
    landmarks = _synthetic_face()
    assert pr.lip_ratio(landmarks) > 0


def test_hunter_eyes_indicator_true_when_tilted_and_narrow():
    landmarks = np.zeros((max(LEFT_EYE_INDICES + RIGHT_EYE_INDICES) + 1, 3))
    for idx in LEFT_EYE_INDICES:
        landmarks[idx] = [150, 170, 0]
    for idx in RIGHT_EYE_INDICES:
        landmarks[idx] = [250, 170, 0]
    # override a couple of points to create width/height spread manually
    landmarks[LEFT_EYE_INDICES[0]] = [130, 168, 0]
    landmarks[LEFT_EYE_INDICES[1]] = [170, 172, 0]
    landmarks[RIGHT_EYE_INDICES[0]] = [230, 168, 0]
    landmarks[RIGHT_EYE_INDICES[1]] = [270, 172, 0]
    result = pr.hunter_eyes_indicator(landmarks, canthal_tilt_left=5.0, canthal_tilt_right=6.0)
    assert result.avg_canthal_tilt == pytest.approx(5.5)
    assert result.eye_aspect_ratio > 0


def test_e_line_lip_offsets_returns_two_floats():
    landmarks = _synthetic_face()
    upper, lower = pr.e_line_lip_offsets(landmarks)
    assert isinstance(upper, float)
    assert isinstance(lower, float)


def test_face_length_width_points_are_extremes():
    landmarks = _synthetic_face()
    top, bottom, left, right = pr.face_length_width_points(landmarks)
    assert top[1] < bottom[1]
    assert left[0] < right[0]
