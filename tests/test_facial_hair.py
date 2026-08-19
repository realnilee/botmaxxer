import numpy as np
import pytest

from cv_pipeline.facial_hair import facial_hair_edge_density_ratio, facial_hair_likely
from cv_pipeline.landmarks import FACE_OVAL_INDICES, LEFT_EYE_INDICES, LIPS_INDICES, RIGHT_EYE_INDICES


def _synthetic_face_landmarks(size: int = 300) -> np.ndarray:
    n_points = max(FACE_OVAL_INDICES + LEFT_EYE_INDICES + RIGHT_EYE_INDICES + LIPS_INDICES) + 1
    landmarks = np.full((n_points, 3), [150.0, 150.0, 0.0])
    center = np.array([150, 150])
    n_oval = len(FACE_OVAL_INDICES)
    for i, idx in enumerate(FACE_OVAL_INDICES):
        angle = 2 * np.pi * i / n_oval
        landmarks[idx] = [center[0] + 100 * np.cos(angle), center[1] + 100 * np.sin(angle), 0]
    rng = np.random.default_rng(7)
    for idx in LEFT_EYE_INDICES:
        landmarks[idx] = [120 + rng.normal(scale=3), 120 + rng.normal(scale=3), 0]
    for idx in RIGHT_EYE_INDICES:
        landmarks[idx] = [180 + rng.normal(scale=3), 120 + rng.normal(scale=3), 0]
    for idx in LIPS_INDICES:
        landmarks[idx] = [150 + rng.normal(scale=5), 190 + rng.normal(scale=5), 0]
    return landmarks


def _noisy_patch(shape, y0, y1, scale, base=150, seed=0):
    img = np.full(shape, base, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    noise = np.clip(base + rng.normal(scale=scale, size=(y1 - y0, shape[1], 3)), 0, 255).astype(np.uint8)
    img[y0:y1] = noise
    return img


def test_bare_jaw_gives_low_ratio():
    size = 300
    landmarks = _synthetic_face_landmarks(size)
    # smooth everywhere -> jaw and forehead should look similarly (low) textured
    img = np.full((size, size, 3), 150, dtype=np.uint8)
    ratio = facial_hair_edge_density_ratio(img, landmarks)
    likely, _ = facial_hair_likely(img, landmarks)
    assert ratio < 1.6
    assert likely is False


def test_textured_jaw_gives_high_ratio():
    size = 300
    landmarks = _synthetic_face_landmarks(size)
    img = np.full((size, size, 3), 150, dtype=np.uint8)
    # add heavy high-frequency noise only in the lower half (jaw region, below lips ~y=190 up to chin ~y=250)
    rng = np.random.default_rng(1)
    jaw_noise = np.clip(150 + rng.normal(scale=80, size=(60, size, 3)), 0, 255).astype(np.uint8)
    img[190:250] = jaw_noise

    ratio = facial_hair_edge_density_ratio(img, landmarks)
    likely, _ = facial_hair_likely(img, landmarks)
    assert ratio > 1.6
    assert likely is True


def test_raises_on_degenerate_region():
    landmarks = np.zeros((10, 3))
    face_oval = [0, 1, 2]
    landmarks[0] = [0, 0, 0]
    landmarks[1] = [1, 0, 0]
    landmarks[2] = [0, 1, 0]
    img = np.full((10, 10, 3), 150, dtype=np.uint8)
    with pytest.raises(ValueError):
        facial_hair_edge_density_ratio(
            img, landmarks, face_oval_indices=face_oval, lips_indices=[0], left_eye_indices=[1], right_eye_indices=[2]
        )
