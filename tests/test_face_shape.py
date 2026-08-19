import numpy as np
import pytest

from cv_pipeline.face_shape import (
    FaceShapeRatios,
    classify_face_shape,
    compute_face_shape_ratios,
)
from cv_pipeline.landmarks import FACE_OVAL_INDICES


def _ratios(length_to_cheekbone, jaw_to_forehead, cheekbone_to_jaw, forehead_width=80, jaw_width=80):
    return FaceShapeRatios(
        face_length=100,
        forehead_width=forehead_width,
        cheekbone_width=90,
        jaw_width=jaw_width,
        length_to_cheekbone_ratio=length_to_cheekbone,
        jaw_to_forehead_ratio=jaw_to_forehead,
        cheekbone_to_jaw_ratio=cheekbone_to_jaw,
    )


def test_classify_oblong_when_face_much_longer_than_wide():
    r = _ratios(length_to_cheekbone=1.8, jaw_to_forehead=1.0, cheekbone_to_jaw=1.0)
    assert classify_face_shape(r) == "oblong"


def test_classify_round_when_short_and_even_width():
    r = _ratios(length_to_cheekbone=1.0, jaw_to_forehead=1.0, cheekbone_to_jaw=1.05)
    assert classify_face_shape(r) == "round"


def test_classify_square_when_even_width_but_longer():
    r = _ratios(length_to_cheekbone=1.1, jaw_to_forehead=1.0, cheekbone_to_jaw=1.05)
    assert classify_face_shape(r) == "square"


def test_classify_heart_when_wide_forehead_narrow_jaw():
    r = _ratios(
        length_to_cheekbone=1.2, jaw_to_forehead=0.7, cheekbone_to_jaw=1.3, forehead_width=90, jaw_width=60
    )
    assert classify_face_shape(r) == "heart"


def test_classify_diamond_when_narrow_forehead_and_jaw():
    r = _ratios(
        length_to_cheekbone=1.2, jaw_to_forehead=0.7, cheekbone_to_jaw=1.3, forehead_width=60, jaw_width=65
    )
    assert classify_face_shape(r) == "diamond"


def test_classify_defaults_to_oval():
    r = _ratios(length_to_cheekbone=1.25, jaw_to_forehead=0.95, cheekbone_to_jaw=1.05)
    assert classify_face_shape(r) == "oval"


def _elliptical_oval_landmarks(rx: float, ry: float, n_points: int = 36) -> np.ndarray:
    max_idx = max(FACE_OVAL_INDICES)
    landmarks = np.zeros((max_idx + 1, 3))
    for i, idx in enumerate(FACE_OVAL_INDICES):
        angle = 2 * np.pi * i / len(FACE_OVAL_INDICES)
        landmarks[idx] = [200 + rx * np.cos(angle), 200 + ry * np.sin(angle), 0]
    return landmarks


def test_compute_ratios_tall_ellipse_has_higher_length_ratio_than_wide_ellipse():
    tall = _elliptical_oval_landmarks(rx=60, ry=120)
    wide = _elliptical_oval_landmarks(rx=100, ry=90)

    tall_ratios = compute_face_shape_ratios(tall)
    wide_ratios = compute_face_shape_ratios(wide)

    assert tall_ratios.length_to_cheekbone_ratio > wide_ratios.length_to_cheekbone_ratio
