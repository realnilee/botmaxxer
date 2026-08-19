"""Facial hair (beard/stubble) presence heuristic.

Why this exists: jaw-contour-dependent metrics (gonial_angle_estimate in
metrics_face.py) assume MediaPipe's face-oval landmarks sit on skin. Research
found no documentation either way on whether MediaPipe's landmarks stay
skin-accurate under a beard (see docs/01_research_dossier.md addendum) --
so rather than silently trust or silently distrust the jaw metrics, we
detect likely facial hair and flag/suppress those metrics when present.

This is a LIGHTWEIGHT GEOMETRIC HEURISTIC (edge-density comparison), not a
trained classifier. Real CelebA-attribute-trained classifiers exist
(see dossier) and would be more accurate -- swapping this out is a fair
future improvement, not done here to avoid pulling in an unvetted
third-party model/weights mid-session.
"""
from __future__ import annotations

import cv2
import numpy as np

from cv_pipeline.landmarks import FACE_OVAL_INDICES, LEFT_EYE_INDICES, LIPS_INDICES, RIGHT_EYE_INDICES


def _face_oval_mask(shape: tuple[int, int], oval_px: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    hull = cv2.convexHull(oval_px.astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    return mask


def _band_mask(shape: tuple[int, int], oval_mask: np.ndarray, y_min: float, y_max: float) -> np.ndarray:
    row_mask = np.zeros(shape, dtype=np.uint8)
    y0, y1 = sorted((int(max(y_min, 0)), int(min(y_max, shape[0]))))
    row_mask[y0:y1, :] = 1
    return oval_mask & row_mask


def facial_hair_edge_density_ratio(
    image_bgr: np.ndarray,
    landmarks_px: np.ndarray,
    face_oval_indices: list[int] = FACE_OVAL_INDICES,
    lips_indices: list[int] = LIPS_INDICES,
    left_eye_indices: list[int] = LEFT_EYE_INDICES,
    right_eye_indices: list[int] = RIGHT_EYE_INDICES,
) -> float:
    """Ratio of edge density in the jaw/chin region vs. the forehead region.

    Facial hair reads as dense high-frequency texture (many short edges)
    compared to bare skin, so a high ratio suggests a beard/stubble.
    """
    h, w = image_bgr.shape[:2]
    oval = landmarks_px[face_oval_indices, :2]
    oval_mask = _face_oval_mask((h, w), oval)

    chin_y = float(oval[:, 1].max())
    oval_top_y = float(oval[:, 1].min())
    lips_y = float(landmarks_px[lips_indices, 1].mean())
    eyes_y = float(
        np.concatenate([landmarks_px[left_eye_indices, 1], landmarks_px[right_eye_indices, 1]]).mean()
    )

    jaw_mask = _band_mask((h, w), oval_mask, lips_y, chin_y)
    forehead_mask = _band_mask((h, w), oval_mask, oval_top_y, eyes_y)

    jaw_pixels = int(jaw_mask.sum())
    forehead_pixels = int(forehead_mask.sum())
    if jaw_pixels < 50 or forehead_pixels < 50:
        raise ValueError("facial_hair_edge_density_ratio: usable region too small")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = (cv2.Canny(gray, 50, 150) > 0)

    jaw_edge_density = float((edges & jaw_mask.astype(bool)).sum()) / jaw_pixels
    forehead_edge_density = float((edges & forehead_mask.astype(bool)).sum()) / forehead_pixels

    if forehead_edge_density == 0:
        return float("inf") if jaw_edge_density > 0 else 1.0
    return jaw_edge_density / forehead_edge_density


def facial_hair_likely(
    image_bgr: np.ndarray, landmarks_px: np.ndarray, ratio_threshold: float = 1.6
) -> tuple[bool, float]:
    """Returns (likely_present, edge_density_ratio).

    ratio_threshold=1.6 is a starting point calibrated against one real
    bearded photo (ratio ~2x) and needs a broader labeled photo set to
    validate false-positive/negative rates (docs/03_test_plan.md).
    """
    ratio = facial_hair_edge_density_ratio(image_bgr, landmarks_px)
    return ratio >= ratio_threshold, ratio
