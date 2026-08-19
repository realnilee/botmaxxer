"""Pure geometry helpers shared by all metric modules.

No photo/landmark-specific knowledge lives here on purpose: these functions
operate on plain 2D/3D point coordinates so they can be unit-tested with
synthetic fixtures, independent of MediaPipe or any anatomical assumptions.
"""
from __future__ import annotations

import numpy as np

PointLike = "np.ndarray | tuple | list"


def to_array(point) -> np.ndarray:
    return np.asarray(point, dtype=float)


def distance(a, b) -> float:
    a, b = to_array(a), to_array(b)
    return float(np.linalg.norm(a - b))


def midpoint(a, b) -> np.ndarray:
    a, b = to_array(a), to_array(b)
    return (a + b) / 2.0


def angle_at_vertex(a, vertex, b) -> float:
    """Angle in degrees between rays vertex->a and vertex->b."""
    a, vertex, b = to_array(a), to_array(vertex), to_array(b)
    v1 = a - vertex
    v2 = b - vertex
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        raise ValueError("angle_at_vertex: zero-length vector")
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def angle_to_horizontal(a, b) -> float:
    """Signed angle in degrees of the line a->b relative to the horizontal axis.

    Positive = b is below-and-right of a in image coordinates (y grows downward).
    """
    a, b = to_array(a), to_array(b)
    delta = b - a
    return float(np.degrees(np.arctan2(delta[1], delta[0])))


def ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        raise ValueError("ratio: division by zero")
    return numerator / denominator


def mirror_x(point, axis_x: float) -> np.ndarray:
    """Reflect a point across a vertical line x = axis_x."""
    point = to_array(point)
    mirrored = point.copy()
    mirrored[0] = 2 * axis_x - point[0]
    return mirrored


def robust_extreme_point(points: np.ndarray, score: np.ndarray, k: int = 5) -> np.ndarray:
    """Mean of the top-k points by `score` instead of a single argmax.

    A single raw argmax/argmin ("the widest point", "the topmost point") is
    sensitive to one noisy landmark jumping by a few pixels between near-
    identical photos of the same face -- averaging a small neighborhood of
    the most-extreme points instead trades a little precision for a lot of
    frame-to-frame stability. See docs/06_face_engine_redesign.md sec.3
    (gonion instability finding).
    """
    if len(points) != len(score):
        raise ValueError("robust_extreme_point: points and score must be the same length")
    k = min(k, len(points))
    if k <= 0:
        raise ValueError("robust_extreme_point: empty point set")
    top_idx = np.argsort(score)[-k:]
    return points[top_idx].mean(axis=0)
