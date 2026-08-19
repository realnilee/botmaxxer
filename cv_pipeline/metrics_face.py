"""Facial metrics graded by evidence quality -- see docs/01_research_dossier.md section 1.

Design principle: every metric here is computed with GENERIC geometric
techniques (convex hull, nearest-neighbor point-cloud matching, extremum
search) rather than hand-picked "landmark index #123 = anatomical point X"
assumptions we cannot currently verify against a real photo. Where an
approximation is used, it's called out explicitly in the docstring.

Evidence tiers (see dossier for citations):
    symmetry            -> weak (small weight in any composite score)
    canthal_tilt         -> moderate-strong (female faces), weak (male faces)
    gonial_angle          -> moderate (clinically measured from a PROFILE view --
                             see gonial_angle_estimate; works geometrically on any
                             angle bucket, but only the profile reading matches
                             the orthodontic literature's measurement protocol)
    nasolabial_angle       -> moderate (rhinoplasty/orthodontic literature,
                             PROFILE view only)
    skin_homogeneity      -> strong
    averageness_distance  -> strong, but needs an external population-mean
                             reference dataset not included here
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cv_pipeline.landmarks import (
    FACE_OVAL_INDICES,
    LEFT_EYE_INDICES,
    LIPS_INDICES,
    NOSE_INDICES,
    RIGHT_EYE_INDICES,
)


# ---------------------------------------------------------------------------
# Symmetry (weak evidence -- low weight in any composite score)
# ---------------------------------------------------------------------------

def facial_symmetry_asymmetry_score(
    landmarks_px: np.ndarray, face_oval_indices: list[int] = FACE_OVAL_INDICES
) -> float:
    """Lower = more symmetric. Normalized by face width so it's scale-independent.

    Mirrors the whole landmark cloud across the vertical midline and measures
    nearest-neighbor distance to the original cloud -- avoids relying on an
    unverified left/right index correspondence table.

    REQUIRES a near-frontal photo. Confirmed on real test photos: a profile
    shot (yaw=63 deg) scored 0.11 vs. ~0.02-0.04 for front/three-quarter
    shots of the same person -- not because the face is more asymmetric, but
    because a profile view only shows one side, which this metric cannot
    distinguish from genuine asymmetry. Gate to the "front" angle bucket in
    the orchestration layer.
    """
    midline_x = symmetry_midline_x(landmarks_px, face_oval_indices)
    mirrored = landmarks_px.copy()
    mirrored[:, 0] = 2 * midline_x - mirrored[:, 0]

    orig_2d = landmarks_px[:, :2]
    mirr_2d = mirrored[:, :2]
    diffs = orig_2d[:, None, :] - mirr_2d[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    nearest = dists.min(axis=1)

    face_width = float(landmarks_px[face_oval_indices, 0].ptp())
    if face_width == 0:
        raise ValueError("degenerate face width in facial_symmetry_asymmetry_score")
    return float(nearest.mean() / face_width)


# ---------------------------------------------------------------------------
# Canthal tilt (moderate-strong for female faces, weak for male -- dossier sec.1)
# ---------------------------------------------------------------------------

def symmetry_midline_x(landmarks_px: np.ndarray, face_oval_indices: list[int] = FACE_OVAL_INDICES) -> float:
    """The vertical line facial_symmetry_asymmetry_score mirrors across -- exposed
    so the report layer can draw the exact same line it scored, not a redrawn
    approximation of it."""
    return float(landmarks_px[face_oval_indices, 0].mean())


def eye_corner_points(landmarks_px: np.ndarray, eye_indices: list[int], midline_x: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (inner_corner, outer_corner) found by distance-to-midline extrema,
    not a hand-picked index -- robust to which exact index MediaPipe assigns.

    Public (not `_`-prefixed) because the report layer draws exactly this
    line on the photo -- reusing this function instead of recomputing the
    corners guarantees the drawn line always matches what was scored.
    """
    eye_points = landmarks_px[eye_indices, :2]
    dist_to_midline = np.abs(eye_points[:, 0] - midline_x)
    inner = eye_points[int(np.argmin(dist_to_midline))]
    outer = eye_points[int(np.argmax(dist_to_midline))]
    return inner, outer


def canthal_tilt_degrees(
    landmarks_px: np.ndarray,
    eye_indices: list[int],
    face_oval_indices: list[int] = FACE_OVAL_INDICES,
) -> float:
    """Positive = outer corner higher than inner corner (upward/"fox eye" tilt).

    Uses |dx| rather than signed dx deliberately: the left and right eyes sit
    on opposite sides of the midline, so "inner -> outer" points in opposite
    raw x-directions for each eye. A naive angle_to_horizontal(inner, outer)
    picks up that sign flip and reports ~180 deg instead of the true small
    tilt angle for whichever eye happens to have outer_x < inner_x -- this
    was caught by running against real photos (see validation notes), not by
    the synthetic unit tests, which happened to only exercise the case where
    outer_x > inner_x.
    """
    midline_x = symmetry_midline_x(landmarks_px, face_oval_indices)
    inner, outer = eye_corner_points(landmarks_px, eye_indices, midline_x)
    dy = inner[1] - outer[1]  # positive if outer corner sits higher (smaller y)
    dx = abs(outer[0] - inner[0])
    if dx == 0:
        raise ValueError("canthal_tilt_degrees: degenerate eye width (dx=0)")
    return float(np.degrees(np.arctan2(dy, dx)))


# ---------------------------------------------------------------------------
# Gonial angle (moderate evidence -- dossier sec.1)
# ---------------------------------------------------------------------------

def gonial_angle_points(
    landmarks_px: np.ndarray,
    face_oval_indices: list[int] = FACE_OVAL_INDICES,
    side: str = "right",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (gonion, ramus_ref, chin) -- the three points gonial_angle_estimate
    measures its angle from. Public so the report layer draws the exact same
    triangle it scored, not a redrawn approximation of it.
    """
    oval = landmarks_px[face_oval_indices, :2]
    midline_x = float(oval[:, 0].mean())

    chin = oval[int(np.argmax(oval[:, 1]))]  # lowest point = chin (menton)
    eye_level_y = float(oval[:, 1].min() + (chin[1] - oval[:, 1].min()) * 0.35)

    side_mask = (oval[:, 0] > midline_x) if side == "right" else (oval[:, 0] < midline_x)
    lower_half_mask = oval[:, 1] > (oval[:, 1].min() + (chin[1] - oval[:, 1].min()) * 0.5)
    candidates = oval[side_mask & lower_half_mask]
    if len(candidates) == 0:
        raise ValueError("gonial_angle_points: no jaw contour points found on requested side")
    dist_from_midline = np.abs(candidates[:, 0] - midline_x)
    gonion = candidates[int(np.argmax(dist_from_midline))]

    ear_candidates = oval[side_mask]
    ramus_ref = ear_candidates[int(np.argmin(np.abs(ear_candidates[:, 1] - eye_level_y)))]

    return gonion, ramus_ref, chin


def gonial_angle_estimate(
    landmarks_px: np.ndarray,
    face_oval_indices: list[int] = FACE_OVAL_INDICES,
    side: str = "right",
) -> float:
    """Approximates the jaw (gonial) angle in degrees using generic extrema on
    the face-oval contour: chin = lowest point, gonion = widest point of the
    lower half, ramus reference = oval point nearest eye-height on that side.

    This is a geometric APPROXIMATION, not a verified anatomical landmark
    lookup -- validate against real photos before trusting absolute values
    (docs/03_test_plan.md section 1).
    """
    gonion, ramus_ref, chin = gonial_angle_points(landmarks_px, face_oval_indices, side)

    v1 = ramus_ref - gonion
    v2 = chin - gonion
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        raise ValueError("gonial_angle_estimate: degenerate vectors")
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


# ---------------------------------------------------------------------------
# Nasolabial angle (moderate evidence -- dossier addendum, PROFILE view only)
# ---------------------------------------------------------------------------

def nasolabial_angle_points(
    landmarks_px: np.ndarray,
    nose_indices: list[int] = NOSE_INDICES,
    lips_indices: list[int] = LIPS_INDICES,
    face_oval_indices: list[int] = FACE_OVAL_INDICES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (nose_tip, subnasale, upper_lip_point).

    Point selection verified against a real profile photo (not guessed):
    nose_tip = the nose-region point protruding furthest from the face-oval
    center (index 1 in the standard MediaPipe mesh, confirmed by visual
    inspection -- this is the same index used in many independent
    head-pose-estimation tutorials, which increases confidence it's right).
    subnasale = the lowest (max-y) nose-region point, i.e. where the nose
    meets the upper lip. upper_lip_point = the topmost (min-y) lips-region
    point, i.e. the upper lip's most superior point in the 2D projection.
    This landmark-based angle is a standard simplification of the true
    clinical measurement (which uses tangent lines to the columella and
    upper lip, not raw points) used in photogrammetric analysis -- treat as
    approximate.
    """
    oval = landmarks_px[face_oval_indices, :2]
    ref_x = float(oval[:, 0].mean())
    nose_pts = landmarks_px[nose_indices, :2]
    protrusion = np.abs(nose_pts[:, 0] - ref_x)
    nose_tip = nose_pts[int(np.argmax(protrusion))]
    subnasale = subnasale_point(landmarks_px, nose_indices)

    lips_pts = landmarks_px[lips_indices, :2]
    upper_lip = lips_pts[int(np.argmin(lips_pts[:, 1]))]

    return nose_tip, subnasale, upper_lip


def subnasale_point(landmarks_px: np.ndarray, nose_indices: list[int] = NOSE_INDICES) -> np.ndarray:
    """The lowest (max-y) nose-region point -- where the nose meets the
    upper lip. Unlike nose_tip (protrusion-based), this doesn't need a
    profile view, so it's also reused by popular_ratios.py for front-view
    facial-thirds/midface measurements."""
    nose_pts = landmarks_px[nose_indices, :2]
    return nose_pts[int(np.argmax(nose_pts[:, 1]))]


def nasolabial_angle_estimate(
    landmarks_px: np.ndarray,
    nose_indices: list[int] = NOSE_INDICES,
    lips_indices: list[int] = LIPS_INDICES,
    face_oval_indices: list[int] = FACE_OVAL_INDICES,
) -> float:
    """Angle at the subnasale between the nose tip and the upper lip.

    REQUIRES a profile (or strong three-quarter) photo -- in a front view the
    nose tip / subnasale barely separate horizontally, and the angle becomes
    noise-dominated (same class of problem as gonial_angle_estimate on a
    frontal photo). Commonly cited normal range in rhinoplasty/orthodontic
    literature: ~90-120 degrees (moderate evidence, see dossier addendum).
    Sanity-checked on a real profile photo: returned 103.9 deg, squarely
    inside that cited range -- not independently clinically validated, but
    not an implausible output either.
    """
    nose_tip, subnasale, upper_lip = nasolabial_angle_points(landmarks_px, nose_indices, lips_indices, face_oval_indices)
    v1 = nose_tip - subnasale
    v2 = upper_lip - subnasale
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        raise ValueError("nasolabial_angle_estimate: degenerate vectors")
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


# ---------------------------------------------------------------------------
# Facial convexity (moderate evidence -- orthodontic literature, PROFILE only)
# ---------------------------------------------------------------------------

def facial_convexity_points(landmarks_px: np.ndarray):
    """Returns (brow, subnasale, chin) -- glabella/subnasale/pogonion proxies."""
    from cv_pipeline.popular_ratios import brow_point

    brow = brow_point(landmarks_px)
    subnasale = subnasale_point(landmarks_px)
    oval = landmarks_px[FACE_OVAL_INDICES, :2]
    chin = oval[int(np.argmax(oval[:, 1]))]
    return brow, subnasale, chin


def facial_convexity_angle(landmarks_px: np.ndarray) -> float:
    """Angle at the subnasale between brow (glabella proxy) and chin
    (pogonion proxy) -- approximates 'total facial convexity', PROFILE only.
    Clinical citations for the true protocol (nasion-subnasale-pogonion,
    hairline-referenced) run higher than what this landmark set measures
    (sanity check on a real photo: 132.7 deg) -- scoring band is calibrated
    to this method's own output, not the textbook figure."""
    brow, subnasale, chin = facial_convexity_points(landmarks_px)
    v1 = brow - subnasale
    v2 = chin - subnasale
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        raise ValueError("facial_convexity_angle: degenerate vectors")
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


# ---------------------------------------------------------------------------
# Skin homogeneity (strong evidence -- dossier sec.1)
# ---------------------------------------------------------------------------

def _polygon_mask(shape: tuple[int, int], points_px: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    hull = cv2.convexHull(points_px.astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    return mask


def skin_homogeneity_score(image_bgr: np.ndarray, landmarks_px: np.ndarray) -> float:
    """Lower = more homogeneous skin tone/texture (dossier: strong predictor).

    Builds a face-oval mask minus eyes/lips (convex hulls, not exact
    segmentation) and returns the std-dev of the L channel in Lab color space
    within that region.
    """
    h, w = image_bgr.shape[:2]
    face_mask = _polygon_mask((h, w), landmarks_px[FACE_OVAL_INDICES, :2])
    exclude_mask = np.zeros((h, w), dtype=np.uint8)
    for idx_set in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES, LIPS_INDICES):
        pts = landmarks_px[idx_set, :2]
        # pad the hull slightly so we exclude surrounding skin too
        centroid = pts.mean(axis=0)
        padded = centroid + (pts - centroid) * 1.6
        exclude_mask |= _polygon_mask((h, w), padded)

    region_mask = (face_mask.astype(bool)) & (~exclude_mask.astype(bool))
    if region_mask.sum() < 50:
        raise ValueError("skin_homogeneity_score: usable skin region too small")

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    return float(l_channel[region_mask].std())


# ---------------------------------------------------------------------------
# Averageness (strong evidence -- dossier sec.1, needs external reference data)
# ---------------------------------------------------------------------------

def procrustes_align(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Best-fit translation+rotation+uniform-scale of `points` onto `reference` (both Nx2)."""
    p_centroid = points.mean(axis=0)
    r_centroid = reference.mean(axis=0)
    p = points - p_centroid
    r = reference - r_centroid
    p_scale = np.linalg.norm(p)
    r_scale = np.linalg.norm(r)
    if p_scale == 0 or r_scale == 0:
        raise ValueError("procrustes_align: degenerate point set")
    p_n, r_n = p / p_scale, r / r_scale
    u, _, vt = np.linalg.svd(p_n.T @ r_n)
    rotation = u @ vt
    return (p_n @ rotation) * r_scale + r_centroid


def averageness_distance(
    landmarks_px: np.ndarray, population_mean_px: np.ndarray, indices: list[int] | None = None
) -> float:
    """Lower = closer to population-average face shape.

    `population_mean_px` must be supplied by the caller (Nx2 or Nx3 array of
    the same landmark indices, averaged over a real reference dataset). No
    such dataset is fabricated or bundled here -- building/licensing one is a
    separate task (see docs/02_implementation_plan.md open questions).
    """
    idx = indices if indices is not None else list(range(landmarks_px.shape[0]))
    a = landmarks_px[idx, :2]
    b = population_mean_px[idx, :2]
    aligned = procrustes_align(a, b)
    b_scale = float(np.linalg.norm(b - b.mean(axis=0)))
    if b_scale == 0:
        raise ValueError("averageness_distance: degenerate reference shape")
    return float(np.mean(np.linalg.norm(aligned - b, axis=1)) / b_scale)


@dataclass
class FaceMetrics:
    symmetry_asymmetry: float
    canthal_tilt_left: float
    canthal_tilt_right: float
    gonial_angle_left: float | None
    gonial_angle_right: float | None
    skin_homogeneity: float
    facial_hair_detected: bool
    facial_hair_edge_ratio: float
    averageness: float | None = None  # None until a reference dataset is wired in


def compute_face_metrics(
    image_bgr: np.ndarray, landmarks_px: np.ndarray, population_mean_px: np.ndarray | None = None
) -> FaceMetrics:
    # imported here (not at module top) to avoid a cv_pipeline.facial_hair <->
    # cv_pipeline.metrics_face circular import if facial_hair.py grows to
    # depend on metrics later
    from cv_pipeline.facial_hair import facial_hair_likely

    has_beard, beard_ratio = facial_hair_likely(image_bgr, landmarks_px)

    return FaceMetrics(
        symmetry_asymmetry=facial_symmetry_asymmetry_score(landmarks_px),
        canthal_tilt_left=canthal_tilt_degrees(landmarks_px, LEFT_EYE_INDICES),
        canthal_tilt_right=canthal_tilt_degrees(landmarks_px, RIGHT_EYE_INDICES),
        # jaw-contour landmarks are not verified reliable under facial hair
        # (docs/01_research_dossier.md addendum) -- suppress rather than
        # report a number that may be measuring beard outline, not jawline
        gonial_angle_left=None if has_beard else gonial_angle_estimate(landmarks_px, side="left"),
        gonial_angle_right=None if has_beard else gonial_angle_estimate(landmarks_px, side="right"),
        skin_homogeneity=skin_homogeneity_score(image_bgr, landmarks_px),
        facial_hair_detected=has_beard,
        facial_hair_edge_ratio=beard_ratio,
        averageness=(
            averageness_distance(landmarks_px, population_mean_px)
            if population_mean_px is not None
            else None
        ),
    )
