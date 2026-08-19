"""Popular beauty ratios -- the golden-ratio/looksmaxxing-community checklist
(face proportions, eye spacing, midface, lip ratio, fWHR, jaw width, "hunter
eyes"). Evidence tier: folklore across the board (see docs/01_research_dossier.md)
-- these are the widely shared social-media targets, not clinical literature.
Included in the report and in the composite score at a low weight, same
treatment as any other metric, just labeled by its own tier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cv_pipeline.geometry import distance
from cv_pipeline.landmarks import (
    FACE_OVAL_INDICES,
    LEFT_EYE_INDICES,
    LEFT_EYEBROW_INDICES,
    LIPS_INDICES,
    NOSE_INDICES,
    RIGHT_EYE_INDICES,
    RIGHT_EYEBROW_INDICES,
)
from cv_pipeline.metrics_face import eye_corner_points, nasolabial_angle_points, subnasale_point, symmetry_midline_x

PHI = 1.618


def brow_point(landmarks_px: np.ndarray) -> np.ndarray:
    """Topmost (min-y) point across both eyebrows -- used as the 'upper
    face' boundary for facial-thirds / midface / fWHR."""
    idx = LEFT_EYEBROW_INDICES + RIGHT_EYEBROW_INDICES
    pts = landmarks_px[idx, :2]
    return pts[int(np.argmin(pts[:, 1]))]


def face_length_width_points(landmarks_px: np.ndarray, face_oval_indices: list[int] = FACE_OVAL_INDICES):
    oval = landmarks_px[face_oval_indices, :2]
    top = oval[int(np.argmin(oval[:, 1]))]
    bottom = oval[int(np.argmax(oval[:, 1]))]
    left = oval[int(np.argmin(oval[:, 0]))]
    right = oval[int(np.argmax(oval[:, 0]))]
    return top, bottom, left, right


def golden_ratio_face(landmarks_px: np.ndarray) -> float:
    """Face length / face width. Popular target: PHI (1.618)."""
    top, bottom, left, right = face_length_width_points(landmarks_px)
    length = distance(top, bottom)
    width = distance(left, right)
    if width == 0:
        raise ValueError("golden_ratio_face: degenerate width")
    return length / width


def facial_thirds_points(landmarks_px: np.ndarray, face_oval_indices: list[int] = FACE_OVAL_INDICES):
    brow = brow_point(landmarks_px)
    subnasale = subnasale_point(landmarks_px)
    chin = landmarks_px[face_oval_indices, :2][int(np.argmax(landmarks_px[face_oval_indices, 1]))]
    return brow, subnasale, chin


def facial_thirds_ratio(landmarks_px: np.ndarray) -> float:
    """(brow->subnasale) / (subnasale->chin). Popular target: 1.0 (equal thirds)."""
    brow, subnasale, chin = facial_thirds_points(landmarks_px)
    upper = abs(subnasale[1] - brow[1])
    lower = abs(chin[1] - subnasale[1])
    if lower == 0:
        raise ValueError("facial_thirds_ratio: degenerate lower third")
    return upper / lower


def midface_ratio(landmarks_px: np.ndarray) -> float:
    """Bizygomatic (cheekbone) width / (brow->subnasale) height. Popular target: ~1.0."""
    from cv_pipeline.face_shape import face_shape_band_points

    bands = face_shape_band_points(landmarks_px)
    cheek_l, cheek_r = bands["cheekbone"]
    width = distance(cheek_l, cheek_r)
    brow = brow_point(landmarks_px)
    subnasale = subnasale_point(landmarks_px)
    height = abs(subnasale[1] - brow[1])
    if height == 0:
        raise ValueError("midface_ratio: degenerate height")
    return width / height


def fwhr(landmarks_px: np.ndarray) -> float:
    """Facial width-to-height ratio: bizygomatic width / (brow->upper lip).
    Popular target band varies by source; commonly cited average ~1.9-2.0."""
    from cv_pipeline.face_shape import face_shape_band_points

    bands = face_shape_band_points(landmarks_px)
    cheek_l, cheek_r = bands["cheekbone"]
    width = distance(cheek_l, cheek_r)
    brow = brow_point(landmarks_px)
    lips_pts = landmarks_px[LIPS_INDICES, :2]
    upper_lip = lips_pts[int(np.argmin(lips_pts[:, 1]))]
    height = abs(upper_lip[1] - brow[1])
    if height == 0:
        raise ValueError("fwhr: degenerate height")
    return width / height


def eye_spacing_points(landmarks_px: np.ndarray):
    midline_x = symmetry_midline_x(landmarks_px)
    left_inner, left_outer = eye_corner_points(landmarks_px, LEFT_EYE_INDICES, midline_x)
    right_inner, right_outer = eye_corner_points(landmarks_px, RIGHT_EYE_INDICES, midline_x)
    return left_inner, left_outer, right_inner, right_outer


def eye_spacing_ratio(landmarks_px: np.ndarray) -> float:
    """Intercanthal gap / average eye width. Popular target: 1.0 ('one eye-width apart')."""
    left_inner, left_outer, right_inner, right_outer = eye_spacing_points(landmarks_px)
    gap = distance(left_inner, right_inner)
    left_w = distance(left_inner, left_outer)
    right_w = distance(right_inner, right_outer)
    avg_w = (left_w + right_w) / 2
    if avg_w == 0:
        raise ValueError("eye_spacing_ratio: degenerate eye width")
    return gap / avg_w


def nose_mouth_points(landmarks_px: np.ndarray):
    nose_pts = landmarks_px[NOSE_INDICES, :2]
    nose_left = nose_pts[int(np.argmin(nose_pts[:, 0]))]
    nose_right = nose_pts[int(np.argmax(nose_pts[:, 0]))]
    lips_pts = landmarks_px[LIPS_INDICES, :2]
    mouth_left = lips_pts[int(np.argmin(lips_pts[:, 0]))]
    mouth_right = lips_pts[int(np.argmax(lips_pts[:, 0]))]
    return nose_left, nose_right, mouth_left, mouth_right


def nose_mouth_width_ratio(landmarks_px: np.ndarray) -> float:
    """Mouth width / nose width. Popular target: ~1.5-1.618."""
    nose_left, nose_right, mouth_left, mouth_right = nose_mouth_points(landmarks_px)
    nose_width = distance(nose_left, nose_right)
    mouth_width = distance(mouth_left, mouth_right)
    if nose_width == 0:
        raise ValueError("nose_mouth_width_ratio: degenerate nose width")
    return mouth_width / nose_width


def jaw_to_face_width_points(landmarks_px: np.ndarray):
    from cv_pipeline.face_shape import face_shape_band_points

    bands = face_shape_band_points(landmarks_px)
    return bands["jaw"], bands["cheekbone"]


def jaw_to_face_width_ratio(landmarks_px: np.ndarray) -> float:
    """Jaw width / cheekbone width -- 'chiselled jaw' proxy. Popular target: ~0.75-0.85."""
    (jaw_l, jaw_r), (cheek_l, cheek_r) = jaw_to_face_width_points(landmarks_px)
    jaw_w = distance(jaw_l, jaw_r)
    cheek_w = distance(cheek_l, cheek_r)
    if cheek_w == 0:
        raise ValueError("jaw_to_face_width_ratio: degenerate cheekbone width")
    return jaw_w / cheek_w


def lip_ratio_points(landmarks_px: np.ndarray, lips_indices: list[int] = LIPS_INDICES):
    lips_pts = landmarks_px[lips_indices, :2]
    top = lips_pts[int(np.argmin(lips_pts[:, 1]))]
    bottom = lips_pts[int(np.argmax(lips_pts[:, 1]))]
    left = lips_pts[int(np.argmin(lips_pts[:, 0]))]
    right = lips_pts[int(np.argmax(lips_pts[:, 0]))]
    seam_y = (left[1] + right[1]) / 2
    return top, bottom, left, right, seam_y


def lip_ratio(landmarks_px: np.ndarray) -> float:
    """Lower lip height / upper lip height (seam approximated by mouth-corner
    height). Popular target: ~1.6 ('golden ratio lips')."""
    top, bottom, left, right, seam_y = lip_ratio_points(landmarks_px)
    upper = abs(seam_y - top[1])
    lower = abs(bottom[1] - seam_y)
    if upper == 0:
        raise ValueError("lip_ratio: degenerate upper lip height")
    return lower / upper


def e_line_points(landmarks_px: np.ndarray):
    """PROFILE-only. Points for the 'E-line'/profile-balance check: nose tip,
    chin, upper lip, lower lip. Popular beauty-content shorthand for the
    Ricketts esthetic line -- here as a descriptive proportion, not a
    clinical mm measurement (no depth calibration from a single 2D photo)."""
    nose_tip, _subnasale, upper_lip = nasolabial_angle_points(landmarks_px)
    oval = landmarks_px[FACE_OVAL_INDICES, :2]
    chin = oval[int(np.argmax(oval[:, 1]))]
    _top, lower_lip, _l, _r, _seam = lip_ratio_points(landmarks_px)
    return nose_tip, chin, upper_lip, lower_lip


def _signed_offset(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    ap = p - a
    cross = ab[0] * ap[1] - ab[1] * ap[0]
    return float(cross / np.linalg.norm(ab))


def e_line_lip_offsets(landmarks_px: np.ndarray) -> tuple[float, float]:
    """Returns (upper_lip_offset, lower_lip_offset) as a fraction of
    nose-to-chin distance -- how far each lip sits from the nose-chin line,
    signed (direction is consistent between the two, not independently
    verified against a clinical polarity convention)."""
    nose_tip, chin, upper_lip, lower_lip = e_line_points(landmarks_px)
    face_height = float(np.linalg.norm(chin - nose_tip))
    if face_height == 0:
        raise ValueError("e_line_lip_offsets: degenerate face height")
    return _signed_offset(upper_lip, nose_tip, chin) / face_height, _signed_offset(lower_lip, nose_tip, chin) / face_height


def _profile_face_height(landmarks_px: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """nose_tip, chin, and the distance between them -- shared height
    reference for the profile-only ratios below (avoids the brow/'nasion'
    landmarks, which sanity-checking on a real photo showed to be an
    unreliable forehead-slope proxy through hair)."""
    nose_tip, _subnasale, _upper_lip = nasolabial_angle_points(landmarks_px)
    oval = landmarks_px[FACE_OVAL_INDICES, :2]
    chin = oval[int(np.argmax(oval[:, 1]))]
    return nose_tip, chin, float(np.linalg.norm(chin - nose_tip))


def philtrum_ratio(landmarks_px: np.ndarray) -> float:
    """(subnasale->upper lip) / (nose_tip->chin). PROFILE only. Popular
    'short/long philtrum' trend metric."""
    _tip, _subnasale, upper_lip = nasolabial_angle_points(landmarks_px)
    subnasale = subnasale_point(landmarks_px)
    _nose_tip, _chin, face_h = _profile_face_height(landmarks_px)
    if face_h == 0:
        raise ValueError("philtrum_ratio: degenerate face height")
    return float(np.linalg.norm(upper_lip - subnasale)) / face_h


def chin_height_ratio(landmarks_px: np.ndarray) -> float:
    """(lower lip->chin) / (nose_tip->chin). PROFILE only. Popular 'strong
    chin' trend metric."""
    _top, lower_lip, _l, _r, _seam = lip_ratio_points(landmarks_px)
    nose_tip, chin, face_h = _profile_face_height(landmarks_px)
    if face_h == 0:
        raise ValueError("chin_height_ratio: degenerate face height")
    return float(np.linalg.norm(chin - lower_lip)) / face_h


def lower_face_ratio(landmarks_px: np.ndarray) -> float:
    """(subnasale->chin) / (nose_tip->chin). PROFILE only. Popular 'lower
    face proportion' trend metric."""
    subnasale = subnasale_point(landmarks_px)
    nose_tip, chin, face_h = _profile_face_height(landmarks_px)
    if face_h == 0:
        raise ValueError("lower_face_ratio: degenerate face height")
    return float(np.linalg.norm(chin - subnasale)) / face_h


@dataclass
class HunterEyesResult:
    is_hunter_eyes: bool
    avg_canthal_tilt: float
    eye_aspect_ratio: float


def hunter_eyes_indicator(landmarks_px: np.ndarray, canthal_tilt_left: float, canthal_tilt_right: float) -> HunterEyesResult:
    """Social-media 'hunter eyes' checklist: positive (upward) canthal tilt
    + a narrow/almond eye shape (high width:height aspect ratio). Purely a
    popular-culture composite, not a defined clinical trait."""
    left_pts = landmarks_px[LEFT_EYE_INDICES, :2]
    right_pts = landmarks_px[RIGHT_EYE_INDICES, :2]
    widths = []
    heights = []
    for pts in (left_pts, right_pts):
        widths.append(pts[:, 0].max() - pts[:, 0].min())
        heights.append(pts[:, 1].max() - pts[:, 1].min())
    avg_width = float(np.mean(widths))
    avg_height = float(np.mean(heights))
    aspect = avg_width / avg_height if avg_height else float("nan")
    avg_tilt = (canthal_tilt_left + canthal_tilt_right) / 2
    return HunterEyesResult(is_hunter_eyes=(avg_tilt > 3.0 and aspect > 2.6), avg_canthal_tilt=avg_tilt, eye_aspect_ratio=aspect)
