"""Declarative metric registry -- see docs/06_face_engine_redesign.md sec.5,14.

Every metric the front/profile face pipeline can compute is one
`MetricDefinition` in `REGISTRY` below, each wired to the centralized
`FaceReferencePoints` (cv_pipeline/reference_points.py) instead of
re-deriving its own anatomical points. `evaluate_registry` turns a photo's
resolved points into a list of `MetricResult`, each carrying an explicit
status (never a silent None) and a confidence level that actually affects
whether/how a metric should be trusted downstream.

SCOPE NOTE: this phase (Phase 2 of docs/06_face_engine_redesign.md sec.17)
migrates the metrics with real evidence-tier decisions from the Phase 1 doc
(KEEP / REWRITE / new ADD) onto the centralized point resolver, plus the
informational/folklore ratios the report still displays. It does NOT yet
implement the hierarchical hollow Structural/Harmony/Presentation PSL number
(scoring_engine, config.py's CategoryWeights is declared but unused) -- that
is next-phase work, per explicit product instruction to keep this round
scoped to the measurement/registry layer. Goode ratio and averageness are
deliberately NOT in this registry yet -- see notes at the bottom of this file
and the Phase 2 completion report.
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from cv_pipeline.config import CONFIDENCE_WEIGHT
from cv_pipeline.geometry import angle_at_vertex, distance
from cv_pipeline.lang import IS_EN, t
from cv_pipeline.metric_types import (
    Confidence,
    MetricDefinition,
    MetricResult,
    MetricStatus,
    ReferenceRange,
)
from cv_pipeline.reference_points import FaceReferencePoints, View

# ---------------------------------------------------------------------------
# Score functions -- generic band/linear shape, same pattern as scoring.py
# ---------------------------------------------------------------------------


def band_score(value: float, low: float, high: float, falloff: float) -> float:
    if low <= value <= high:
        return 100.0
    dist = (low - value) if value < low else (value - high)
    return float(max(0.0, 100.0 * (1 - dist / falloff)))


def linear_score(value: float, worst: float, best: float) -> float:
    if best == worst:
        raise ValueError("linear_score: best == worst")
    t = (value - worst) / (best - worst)
    return float(max(0.0, min(100.0, t * 100.0)))


def score_symmetry(value: float) -> float:
    return linear_score(value, worst=0.15, best=0.0)


def score_canthal_tilt(value_degrees: float) -> float:
    return band_score(value_degrees, low=4.0, high=12.0, falloff=25.0)


def score_gonial_angle(value_degrees: float, ideal: float = 130.0) -> float:
    return band_score(value_degrees, low=ideal - 5, high=ideal + 5, falloff=25.0)


def score_nasolabial_angle(value_degrees: float) -> float:
    return band_score(value_degrees, low=90.0, high=120.0, falloff=20.0)


def score_skin_homogeneity(value: float) -> float:
    return linear_score(value, worst=60.0, best=15.0)


def score_facial_convexity(value_degrees: float) -> float:
    """REWRITTEN for Phase 2 -- see docs/06_face_engine_redesign.md sec.14.
    Uses the corrected glabella(idx9)/subnasale/chin_pogonion points (the
    old band was centered on the OLD, since-replaced brow/menton points'
    output -- 132.7 deg -- which this phase found to be the wrong anatomical
    landmarks, not just an uncalibrated band). This band [158,174] is a
    general orthodontic-literature-informed heuristic (roughly "total facial
    convexity" normal being close to a straight profile), NOT independently
    re-verified against a citation this session -- kept at aesthetic_heuristic/
    weak, not scientific_anatomical/moderate, until that citation check
    happens (flagged as a remaining methodological issue)."""
    return band_score(value_degrees, low=158.0, high=174.0, falloff=22.0)


def score_e_line_offset(value_ratio: float, low: float, high: float) -> float:
    """value_ratio: signed lip-to-E-line offset as a fraction of nose-to-chin
    distance (positive = in front of / anterior to the line). REWRITTEN for
    Phase 2 -- previously e_line had NO score function at all (metrics_face
    computed the offsets, scoring.py never turned them into a score). The
    band below is a heuristic proportional translation of the classic
    Ricketts mm figures (lower lip ~0 to -2mm, upper lip ~-2 to -4mm behind
    the line) into relative units, NOT a literature-sourced ratio -- the
    exact mm-to-ratio conversion needs calibration against a labeled photo
    set (see Phase 2 completion report open issues)."""
    return band_score(value_ratio, low=low, high=high, falloff=0.08)


def score_e_line_lower(value_ratio: float) -> float:
    return score_e_line_offset(value_ratio, low=-0.04, high=0.01)


def score_e_line_upper(value_ratio: float) -> float:
    return score_e_line_offset(value_ratio, low=-0.07, high=-0.02)


def score_mentolabial_angle(value_degrees: float) -> float:
    """NEW metric for Phase 2. Piecewise-linear through the actual breakpoints
    reported by Naini FB et al., Maxillofac Plast Reconstr Surg 2017;39:4
    (psychophysical rating study, not just a descriptive norm): ~107-118 deg
    rated most attractive, up to ~140 deg acceptable, <98 or >162 rated very
    unattractive. Deliberately piecewise-linear through the cited breakpoints
    rather than a smooth curve fit to avoid implying more precision than a
    4-breakpoint study supports."""
    xp = [80.0, 98.0, 107.0, 118.0, 140.0, 162.0, 180.0]
    fp = [5.0, 15.0, 95.0, 95.0, 55.0, 15.0, 5.0]
    return float(np.interp(value_degrees, xp, fp))


def score_golden_ratio_face(value_ratio: float) -> float:
    """Phase 27: band_score against REF_GOLDEN_RATIO_FACE's dataset-derived
    range -- see that ReferenceRange's `source`/`notes` for why this is
    'typical for this measurement method,' not a validated attractiveness
    target (the phi=1.618 premise is debunked, see docs/01_research_dossier.md)."""
    return band_score(value_ratio, low=1.14, high=1.24, falloff=0.10)


# ---------------------------------------------------------------------------
# Phase 29: popular looksmaxxing-convention score functions for 6 of the 9
# previously-informational folklore metrics -- see REF_* ReferenceRange
# objects near each metric's definition below for the exact source of each
# number (looksmax.org threads, neoclassical/Farkas canon citations), per
# explicit product instruction: this is an informational/community product,
# not a scientific one, so widely-cited popular convention numbers are
# scored (weighted down via EVIDENCE_WEIGHTS["folklore"]=0.15 same as
# golden_ratio_face already was), not withheld for lack of scientific
# backing -- but every number here is a REAL cited community convention,
# never invented by this codebase. See docs/06_face_engine_redesign.md
# sec.14/31 for the pre-Phase-29 "informational only" decision this
# reverses, and this phase's own report for the reversal's rationale.
# ---------------------------------------------------------------------------


def score_facial_thirds(value_ratio: float) -> float:
    """Popular target ~1.0 ('equal thirds', classical Vitruvius/da Vinci
    neoclassical canon) -- see REF_FACIAL_THIRDS. A narrower masculine
    alternative (~0.87-0.89) is debated within looksmax.org itself, not a
    second consensus number, so not used as the band."""
    return band_score(value_ratio, low=0.90, high=1.10, falloff=0.20)


def score_eye_spacing_ratio(value_ratio: float) -> float:
    """Popular target ~1.0 ('one eye width apart'), cited range 0.93-1.04
    on looksmax.org -- see REF_EYE_SPACING_RATIO. falloff widened from the
    original 0.20 to 0.45: with the tighter falloff, two real photos
    (measured 1.219 and 1.270 via this exact landmark-distance formula)
    both landed at or near a hard 0 despite being a plausible, unremarkable
    amount above the popular "ideal" -- the original falloff made this
    metric near-binary for real photos instead of a gradient. Widening it
    keeps the same target center but spreads real-world values across a
    meaningful range instead of collapsing most of them to 0."""
    return band_score(value_ratio, low=0.93, high=1.04, falloff=0.45)


def score_jaw_to_face_width_ratio(value_ratio: float) -> float:
    """Popular target 0.75-0.90 (core cluster ~0.80-0.85 across several
    looksmax.org threads + jaw-implant aesthetic-surgery sources) -- see
    REF_JAW_TO_FACE_WIDTH_RATIO."""
    return band_score(value_ratio, low=0.75, high=0.90, falloff=0.15)


def score_lip_ratio(value_ratio: float) -> float:
    """Popular target 1.6 ('golden ratio lips', widely cited in aesthetic
    medicine/beauty media AND looksmax content) -- see REF_LIP_RATIO for
    the honest caveat that actual preference-rating research (PMFA
    Journal 2024, JAMA Facial Plastic Surgery 2017) found 1:1 preferred
    over 1:1.6 by a majority of raters, i.e. this is the popular claim,
    not the research finding."""
    return band_score(value_ratio, low=1.5, high=1.7, falloff=0.3)


def score_midface_ratio(value_ratio: float) -> float:
    """Recalibrated band -- see REF_MIDFACE_RATIO's notes for the full
    reasoning. The original 0.9-1.1 band was borrowed from looksmax.org
    threads that mostly measure a DIFFERENT pair of points (interpupillary
    distance / pupil-to-lip height); this metric's own formula (bizygomatic
    cheekbone width / brow-to-subnasale height, see _raw_midface_ratio)
    structurally produces ~1.8-2.2 for essentially any real adult face
    (standard Farkas anthropometric norms: ~130-145mm cheekbone width over
    ~55-70mm brow-to-nose-base height), so the old band silently scored
    ~0/100 for almost everyone -- confirmed on two real photos (1.879,
    1.971), both nowhere near 0.9-1.1. Recentered on this formula's actual
    realistic output range instead."""
    return band_score(value_ratio, low=1.9, high=2.2, falloff=0.4)


def score_nose_mouth_width_ratio(value_ratio: float) -> float:
    """Popular target 1.5 (neoclassical/Farkas canon: mouth ~1.5x nose
    width, also independently cited on looksmax.org, cluster 1.4-1.6) --
    see REF_NOSE_MOUTH_WIDTH_RATIO."""
    return band_score(value_ratio, low=1.4, high=1.6, falloff=0.2)


def score_chin_height_ratio(value_ratio: float) -> float:
    """Popular 'chin-to-philtrum ratio' target 2.0-3.0 (looksmax.org) --
    see REF_CHIN_HEIGHT_RATIO. Formula redefined in Phase 29, see
    _raw_chin_height_ratio's docstring."""
    return band_score(value_ratio, low=2.0, high=3.0, falloff=0.5)


def score_lower_face_ratio(value_ratio: float) -> float:
    """Popular looksmax.org 'masculine lower third' target 0.40-0.45 (of
    whole hairline-to-chin face height) -- see REF_LOWER_FACE_RATIO.
    Formula redefined in Phase 29, see _raw_lower_face_ratio's docstring."""
    return band_score(value_ratio, low=0.40, high=0.45, falloff=0.05)


# ---------------------------------------------------------------------------
# Raw measurement functions: (points, landmarks_px, image_bgr) -> float
# ---------------------------------------------------------------------------


def _raw_symmetry(points: FaceReferencePoints, landmarks_px: np.ndarray, _img) -> float:
    from cv_pipeline.metrics_face import facial_symmetry_asymmetry_score

    return facial_symmetry_asymmetry_score(landmarks_px)


def _raw_canthal_tilt(points: FaceReferencePoints, _lm, _img) -> float:
    def tilt(inner: np.ndarray, outer: np.ndarray) -> float:
        dy = inner[1] - outer[1]
        dx = abs(outer[0] - inner[0])
        if dx == 0:
            raise ValueError("_raw_canthal_tilt: degenerate eye width")
        return float(np.degrees(np.arctan2(dy, dx)))

    left = tilt(points.eye_left_inner, points.eye_left_outer)
    right = tilt(points.eye_right_inner, points.eye_right_outer)
    return (left + right) / 2.0


def _raw_gonial_angle(points: FaceReferencePoints, _lm, _img) -> float:
    """Phase 23 (docs/06_face_engine_redesign.md sec.33): a profile photo
    shows only ONE side of the jaw -- the gonion_left/gonion_right (and
    ramus_ref_left/right) split by reference_points.py is a left/right-of-
    midline split, NOT a near-side/far-side one. For a real profile test
    photo, measuring both sides independently found a 22-degree gap
    (119.8 vs 97.8 deg) between them: the side away from the nose's
    anterior direction traces the REAL, visible jaw contour, while the
    side toward the nose lands ON TOP OF the chin/mouth cluster (the
    occluded far side of the head collapses onto the visible anterior
    features in MediaPipe's monocular projection, it is not an independent
    measurement). Averaging the two was blending a real reading with a
    meaningless one. Fixed by using ONLY the posterior (away-from-nose)
    side -- determined the same way reference_points.py's own
    _anterior_sign already does (nose_tip vs midline_x), not a new rule."""
    if points.nose_tip[0] > points.midline_x:
        return angle_at_vertex(points.ramus_ref_left, points.gonion_left, points.chin_menton)
    return angle_at_vertex(points.ramus_ref_right, points.gonion_right, points.chin_menton)


def _raw_nasolabial_angle(points: FaceReferencePoints, _lm, _img) -> float:
    return angle_at_vertex(points.nose_tip, points.subnasale, points.lip_top)


def _raw_facial_convexity(points: FaceReferencePoints, _lm, _img) -> float:
    if points.chin_pogonion is None:
        raise ValueError("_raw_facial_convexity: chin_pogonion unavailable")
    return angle_at_vertex(points.glabella, points.subnasale, points.chin_pogonion)


def _signed_offset_ratio(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    ap = p - a
    cross = ab[0] * ap[1] - ab[1] * ap[0]
    norm_ab = np.linalg.norm(ab)
    if norm_ab == 0:
        raise ValueError("_signed_offset_ratio: degenerate reference line")
    face_height = np.linalg.norm(ab)
    return float((cross / norm_ab) / face_height)


def _mirror_invariance_sign(points: FaceReferencePoints) -> float:
    """Phase 26 bugfix: the 2D cross product inside _signed_offset_ratio
    encodes ORIENTATION (chirality), not just distance -- mirroring a photo
    horizontally negates it exactly (ab.x and ap.x both flip sign, ab.y/ap.y
    don't, so cross = ab.x*ap.y - ab.y*ap.x flips sign), even though whether
    a lip sits in front of or behind the E-line is a physical fact about the
    face that must NOT depend on which way the person happened to turn for
    the photo. Confirmed on a real profile photo: mirroring
    94646029667583361.jpeg flipped e_line_upper_lip from -0.0086 (score 85.8)
    to +0.0434 (score 20.8) for the same face. Corrected the same way
    _raw_gonial_angle already resolves this class of ambiguity (Phase 23):
    nose_tip vs midline_x tells us which way the face is turned, so we
    normalize onto one consistent reference orientation instead of leaving
    the sign to depend on an arbitrary, anatomically meaningless photo
    choice."""
    return -1.0 if points.nose_tip[0] > points.midline_x else 1.0


def _raw_e_line_upper(points: FaceReferencePoints, _lm, _img) -> float:
    if points.chin_pogonion is None:
        raise ValueError("_raw_e_line_upper: chin_pogonion unavailable")
    raw = _signed_offset_ratio(points.lip_top, points.nose_tip, points.chin_pogonion)
    return raw * _mirror_invariance_sign(points)


def _raw_e_line_lower(points: FaceReferencePoints, _lm, _img) -> float:
    if points.chin_pogonion is None:
        raise ValueError("_raw_e_line_lower: chin_pogonion unavailable")
    raw = _signed_offset_ratio(points.lip_bottom, points.nose_tip, points.chin_pogonion)
    return raw * _mirror_invariance_sign(points)


def _raw_mentolabial_angle(points: FaceReferencePoints, _lm, _img) -> float:
    if points.labiomental_sulcus is None or points.chin_pogonion is None:
        raise ValueError("_raw_mentolabial_angle: labiomental_sulcus/chin_pogonion unavailable")
    return angle_at_vertex(points.lip_bottom, points.labiomental_sulcus, points.chin_pogonion)


def _raw_skin_homogeneity(_points: FaceReferencePoints, landmarks_px: np.ndarray, image_bgr: Optional[np.ndarray]) -> float:
    from cv_pipeline.metrics_face import skin_homogeneity_score

    if image_bgr is None:
        raise ValueError("_raw_skin_homogeneity: image_bgr required")
    return skin_homogeneity_score(image_bgr, landmarks_px)


# --- informational / folklore ratios --------------------------------------
# Phase 6A audit (docs/06_face_engine_redesign.md sec.18): of the 11 legacy
# popular_ratios.py-wired informational metrics, 9 turned out to rest on
# anatomical points that are EXACTLY the same extremum criteria already
# centralized in reference_points.py (golden_ratio_face's "brow", "chin" for
# facial thirds/midface/fwhr, "nose/mouth corners", etc.) -- those 9 are
# migrated below onto FaceReferencePoints, byte-for-byte the same formula,
# only the point SOURCE changed (raw landmarks_px re-derivation -> the
# already-computed, robust_extreme_point-stabilized FaceReferencePoints
# fields). This is why raw_value for these 9 can shift by a small amount
# (typically <1%) versus the old legacy output on the same photo: they now
# benefit from the same Phase 3.5 jitter-robustness fix already applied to
# every CORE metric, not a methodology change.
#
# nose_mouth_width_ratio needs a point concept with NO existing named
# FaceReferencePoints field (lateral NOSE WIDTH -- a fundamentally different
# axis than the existing protrusion-based nose_tip) and per explicit product
# instruction we do NOT invent a new reference point just to manufacture an
# annotation -- it stays on the legacy landmarks_px path, dependencies=(),
# no annotation. golden_ratio_face WAS in this category too (Phase 6A) but
# Phase 27 explicitly authorized adding the missing global-extreme points
# (FaceReferencePoints.oval_top/oval_left/oval_right) specifically so this
# metric could get a real annotation and join scoring -- see
# _raw_golden_ratio_face below, no longer legacy-wired.


def _legacy(fn_name: str):
    def _raw(_points: FaceReferencePoints, landmarks_px: np.ndarray, _img) -> float:
        import cv_pipeline.popular_ratios as pr

        return getattr(pr, fn_name)(landmarks_px)

    return _raw


def brow_top_field(points: FaceReferencePoints) -> str:
    """Which of brow_left/brow_right is the more superior (smaller y) point --
    the single source of truth for the 'brow' concept popular_ratios.py's
    brow_point() used to re-derive as argmin-y over the UNION of both
    eyebrows (mathematically identical to picking the higher of the two
    per-side extrema already resolved in FaceReferencePoints). Exposed
    (not `_`-prefixed) so annotation.py's build_annotation can draw a line
    to the SAME point this function feeds into the raw value, guaranteeing
    the picture always matches the number -- see facial_thirds/midface_ratio/
    fwhr below."""
    return "brow_left" if points.brow_left[1] <= points.brow_right[1] else "brow_right"


def _brow_top_point(points: FaceReferencePoints) -> np.ndarray:
    return getattr(points, brow_top_field(points))


def _raw_golden_ratio_face(points: FaceReferencePoints, _lm, _img) -> float:
    """Face length (oval_top->chin_menton) / face width (oval_left->
    oval_right). Phase 27: previously wired to popular_ratios.golden_ratio_face,
    which re-derived the same 4 points via raw argmin/argmax over
    landmarks_px on every call -- the same discontinuous-jitter failure
    mode Phase 3.5 already found and fixed for lip_top/nose_tip (a 1-2 deg
    roll perturbation can swap which single landmark wins the argmax).
    Now uses the centralized, robust_extreme_point-averaged oval_top/
    oval_left/oval_right/chin_menton fields -- same fix, same reasoning,
    now applied here too."""
    height = distance(points.oval_top, points.chin_menton)
    width = distance(points.oval_left, points.oval_right)
    if width == 0:
        raise ValueError("_raw_golden_ratio_face: degenerate width")
    return height / width


def _raw_facial_thirds(points: FaceReferencePoints, _lm, _img) -> float:
    brow = _brow_top_point(points)
    upper = abs(points.subnasale[1] - brow[1])
    lower = abs(points.chin_menton[1] - points.subnasale[1])
    if lower == 0:
        raise ValueError("_raw_facial_thirds: degenerate lower third")
    return upper / lower


def _raw_midface_ratio(points: FaceReferencePoints, _lm, _img) -> float:
    width = distance(points.cheekbone_left, points.cheekbone_right)
    brow = _brow_top_point(points)
    height = abs(points.subnasale[1] - brow[1])
    if height == 0:
        raise ValueError("_raw_midface_ratio: degenerate height")
    return width / height


def _raw_fwhr(points: FaceReferencePoints, _lm, _img) -> float:
    width = distance(points.cheekbone_left, points.cheekbone_right)
    brow = _brow_top_point(points)
    height = abs(points.lip_top[1] - brow[1])
    if height == 0:
        raise ValueError("_raw_fwhr: degenerate height")
    return width / height


def _raw_eye_spacing_ratio(points: FaceReferencePoints, _lm, _img) -> float:
    gap = distance(points.eye_left_inner, points.eye_right_inner)
    left_w = distance(points.eye_left_inner, points.eye_left_outer)
    right_w = distance(points.eye_right_inner, points.eye_right_outer)
    avg_w = (left_w + right_w) / 2
    if avg_w == 0:
        raise ValueError("_raw_eye_spacing_ratio: degenerate eye width")
    return gap / avg_w


def _raw_jaw_to_face_width_ratio(points: FaceReferencePoints, _lm, _img) -> float:
    jaw_w = distance(points.jaw_left, points.jaw_right)
    cheek_w = distance(points.cheekbone_left, points.cheekbone_right)
    if cheek_w == 0:
        raise ValueError("_raw_jaw_to_face_width_ratio: degenerate cheekbone width")
    return jaw_w / cheek_w


def _raw_lip_ratio(points: FaceReferencePoints, _lm, _img) -> float:
    upper = abs(points.lip_seam_y - points.lip_top[1])
    lower = abs(points.lip_bottom[1] - points.lip_seam_y)
    if upper == 0:
        raise ValueError("_raw_lip_ratio: degenerate upper lip height")
    return lower / upper


def _raw_philtrum_ratio(points: FaceReferencePoints, _lm, _img) -> float:
    face_h = distance(points.nose_tip, points.chin_menton)
    if face_h == 0:
        raise ValueError("_raw_philtrum_ratio: degenerate face height")
    return distance(points.lip_top, points.subnasale) / face_h


def _raw_chin_height_ratio(points: FaceReferencePoints, _lm, _img) -> float:
    """Phase 29: REDEFINED to match the actual popular looksmax.org
    'chin-to-philtrum ratio' convention (chin height / philtrum length),
    replacing the old chin-height-over-whole-face-height definition, which
    had no popular-convention number to score against (see the Phase 29
    research report -- looksmax.org discusses chin height only as an
    absolute mm figure, never as a ratio to nose_tip-to-chin, so that old
    formula could never honestly cite a target). philtrum length
    (subnasale-to-lip_top) is the same distance philtrum_ratio's numerator
    already uses -- not a new concept, just reused as this metric's
    denominator."""
    philtrum_len = distance(points.subnasale, points.lip_top)
    if philtrum_len == 0:
        raise ValueError("_raw_chin_height_ratio: degenerate philtrum length")
    return distance(points.chin_menton, points.lip_bottom) / philtrum_len


def _raw_lower_face_ratio(points: FaceReferencePoints, _lm, image_bgr) -> float:
    """Phase 29: REDEFINED to match the popular looksmax.org 'lower face
    third' convention (lower-third height / whole-face height, measured
    hairline-to-chin), replacing the old subnasale-to-chin-over-nose-to-chin
    definition, which used the wrong denominator to honestly cite either
    the classical 33% canon or looksmax.org's 40-45% 'masculine' figure
    (see the Phase 29 research report). Requires a REAL hairline point,
    which cv_pipeline.reference_points/FaceReferencePoints cannot provide
    (MediaPipe's face mesh only covers visible skin, never hair -- see
    that module's docstring) -- resolved here via
    cv_pipeline.hair_segmentation's separate MediaPipe Selfie Multiclass
    segmenter (hair/face-skin category boundary), the ONLY raw_fn in this
    registry that needs image_bgr for something other than skin_homogeneity's
    pixel-color analysis. The segmenter is a lazy module-level singleton
    (get_hair_segmenter()) so it's created once, not once per photo -- see
    that module's docstring for why this couldn't just be threaded through
    like FaceLandmarkExtractor without touching every raw_fn's signature."""
    if image_bgr is None:
        raise ValueError("_raw_lower_face_ratio: image_bgr required for hairline segmentation")
    from cv_pipeline.hair_segmentation import estimate_hairline_y, get_hair_segmenter

    image_rgb = image_bgr[:, :, ::-1]
    segmenter = get_hair_segmenter()
    seg_result = segmenter.segment(image_rgb)
    # POSTERIOR side only (away from nose) -- same criterion
    # _raw_gonial_angle uses (nose_tip vs midline_x), for the same reason:
    # on a profile photo the anterior side's landmarks collapse onto the
    # occluded far side of the head in MediaPipe's monocular projection, so
    # only the posterior brow point is a meaningful horizontal anchor for
    # where the visible forehead actually is. On a front photo, both sides
    # are equally valid; using the posterior-side selector there still
    # picks a real brow point (nose_tip is ~centered, so the "posterior"
    # label is just an arbitrary consistent pick, not a front-specific bug).
    posterior_is_left = points.nose_tip[0] > points.midline_x
    forehead_anchor = points.brow_left if posterior_is_left else points.brow_right
    x_at_forehead = int(round(forehead_anchor[0]))
    hairline_y = estimate_hairline_y(seg_result.category_mask, x_at_forehead)
    if hairline_y is None:
        raise ValueError("_raw_lower_face_ratio: hairline not resolvable from segmentation mask")
    whole_face_h = abs(points.chin_menton[1] - hairline_y)
    if whole_face_h == 0:
        raise ValueError("_raw_lower_face_ratio: degenerate whole-face height")
    return abs(points.chin_menton[1] - points.subnasale[1]) / whole_face_h


# ---------------------------------------------------------------------------
# Reference ranges (full metadata -- see metric_types.ReferenceRange)
# ---------------------------------------------------------------------------

REF_SYMMETRY = ReferenceRange(
    low=0.0, high=0.15, falloff=0.15, reference_type="descriptive_only", unit="ratio (nearest-neighbor dist / face width)",
    source="Rhodes 2006 review (symmetry-attractiveness link is real but small; no absolute numeric scale exists in the literature for THIS photogrammetric method)",
    notes="Score band is a product heuristic on our own units, not a literature scale.",
    calibration_status="product_heuristic",
)
REF_CANTHAL_TILT = ReferenceRange(
    low=4.0, high=12.0, falloff=25.0, reference_type="research_attractiveness", unit="degrees",
    source="Ing et al. 2007 (female faces, p<0.0001); evidence markedly weaker for male faces",
    notes="Scored identically regardless of declared sex this phase (sex-conditioned scoring is a config-only change, not yet wired).",
    sex="unspecified", calibration_status="literature",
)
REF_GONIAL_ANGLE = ReferenceRange(
    low=125.0, high=135.0, falloff=25.0, reference_type="scientific_anatomical", unit="degrees",
    source="Mommaerts 2016 (~130 deg central estimate, male-oriented citation; female-cited range 122-135 close enough for a shared first-version target)",
    calibration_status="literature",
)
REF_NASOLABIAL_ANGLE = ReferenceRange(
    low=90.0, high=120.0, falloff=20.0, reference_type="scientific_anatomical", unit="degrees",
    source="Rhinoplasty/orthodontic literature, commonly cited normal range",
    calibration_status="literature",
)
REF_FACIAL_CONVEXITY = ReferenceRange(
    low=158.0, high=174.0, falloff=22.0, reference_type="descriptive_only", unit="degrees",
    source="Phase 3.5 research check found real citations for the G-Sn-Pg 'angle of facial convexity' convention this formula actually matches: Legan HL & Burstone CJ, J Oral Surg 1980;38(10):744-751 (cephalometric, 12+-4 deg convexity = ~168+-4 deg in this angle convention); Park CW et al., Archives of Aesthetic Plastic Surgery 2018 (soft-tissue/photographic, 169.11+-2.67 deg Asian / 170.67+-3.12 deg Western, descriptive study of already-attractive celebrities, NOT a rating experiment). Our own glabella point (MediaPipe idx9) has NO validated anatomical source -- see metric notes.",
    notes="Downgraded from aesthetic_heuristic to descriptive_only this phase: the range above is now citation-backed for WHERE it came from, but the underlying glabella landmark identification is not, so scoring against this range would still imply more precision than we have. Kept informational (include_in_score=False).",
    calibration_status="literature",
)
REF_E_LINE_LOWER = ReferenceRange(
    low=-0.04, high=0.01, falloff=0.08, reference_type="aesthetic_heuristic", unit="ratio (offset / nose-to-chin distance)",
    source="Proportional translation of Ricketts' E-line mm norms (moderate evidence for the underlying concept -- Ricketts 1957/1968; 2023 photogrammetric validation study found relative measurement correlates well with cephalometric, r=0.90-0.91) -- the mm-to-ratio conversion factor itself is a heuristic, not independently calibrated",
    calibration_status="product_heuristic",
)
REF_E_LINE_UPPER = ReferenceRange(
    low=-0.07, high=-0.02, falloff=0.08, reference_type="aesthetic_heuristic", unit="ratio (offset / nose-to-chin distance)",
    source="Same as e_line_lower", calibration_status="product_heuristic",
)
REF_MENTOLABIAL_ANGLE = ReferenceRange(
    low=107.0, high=118.0, falloff=20.0, reference_type="research_attractiveness", unit="degrees",
    source="Naini FB et al., Maxillofac Plast Reconstr Surg 2017;39:4 -- psychophysical rating study (clinicians + laypeople + patients)",
    notes="The ANGLE CONCEPT has good evidence (real rating study) -- the reason this metric is informational-only (see MetricDefinition.notes) is that OUR measurement of it (labiomental_sulcus point-finding) is unreliable, not that the reference range lacks evidence. Keep this range if/when the point-finding is fixed.",
    calibration_status="literature",
)
REF_SKIN_HOMOGENEITY = ReferenceRange(
    low=15.0, high=60.0, falloff=0.0, reference_type="scientific_anatomical", unit="std-dev of L channel (Lab colorspace)",
    source="Skin homogeneity as an attractiveness predictor is a strong, reproducible cross-study finding (dossier); the absolute NUMERIC scale here is specific to this L-channel-stddev method and highly lighting-sensitive -- treat the score as noisy, not precise",
    calibration_status="product_heuristic",
)
REF_GOLDEN_RATIO_FACE = ReferenceRange(
    low=1.14, high=1.24, falloff=0.10, reference_type="descriptive_only", unit="ratio (face length / face width)",
    source="docs/01_research_dossier.md (PubMed 38228978, PMC4369102, n=168): the popular phi=1.618 'golden ratio face' "
    "target is DEBUNKED by direct measurement -- no study supports any specific length/width ratio as an attractiveness "
    "predictor. This range is NOT a claimed ideal: it is the observed mean +/- 1 std-dev of THIS measurement method "
    "(oval_top-to-chin_menton / oval_left-to-oval_right) across n=16 real front-view calibration photos (Phase "
    "25/26 dataset), i.e. 'typical for this method,' not 'scientifically optimal.' falloff=2 std-dev.",
    calibration_status="test_photo_calibrated",
    notes="Phase 27: kept evidence_tier='folklore' and this deliberately modest weight specifically BECAUSE the "
    "underlying phi=1.618 premise is debunked -- see MetricDefinition.notes for the full reasoning on why this is "
    "included in scoring anyway (product instruction) without overclaiming evidence. n=16 is not enough for a stable "
    "population estimate; revisit this range as the calibration dataset grows (see Phase 25/26 reports).",
)

# Phase 29: 6 popular-convention ReferenceRanges researched from actual
# looksmax.org threads / neoclassical-canon citations (web search, not
# invented) -- see each score_* function's docstring above and the phase
# report for the full source list per number, including where the
# community itself has NO single consensus value (midface_ratio,
# jaw_to_face_width_ratio) vs. a widely-repeated one (eye_spacing_ratio,
# lip_ratio, nose_mouth_width_ratio).
REF_FACIAL_THIRDS = ReferenceRange(
    low=0.90, high=1.10, falloff=0.20, reference_type="psl_convention",
    unit="ratio (subnasale-to-brow height / chin-to-subnasale height)",
    source="Classical 'equal facial thirds' canon (Vitruvius/da Vinci-era neoclassical proportions), widely repeated "
    "across historical and popular beauty-canon sources -- target ~1.0 (equal middle/lower thirds). NOT a validated "
    "attractiveness predictor: direct measurement studies (PMC4369102, n=168, see docs/01_research_dossier.md) found "
    "this canon holds for only 0-20% of real faces. A narrower 'masculine' alternative (~0.87-0.89) is debated on "
    "looksmax.org but is not itself a second consensus number, so not used here.",
    calibration_status="product_heuristic",
    notes="Phase 29: included in scoring per explicit product instruction (informational/community product, not "
    "scientific) -- evidence_tier stays 'folklore', weight stays the modest EVIDENCE_WEIGHTS['folklore']=0.15.",
)
REF_EYE_SPACING_RATIO = ReferenceRange(
    low=0.93, high=1.04, falloff=0.45, reference_type="psl_convention",
    unit="ratio (intercanthal gap / average eye width)",
    source="'One eye width apart' -- the most widely cited popular eye-spacing rule, repeated across looksmax.org "
    "threads and general beauty content; specific range 0.93-1.04 cited on looksmax.org measuring guides. No "
    "peer-reviewed attractiveness study found for this exact ratio.",
    calibration_status="product_heuristic",
    notes="Phase 29: included in scoring per explicit product instruction, folklore tier/weight unchanged. "
    "Recalibration fix: falloff widened 0.20 -> 0.45 after two real photos (1.219, 1.270 via this exact "
    "landmark-distance formula) both scored near 0 despite being an unremarkable amount above the popular "
    "'ideal' -- the tight falloff made this metric near-binary in practice instead of a gradient. Target "
    "center (0.93-1.04) unchanged, only the falloff's forgiveness widened.",
)
REF_JAW_TO_FACE_WIDTH_RATIO = ReferenceRange(
    low=0.75, high=0.90, falloff=0.15, reference_type="psl_convention", unit="ratio (jaw width / cheekbone width)",
    source="looksmax.org threads on bigonial-to-bizygomatic/jaw-to-cheekbone ratio cite a range from 0.625 to 0.90 "
    "depending on measurement method (soft-tissue jaw width vs. bony bigonial width); the core cluster repeated "
    "across multiple sources is 0.75-0.90 (jaw ~80-85% of cheekbone width), which this range uses. No single "
    "consensus number exists even within the community.",
    calibration_status="product_heuristic",
    notes="Phase 29: included in scoring per explicit product instruction, folklore tier/weight unchanged.",
)
REF_LIP_RATIO = ReferenceRange(
    low=1.5, high=1.7, falloff=0.3, reference_type="psl_convention", unit="ratio (lower lip height / upper lip height)",
    source="'Golden ratio lips' (1:1.6, sometimes stated as 1.618) -- one of the most widely repeated popular beauty "
    "targets, cited across aesthetic medicine marketing and looksmax content alike. HONEST CAVEAT: actual "
    "preference-rating research disagrees -- PMFA Journal 2024 (n=307) found 1:1 preferred by 43-46% of raters vs. "
    "1:1.6 preferred mainly by older respondents (p=0.035); this range reflects the popular CLAIM, not a validated "
    "preference finding (see docs/01_research_dossier.md/docs/06_face_engine_redesign.md sec.14 for the original "
    "research that led to this metric being demoted before Phase 29).",
    calibration_status="product_heuristic",
    notes="Phase 29: included in scoring per explicit product instruction despite the documented research "
    "contradiction above -- this is a deliberate 'popular convention, not science' inclusion, folklore tier/weight "
    "unchanged, and the contradiction stays documented here rather than hidden.",
)
REF_MIDFACE_RATIO = ReferenceRange(
    low=1.9, high=2.2, falloff=0.4, reference_type="psl_convention",
    unit="ratio (cheekbone width / brow-to-subnasale height)",
    source="'Midface ratio' is one of the most frequently named specific metrics in looksmax.org content by that "
    "exact term, but the community has NO single consensus number: threads variously cite 0.95-1, 1.1:1, and "
    "0.93-1.01 -- ALL measured via a DIFFERENT landmark pair (interpupillary distance / pupil-to-lip height) than "
    "this metric's own bizygomatic-width/brow-to-subnasale definition. The originally shipped 0.9-1.1 band "
    "directly copied those numbers without reconciling the landmark mismatch, so it scored ~0/100 for nearly "
    "every real face: this formula structurally outputs ~1.8-2.2 for any typical adult (standard Farkas "
    "anthropometric norms, ~130-145mm bizygomatic width over ~55-70mm brow-to-subnasale height), confirmed on "
    "two real photos (1.879, 1.971). Recalibrated onto this formula's own realistic output range instead of the "
    "community's differently-defined convention.",
    calibration_status="product_heuristic",
    notes="Phase 29: included in scoring per explicit product instruction, folklore tier/weight unchanged. "
    "Recalibration fix: band moved from 0.9-1.1 to 1.9-2.2 (falloff 0.2 -> 0.4) to match this formula's actual "
    "output range -- see source note. Still a heuristic center (n=2 real photos, not a real calibration "
    "dataset), not a claim of scientific validation; revisit as more real photos accumulate, same caveat "
    "REF_GOLDEN_RATIO_FACE's n=16 note already models.",
)
REF_NOSE_MOUTH_WIDTH_RATIO = ReferenceRange(
    low=1.4, high=1.6, falloff=0.2, reference_type="psl_convention", unit="ratio (mouth width / nose width)",
    source="Neoclassical/Farkas anthropometric canon: mouth width ~1.5x nose width, cited both in classical "
    "beauty-canon literature and independently on looksmax.org (cluster 1.4-1.6 across sources). Farkas's own "
    "population data found only ~1/5 of real faces actually reach 1.5, i.e. this is a popular target, not a "
    "population norm.",
    calibration_status="product_heuristic",
    notes="Phase 29: included in scoring per explicit product instruction, folklore tier/weight unchanged.",
)
REF_CHIN_HEIGHT_RATIO = ReferenceRange(
    low=2.0, high=3.0, falloff=0.5, reference_type="psl_convention",
    unit="ratio (chin height, chin_menton-to-lip_bottom / philtrum length, subnasale-to-lip_top)",
    source="looksmax.org 'chin-to-philtrum ratio' threads cite a 2.0-3.0 range, with some formulas making the "
    "'ideal' depend on absolute philtrum length in mm (e.g. lower target for a longer philtrum). This range uses "
    "the simple 2.0-3.0 band, not the mm-dependent formula, since this codebase doesn't have a validated "
    "px-to-mm calibration (see docs/06_face_engine_redesign.md for why absolute-mm claims are avoided elsewhere).",
    calibration_status="product_heuristic",
    notes="Phase 29: this metric's FORMULA was redefined from the old (non_modifiable) chin-height/whole-face-"
    "height ratio to match this popular convention exactly -- see _raw_chin_height_ratio's docstring. "
    "raw_value for records created before this phase is NOT comparable to records after it.",
)
REF_LOWER_FACE_RATIO = ReferenceRange(
    low=0.40, high=0.45, falloff=0.05, reference_type="psl_convention",
    unit="ratio (lower-third height, subnasale-to-chin_menton / whole face height, hairline-to-chin_menton)",
    source="looksmax.org 'masculine lower-third' convention: 40-45% of whole face height (hairline to chin), "
    "vs. the classical neoclassical-canon 33% ('equal thirds', see REF_FACIAL_THIRDS) which the community "
    "explicitly considers a more feminine/'gynecocentric' proportion for this specific ratio. This range uses "
    "the looksmax 'masculine' figure since that's the community's own stated target for this exact ratio, not "
    "the classical one already covered by facial_thirds.",
    calibration_status="product_heuristic",
    notes="Phase 29: this metric's FORMULA was redefined from subnasale-to-chin/nose_tip-to-chin to the "
    "looksmax-convention subnasale-to-chin/hairline-to-chin -- see _raw_lower_face_ratio's docstring. Requires "
    "cv_pipeline.hair_segmentation (new dependency, MediaPipe Selfie Multiclass Segmenter) -- if the hairline "
    "isn't resolvable (e.g. hair fully covering the forehead), this metric returns LANDMARK_UNAVAILABLE rather "
    "than a fabricated value. raw_value for records created before this phase is NOT comparable to records "
    "after it.",
)


def _pass_through(x: float) -> float:
    return x


REGISTRY: tuple[MetricDefinition, ...] = (
    # --- SCORED ---
    MetricDefinition(
        metric_id="facial_symmetry", label_ru="Симметрия лица", category_path=("harmony", "symmetry", "facial_symmetry"),
        view="front", unit="ratio", evidence_tier="weak", reference_type="descriptive_only", include_in_score=True,
        dependencies=(), raw_fn=_raw_symmetry, score_fn=score_symmetry, reference=REF_SYMMETRY,
        modifiability="non_modifiable", max_yaw_degrees=10.0,
        notes="Uses the whole anatomically-relevant landmark cloud mirrored across the midline, not a single named reference point -- no single-landmark dependency concentration. "
        "max_yaw_degrees tightened to 10 deg (below the front-bucket gate's 15 deg) -- a profile shot at yaw=63 deg previously scored implausibly asymmetric (0.11 vs 0.02-0.04) purely from one-sided visibility, so this metric needs a closer-to-true-frontal photo than the generic front gate requires.",
        user_facing_description=(
            "Сравнивает левую и правую половины лица. Небольшая асимметрия — это норма почти для всех "
            "людей, полная симметрия встречается редко. Показатель почти не поддаётся сознательному изменению — "
            "он отражает естественное строение лица, а не позу или мимику."
        ),
    ),
    MetricDefinition(
        metric_id="canthal_tilt", label_ru="Кантальный тилт", category_path=("harmony", "eye_harmony", "canthal_tilt"),
        view="front", unit="degrees", evidence_tier="moderate", reference_type="research_attractiveness", include_in_score=True,
        dependencies=("eye_left_inner", "eye_left_outer", "eye_right_inner", "eye_right_outer"),
        raw_fn=_raw_canthal_tilt, score_fn=score_canthal_tilt, reference=REF_CANTHAL_TILT,
        modifiability="non_modifiable",
        notes="Phase 3.5 robustness finding: averaging left+right eye tilt with the existing |dx| sign-correction makes this metric mathematically INVARIANT to global photo roll even without alignment (per-eye tilt shifts by the full rotation in opposite directions and cancels in the average) -- confirmed on the real test photo. This is a property of THIS formula, not a general guarantee for other angle metrics.",
        user_facing_description=(
            "Угол наклона линии глаза (от внутреннего к внешнему уголку). Положительный наклон вверх иногда "
            "называют «лисьими глазами». Научная поддержка сильнее для женских лиц, чем для мужских — сейчас "
            "оценивается по одной и той же шкале независимо от пола. Анатомическая особенность, естественными "
            "средствами не меняется (макияж может создать зрительную иллюзию, но не меняет измерение)."
        ),
    ),
    MetricDefinition(
        metric_id="gonial_angle", label_ru="Гониальный угол", category_path=("structural", "jaw", "gonial_angle"),
        view="profile", unit="degrees", evidence_tier="moderate", reference_type="scientific_anatomical", include_in_score=True,
        dependencies=("gonion_left", "gonion_right", "ramus_ref_left", "ramus_ref_right", "chin_menton"),
        raw_fn=_raw_gonial_angle, score_fn=score_gonial_angle, reference=REF_GONIAL_ANGLE,
        requires_no_facial_hair=True, modifiability="non_modifiable",
        notes="Previously front-view was also allowed (gave a different/wrong number); Phase 2 restricts this metric to profile view. "
        "Phase 3.5 robustness matrix: STABLE under translate/scale (as expected for any point-based angle), but real re-detection noise under brightness perturbation moved the reading by -14.7 to +26.1 deg, and a 3% crop by -8.1 deg -- this is real MediaPipe landmark jitter on the jaw contour under adverse conditions, not a formula bug (translate/scale/roll-after-alignment are all exactly stable). Treat single-photo gonial readings as noisy; the quality_margin confidence factor added this phase partially mitigates but does not eliminate this.",
        user_facing_description=(
            "Угол нижней челюсти на профиле — насколько выражен переход от челюсти к шее. Это измерение "
            "кости, оно не меняется тренировками лица или похудением. Борода часто перекрывает контур челюсти "
            "и снижает надёжность измерения — при её обнаружении уверенность автоматически понижается."
        ),
    ),
    MetricDefinition(
        metric_id="nasolabial_angle", label_ru="Носогубный угол", category_path=("harmony", "profile_harmony", "nasolabial_angle"),
        view="profile", unit="degrees", evidence_tier="moderate", reference_type="scientific_anatomical", include_in_score=True,
        dependencies=("nose_tip", "subnasale", "lip_top"), raw_fn=_raw_nasolabial_angle, score_fn=score_nasolabial_angle,
        reference=REF_NASOLABIAL_ANGLE, modifiability="non_modifiable",
        notes="Phase 3.5 bugfix: `lip_top` (and nose_tip/subnasale) previously used raw argmin/argmax point selection, which DISCONTINUOUSLY jumped to a different landmark under a synthetic 2-deg roll perturbation on the real test photo (29px position jump for a rotation that should move a rigid point ~2-3px), producing a ~49-deg angle artifact despite angle_at_vertex being mathematically rotation-invariant. Fixed by switching these points to the same robust_extreme_point (top-3 mean) already used elsewhere in reference_points.py -- now exactly stable under translate/scale/roll. Real re-detection noise under brightness/crop perturbation remains (a real-world limitation, not a formula bug): -17 to +20 deg under +-40 brightness.",
        user_facing_description=(
            "Угол между кончиком носа, точкой под носом и верхней губой на профиле. Используется в "
            "ортодонтии и ринопластике как ориентир гармоничного профиля. Анатомическая особенность, "
            "тренировками или косметическими средствами не меняется."
        ),
    ),
    MetricDefinition(
        metric_id="facial_convexity_angle", label_ru="Выпуклость профиля (приближённо)", category_path=("structural", "profile_structure", "facial_convexity_angle"),
        view="profile", unit="degrees", evidence_tier="weak", reference_type="descriptive_only", include_in_score=False,
        dependencies=("glabella", "subnasale", "chin_pogonion"), raw_fn=_raw_facial_convexity, score_fn=score_facial_convexity,
        reference=REF_FACIAL_CONVEXITY, modifiability="non_modifiable",
        notes="DEMOTED to informational in Phase 3.5, INVESTIGATED FURTHER in Phase 3.75 Part 3 -- still informational, no change to that decision. Renamed from 'total facial convexity' -- literature reserves that term for the DIFFERENT glabella-nose_tip-pogonion angle (~135-140 deg); our subnasale-vertex formula corresponds to the separate '(angle of) facial convexity' G-Sn-Pg convention (~165-170 deg: Park et al. 2018, Legan & Burstone 1980). No official/academic source confirms canonical-mesh index 9 as anatomical glabella (only a non-peer-reviewed blog that inconsistently labels BOTH index 9 and 151 as glabella). Phase 3.75 tried a GEOMETRIC alternative (most-anterior point within the oval-contour band between the hairline-top and nasion, i.e. no hand-picked index) instead of the fixed idx9 -- visualized on the real profile photo, it landed even higher and further from true glabella (near the hairline bulge) than idx9 does, i.e. WORSE, not better. Both approaches rejected; label softened to not assert a specific unverified anatomical name. Our measured value (~154.8 deg) sits 10-17 deg outside every G-Sn-Pg literature norm found. Geometrically stable under translate/scale/roll, but real re-detection noise under brightness (+4.4 to +5.7 deg) and crop (+3.0 deg) remains.",
        user_facing_description=(
            "Показывает общую плавность профиля лица: насколько прямая линия соединяет лоб, кончик носа и подбородок, "
            "если смотреть сбоку. Более плавный профиль часто воспринимается как гармоничный, более выраженный излом — "
            "как «выпуклый» профиль. Мы не включаем эту метрику в основной балл: используемая точка на лбу (аналог "
            "glabella) не имеет надёжного подтверждения в открытых источниках MediaPipe, поэтому число может слегка "
            "отличаться от того, что дало бы точное анатомическое измерение. Показываем как ориентир для профиля, "
            "не как точную научную оценку."
        ),
    ),
    MetricDefinition(
        metric_id="e_line_upper_lip", label_ru="E-line — верхняя губа", category_path=("harmony", "profile_harmony", "e_line_upper_lip"),
        view="profile", unit="ratio", evidence_tier="weak", reference_type="aesthetic_heuristic", include_in_score=True,
        dependencies=("nose_tip", "chin_pogonion", "lip_top"), raw_fn=_raw_e_line_upper, score_fn=score_e_line_upper,
        reference=REF_E_LINE_UPPER, modifiability="non_modifiable",
        notes="Previously computed but NEVER scored (scoring.py had no score_e_line function at all) -- this is a real implementation gap fix, not a threshold tweak. Benefited from the same lip_top/nose_tip stability fix as nasolabial_angle -- now exactly stable under translate/scale/roll; brightness perturbation still moves it (~-0.04 at +-40 brightness), a real re-detection-noise limitation.",
        user_facing_description=(
            "Насколько верхняя губа выступает вперёд или назад относительно линии нос-подбородок на профиле "
            "(классическая линия Рикеттса). Диапазон переведён в относительные единицы эвристически, не откалиброван "
            "по реальной выборке фото — ориентир, а не точный клинический показатель."
        ),
    ),
    MetricDefinition(
        metric_id="e_line_lower_lip", label_ru="E-line — нижняя губа", category_path=("harmony", "profile_harmony", "e_line_lower_lip"),
        view="profile", unit="ratio", evidence_tier="weak", reference_type="aesthetic_heuristic", include_in_score=True,
        dependencies=("nose_tip", "chin_pogonion", "lip_bottom"), raw_fn=_raw_e_line_lower, score_fn=score_e_line_lower,
        reference=REF_E_LINE_LOWER, modifiability="non_modifiable",
        user_facing_description=(
            "То же самое, что и E-line для верхней губы, но для нижней. Обе метрики измеряют похожее и "
            "коррелируют между собой — в общей оценке это учтено (см. dependency-группу профильных метрик)."
        ),
    ),
    MetricDefinition(
        metric_id="mentolabial_angle", label_ru="Ментолабиальный угол", category_path=("structural", "chin", "mentolabial_angle"),
        view="profile", unit="degrees", evidence_tier="moderate", reference_type="research_attractiveness", include_in_score=False,
        dependencies=("labiomental_sulcus", "lip_bottom", "chin_pogonion"), raw_fn=_raw_mentolabial_angle,
        score_fn=score_mentolabial_angle, reference=REF_MENTOLABIAL_ANGLE,
        requires_no_facial_hair=True, experimental=True, modifiability="non_modifiable",
        notes="DEMOTED to informational in Phase 3.5, RE-AUDITED in Phase 3.75 Part 4 -- still experimental, but for a different reason now. The Phase 3.5 finding (labiomental_sulcus search used a FIXED 60px margin, not scale-normalized) was CONFIRMED as a real structural bug and FIXED this phase: the margin is now 8% of the nose_tip-to-chin_pogonion distance (see reference_points.py._labiomental_sulcus) -- pure scale/translation perturbation is now exactly invariant (was -13.0/+6.7 deg drift before the fix, is <0.1 deg after). Despite the fix, the metric remains unreliable for a SEPARATE reason shared with gonial_angle/nasolabial_angle (see Part 2 lighting diagnostic): the labiomental fold sits in the same low-contrast, often beard-covered jaw/chin transition zone that Phase 3.75 found to be the most lighting-sensitive landmark region in the whole face mesh -- brightness perturbation alone moved this specific angle by -10.5 to -51.8 deg on the real bearded test photo (worse than gonial/nasolabial's own brightness sensitivity). The current baseline reading (~93 deg) is also still just below Naini et al. 2017's 98-162 deg 'acceptable' band. status=EXPERIMENTAL, scored=false stands: one real bug is fixed, but the underlying photogrammetric fragility of this specific facial region is not something reference-point-extraction code can fix further (see Part 2 root-cause finding: increasing robust_extreme_point's k does not reduce this class of drift). Raw value still shown to the user with this caveat -- not hidden.",
        user_facing_description=(
            "Угол между нижней губой, складкой над подбородком и самой выступающей точкой подбородка на профиле — "
            "по некоторым исследованиям связан с восприятием гармоничного подбородка. Мы помечаем эту метрику как "
            "экспериментальную: складка над подбородком — очень мелкая деталь на фото, и её точное положение пока "
            "определяется недостаточно стабильно, особенно при бороде или неидеальном освещении. Показываем "
            "значение для интереса, но не используем его в основной оценке, пока не сможем измерять надёжнее."
        ),
    ),
    MetricDefinition(
        metric_id="skin_homogeneity", label_ru="Однородность кожи", category_path=("presentation", "skin", "skin_homogeneity"),
        view="front", unit="std-dev", evidence_tier="strong", reference_type="scientific_anatomical", include_in_score=True,
        dependencies=(), raw_fn=_raw_skin_homogeneity, score_fn=score_skin_homogeneity, reference=REF_SKIN_HOMOGENEITY,
        modifiability="modifiable",
        user_facing_description=(
            "Насколько ровный тон и текстура кожи в зоне лица (без глаз и губ). Единственная из основных "
            "метрик, которую реально можно улучшить — уходом за кожей, SPF и временем. Сильно зависит от освещения "
            "фото, поэтому оценивайте её в динамике, а не по одному снимку."
        ),
    ),
    # --- golden_ratio_face: Phase 27, promoted from informational into scoring ---
    MetricDefinition(
        metric_id="golden_ratio_face", label_ru="Золотое сечение лица", category_path=("structural", "facial_proportions", "golden_ratio_face"),
        view="front", unit="ratio", evidence_tier="folklore", reference_type="descriptive_only", include_in_score=True,
        dependencies=("oval_top", "chin_menton", "oval_left", "oval_right"), raw_fn=_raw_golden_ratio_face,
        score_fn=score_golden_ratio_face, reference=REF_GOLDEN_RATIO_FACE, modifiability="non_modifiable",
        notes="Phase 27 audit (see also Phase 27 developer calibration report). Formula (length/width of the face "
        "oval) is geometrically sound and now uses the same robust_extreme_point-averaged, jitter-stable "
        "construction as every other extremum-based point (oval_top/oval_left/oval_right added to "
        "FaceReferencePoints specifically for this) -- previously used popular_ratios.golden_ratio_face's raw "
        "argmin/argmax over landmarks_px, the same discontinuous-jitter bug class Phase 3.5 fixed elsewhere. "
        "What is NOT fixed, and cannot be by a formula change: the popular phi=1.618 target itself is DEBUNKED "
        "(docs/01_research_dossier.md, PMC4369102 n=168 direct measurement, PubMed 38228978 review -- 'no "
        "convincing evidence' for any canonical face-proportion ratio). Included in scoring per explicit Phase 27 "
        "product instruction, but evidence_tier stays 'folklore' (weight 0.15, the system's existing lowest tier) "
        "and the reference band is NOT the debunked 1.618 -- it's this method's own measured mean+/-1std across "
        "the n=16 real calibration dataset (REF_GOLDEN_RATIO_FACE, calibration_status='test_photo_calibrated'), "
        "i.e. scored against 'typical,' never presented as 'scientifically ideal.' Architectural note: shares "
        "chin_menton with gonial_angle, so metric_correlation_pairs groups them in the structural category -- "
        "golden_ratio_face's effective weight is capped at gonial_angle's (moderate=0.7 > folklore=0.15), which "
        "is the existing anti-double-counting mechanism working as designed and is exactly what keeps this "
        "folklore-tier metric from being able to meaningfully move -- let alone dominate -- the Score.",
        user_facing_description=(
            "Соотношение длины и ширины лица. Популярное число «1.618» как идеал не подтверждено исследованиями — "
            "мы сравниваем результат с типичными значениями по нашей же методике измерения, а не с этим мифом. "
            "Анатомическая пропорция, почти не меняется тренировками или уходом."
        ),
    ),
    MetricDefinition(
        metric_id="facial_thirds", label_ru="Трети лица", category_path=("structural", "facial_proportions", "facial_thirds"),
        view="front", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=("brow_left", "brow_right", "subnasale", "chin_menton"), raw_fn=_raw_facial_thirds,
        score_fn=score_facial_thirds, reference=REF_FACIAL_THIRDS, modifiability="non_modifiable",
        notes="Debunked as SCIENCE ('equal thirds' contradicted by direct measurement, PMC4369102, n=168) but "
        "kept as the classical/popular canon target -- see REF_FACIAL_THIRDS. "
        "Phase 6A: migrated onto FaceReferencePoints (brow_left/brow_right/subnasale/chin_menton, "
        "same anatomical criteria brow_point()/subnasale_point()/oval-argmax used, just centralized + "
        "robustified) -- see docs/06_face_engine_redesign.md sec.18. Phase 29: added to scoring, see REF_FACIAL_THIRDS.",
    ),
    MetricDefinition(
        metric_id="midface_ratio", label_ru="Мидфейс", category_path=("structural", "midface", "midface_ratio"),
        view="front", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=("brow_left", "brow_right", "subnasale", "cheekbone_left", "cheekbone_right"),
        raw_fn=_raw_midface_ratio, score_fn=score_midface_ratio, reference=REF_MIDFACE_RATIO, modifiability="non_modifiable",
        notes="Phase 6A: migrated onto FaceReferencePoints (cheekbone band identical to face_shape.py's, "
        "brow/subnasale as facial_thirds) -- see docs/06_face_engine_redesign.md sec.18. Phase 29: added to "
        "scoring using the popular looksmax.org 'midface ratio' convention -- see REF_MIDFACE_RATIO for the "
        "landmark-definition caveat.",
    ),
    MetricDefinition(
        metric_id="fwhr", label_ru="fWHR (воспринимаемая доминантность)", category_path=("structural", "midface", "fwhr"),
        view="front", unit="ratio", evidence_tier="weak", reference_type="research_attractiveness", include_in_score=False,
        dependencies=("brow_left", "brow_right", "cheekbone_left", "cheekbone_right", "lip_top"),
        raw_fn=_raw_fwhr, modifiability="non_modifiable",
        notes="Strong evidence for PERCEIVED DOMINANCE, weak/contradictory for attractiveness (Kramer meta-analysis) -- relabeled accordingly, excluded from score. "
        "Phase 6A: migrated onto FaceReferencePoints -- see docs/06_face_engine_redesign.md sec.18.",
    ),
    MetricDefinition(
        metric_id="eye_spacing_ratio", label_ru="Расстояние между глазами", category_path=("harmony", "feature_proportions", "eye_spacing_ratio"),
        view="front", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=("eye_left_inner", "eye_left_outer", "eye_right_inner", "eye_right_outer"),
        raw_fn=_raw_eye_spacing_ratio, score_fn=score_eye_spacing_ratio, reference=REF_EYE_SPACING_RATIO, modifiability="non_modifiable",
        notes="Phase 6A: migrated onto FaceReferencePoints -- eye_corner_points() is the exact same "
        "distance-to-midline algorithm already centralized for canthal_tilt, no refactor needed at all. "
        "See docs/06_face_engine_redesign.md sec.18. Phase 29: added to scoring using the popular 'one eye "
        "width apart' convention -- see REF_EYE_SPACING_RATIO.",
    ),
    MetricDefinition(
        metric_id="nose_mouth_width_ratio", label_ru="Рот/нос", category_path=("harmony", "feature_proportions", "nose_mouth_width_ratio"),
        view="front", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=(), raw_fn=_legacy("nose_mouth_width_ratio"), score_fn=score_nose_mouth_width_ratio,
        reference=REF_NOSE_MOUTH_WIDTH_RATIO, modifiability="non_modifiable",
        notes="Phase 6A audit: NOT migrated. Mouth width matches mouth_left/mouth_right exactly, but "
        "nose WIDTH (lateral min-x/max-x of NOSE_INDICES) has no corresponding FaceReferencePoints field -- "
        "the only existing nose field (nose_tip) is a protrusion/anterior-direction point, a different axis "
        "entirely. Per explicit product instruction, we do not add a new reference point just to manufacture "
        "an annotation -- stays on the legacy path, no annotation. See docs/06_face_engine_redesign.md sec.18. "
        "Phase 29: added to scoring using the neoclassical/Farkas 'mouth ~1.5x nose width' convention -- see "
        "REF_NOSE_MOUTH_WIDTH_RATIO.",
    ),
    MetricDefinition(
        metric_id="jaw_to_face_width_ratio", label_ru="Точёная челюсть", category_path=("structural", "jaw", "jaw_to_face_width_ratio"),
        view="front", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=("jaw_left", "jaw_right", "cheekbone_left", "cheekbone_right"),
        raw_fn=_raw_jaw_to_face_width_ratio, score_fn=score_jaw_to_face_width_ratio,
        reference=REF_JAW_TO_FACE_WIDTH_RATIO, modifiability="partially_modifiable",
        notes="Bone width itself is non_modifiable, but perceived jaw definition also depends on facial fat percentage, which is modifiable -- classified partially_modifiable to reflect that real-world caveat, not because the skeletal width changes. "
        "Phase 6A: migrated onto FaceReferencePoints -- jaw/cheekbone bands identical to face_shape.py's, "
        "cleanest migration candidate (no ambiguity). See docs/06_face_engine_redesign.md sec.18. Phase 29: "
        "added to scoring using the popular looksmax.org jaw-to-cheekbone convention -- see "
        "REF_JAW_TO_FACE_WIDTH_RATIO for the no-single-consensus caveat.",
    ),
    MetricDefinition(
        metric_id="lip_ratio", label_ru="Пропорции губ", category_path=("harmony", "feature_proportions", "lip_ratio"),
        view="front", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=("lip_top", "lip_bottom", "mouth_left", "mouth_right"),
        raw_fn=_raw_lip_ratio, score_fn=score_lip_ratio, reference=REF_LIP_RATIO, modifiability="partially_modifiable",
        notes="Popular '1:1.6' target directly contradicted by a rating study (PMFA Journal 2024, n=307); underlying photogrammetric literature exists but disagrees between sources (1:1 vs ~1:1.7) -- neither is presented as the winner. partially_modifiable: dermal filler is a common real-world modification path (a cosmetic intervention, not a trainable behavior). "
        "Phase 6A: migrated onto FaceReferencePoints -- lip_seam_y already existed as a field with an "
        "IDENTICAL formula to legacy lip_ratio_points()'s seam_y, cleanest migration of all 11. "
        "See docs/06_face_engine_redesign.md sec.18. Phase 29: added to scoring using the popular 'golden ratio "
        "lips' 1:1.6 convention despite the documented research contradiction -- see REF_LIP_RATIO.",
    ),
    MetricDefinition(
        metric_id="philtrum_ratio", label_ru="Филтрум", category_path=("structural", "facial_proportions", "philtrum_ratio"),
        view="profile", unit="ratio", evidence_tier="folklore", reference_type="descriptive_only", include_in_score=False,
        dependencies=("lip_top", "subnasale", "nose_tip", "chin_menton"),
        raw_fn=_raw_philtrum_ratio, modifiability="non_modifiable",
        notes="Phase 6A: migrated onto FaceReferencePoints (uses chin_menton, NOT chin_pogonion -- matches "
        "the legacy oval-argmax 'chin' concept). See docs/06_face_engine_redesign.md sec.18. Phase 29 research "
        "found no popular looksmax convention for THIS exact ratio (philtrum length / whole nose-to-chin face "
        "height) -- the community's 'chin-to-philtrum' concept was instead used to redefine chin_height_ratio "
        "(see that metric's raw_fn docstring), which reuses this same philtrum-length distance as its "
        "denominator. philtrum_ratio itself stays informational-only: inventing a target for a ratio no "
        "community source actually cites would be exactly the fabrication this project avoids.",
    ),
    MetricDefinition(
        metric_id="chin_height_ratio", label_ru="Высота подбородка (к филтруму)", category_path=("structural", "chin", "chin_height_ratio"),
        view="profile", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=("lip_bottom", "chin_menton", "subnasale", "lip_top"),
        raw_fn=_raw_chin_height_ratio, score_fn=score_chin_height_ratio, reference=REF_CHIN_HEIGHT_RATIO,
        modifiability="non_modifiable",
        notes="Phase 6A: migrated onto FaceReferencePoints -- see docs/06_face_engine_redesign.md sec.18. "
        "Phase 29: FORMULA REDEFINED from chin-height/whole-face-height to the popular looksmax.org "
        "'chin-to-philtrum ratio' (chin height / philtrum length) -- see _raw_chin_height_ratio's docstring and "
        "REF_CHIN_HEIGHT_RATIO. label_ru updated to reflect the new denominator; raw_value is NOT comparable to "
        "pre-Phase-29 historical records.",
    ),
    MetricDefinition(
        metric_id="lower_face_ratio", label_ru="Нижняя треть лица", category_path=("structural", "chin", "lower_face_ratio"),
        view="profile", unit="ratio", evidence_tier="folklore", reference_type="psl_convention", include_in_score=True,
        dependencies=("subnasale", "chin_menton", "brow_left", "brow_right", "nose_tip"),
        raw_fn=_raw_lower_face_ratio, score_fn=score_lower_face_ratio, reference=REF_LOWER_FACE_RATIO,
        modifiability="non_modifiable",
        notes="Phase 6A: migrated onto FaceReferencePoints -- see docs/06_face_engine_redesign.md sec.18. "
        "Phase 29: FORMULA REDEFINED from subnasale-to-chin/nose_tip-to-chin to the popular looksmax.org "
        "'masculine lower third' convention (subnasale-to-chin / hairline-to-chin) -- see "
        "_raw_lower_face_ratio's docstring and REF_LOWER_FACE_RATIO. Requires a NEW dependency, "
        "cv_pipeline.hair_segmentation (separate MediaPipe segmentation model), the first metric in this "
        "registry needing image_bgr for anything beyond skin_homogeneity's pixel-color analysis. raw_value is "
        "NOT comparable to pre-Phase-29 historical records.",
        user_facing_description=(
            "Доля нижней трети лица (от кончика носа до подбородка) от общей высоты лица (от линии роста волос "
            "до подбородка). Популярная в looksmax-сообществах цель — 40-45% (более выраженная нижняя треть "
            "считается «мужественной» чертой); классический канон равных третей (33%) считается более «женской» "
            "пропорцией для этого же соотношения. Линия роста волос определяется отдельной моделью сегментации, "
            "не всегда точно при чёлке или сложной причёске."
        ),
    ),
)


def _translate_registry(registry: tuple[MetricDefinition, ...]) -> tuple[MetricDefinition, ...]:
    """English bot only: swap each metric's display name and plain-language
    description for its English twin (cv_pipeline/metric_texts_en.py). The
    Russian originals above stay untouched, and a metric with no English
    entry fails loudly at import instead of silently shipping Russian text
    inside an English report."""
    if not IS_EN:
        return registry
    import dataclasses

    from cv_pipeline.metric_texts_en import METRIC_TEXT_EN

    translated = []
    for definition in registry:
        if definition.metric_id not in METRIC_TEXT_EN:
            raise RuntimeError(f"metric_texts_en.METRIC_TEXT_EN has no entry for metric {definition.metric_id!r}")
        label, description = METRIC_TEXT_EN[definition.metric_id]
        translated.append(dataclasses.replace(
            definition, label_ru=label,
            user_facing_description=description if description is not None else definition.user_facing_description,
        ))
    return tuple(translated)


REGISTRY = _translate_registry(REGISTRY)

# ---------------------------------------------------------------------------
# Evaluation engine
# ---------------------------------------------------------------------------


def _dependency_available(points: FaceReferencePoints, dep: str) -> bool:
    value = getattr(points, dep, None)
    return value is not None


def _unresolved(definition: MetricDefinition, status: MetricStatus, notes: str) -> MetricResult:
    return MetricResult(
        metric_id=definition.metric_id, label_ru=definition.label_ru, raw_value=None, unit=definition.unit,
        score_0_100=None, reference=definition.reference, evidence_tier=definition.evidence_tier,
        include_in_score=definition.include_in_score, confidence=Confidence.LOW, status=status, notes=notes,
    )


# Confidence downgrade reasons, evaluated in priority order (highest first).
# Multiple reasons can fire at once; the STATUS reported is the highest-
# priority one that fired (most specific/actionable), but confidence still
# reflects the total number of independent problems found -- see
# docs/06_face_engine_redesign.md sec.6 and the Phase 3.5 confidence-model
# audit: "LOW confidence measurement must not carry the same weight as HIGH
# confidence measurement," which requires confidence to degrade with EVERY
# stacking problem, not just the first one found.
_OCCLUDED_PRIORITY = 3
_EXPERIMENTAL_PRIORITY = 2
_DEGRADED_PRIORITY = 1


def evaluate_metric(
    definition: MetricDefinition,
    points: FaceReferencePoints,
    landmarks_px: np.ndarray,
    view: View,
    *,
    image_bgr: Optional[np.ndarray] = None,
    has_facial_hair: bool = False,
    roll_degrees: float = 0.0,
    yaw_degrees: Optional[float] = None,
    quality_margin: Optional[float] = None,
    profile_tilt_degrees: Optional[float] = None,
    profile_tilt_confidence_threshold: float = 20.0,
) -> MetricResult:
    """quality_margin: 0.0 (right at the photo-quality reject threshold) to
    1.0 (comfortably clears it) -- see pipeline.quality_margin. yaw_degrees:
    the photo's raw detected yaw, used only against
    `definition.max_yaw_degrees` (a metric-specific tolerance tighter than
    the photo-level angle-bucket gate, e.g. facial_symmetry). roll_degrees:
    the FRONT-view post-alignment residual roll (0.0 for profile, where it
    is not a trustworthy signal -- see pipeline.analyze_face_photo).
    profile_tilt_degrees: the separate, uncorrected PROFILE-view tilt
    DETECTOR (alignment.estimate_profile_tilt_degrees) -- never used to
    rotate anything, only to downgrade confidence on profile metrics when
    the silhouette looks implausibly tilted (Phase 3.75)."""
    if definition.view != "either" and definition.view != view:
        return _unresolved(definition, MetricStatus.NOT_APPLICABLE, f"requires '{definition.view}' view, photo is '{view}'")

    if definition.max_yaw_degrees is not None and yaw_degrees is not None and abs(yaw_degrees) > definition.max_yaw_degrees:
        return _unresolved(
            definition, MetricStatus.NOT_APPLICABLE,
            t(
                f"yaw {yaw_degrees:.1f}° превышает собственный допуск метрики ({definition.max_yaw_degrees}°), "
                f"даже если фото прошло общий angle-bucket gate",
                f"yaw {yaw_degrees:.1f}° exceeds this metric's own tolerance ({definition.max_yaw_degrees}°), "
                f"even though the photo passed the general angle-bucket gate",
            ),
        )

    missing = [d for d in definition.dependencies if not _dependency_available(points, d)]
    if missing:
        return _unresolved(definition, MetricStatus.LANDMARK_UNAVAILABLE, f"unresolved reference point(s): {', '.join(missing)}")

    try:
        raw_value = definition.raw_fn(points, landmarks_px, image_bgr)
    except ValueError as exc:
        return _unresolved(definition, MetricStatus.LANDMARK_UNAVAILABLE, str(exc))

    reasons: list[tuple[int, MetricStatus, str]] = []
    if definition.requires_no_facial_hair and has_facial_hair:
        reasons.append((_OCCLUDED_PRIORITY, MetricStatus.OCCLUDED, t("контур челюсти/подбородка перекрыт волосами", "the jaw/chin contour is covered by hair")))
    if definition.experimental:
        reasons.append((_EXPERIMENTAL_PRIORITY, MetricStatus.EXPERIMENTAL, t("метод измерения ещё не валидирован на широком наборе фото", "the measurement method has not yet been validated on a wide set of photos")))
    if quality_margin is not None and quality_margin < 0.3:
        reasons.append((_DEGRADED_PRIORITY, MetricStatus.LOW_CONFIDENCE, t(f"фото близко к порогу качества (margin={quality_margin:.2f})", f"the photo is close to the quality threshold (margin={quality_margin:.2f})")))
    if abs(roll_degrees) > 10.0:
        reasons.append((_DEGRADED_PRIORITY, MetricStatus.LOW_CONFIDENCE, t(f"сильный наклон головы до коррекции ({roll_degrees:.1f}°)", f"strong head tilt before correction ({roll_degrees:.1f}°)")))
    if profile_tilt_degrees is not None and abs(profile_tilt_degrees) > profile_tilt_confidence_threshold:
        reasons.append((_DEGRADED_PRIORITY, MetricStatus.LOW_CONFIDENCE, t(f"силуэт профиля выглядит наклонённым (~{profile_tilt_degrees:.1f}°), коррекция не применяется (см. Phase 3.75)", f"the profile silhouette looks tilted (~{profile_tilt_degrees:.1f}°), no correction is applied")))

    confidence = [Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW][min(len(reasons), 2)]
    status = max(reasons, key=lambda r: r[0])[1] if reasons else MetricStatus.OK
    notes = "; ".join(r[2] for r in reasons)

    score = definition.score_fn(raw_value) if definition.score_fn else None

    return MetricResult(
        metric_id=definition.metric_id, label_ru=definition.label_ru, raw_value=raw_value, unit=definition.unit,
        score_0_100=score, reference=definition.reference, evidence_tier=definition.evidence_tier,
        include_in_score=definition.include_in_score, confidence=confidence, status=status, notes=notes,
    )


def evaluate_registry(
    points: FaceReferencePoints,
    landmarks_px: np.ndarray,
    view: View,
    *,
    image_bgr: Optional[np.ndarray] = None,
    has_facial_hair: bool = False,
    roll_degrees: float = 0.0,
    yaw_degrees: Optional[float] = None,
    quality_margin: Optional[float] = None,
    profile_tilt_degrees: Optional[float] = None,
    profile_tilt_confidence_threshold: float = 20.0,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
) -> list[MetricResult]:
    return [
        evaluate_metric(
            d, points, landmarks_px, view, image_bgr=image_bgr, has_facial_hair=has_facial_hair,
            roll_degrees=roll_degrees, yaw_degrees=yaw_degrees, quality_margin=quality_margin,
            profile_tilt_degrees=profile_tilt_degrees, profile_tilt_confidence_threshold=profile_tilt_confidence_threshold,
        )
        for d in registry
    ]


def dependency_report(registry: tuple[MetricDefinition, ...] = REGISTRY) -> dict[str, list[str]]:
    """Which reference points feed which metrics -- the concrete artifact
    that lets us SEE double-counting risk instead of just asserting it's
    handled. Only covers metrics wired onto FaceReferencePoints (the scored
    ones) -- the legacy-wired informational metrics don't declare real
    dependencies yet, see file docstring."""
    report: dict[str, list[str]] = {}
    for definition in registry:
        for dep in definition.dependencies:
            report.setdefault(dep, []).append(definition.metric_id)
    return report


def metric_correlation_pairs(registry: tuple[MetricDefinition, ...] = REGISTRY) -> list[tuple[str, str, frozenset[str]]]:
    """For every pair of SCORED metrics that share >=1 reference point, the
    specific shared point(s) -- an architectural HOOK for the future
    hierarchical aggregator to avoid double-counting correlated measurements
    (e.g. down-weight a pair that shares a point when combining a leaf's
    metrics). Deliberately does NOT decide any weighting itself -- per
    explicit product instruction, the aggregator is a later phase; this only
    exposes the data it will need.

    Phase 27 fix: only pairs metrics with the SAME `view`. A dependency name
    like "chin_menton" is a FaceReferencePoints FIELD NAME, resolved fresh
    per photo -- a front-view metric's chin_menton and a profile-view
    metric's chin_menton come from two different photos and share no real
    geometry, just a name. Found when golden_ratio_face (front) was promoted
    into scoring and, being view-blind, this function started pairing it
    with gonial_angle (profile) purely because both happen to depend on a
    field called "chin_menton" -- which would have capped/blended two
    unrelated photos' metrics together in compute_category_score for no
    real reason. No same-view collisions existed before that pair, so this
    was a latent gap, not something previously relied upon.
    """
    scored = [d for d in registry if d.include_in_score and d.dependencies]
    pairs: list[tuple[str, str, frozenset[str]]] = []
    for i, a in enumerate(scored):
        for b in scored[i + 1 :]:
            if a.view != b.view:
                continue
            shared = frozenset(a.dependencies) & frozenset(b.dependencies)
            if shared:
                pairs.append((a.metric_id, b.metric_id, shared))
    return pairs


_COVERAGE_ZERO_STATUSES = (MetricStatus.LANDMARK_UNAVAILABLE, MetricStatus.PHOTO_INVALID)


def measurement_coverage(results: list[MetricResult]) -> float:
    """Confidence-WEIGHTED fraction of applicable metrics successfully
    measured -- NOT a raw count. A metric that resolved to a number but with
    LOW confidence (occluded / experimental / degraded photo) contributes
    only partial credit (see config.CONFIDENCE_WEIGHT), and a metric with
    no resolvable landmark contributes zero -- so "10/10 easily-measured but
    low-quality metrics" can no longer read as 100% coverage, per explicit
    product requirement. NOT_APPLICABLE (wrong view) is excluded from the
    denominator entirely -- it isn't a measurement failure.
    """
    applicable = [r for r in results if r.status != MetricStatus.NOT_APPLICABLE]
    if not applicable:
        return 0.0
    total = 0.0
    for r in applicable:
        if r.status in _COVERAGE_ZERO_STATUSES:
            continue
        total += CONFIDENCE_WEIGHT[r.confidence]
    return total / len(applicable)


ProductClassification = Literal["core", "informational", "experimental"]


def product_classification(definition: MetricDefinition) -> ProductClassification:
    """Phase 3.75 Part 5: CORE / INFORMATIONAL / EXPERIMENTAL, derived from
    the SAME two flags that already drive scoring/confidence behavior
    (include_in_score, experimental) -- deliberately NOT a new independent
    field, per the single-source-of-truth requirement: a metric's product
    classification must never be able to drift out of sync with what the
    engine actually does with it.

    A fourth category, DISABLED, is NOT representable here -- disabled
    metrics (averageness_distance, Goode ratio, mandibular_plane_angle,
    cervicomental_angle, forehead_projection, facial_fifths) are simply
    absent from REGISTRY; see the Phase 3.75 report for the full list and
    why each was excluded rather than added as a permanently-off entry.
    """
    if definition.experimental:
        return "experimental"
    if definition.include_in_score:
        return "core"
    return "informational"
