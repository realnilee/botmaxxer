"""Body metrics graded by evidence quality -- see docs/01_research_dossier.md section 2.

IMPORTANT LIMITATION found while building this against real photos: MediaPipe
Pose's 33 keypoints do NOT include a waist point -- there is no anatomical
"narrowest torso point" landmark. That means a true waist-to-hip ratio (WHR,
moderate evidence for women, dossier sec.2) is NOT computable from these
landmarks alone; it would need torso silhouette segmentation, which is out
of scope for this module. What IS computed here is shoulder-to-hip WIDTH
ratio (a proxy for the "V-taper"/Adonis-index folklore metric, already
weak/folklore evidence per dossier) -- it is named accordingly, not called
"WHR", to avoid silently mislabeling a different measurement as a
moderate-evidence one.

Evidence tiers (see dossier for citations):
    shoulder_to_hip_ratio -> weak/folklore (V-taper preference is real,
                              precise "golden" ratios like 1.618 are not)
    leg_to_torso_ratio     -> weak
    shoulder_tilt          -> moderate (posture literature, via pose keypoints)
    pelvic_tilt            -> moderate
    craniovertebral_angle  -> moderate (forward-head-posture literature),
                              but photo-angle/camera-level sensitive

PHOTO-ANGLE GATING (confirmed on real test photos, not just theory):
    - shoulder_to_hip_width_ratio / shoulder_tilt / pelvic_tilt / leg_to_torso_ratio
      need a FRONT or BACK photo (any view where left/right landmarks are
      laterally separated). Running them on a SIDE photo silently produces
      nonsense: on a real side-view test photo, the left/right shoulders
      nearly overlap in x (profile view), giving shoulder_to_hip_ratio=0.29
      instead of a plausible ~1-2, and shoulder_tilt/pelvic_tilt of 50-60 deg
      instead of near-0.
    - craniovertebral_angle_degrees needs an actual SIDE photo -- running it
      on front/back photos is geometrically meaningless (the ear has little
      horizontal offset from the shoulder in a front/back projection
      regardless of real posture) even though the function will happily
      return a number.
    - shoulder_to_hip_ratio also is NOT directly comparable across photos
      taken at different camera distances/framing: on the real test set, the
      same person measured 1.79 from the front photo vs 2.79 from the back
      photo -- likely a framing/distance difference between shots, not a
      real anatomical difference. Use one canonical photo (front) per report,
      don't average across angles.
    The orchestration layer (bot) must route landmarks from the correct
    photo into the correct function -- these functions do not self-detect
    photo angle (that's landmarks.classify_angle_bucket's job, on the face
    photo; body photos don't have an equivalent bucket classifier yet).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cv_pipeline.geometry import distance, midpoint
from cv_pipeline.pose import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)

VISIBILITY_THRESHOLD = 0.5


def _visible(landmarks_px: np.ndarray, idx: int, threshold: float = VISIBILITY_THRESHOLD) -> bool:
    return bool(landmarks_px[idx, 3] >= threshold)


def shoulder_to_hip_width_ratio(landmarks_px: np.ndarray) -> float:
    """Bideltoid-width-proxy / hip-width proxy. NOT a clinical WHR -- see module docstring."""
    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
        if not _visible(landmarks_px, idx):
            raise ValueError("shoulder_to_hip_width_ratio: shoulder/hip landmarks not visible enough")
    shoulder_width = distance(landmarks_px[LEFT_SHOULDER, :2], landmarks_px[RIGHT_SHOULDER, :2])
    hip_width = distance(landmarks_px[LEFT_HIP, :2], landmarks_px[RIGHT_HIP, :2])
    if hip_width == 0:
        raise ValueError("shoulder_to_hip_width_ratio: degenerate hip width")
    return shoulder_width / hip_width


def leg_to_torso_ratio(landmarks_px: np.ndarray) -> float:
    """Weak evidence (dossier sec.2). Requires ankle landmarks to be visible
    -- confirmed on real test photos that torso-framed shots often crop the
    ankles out, in which case this raises rather than returning a number
    computed from an off-frame guess.
    """
    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_ANKLE, RIGHT_ANKLE):
        if not _visible(landmarks_px, idx):
            raise ValueError(
                "leg_to_torso_ratio: ankle/hip/shoulder landmarks not visible enough "
                "(common when the photo frames torso only)"
            )
    shoulder_mid = midpoint(landmarks_px[LEFT_SHOULDER, :2], landmarks_px[RIGHT_SHOULDER, :2])
    hip_mid = midpoint(landmarks_px[LEFT_HIP, :2], landmarks_px[RIGHT_HIP, :2])
    ankle_mid = midpoint(landmarks_px[LEFT_ANKLE, :2], landmarks_px[RIGHT_ANKLE, :2])
    torso_length = distance(shoulder_mid, hip_mid)
    leg_length = distance(hip_mid, ankle_mid)
    if torso_length == 0:
        raise ValueError("leg_to_torso_ratio: degenerate torso length")
    return leg_length / torso_length


def shoulder_tilt_degrees(landmarks_px: np.ndarray) -> float:
    """Front-view shoulder-height asymmetry. 0 = level shoulders.
    Positive = right shoulder (image-right) higher than left.
    """
    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER):
        if not _visible(landmarks_px, idx):
            raise ValueError("shoulder_tilt_degrees: shoulder landmarks not visible enough")
    left = landmarks_px[LEFT_SHOULDER, :2]
    right = landmarks_px[RIGHT_SHOULDER, :2]
    dy = left[1] - right[1]  # positive if right shoulder is higher (smaller y)
    dx = abs(right[0] - left[0])
    if dx == 0:
        raise ValueError("shoulder_tilt_degrees: degenerate shoulder width")
    return float(np.degrees(np.arctan2(dy, dx)))


def pelvic_tilt_degrees(landmarks_px: np.ndarray) -> float:
    """Front-view hip-height asymmetry, same convention as shoulder_tilt_degrees."""
    for idx in (LEFT_HIP, RIGHT_HIP):
        if not _visible(landmarks_px, idx):
            raise ValueError("pelvic_tilt_degrees: hip landmarks not visible enough")
    left = landmarks_px[LEFT_HIP, :2]
    right = landmarks_px[RIGHT_HIP, :2]
    dy = left[1] - right[1]
    dx = abs(right[0] - left[0])
    if dx == 0:
        raise ValueError("pelvic_tilt_degrees: degenerate hip width")
    return float(np.degrees(np.arctan2(dy, dx)))


def craniovertebral_angle_points(landmarks_px: np.ndarray) -> tuple[int, int]:
    """Returns (shoulder_idx, ear_idx) -- the two landmark indices
    craniovertebral_angle_degrees measures its angle from. Public so the
    report layer draws the exact same line it scored.
    """
    if not _visible(landmarks_px, LEFT_SHOULDER) and not _visible(landmarks_px, RIGHT_SHOULDER):
        raise ValueError("craniovertebral_angle_points: no visible shoulder landmark")
    shoulder_idx = LEFT_SHOULDER if _visible(landmarks_px, LEFT_SHOULDER) else RIGHT_SHOULDER
    shoulder = landmarks_px[shoulder_idx, :2]

    candidates = [idx for idx in (LEFT_EAR, RIGHT_EAR) if _visible(landmarks_px, idx)]
    if not candidates:
        raise ValueError("craniovertebral_angle_points: no visible ear landmark")
    ear_idx = max(candidates, key=lambda idx: abs(landmarks_px[idx, 0] - shoulder[0]))
    return shoulder_idx, ear_idx


def craniovertebral_angle_degrees(landmarks_px: np.ndarray) -> float:
    """Approximates the clinical craniovertebral angle (forward-head-posture
    indicator, dossier sec.2) using shoulder as a C7-vertebra proxy and ear
    as the tragus proxy, from a SIDE-view photo.

    Higher = more upright (less forward head posture); literature cites
    ~50 deg as a common FHP threshold, but that's for the clinical
    measurement protocol (camera level, natural stance) -- this photo-based
    approximation has NOT been validated against that protocol, treat as
    directional, not diagnostic.

    Picks whichever ear has the larger horizontal offset from the shoulder
    (the more "visible from the side" one) rather than assuming left/right,
    since MediaPipe reported high visibility for both ears even on a side
    photo during real-photo testing (visibility alone isn't a reliable
    occlusion signal for pose).
    """
    shoulder_idx, ear_idx = craniovertebral_angle_points(landmarks_px)
    shoulder = landmarks_px[shoulder_idx, :2]
    ear = landmarks_px[ear_idx, :2]

    dy = shoulder[1] - ear[1]  # positive if ear is above shoulder
    dx = abs(ear[0] - shoulder[0])
    if dx == 0:
        raise ValueError("craniovertebral_angle_degrees: degenerate horizontal offset")
    return float(np.degrees(np.arctan2(dy, dx)))


# ---------------------------------------------------------------------------
# Arm symmetry / proportions (weak/folklore -- generic bilateral symmetry,
# same "not hand-picked, just extrema/chain-length" philosophy as face symmetry)
# ---------------------------------------------------------------------------

def _arm_chain_length(landmarks_px: np.ndarray, shoulder_idx: int, elbow_idx: int, wrist_idx: int) -> float:
    shoulder = landmarks_px[shoulder_idx, :2]
    elbow = landmarks_px[elbow_idx, :2]
    wrist = landmarks_px[wrist_idx, :2]
    return distance(shoulder, elbow) + distance(elbow, wrist)


def arm_length_symmetry(landmarks_px: np.ndarray) -> float:
    """abs(left arm chain - right arm chain) / average -- lower = more
    symmetric. Weak evidence, generic bilateral symmetry (like face symmetry)."""
    for idx in (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST):
        if not _visible(landmarks_px, idx):
            raise ValueError("arm_length_symmetry: arm landmarks not visible enough")
    left_len = _arm_chain_length(landmarks_px, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
    right_len = _arm_chain_length(landmarks_px, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
    avg_len = (left_len + right_len) / 2
    if avg_len == 0:
        raise ValueError("arm_length_symmetry: degenerate arm length")
    return abs(left_len - right_len) / avg_len


def forearm_to_upperarm_ratio(landmarks_px: np.ndarray, side: str = "left") -> float:
    """forearm (elbow->wrist) / upper arm (shoulder->elbow). Popular 'arm
    proportions' trend metric, folklore tier -- no clinical target."""
    shoulder_idx, elbow_idx, wrist_idx = (
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST) if side == "left" else (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
    )
    for idx in (shoulder_idx, elbow_idx, wrist_idx):
        if not _visible(landmarks_px, idx):
            raise ValueError("forearm_to_upperarm_ratio: arm landmarks not visible enough")
    upper_arm = distance(landmarks_px[shoulder_idx, :2], landmarks_px[elbow_idx, :2])
    forearm = distance(landmarks_px[elbow_idx, :2], landmarks_px[wrist_idx, :2])
    if upper_arm == 0:
        raise ValueError("forearm_to_upperarm_ratio: degenerate upper arm length")
    return forearm / upper_arm


# ---------------------------------------------------------------------------
# Standing posture from a SIDE photo beyond CVA (moderate -- plumb-line
# postural assessment is a standard PT technique)
# ---------------------------------------------------------------------------

def _visible_side_shoulder_ankle(landmarks_px: np.ndarray) -> tuple[int, int]:
    for shoulder_idx, ankle_idx in ((LEFT_SHOULDER, LEFT_ANKLE), (RIGHT_SHOULDER, RIGHT_ANKLE)):
        if _visible(landmarks_px, shoulder_idx) and _visible(landmarks_px, ankle_idx):
            return shoulder_idx, ankle_idx
    raise ValueError("_visible_side_shoulder_ankle: no visible shoulder+ankle pair (legs likely out of frame)")


def standing_lean_angle(landmarks_px: np.ndarray) -> float:
    """Angle of the shoulder-to-ankle line from vertical (plumb line).
    0 = perfectly upright; positive = shoulder forward of ankle (leaning
    forward). Requires the ankle to be visible in frame -- commonly NOT the
    case for torso-framed photos (confirmed on the real test photo)."""
    shoulder_idx, ankle_idx = _visible_side_shoulder_ankle(landmarks_px)
    shoulder = landmarks_px[shoulder_idx, :2]
    ankle = landmarks_px[ankle_idx, :2]
    dx = shoulder[0] - ankle[0]
    dy = ankle[1] - shoulder[1]
    if dy == 0:
        raise ValueError("standing_lean_angle: degenerate vertical span")
    return float(np.degrees(np.arctan(dx / dy)))


def knee_plumb_offset(landmarks_px: np.ndarray) -> float:
    """Perpendicular offset of the knee from the hip-ankle line, normalized
    by leg length -- a genu recurvatum (knee hyperextension) indicator used
    in plumb-line postural assessment. Requires hip+knee+ankle visible on
    one side."""
    for hip_idx, knee_idx, ankle_idx in ((LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)):
        if _visible(landmarks_px, hip_idx) and _visible(landmarks_px, knee_idx) and _visible(landmarks_px, ankle_idx):
            hip = landmarks_px[hip_idx, :2]
            knee = landmarks_px[knee_idx, :2]
            ankle = landmarks_px[ankle_idx, :2]
            leg_vec = ankle - hip
            leg_len = float(np.linalg.norm(leg_vec))
            if leg_len == 0:
                raise ValueError("knee_plumb_offset: degenerate leg length")
            cross = leg_vec[0] * (knee[1] - hip[1]) - leg_vec[1] * (knee[0] - hip[0])
            return float(cross / leg_len) / leg_len
    raise ValueError("knee_plumb_offset: no visible hip+knee+ankle set (legs likely out of frame)")


@dataclass
class BodyMetrics:
    shoulder_to_hip_ratio: float | None
    shoulder_tilt_degrees: float | None
    pelvic_tilt_degrees: float | None
    leg_to_torso_ratio: float | None = None
    craniovertebral_angle_degrees: float | None = None
    arm_length_symmetry: float | None = None
    forearm_to_upperarm_ratio: float | None = None


def compute_body_metrics_from_front(landmarks_px: np.ndarray) -> BodyMetrics:
    def _safe(fn):
        try:
            return fn(landmarks_px)
        except ValueError:
            return None

    return BodyMetrics(
        shoulder_to_hip_ratio=_safe(shoulder_to_hip_width_ratio),
        shoulder_tilt_degrees=_safe(shoulder_tilt_degrees),
        pelvic_tilt_degrees=_safe(pelvic_tilt_degrees),
        leg_to_torso_ratio=_safe(leg_to_torso_ratio),
        arm_length_symmetry=_safe(arm_length_symmetry),
        forearm_to_upperarm_ratio=_safe(forearm_to_upperarm_ratio),
    )


@dataclass
class PostureMetrics:
    craniovertebral_angle_degrees: float | None
    standing_lean_angle_degrees: float | None = None
    knee_plumb_offset: float | None = None


def compute_posture_from_side(landmarks_px: np.ndarray) -> PostureMetrics:
    def _safe(fn):
        try:
            return fn(landmarks_px)
        except ValueError:
            return None

    return PostureMetrics(
        craniovertebral_angle_degrees=_safe(craniovertebral_angle_degrees),
        standing_lean_angle_degrees=_safe(standing_lean_angle),
        knee_plumb_offset=_safe(knee_plumb_offset),
    )
