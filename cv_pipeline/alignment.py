"""Roll correction and scale normalization for extracted face landmarks.

WHY THIS EXISTS (docs/06_face_engine_redesign.md sec.3, docs/05_technical_audit.md):
every angle_to_horizontal-based measurement (canthal tilt, and anything
computed with `angle_at_vertex`/atan2 on raw pixel coordinates) implicitly
assumes the photo's vertical axis matches the face's true vertical axis. A
tilted head (nonzero roll) silently shifts every one of those numbers, and
nothing in the pre-Phase-2 pipeline corrected for it -- MediaPipe's own pose
matrix roll value was extracted (landmarks.euler_angles_from_pose_matrix) but
never applied to anything.

METHOD, documented (not a black-box cv2 call): roll is estimated from the
line between the two eye centroids -- robust because it uses many points per
eye (mean of LEFT_EYE_INDICES / RIGHT_EYE_INDICES), not a single canthus
landmark. The landmark cloud is then rotated by -roll about the eye-line
midpoint:

    p' = R(-roll) @ (p - center) + center

where R(theta) is the standard 2D rotation matrix. This is a coordinate
transform applied to already-extracted landmarks, not a re-detection on a
rotated image -- it removes in-plane tilt noise from a successful detection,
it cannot rescue a face MediaPipe failed to find because of extreme roll.

Scale normalization (normalize_scale) is a separate, optional step: it makes
absolute pixel distances comparable across photos of different framing/
resolution by rescaling so interpupillary distance (IPD) equals a fixed
reference. Ratio-based metrics don't need it (scale cancels out); it exists
for future features that compare raw distances across photos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cv_pipeline.landmarks import FACE_OVAL_INDICES, LEFT_EYE_INDICES, RIGHT_EYE_INDICES


def eye_centers(landmarks_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(left_eye_centroid, right_eye_centroid) -- 'left'/'right' per
    MediaPipe's own LEFT_EYE_INDICES/RIGHT_EYE_INDICES convention (the
    subject's own left/right, not image-left/right)."""
    left = landmarks_px[LEFT_EYE_INDICES, :2].mean(axis=0)
    right = landmarks_px[RIGHT_EYE_INDICES, :2].mean(axis=0)
    return left, right


def estimate_roll_degrees(landmarks_px: np.ndarray) -> float:
    """Signed angle of the eye-center line relative to horizontal, degrees,
    normalized to (-90, 90].

    A LINE's angle (as opposed to a direction/vector's angle) only means
    something modulo 180 degrees: MediaPipe's LEFT_EYE_INDICES is the
    subject's own left eye, which sits on the image's RIGHT side for a
    camera-facing photo, so `right_eye - left_eye` points "backwards"
    (roughly -x) for an upright face -- raw atan2 on that difference lands
    near +-180 deg instead of near 0 deg for a face with almost no real
    tilt. CONFIRMED on a real photo during Phase 2 testing: an upright
    front-facing selfie produced a raw roll of -178.8 deg before this
    normalization, which would have rotated the whole landmark cloud by
    ~179 deg (flipping the face) instead of applying the ~1 deg correction
    actually needed. Folding the angle into (-90, 90] fixes this without
    depending on which eye happens to be labeled 'left' vs 'right'.
    """
    left, right = eye_centers(landmarks_px)
    delta = right - left
    if np.linalg.norm(delta) == 0:
        raise ValueError("estimate_roll_degrees: degenerate eye-center distance")
    angle = float(np.degrees(np.arctan2(delta[1], delta[0])))
    if angle > 90.0:
        angle -= 180.0
    elif angle <= -90.0:
        angle += 180.0
    return angle


def rotation_matrix_2d(theta_degrees: float) -> np.ndarray:
    theta = np.radians(theta_degrees)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class AlignmentResult:
    landmarks_px: np.ndarray  # roll-corrected copy, same shape as input (x,y rotated; z untouched)
    roll_degrees: float  # the roll that was measured and removed
    center: np.ndarray  # (2,) pivot point used for rotation, in the ORIGINAL (pre-rotation) coordinate frame


def align_roll(landmarks_px: np.ndarray) -> AlignmentResult:
    """Rotates the landmark cloud about the eye-line midpoint so the
    eye-center line becomes horizontal. See module docstring for the
    documented transform."""
    roll = estimate_roll_degrees(landmarks_px)
    left, right = eye_centers(landmarks_px)
    center = (left + right) / 2.0

    rot = rotation_matrix_2d(-roll)
    xy = landmarks_px[:, :2] - center
    rotated_xy = xy @ rot.T + center

    aligned = landmarks_px.copy()
    aligned[:, :2] = rotated_xy
    return AlignmentResult(landmarks_px=aligned, roll_degrees=roll, center=center)


def interpupillary_distance(landmarks_px: np.ndarray) -> float:
    left, right = eye_centers(landmarks_px)
    return float(np.linalg.norm(right - left))


def estimate_profile_tilt_degrees(landmarks_px: np.ndarray, oval_indices: list[int] = FACE_OVAL_INDICES) -> float:
    """DETECTOR, not a corrector -- see docs/06_face_engine_redesign.md /
    Phase 3.75 research. Estimates in-plane head tilt for a PROFILE photo
    from the major axis (first PCA component) of the face-oval point cloud,
    sign-fixed to point 'downward' (toward larger y) so the result is a
    continuous, signed deviation-from-vertical in degrees.

    WHY THIS IS DETECTION-ONLY: front-view roll correction (align_roll)
    works because bilateral symmetry gives a genuine ground truth -- the two
    eyes SHOULD be level. A profile photo has no bilateral reference.
    Phase 3.75 evaluated several single-view candidates (nasal-dorsum PCA,
    forehead-top-to-chin line, glabella-to-chin line) against this one --
    nasal-dorsum PCA was REJECTED outright: its own baseline reading on the
    real test photo was ~-42 degrees from vertical, i.e. the nasal dorsum's
    natural forward slope is nowhere near vertical, so 'should be vertical'
    is simply the wrong assumption for that axis. The face-oval PCA axis's
    baseline (~-3.9 degrees) is at least plausible, but there is no way to
    verify from a SINGLE 2D photo whether that number reflects genuine
    camera/head roll or this individual's natural facial-oval asymmetry --
    doing so would require a second, externally-calibrated reference (e.g.
    a plumb-line photo, or tracked ear landmarks, neither available here).

    Confirmed on the real test photo: mathematically exact and linear under
    synthetic roll injection (a +2/+5/+10 deg synthetic rotation moved the
    reading by exactly +2/+5/+10 deg, as expected for any rigid point
    cloud's PCA axis) and exactly invariant under scale/translation -- but
    real MediaPipe re-detection noise under +-40 brightness alone moved the
    reading by -4 to +18 degrees, which is LARGER than many plausible true
    head tilts. This is why the value is used only to flag grossly
    implausible photos (see pipeline.py), never to rotate landmarks.
    """
    points = landmarks_px[oval_indices, :2]
    centered = points - points.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    if direction[1] < 0:
        direction = -direction
    angle_from_horizontal = float(np.degrees(np.arctan2(direction[1], direction[0])))
    return angle_from_horizontal - 90.0


def normalize_scale(landmarks_px: np.ndarray, reference_ipd: float = 100.0) -> tuple[np.ndarray, float]:
    """Uniformly rescales the (already roll-aligned) landmark cloud so its
    IPD equals `reference_ipd` pixels. Returns (scaled_landmarks, scale_factor).
    """
    ipd = interpupillary_distance(landmarks_px)
    if ipd == 0:
        raise ValueError("normalize_scale: degenerate IPD (zero)")
    scale = reference_ipd / ipd
    left, right = eye_centers(landmarks_px)
    center = (left + right) / 2.0
    scaled = landmarks_px.copy()
    scaled[:, :2] = (landmarks_px[:, :2] - center) * scale + center
    return scaled, scale
