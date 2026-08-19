"""Phase 3: combined photo-upload gate -- quality + angle + soft plausibility.

HONESTY NOTE (docs/01_research_dossier.md section 3): reliable liveness/
anti-spoof fundamentally needs a live video challenge (blink, turn head);
a single uploaded photo cannot be proven to be "a real photo of a living
person" with confidence, and open-source passive anti-spoof models are
validated on live camera captures, not arbitrary uploads. This module does
NOT attempt that. What it does, in three tiers:

  1. HARD reject: unusable photo (quality.py -- too blurry/dark/bright/small)
  2. HARD reject: no face detected, or face detected at the wrong angle for
     the requested slot (e.g. a profile shot uploaded as the "front" photo)
  3. SOFT flag (never blocks): face framing that looks atypical for a real
     handheld camera photo -- a fraud-scoring signal for manual review, not
     a security gate. A well-made AI-generated or printed/screen photo will
     likely NOT be caught by tier 3 -- don't oversell this to users as
     "we verified you're a real person."
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cv_pipeline.landmarks import FACE_OVAL_INDICES, FaceLandmarkExtractor, classify_angle_bucket, euler_angles_from_pose_matrix
from cv_pipeline.quality import QualityReport, check_photo_quality

# Calibrated against 3 real handheld selfies (front/profile/three_quarter of
# the same person): face-height-to-image-height ratio measured 0.38-0.41.
# Bounds below are deliberately generous (not tightly fit to n=3) -- meant to
# catch grossly wrong submissions (a tiny face in a landscape photo, or an
# impossible near-100% crop), not to be a precise framing critic.
MIN_FACE_HEIGHT_RATIO = 0.12
MAX_FACE_HEIGHT_RATIO = 0.85


@dataclass
class FaceUploadReport:
    passed: bool
    hard_reject_reasons: list[str] = field(default_factory=list)
    soft_flags: list[str] = field(default_factory=list)
    quality: QualityReport | None = None
    detected_angle_bucket: str | None = None
    yaw_degrees: float | None = None
    face_height_ratio: float | None = None


def evaluate_face_upload(
    image_bgr: np.ndarray,
    expected_bucket: str,
    extractor: FaceLandmarkExtractor,
) -> FaceUploadReport:
    """expected_bucket: one of 'front', 'three_quarter', 'profile' -- which
    slot in the upload flow this photo is meant to fill.
    """
    if expected_bucket not in ("front", "three_quarter", "profile"):
        raise ValueError(f"evaluate_face_upload: unknown expected_bucket {expected_bucket!r}")

    quality = check_photo_quality(image_bgr)
    hard_reject_reasons = list(quality.reasons)

    if not quality.passed:
        return FaceUploadReport(passed=False, hard_reject_reasons=hard_reject_reasons, quality=quality)

    import cv2

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = extractor.extract(image_rgb)
    if result is None:
        hard_reject_reasons.append("no face detected in photo")
        return FaceUploadReport(passed=False, hard_reject_reasons=hard_reject_reasons, quality=quality)

    landmarks_px = result.pixel_coords()

    yaw_degrees = None
    detected_bucket = None
    if result.pose_matrix is not None:
        yaw_degrees, _pitch, _roll = euler_angles_from_pose_matrix(result.pose_matrix)
        detected_bucket = classify_angle_bucket(yaw_degrees)
        if detected_bucket != expected_bucket:
            hard_reject_reasons.append(
                f"wrong angle: expected '{expected_bucket}' photo, detected '{detected_bucket}' "
                f"(yaw={yaw_degrees:.1f} deg)"
            )

    oval = landmarks_px[FACE_OVAL_INDICES, :2]
    face_height_ratio = float((oval[:, 1].max() - oval[:, 1].min()) / result.image_height)

    soft_flags: list[str] = []
    if not (MIN_FACE_HEIGHT_RATIO <= face_height_ratio <= MAX_FACE_HEIGHT_RATIO):
        soft_flags.append(
            f"unusual face framing: face spans {face_height_ratio:.0%} of photo height "
            f"(expected roughly {MIN_FACE_HEIGHT_RATIO:.0%}-{MAX_FACE_HEIGHT_RATIO:.0%})"
        )

    passed = not hard_reject_reasons
    return FaceUploadReport(
        passed=passed,
        hard_reject_reasons=hard_reject_reasons,
        soft_flags=soft_flags,
        quality=quality,
        detected_angle_bucket=detected_bucket,
        yaw_degrees=yaw_degrees,
        face_height_ratio=face_height_ratio,
    )
