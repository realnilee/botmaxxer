"""Orchestration layer for the redesigned face measurement pipeline -- see
docs/06_face_engine_redesign.md sec.2 (4-level architecture) and sec.6
(validation layer, previously written but never wired into anything --
docs/05_technical_audit.md finding H-something).

`analyze_face_photo` is the single entry point: quality/angle gates run
FIRST and produce a structured rejection (never a silent empty result) if
the photo can't be used; only a photo that passes goes through alignment,
centralized reference-point resolution, and metric-registry evaluation.

Deliberately NOT done here (later phases, see docs/06_face_engine_redesign.md
sec.17): hierarchical Structural/Harmony/Presentation aggregation into one
PSL number: MetricResult lists are returned as-is, un-aggregated, so nothing
here can hide a modeling choice inside a number the user can't unpack.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import cv2
import numpy as np

from cv_pipeline.alignment import align_roll, estimate_profile_tilt_degrees, estimate_roll_degrees
from cv_pipeline.config import (
    ANALYSIS_ENGINE_VERSION,
    REFERENCE_DATASET_VERSION,
    SCORING_MODEL_VERSION,
    EngineConfig,
    DEFAULT_CONFIG,
)
from cv_pipeline.facial_hair import facial_hair_likely
from cv_pipeline.landmarks import FACE_OVAL_INDICES, FaceLandmarkExtractor, classify_angle_bucket, euler_angles_from_pose_matrix
from cv_pipeline.metric_registry import REGISTRY, evaluate_registry, measurement_coverage
from cv_pipeline.metric_types import MetricResult
from cv_pipeline.quality import QualityReport, check_photo_quality, quality_margin as compute_quality_margin
from cv_pipeline.reference_points import FaceReferencePoints, View, resolve_reference_points
from cv_pipeline.lang import t

RejectionStage = Literal["quality", "face_detection", "angle_mismatch", "excessive_tilt"]

# Phase 22: profile-view detection fallback constants -- see
# docs/06_face_engine_redesign.md sec.32 (root-cause diagnostic) for the
# measurements these are based on. NOT used for "front", ever (see
# analyze_face_photo below) -- front detection was 100% stable across every
# tested resize/quality/crop/brightness variant in that diagnostic, so it
# gets none of this extra machinery and none of its risk.
#
# Pass 2 (low-confidence retry): re-runs the SAME image through a second
# FaceLandmarkExtractor instance built with a much lower
# min_face_detection_confidence/min_face_presence_confidence (0.1 instead
# of MediaPipe's 0.5 default). Measured recovery on a real profile.jpg put
# through a resize x JPEG-quality grid simulating Telegram compression:
# 3 of 6 previously-undetected variants recovered, with yaw estimates
# landing within ~1-5 degrees of the native-resolution reading.
#
# Pass 3 (upscale retry): re-runs a 1.5x upscaled copy of the image through
# the PRIMARY (default-confidence) extractor. Recovered a DIFFERENT,
# mostly non-overlapping 3 of 6 variants in the same experiment -- 2.0x was
# tried too and recovered FEWER cases than 1.5x (non-monotonic: more
# upscaling is not simply better), so 1.5x is the evidence-backed choice,
# not a round-number guess. Landmarks from this pass are re-projected onto
# the ORIGINAL image's pixel dimensions (see _landmarks_px_for_original)
# so nothing downstream (facial-hair sampling, reference points, metric
# evaluation) ever sees upscaled-image pixel coordinates.
#
# Combining both passes was necessary in the experiment -- neither alone
# recovered all 6 previously-failing variants, but together they did.
PROFILE_FALLBACK_UPSCALE_FACTOR = 1.5

# Pass 4 (combined retry, added after a wider follow-up sweep -- 128
# resize x JPEG-quality x encoder combinations on the SAME real profile
# photo, both PIL and cv2 encoders, covering the range Telegram's own
# compression realistically produces): Pass 2 alone recovered detection for
# only 46/128 of these variants (roughly matching the earlier 6-case
# estimate's proportions), leaving a much larger residual failure rate on
# this wider, more realistic grid than the original narrow experiment
# suggested. A FOURTH pass -- upscale 2.5x AND the low-confidence extractor
# TOGETHER -- recovered 33 additional variants that neither Pass 2 nor
# Pass 3 alone could reach, cutting the residual failure rate roughly in
# half again (61/128 -> 28/128). This combination is NOT simply "Pass 2 +
# Pass 3 stacked" -- combining low confidence with a SMALLER upscale
# (1.5x/2.0x) was tested first and made results WORSE (fewer recoveries)
# on several variants, so 2.5x specifically (not a smaller or larger
# round number) is the evidence-backed choice for the combined pass.
# Even larger scales (3.0x-3.5x) were tried and recovered a few more cases
# still (down to 16/128), but each further step is smaller, more likely to
# be overfit to this one real photo (no second/third real profile photo
# was available to cross-validate against), and adds more worst-case
# latency for an already-rare fallback path -- so this is the deliberate
# stopping point, not the ceiling of what's technically possible. The
# residual failure rate at THIS stopping point (~22% on the wide grid) is
# reported honestly in the Phase 22 report rather than rounded up to "solved".
PROFILE_FALLBACK_COMBINED_UPSCALE_FACTOR = 2.5

# Pass 5 (Phase 30, face-crop retry): passes 2-4 all resize the WHOLE
# frame -- none of them change the face's SIZE RELATIVE TO THE FRAME, so
# none of them help when detection fails specifically because the face
# occupies a small fraction of a large, busy image (lots of background/
# body). Confirmed as a real, distinct failure mode on a real user-reported
# photo (a clean, unobstructed, near-90-degree profile shot MediaPipe's
# primary AND low-confidence extractors both failed on at full resolution
# AND at every whole-image upscale factor already tried): an independent
# classical detector (OpenCV's bundled Haar cascade, already a transitive
# dependency via opencv-python, no new package) found the face's rough
# location on the very same full frame without difficulty, and once that
# region was cropped out (with margin) and fed to MediaPipe alone, primary
# detection succeeded immediately. Pass 5 mirrors this: run BOTH the
# frontal and profile Haar cascades (a profile shot's silhouette matches
# the profile cascade far better than the frontal one), take the largest
# hit, crop with a generous margin, and retry MediaPipe on that crop only.
# Deliberately the LAST pass (only tried once passes 1-4 all failed) since
# Haar cascades have their own false-positive risk on non-face content --
# using it only as a last resort, on an already-quality-gated photo, keeps
# that risk from ever affecting a photo the existing passes would have
# handled anyway.
PROFILE_FALLBACK_CROP_MARGIN_RATIO = 0.6  # fraction of the detected face box added as margin on each side


@dataclass(frozen=True)
class PhotoRejection:
    stage: RejectionStage
    reasons: list[str]
    quality: Optional[QualityReport] = None
    # Phase 30 fix: the numeric yaw that actually triggered an
    # "angle_mismatch" rejection used to be computed (see analyze_face_photo's
    # yaw_degrees local) and embedded ONLY as text inside `reasons` (e.g.
    # "...(yaw=61.1°)") -- nowhere structured, so every log/metric that
    # reads a REJECTED photo's yaw (see telegram_bot/handlers.py's
    # event=profile_rejected line) saw yaw=None regardless of what the
    # real number was. None for every OTHER rejection stage ("quality",
    # "face_detection", "excessive_tilt") -- yaw was never computed or
    # meaningful for those (face_detection means no pose_matrix existed at
    # all; quality/excessive_tilt reject before/without needing it).
    yaw_degrees: Optional[float] = None


@dataclass(frozen=True)
class FacePhotoAnalysis:
    view: View
    metrics: list[MetricResult]
    front_measurement_coverage: Optional[float]
    profile_measurement_coverage: Optional[float]
    roll_degrees: float  # only applied as a correction (and only trustworthy) for view in ("front", "three_quarter") -- see analyze_face_photo
    yaw_degrees: Optional[float]
    detected_angle_bucket: Optional[str]
    has_facial_hair: bool
    soft_flags: list[str]
    quality: QualityReport
    quality_margin: float  # 0.0 (barely passed the gate) .. 1.0 (comfortably clear) -- see quality.quality_margin
    profile_tilt_degrees: Optional[float]  # DETECTOR only, never applied as a correction -- see alignment.estimate_profile_tilt_degrees
    reference_points: FaceReferencePoints
    analysis_engine_version: str = ANALYSIS_ENGINE_VERSION
    scoring_model_version: str = SCORING_MODEL_VERSION
    reference_dataset_version: str = REFERENCE_DATASET_VERSION
    # Phase 22: which detection attempt produced this result -- "primary"
    # (unchanged existing behavior, the only value ever seen for "front"),
    # "profile_fallback_low_confidence", "profile_fallback_upscale",
    # "profile_fallback_combined", or (Phase 30) "profile_fallback_face_crop"
    # (see PROFILE_FALLBACK_UPSCALE_FACTOR / PROFILE_FALLBACK_COMBINED_
    # UPSCALE_FACTOR / PROFILE_FALLBACK_CROP_MARGIN_RATIO above).
    # Diagnostic-only: nothing downstream (scoring, presentation, schema)
    # reads this field -- it exists so a caller/test can tell WHICH pass a
    # profile photo needed without re-deriving it, not to change any decision.
    detection_pass: str = "primary"


@dataclass(frozen=True)
class FacePhotoResult:
    status: Literal["ok", "rejected"]
    analysis: Optional[FacePhotoAnalysis] = None
    rejection: Optional[PhotoRejection] = None


def _bucket_for_pose(pose_matrix: Optional[np.ndarray], config: EngineConfig) -> tuple[Optional[float], Optional[str]]:
    if pose_matrix is None:
        return None, None
    yaw_degrees, _pitch, _roll = euler_angles_from_pose_matrix(pose_matrix)
    bucket = classify_angle_bucket(
        yaw_degrees, front_max=config.framing.front_yaw_max_degrees, three_quarter_max=config.framing.three_quarter_yaw_max_degrees,
    )
    return yaw_degrees, bucket


# Loaded once at import time, not per-call -- cv2.CascadeClassifier's own
# constructor reads and parses an XML file from disk, which is wasted work
# to repeat on every rejected photo. Both cascades ship inside opencv-python
# itself (cv2.data.haarcascades), so this adds no new file/network
# dependency beyond what requirements.txt already pins.
_HAAR_FRONTAL = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_HAAR_PROFILE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")


def _largest_face_box(image_bgr: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Phase 30 Pass 5: rough face localization via OpenCV's classical Haar
    cascades -- used ONLY to find a crop region for MediaPipe to retry on,
    never as a measurement source itself (no landmarks, no angle, no
    metric ever reads a Haar box directly). Tries both the frontal and
    profile cascades (a profile shot's silhouette matches the profile
    cascade specifically -- see PROFILE_FALLBACK_CROP_MARGIN_RATIO's
    docstring) and returns the single largest detected box across both,
    on the theory that the real face is very likely also the most
    prominent thing either cascade found. Returns None if neither cascade
    finds anything -- a real, expected outcome, not an error."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    boxes = []
    for cascade in (_HAAR_FRONTAL, _HAAR_PROFILE):
        detected = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
        boxes.extend(tuple(box) for box in detected)
    if not boxes:
        return None
    return max(boxes, key=lambda box: box[2] * box[3])  # widest*tallest


def _crop_with_margin(
    image_bgr: np.ndarray, box: tuple[int, int, int, int], margin_ratio: float
) -> tuple[np.ndarray, int, int]:
    """Crops `box` (x, y, w, h) out of `image_bgr` with `margin_ratio` extra
    space added on every side (clamped to the image bounds), returning the
    crop plus the (x0, y0) offset needed to map crop-local coordinates back
    onto the original image."""
    x, y, w, h = box
    margin_x, margin_y = int(w * margin_ratio), int(h * margin_ratio)
    x0 = max(0, x - margin_x)
    y0 = max(0, y - margin_y)
    x1 = min(image_bgr.shape[1], x + w + margin_x)
    y1 = min(image_bgr.shape[0], y + h + margin_y)
    return image_bgr[y0:y1, x0:x1], x0, y0


def analyze_face_photo(
    image_bgr: np.ndarray,
    expected_view: View,
    extractor: FaceLandmarkExtractor,
    *,
    config: EngineConfig = DEFAULT_CONFIG,
    profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
) -> FacePhotoResult:
    """expected_view: 'front' or 'profile' (three_quarter accepted for framing
    checks but no metric in REGISTRY currently targets it).

    `profile_fallback_extractor` (Phase 22, optional): a SECOND
    FaceLandmarkExtractor built with a lower detection/presence confidence
    (see PROFILE_FALLBACK_UPSCALE_FACTOR's docstring above for why). Used
    ONLY when expected_view == "profile" AND the primary extractor's first
    attempt fails or lands outside the "profile" yaw bucket -- "front" never
    touches this parameter or the fallback code path at all, so omitting it
    (None, the default) reproduces the exact pre-Phase-22 behavior for both
    views except that profile still gets the upscale retry below (which
    needs no second extractor instance)."""
    quality = check_photo_quality(
        image_bgr,
        min_width=config.quality.min_width,
        min_height=config.quality.min_height,
        blur_threshold=config.quality.blur_threshold,
        min_brightness=config.quality.min_brightness,
        max_brightness=config.quality.max_brightness,
        max_overexposed_pct=config.quality.max_overexposed_pct,
        max_underexposed_pct=config.quality.max_underexposed_pct,
    )
    if not quality.passed:
        return FacePhotoResult(status="rejected", rejection=PhotoRejection(stage="quality", reasons=quality.reasons, quality=quality))

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    detection = extractor.extract(image_rgb)
    detection_pass = "primary"
    yaw_degrees, detected_bucket = _bucket_for_pose(detection.pose_matrix if detection is not None else None, config)
    # Phase 30: crop-reprojection state, set only when Pass 5 (below) runs
    # and succeeds -- default is the identity mapping (no crop, whole
    # original image), reproducing the pre-Phase-30 reprojection exactly
    # for every other pass/view.
    crop_offset_x, crop_offset_y, crop_w, crop_h = 0, 0, image_bgr.shape[1], image_bgr.shape[0]

    # Phase 22 sec.5-7: profile-only multi-pass fallback. Guarded on
    # expected_view == "profile" so "front" NEVER enters this block --
    # front's detection result/behavior above this point is therefore
    # byte-for-byte identical to before this phase.
    if expected_view == "profile" and (detection is None or detected_bucket != "profile"):
        if profile_fallback_extractor is not None:
            candidate = profile_fallback_extractor.extract(image_rgb)
            candidate_yaw, candidate_bucket = _bucket_for_pose(candidate.pose_matrix if candidate is not None else None, config)
            if candidate is not None and candidate_bucket == "profile":
                detection, yaw_degrees, detected_bucket = candidate, candidate_yaw, candidate_bucket
                detection_pass = "profile_fallback_low_confidence"

        if detection is None or detected_bucket != "profile":
            scale = PROFILE_FALLBACK_UPSCALE_FACTOR
            upscaled_bgr = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            upscaled_rgb = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2RGB)
            candidate = extractor.extract(upscaled_rgb)
            candidate_yaw, candidate_bucket = _bucket_for_pose(candidate.pose_matrix if candidate is not None else None, config)
            if candidate is not None and candidate_bucket == "profile":
                detection, yaw_degrees, detected_bucket = candidate, candidate_yaw, candidate_bucket
                detection_pass = "profile_fallback_upscale"

        # Pass 4: upscale AND low confidence TOGETHER -- see
        # PROFILE_FALLBACK_COMBINED_UPSCALE_FACTOR's docstring above for why
        # this is a distinct, separately-justified pass (not implied by
        # passes 2/3 alone -- a SMALLER combined upscale was tested and
        # found to make things worse, not better).
        if profile_fallback_extractor is not None and (detection is None or detected_bucket != "profile"):
            scale = PROFILE_FALLBACK_COMBINED_UPSCALE_FACTOR
            upscaled_bgr = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            upscaled_rgb = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2RGB)
            candidate = profile_fallback_extractor.extract(upscaled_rgb)
            candidate_yaw, candidate_bucket = _bucket_for_pose(candidate.pose_matrix if candidate is not None else None, config)
            if candidate is not None and candidate_bucket == "profile":
                detection, yaw_degrees, detected_bucket = candidate, candidate_yaw, candidate_bucket
                detection_pass = "profile_fallback_combined"

        # Pass 5 (Phase 30): face-crop retry -- see PROFILE_FALLBACK_CROP_
        # MARGIN_RATIO's docstring above for the failure mode this targets
        # (face occupies a small fraction of a large frame; passes 2-4 all
        # resize the WHOLE frame and never change that fraction). Tried
        # last, only after passes 1-4 have all failed. Tries BOTH extractors
        # on the same crop (primary, then low-confidence if available) --
        # a real measurement on the photo this pass was built for found no
        # single margin/extractor combination was reliably sufficient alone
        # (e.g. the primary extractor recovered detection at some margins
        # but not others, while the low-confidence extractor recovered a
        # different, only partially-overlapping set), the same "two knobs
        # together needed" pattern passes 2-4 already establish.
        if detection is None or detected_bucket != "profile":
            face_box = _largest_face_box(image_bgr)
            if face_box is not None:
                cropped_bgr, x0, y0 = _crop_with_margin(image_bgr, face_box, PROFILE_FALLBACK_CROP_MARGIN_RATIO)
                cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
                crop_extractors = [extractor]
                if profile_fallback_extractor is not None:
                    crop_extractors.append(profile_fallback_extractor)
                for crop_extractor in crop_extractors:
                    candidate = crop_extractor.extract(cropped_rgb)
                    candidate_yaw, candidate_bucket = _bucket_for_pose(candidate.pose_matrix if candidate is not None else None, config)
                    if candidate is not None and candidate_bucket == "profile":
                        detection, yaw_degrees, detected_bucket = candidate, candidate_yaw, candidate_bucket
                        detection_pass = "profile_fallback_face_crop"
                        crop_offset_x, crop_offset_y = x0, y0
                        crop_h, crop_w = cropped_bgr.shape[0], cropped_bgr.shape[1]
                        break

    if detection is None:
        # Phase 3.75 finding: passing the quality gate (blur/brightness/
        # exposure checks) does NOT guarantee MediaPipe will detect a face --
        # profile poses in particular were found to be far more fragile to
        # contrast/JPEG-compression/noise/saturation changes than front
        # poses, even at quality levels that pass every existing check (see
        # scripts/lighting_diagnostic.py). The message says so honestly
        # instead of implying the photo is simply unusable.
        reason = t("лицо не найдено на фото", "no face found in the photo")
        if expected_view == "profile":
            reason += t(
                " (профильные фото чувствительнее к сжатию/шуму/контрасту, чем анфас — "
                "попробуйте менее сжатое изображение при ровном освещении)",
                " (profile photos are more sensitive to compression, noise and contrast than front photos — "
                "try a less compressed image in even lighting)",
            )
        return FacePhotoResult(
            status="rejected",
            rejection=PhotoRejection(stage="face_detection", reasons=[reason], quality=quality),
        )

    # Phase 22: a detection made on an upscaled copy (profile_fallback_upscale
    # or profile_fallback_combined) carries NORMALIZED [0,1] landmarks,
    # which are resolution-independent -- projecting them onto the ORIGINAL
    # image's pixel size (instead of calling detection.pixel_coords(),
    # which would use the upscaled copy's own width/height) keeps every
    # downstream consumer of `image_bgr` + `landmarks_px` (facial-hair
    # sampling, reference points, metric evaluation) in the same, original-
    # resolution coordinate space they have always assumed. For "primary"
    # and "profile_fallback_low_confidence" this produces numerically
    # identical output to detection.pixel_coords(), since those passes
    # never resize the image.
    #
    # Phase 30: a detection made on a Pass-5 face-crop needs an EXTRA step
    # a plain upscale doesn't -- the crop moved the coordinate origin too
    # (crop_offset_x/y), not just the scale, so the normalized landmark
    # must first be projected onto the CROP's own pixel size, then shifted
    # by the crop's offset within the original image. When Pass 5 never
    # ran (crop_offset_x/y == 0 and crop_w/h == the original image's own
    # size, set above), this reduces to exactly the pre-Phase-30 formula.
    landmarks_px = detection.landmarks.copy()
    landmarks_px[:, 0] = landmarks_px[:, 0] * crop_w + crop_offset_x
    landmarks_px[:, 1] = landmarks_px[:, 1] * crop_h + crop_offset_y

    if detected_bucket is not None and expected_view in ("front", "profile") and detected_bucket != expected_view:
        return FacePhotoResult(
            status="rejected",
            rejection=PhotoRejection(
                stage="angle_mismatch",
                reasons=[
                    t(
                        f"ожидался ракурс '{expected_view}', обнаружен '{detected_bucket}' (yaw={yaw_degrees:.1f}°)",
                        f"expected a '{expected_view}' view, detected '{detected_bucket}' (yaw={yaw_degrees:.1f}°)",
                    )
                ],
                quality=quality,
                yaw_degrees=yaw_degrees,
            ),
        )

    oval = landmarks_px[FACE_OVAL_INDICES, :2]
    face_height_ratio = float((oval[:, 1].max() - oval[:, 1].min()) / image_bgr.shape[0])
    soft_flags: list[str] = []
    if not (config.framing.min_face_height_ratio <= face_height_ratio <= config.framing.max_face_height_ratio):
        soft_flags.append(t(
            f"нетипичный кадр: лицо занимает {face_height_ratio:.0%} высоты фото "
            f"(ожидается примерно {config.framing.min_face_height_ratio:.0%}-{config.framing.max_face_height_ratio:.0%})",
            f"unusual framing: the face takes up {face_height_ratio:.0%} of the photo height "
            f"(expected roughly {config.framing.min_face_height_ratio:.0%}-{config.framing.max_face_height_ratio:.0%})",
        ))

    roll_degrees = estimate_roll_degrees(landmarks_px)
    # Eye-center-line roll estimation/correction is only reliable when BOTH
    # eyes are genuinely visible (front / three_quarter). CONFIRMED on a real
    # profile test photo during Phase 2 testing: with only one eye visible,
    # MediaPipe's estimate for the occluded far eye is model-prior-driven
    # rather than evidence-driven, giving a ~65px baseline (vs. several
    # hundred px on a front photo) that is dominated by landmark noise --
    # "correcting" a profile photo by the resulting ~30 deg roll estimate
    # measurably WORSENED known-good angles (nasolabial 103.9->41.0 deg,
    # facial convexity 153.7->179.4 deg, i.e. collapsed to a near-degenerate
    # straight line). Applying alignment only to front/three_quarter avoids
    # this until a profile-appropriate roll reference is designed.
    if expected_view in ("front", "three_quarter"):
        aligned_landmarks = align_roll(landmarks_px).landmarks_px
    else:
        aligned_landmarks = landmarks_px

    # PROFILE-only: a DETECTOR (not a corrector, see alignment.
    # estimate_profile_tilt_degrees for the full Phase 3.75 rationale --
    # no landmark evidence lets us tell genuine camera/head roll apart from
    # this individual's natural facial-oval asymmetry in a single 2D
    # profile photo). Used only to reject grossly implausible photos or
    # downgrade confidence -- landmarks are never rotated by this value.
    profile_tilt_degrees: Optional[float] = None
    if expected_view == "profile":
        profile_tilt_degrees = estimate_profile_tilt_degrees(landmarks_px)
        if abs(profile_tilt_degrees) > config.framing.profile_tilt_reject_degrees:
            return FacePhotoResult(
                status="rejected",
                rejection=PhotoRejection(
                    stage="excessive_tilt",
                    reasons=[
                        t(
                            f"силуэт профиля выглядит наклонённым слишком сильно (~{profile_tilt_degrees:.1f}°); "
                            f"надёжная коррекция roll для профиля недоступна (см. Phase 3.75) -- переснимите с более "
                            f"вертикальным положением головы",
                            f"the profile silhouette looks tilted too much (~{profile_tilt_degrees:.1f}°); "
                            f"reliable roll correction isn't available for profile photos -- please retake it with "
                            f"your head more upright",
                        )
                    ],
                    quality=quality,
                ),
            )

    has_facial_hair, _beard_ratio = facial_hair_likely(image_bgr, aligned_landmarks)

    # roll_degrees is only a trustworthy confidence signal where it was
    # actually used to correct the landmarks (see comment above) -- on
    # profile photos it is noise, not a real head-tilt measurement, so it
    # must not drive a "high roll -> low confidence" downgrade there.
    roll_for_confidence = roll_degrees if expected_view in ("front", "three_quarter") else 0.0

    margin = compute_quality_margin(
        quality,
        blur_threshold=config.quality.blur_threshold,
        min_brightness=config.quality.min_brightness,
        max_brightness=config.quality.max_brightness,
        max_overexposed_pct=config.quality.max_overexposed_pct,
        max_underexposed_pct=config.quality.max_underexposed_pct,
    )

    if profile_tilt_degrees is not None and abs(profile_tilt_degrees) > config.framing.profile_tilt_confidence_degrees:
        soft_flags.append(t(
            f"силуэт профиля выглядит наклонённым (~{profile_tilt_degrees:.1f}°); коррекция не применяется, "
            f"затронутые метрики получат сниженную уверенность",
            f"the profile silhouette looks tilted (~{profile_tilt_degrees:.1f}°); no correction is applied, "
            f"the affected metrics get reduced confidence",
        ))

    points = resolve_reference_points(aligned_landmarks, view=expected_view)
    metrics = evaluate_registry(
        points,
        aligned_landmarks,
        expected_view,
        image_bgr=image_bgr,
        has_facial_hair=has_facial_hair,
        roll_degrees=roll_for_confidence,
        yaw_degrees=yaw_degrees,
        quality_margin=margin,
        profile_tilt_degrees=profile_tilt_degrees,
        profile_tilt_confidence_threshold=config.framing.profile_tilt_confidence_degrees,
    )

    coverage = measurement_coverage(metrics)
    front_coverage = coverage if expected_view == "front" else None
    profile_coverage = coverage if expected_view == "profile" else None

    analysis = FacePhotoAnalysis(
        view=expected_view,
        metrics=metrics,
        front_measurement_coverage=front_coverage,
        profile_measurement_coverage=profile_coverage,
        roll_degrees=roll_degrees,
        yaw_degrees=yaw_degrees,
        detected_angle_bucket=detected_bucket,
        has_facial_hair=has_facial_hair,
        soft_flags=soft_flags,
        quality=quality,
        quality_margin=margin,
        profile_tilt_degrees=profile_tilt_degrees,
        reference_points=points,
        detection_pass=detection_pass,
    )
    return FacePhotoResult(status="ok", analysis=analysis)
