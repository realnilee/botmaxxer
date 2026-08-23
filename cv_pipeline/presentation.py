"""Phase 5A presentation builders: transform already-computed objects
(MetricResult, FacePhotoAnalysis, PSLResult, PotentialScore, Finding) into
the display-ready cv_pipeline.presentation_types model. PURE TRANSFORMATION
ONLY -- nothing here calls scoring_engine's internals directly except the
three top-level compute_* entry points (compute_psl_result,
compute_potential_score), and nothing here alters a score, confidence, or
status value it receives. See the Phase 5A audit for the full list of things
this layer must never do.
"""
from __future__ import annotations

import base64
from typing import Optional

import numpy as np

from cv_pipeline.annotation import Annotation, build_annotations
from cv_pipeline.config import DEFAULT_CONFIG, EngineConfig, PSL_DISCLAIMER_RU
from cv_pipeline.interpretation import build_findings
from cv_pipeline.metric_registry import REGISTRY
from cv_pipeline.metric_types import Confidence, MetricDefinition, MetricResult, Sex
from cv_pipeline.pipeline import FacePhotoResult
from cv_pipeline.presentation_types import AnalysisResult, EmbeddedImage, MetricPresentation, PhotoMetadata
from cv_pipeline.scoring_engine import compute_potential_score, compute_psl_result, merge_metric_results

_VISUALIZATION_TYPE_BY_METRIC: dict[str, str] = {
    "facial_symmetry": "axis",
    "skin_homogeneity": "region",
    "canthal_tilt": "angle",
    "gonial_angle": "angle",
    "nasolabial_angle": "angle",
    "facial_convexity_angle": "angle",
    "mentolabial_angle": "angle",
    "e_line_upper_lip": "offset",
    "e_line_lower_lip": "offset",
    # Phase 6A: informational metrics migrated onto FaceReferencePoints --
    # see docs/06_face_engine_redesign.md sec.18. nose_mouth_width_ratio is
    # deliberately absent (stays "none") -- no matching named reference
    # point exists for it, see metric_registry.py. golden_ratio_face WAS
    # also absent for the same reason until Phase 27 added the missing
    # oval_top/oval_left/oval_right points specifically so it could get one.
    "facial_thirds": "ratio",
    "midface_ratio": "ratio",
    "fwhr": "ratio",
    "eye_spacing_ratio": "ratio",
    "jaw_to_face_width_ratio": "ratio",
    "lip_ratio": "ratio",
    "philtrum_ratio": "ratio",
    "chin_height_ratio": "ratio",
    "lower_face_ratio": "ratio",
    "golden_ratio_face": "ratio",
}


def build_metric_presentation(
    result: MetricResult, *, registry: tuple[MetricDefinition, ...] = REGISTRY
) -> MetricPresentation:
    definitions_by_id = {d.metric_id: d for d in registry}
    definition = definitions_by_id.get(result.metric_id)

    category = definition.category_path[0] if definition else None
    modifiability = definition.modifiability if definition else "non_modifiable"
    interpretation = definition.user_facing_description if definition else ""
    experimental = definition.experimental if definition else False
    reference_source = result.reference.source if result.reference else ""
    reference_low = result.reference.low if result.reference else None
    reference_high = result.reference.high if result.reference else None
    visualization_type = _VISUALIZATION_TYPE_BY_METRIC.get(result.metric_id, "none")

    return MetricPresentation(
        metric_id=result.metric_id,
        display_name=result.label_ru,
        raw_value=result.raw_value,
        unit=result.unit,
        normalized_score=result.score_0_100 if result.include_in_score else None,
        status=result.status.value,
        confidence=result.confidence.value,
        evidence_tier=result.evidence_tier,
        category=category,
        scored=result.include_in_score,
        experimental=experimental,
        modifiability=modifiability,
        interpretation=interpretation,
        confidence_note=result.notes,
        visualization_type=visualization_type,
        annotation_id=f"annotation:{result.metric_id}" if visualization_type != "none" else None,
        reference_source=reference_source,
        reference_low=reference_low,
        reference_high=reference_high,
    )


def build_photo_metadata(photo_result: Optional[FacePhotoResult], view: str) -> Optional[PhotoMetadata]:
    if photo_result is None:
        return None
    if photo_result.status == "rejected":
        return PhotoMetadata(
            view=view, rejected=True, rejection_stage=photo_result.rejection.stage,
            rejection_reasons=tuple(photo_result.rejection.reasons),
            # Phase 30 fix: yaw_degrees now comes from the rejection itself
            # (populated only for stage="angle_mismatch", see
            # PhotoRejection's own docstring) instead of being hardcoded to
            # None regardless of what was actually measured -- every other
            # field here stays None/empty because analysis never ran far
            # enough to produce them for a rejected photo.
            roll_degrees=None, yaw_degrees=photo_result.rejection.yaw_degrees, detected_angle_bucket=None, has_facial_hair=None,
            soft_flags=(), quality_margin=None, profile_tilt_degrees=None, measurement_coverage=None,
        )
    analysis = photo_result.analysis
    coverage = analysis.front_measurement_coverage if view == "front" else analysis.profile_measurement_coverage
    return PhotoMetadata(
        view=view, rejected=False, rejection_stage=None, rejection_reasons=(),
        roll_degrees=analysis.roll_degrees, yaw_degrees=analysis.yaw_degrees,
        detected_angle_bucket=analysis.detected_angle_bucket, has_facial_hair=analysis.has_facial_hair,
        soft_flags=tuple(analysis.soft_flags), quality_margin=analysis.quality_margin,
        profile_tilt_degrees=analysis.profile_tilt_degrees, measurement_coverage=coverage,
    )


def _build_limitations_and_warnings(
    front_meta: Optional[PhotoMetadata], profile_meta: Optional[PhotoMetadata], metrics: list[MetricResult],
    *, registry: tuple[MetricDefinition, ...] = REGISTRY,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    limitations: list[str] = [
        PSL_DISCLAIMER_RU,
        "Potential estimate is based only on currently supported modifiable metrics -- it is a modelled "
        "ceiling, not a guaranteed or predicted outcome.",
    ]
    warnings: list[str] = []

    # Phase 27: structural gained a 2nd core metric (golden_ratio_face,
    # alongside gonial_angle) specifically so this category no longer rests
    # on one single measurement -- this check is kept alive (not deleted) as
    # an automatic guard rather than a one-time fact, in case a future phase
    # ever demotes one of them back out of scoring; see
    # tests/test_presentation.py::test_structural_single_metric_limitation_
    # would_reappear_if_structural_lost_a_core_metric for direct coverage of
    # this now-inactive path with a reduced synthetic registry.
    structural_core_ids = {d.metric_id for d in registry if d.include_in_score and d.category_path[0] == "structural"}
    if len(structural_core_ids) <= 1:
        limitations.append(
            "Structural category currently rests on a single core metric (gonial_angle) -- its weight (45%) "
            "reflects a product decision about how much structure should matter, not the number of independent "
            "skeletal measurements behind it."
        )

    if profile_meta is not None and not profile_meta.rejected:
        warnings.append(
            "Profile roll correction is not applied (no reliable single-photo method exists for a pure profile "
            "view) -- profile-derived measurements assume an approximately upright head position."
        )

    for meta, label in ((front_meta, "front"), (profile_meta, "profile")):
        if meta is None:
            continue
        if meta.rejected:
            warnings.append(f"{label} photo was rejected at stage '{meta.rejection_stage}': {'; '.join(meta.rejection_reasons)}")
            continue
        for flag in meta.soft_flags:
            warnings.append(f"{label}: {flag}")

    return tuple(limitations), tuple(warnings)


def _encode_image_data_uri(image_bgr: np.ndarray, *, quality: int = 85) -> EmbeddedImage:
    """The ONLY place an EmbeddedImage is ever constructed from pixels --
    always JPEG, always via cv2's own encoder, so the resulting data URI's
    MIME type is guaranteed correct and the payload is guaranteed to be
    actual image bytes (never a caller-supplied string taken on faith)."""
    import cv2

    height, width = image_bgr.shape[:2]
    ok, buffer = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("_encode_image_data_uri: JPEG encoding failed")
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return EmbeddedImage(data_uri=f"data:image/jpeg;base64,{encoded}", width=width, height=height)


def build_analysis_result(
    front: Optional[FacePhotoResult],
    profile: Optional[FacePhotoResult],
    *,
    analysis_engine_version: str,
    scoring_model_version: str,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
    config: EngineConfig = DEFAULT_CONFIG,
    front_image_bgr: Optional[np.ndarray] = None,
    profile_image_bgr: Optional[np.ndarray] = None,
    sex: Optional[Sex] = None,
) -> AnalysisResult:
    """front_image_bgr/profile_image_bgr are OPTIONAL -- see
    presentation_types.EmbeddedImage. The pipeline itself does not retain
    photos after processing (privacy default from earlier phases); passing
    an image here is an explicit opt-in by the CALLER, not something this
    function goes looking for.

    `sex`: caller-supplied self-report ("male"/"female"/"unspecified"/None),
    e.g. a Telegram user answering "мужчина / женщина" before the first
    photo. This is the ONLY source of sex this function ever uses -- Phase
    27's geometric auto-classifier (front-photo landmark ratios) was removed
    per explicit product decision: an unvalidated heuristic guessing at
    something the user can just be asked directly added error and
    uncertainty for no benefit. Passed straight through to
    compute_psl_result with Confidence.HIGH (a deliberate self-report is
    strictly more trustworthy than any geometric estimate could be) --
    unspecified/None still fall back to the neutral tier vocabulary exactly
    as before (see compute_psl_result/psl_tiers_for_sex)."""
    front_metrics = front.analysis.metrics if (front is not None and front.status == "ok") else []
    profile_metrics = profile.analysis.metrics if (profile is not None and profile.status == "ok") else []
    merged = merge_metric_results(front_metrics, profile_metrics)

    front_meta = build_photo_metadata(front, "front")
    profile_meta = build_photo_metadata(profile, "profile")

    sex_confidence = Confidence.HIGH if sex is not None else None

    psl = compute_psl_result(
        merged, registry=registry, config=config,
        analysis_engine_version=analysis_engine_version, scoring_model_version=scoring_model_version,
        sex=sex, sex_confidence=sex_confidence,
    ) if merged else None
    potential = compute_potential_score(merged, registry=registry, config=config) if merged else None
    findings = tuple(build_findings(merged, registry=registry)) if merged else ()

    metric_presentations = tuple(build_metric_presentation(r, registry=registry) for r in merged)

    limitations, warnings = _build_limitations_and_warnings(front_meta, profile_meta, merged, registry=registry)

    annotations: list[Annotation] = []
    if front is not None and front.status == "ok":
        annotations.extend(build_annotations(front.analysis.metrics, front.analysis.reference_points, registry=registry))
    if profile is not None and profile.status == "ok":
        annotations.extend(build_annotations(profile.analysis.metrics, profile.analysis.reference_points, registry=registry))

    front_image = _encode_image_data_uri(front_image_bgr) if front_image_bgr is not None else None
    profile_image = _encode_image_data_uri(profile_image_bgr) if profile_image_bgr is not None else None

    return AnalysisResult(
        analysis_engine_version=analysis_engine_version, scoring_model_version=scoring_model_version,
        front_photo=front_meta, profile_photo=profile_meta, metrics=metric_presentations,
        psl=psl, potential=potential, findings=findings, limitations=limitations, warnings=warnings,
        annotations=tuple(annotations), front_image=front_image, profile_image=profile_image,
    )
