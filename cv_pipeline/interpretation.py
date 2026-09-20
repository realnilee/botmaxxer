"""Phase 4 interpretation layer: MetricResult (+ CategoryScore, for context)
-> structured Finding objects. Deliberately NOT prose -- title_key/
description_key are lookup keys for a future localized text-template layer
(explicit product instruction: "не нужно пока делать красивый русский prose
engine"). This module only classifies and ranks; it does not render text.

Scope: only CORE (scored) metrics generate findings. Informational/
experimental metrics are measurement curiosities, not aesthetic judgments --
generating a "strength"/"weakness" Finding for a folklore ratio would imply
an evidence-backed judgment that does not exist, which is exactly what this
whole project has been trying to stop doing.
"""
from __future__ import annotations

from cv_pipeline.lang import t
from cv_pipeline.metric_registry import REGISTRY
from cv_pipeline.metric_types import Confidence, MetricDefinition, MetricResult, MetricStatus
from cv_pipeline.scoring_types import Finding, FindingSeverity, FindingType

# Score thresholds for strength/weakness classification -- symmetric around
# the midpoint of the 0-100 scoring bands (which are themselves already
# evidence-anchored per-metric, see metric_registry.py). These thresholds
# are a presentation-layer heuristic on TOP of that, not a new scientific
# claim: "score >= 70" means "this metric's own band_score/linear_score
# function judged the measurement favorably," nothing more.
_STRENGTH_THRESHOLD = 70.0
_WEAKNESS_THRESHOLD = 40.0

_CONFIDENCE_NOTE_RU = {
    Confidence.HIGH: t("высокая уверенность измерения", "high measurement confidence"),
    Confidence.MEDIUM: t("средняя уверенность измерения", "medium measurement confidence"),
    Confidence.LOW: t("низкая уверенность измерения", "low measurement confidence"),
}

_STATUS_CONFIDENCE_OVERRIDE_RU = {
    MetricStatus.OCCLUDED: t(
        "низкая уверенность: часть лица перекрыта (борода/волосы)",
        "low confidence: part of the face is covered (beard/hair)",
    ),
    MetricStatus.LOW_CONFIDENCE: t(
        "низкая уверенность из-за качества фото или ракурса",
        "low confidence due to photo quality or angle",
    ),
}


def _severity_for_distance(score_0_100: float, threshold: float) -> FindingSeverity:
    distance = abs(score_0_100 - threshold)
    if distance >= 30:
        return "high"
    if distance >= 15:
        return "medium"
    return "low"


def _confidence_note(result: MetricResult) -> str:
    override = _STATUS_CONFIDENCE_OVERRIDE_RU.get(result.status)
    if override:
        return override
    return _CONFIDENCE_NOTE_RU[result.confidence]


def build_findings(
    metric_results: list[MetricResult],
    *,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
) -> list[Finding]:
    """One Finding per CORE metric that produced a usable score -- strength
    if its own score is comfortably high, weakness if comfortably low,
    neutral otherwise. Metrics with no usable score (NOT_APPLICABLE /
    LANDMARK_UNAVAILABLE / no result at all) produce NO finding -- an
    absent measurement is not itself a finding, see Phase 4 report sec. H.
    """
    definitions_by_id = {d.metric_id: d for d in registry}
    findings: list[Finding] = []

    for result in metric_results:
        definition = definitions_by_id.get(result.metric_id)
        if definition is None or not definition.include_in_score:
            continue
        if result.status in (MetricStatus.NOT_APPLICABLE, MetricStatus.LANDMARK_UNAVAILABLE, MetricStatus.PHOTO_INVALID):
            continue
        if result.score_0_100 is None:
            continue

        score = result.score_0_100
        if score >= _STRENGTH_THRESHOLD:
            finding_type: FindingType = "strength"
            severity = _severity_for_distance(score, _STRENGTH_THRESHOLD)
            title_key = f"{result.metric_id}_strength"
            description_key = f"{result.metric_id}_strength_desc"
        elif score <= _WEAKNESS_THRESHOLD:
            finding_type = "weakness"
            severity = _severity_for_distance(score, _WEAKNESS_THRESHOLD)
            title_key = f"{result.metric_id}_weakness"
            description_key = f"{result.metric_id}_weakness_desc"
        else:
            finding_type = "neutral"
            severity = "low"
            title_key = f"{result.metric_id}_neutral"
            description_key = f"{result.metric_id}_neutral_desc"

        findings.append(
            Finding(
                metric_id=result.metric_id, type=finding_type, severity=severity,
                title_key=title_key, description_key=description_key,
                confidence_note=_confidence_note(result),
            )
        )

    # Strongest signals first: high-severity strengths/weaknesses surface
    # before neutral findings, ties broken by metric_id for determinism.
    severity_rank = {"high": 0, "medium": 1, "low": 2}
    type_rank = {"strength": 0, "weakness": 0, "neutral": 1}
    findings.sort(key=lambda f: (type_rank[f.type], severity_rank[f.severity], f.metric_id))
    return findings
