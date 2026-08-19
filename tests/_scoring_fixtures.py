"""Shared synthetic MetricResult builders for Phase 4 scoring-engine tests.

Not a test module itself (underscore-prefixed). Deliberately synthetic, not
tied to any one real photo -- the whole point of these fixtures is to test
the AGGREGATION math independent of measurement-layer specifics (explicit
product instruction: "Сделай synthetic fixtures... Scoring Engine должен
быть независим от одного fixture").
"""
from __future__ import annotations

from cv_pipeline.metric_registry import REGISTRY
from cv_pipeline.metric_types import Confidence, MetricResult, MetricStatus

_DEFINITIONS_BY_ID = {d.metric_id: d for d in REGISTRY}


def make_result(
    metric_id: str,
    score: float | None,
    *,
    confidence: Confidence = Confidence.HIGH,
    status: MetricStatus = MetricStatus.OK,
    raw_value: float | None = 1.0,
) -> MetricResult:
    definition = _DEFINITIONS_BY_ID[metric_id]
    return MetricResult(
        metric_id=metric_id, label_ru=definition.label_ru, raw_value=raw_value, unit=definition.unit,
        score_0_100=score, reference=definition.reference, evidence_tier=definition.evidence_tier,
        include_in_score=definition.include_in_score, confidence=confidence, status=status,
    )


def not_applicable(metric_id: str) -> MetricResult:
    return make_result(metric_id, None, confidence=Confidence.LOW, status=MetricStatus.NOT_APPLICABLE, raw_value=None)


def unavailable(metric_id: str) -> MetricResult:
    return make_result(metric_id, None, confidence=Confidence.LOW, status=MetricStatus.LANDMARK_UNAVAILABLE, raw_value=None)


CORE_METRIC_IDS: tuple[str, ...] = tuple(d.metric_id for d in REGISTRY if d.include_in_score)


def all_core_at(score: float, confidence: Confidence = Confidence.HIGH) -> list[MetricResult]:
    """One MetricResult per CORE metric, uniformly at `score`/`confidence` --
    the 'perfectly consistent' fixture used for basic monotonicity checks."""
    return [make_result(metric_id, score, confidence=confidence) for metric_id in CORE_METRIC_IDS]


def low_profile() -> list[MetricResult]:
    return all_core_at(15.0, confidence=Confidence.HIGH)


def average_profile() -> list[MetricResult]:
    return all_core_at(55.0, confidence=Confidence.HIGH)


def high_profile() -> list[MetricResult]:
    return all_core_at(88.0, confidence=Confidence.HIGH)


def extreme_low_profile() -> list[MetricResult]:
    return all_core_at(0.0, confidence=Confidence.HIGH)


def extreme_high_profile() -> list[MetricResult]:
    return all_core_at(100.0, confidence=Confidence.HIGH)


def all_low_confidence(score: float = 55.0) -> list[MetricResult]:
    return all_core_at(score, confidence=Confidence.LOW)


def mixed_confidence(score: float = 55.0) -> list[MetricResult]:
    """Alternates HIGH/MEDIUM/LOW across the 7 CORE metrics, deterministically."""
    levels = [Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW]
    return [
        make_result(metric_id, score, confidence=levels[i % 3])
        for i, metric_id in enumerate(CORE_METRIC_IDS)
    ]


def only_front_view() -> list[MetricResult]:
    """front-only metrics OK, profile-only metrics NOT_APPLICABLE -- matches
    what cv_pipeline.pipeline.analyze_face_photo actually produces when only
    a front photo has been analyzed."""
    front_only = {"facial_symmetry", "canthal_tilt", "skin_homogeneity"}
    results = []
    for metric_id in CORE_METRIC_IDS:
        if metric_id in front_only:
            results.append(make_result(metric_id, 70.0))
        else:
            results.append(not_applicable(metric_id))
    return results


def only_profile_view() -> list[MetricResult]:
    front_only = {"facial_symmetry", "canthal_tilt", "skin_homogeneity"}
    results = []
    for metric_id in CORE_METRIC_IDS:
        if metric_id in front_only:
            results.append(not_applicable(metric_id))
        else:
            results.append(make_result(metric_id, 70.0))
    return results


def all_unavailable() -> list[MetricResult]:
    return [unavailable(metric_id) for metric_id in CORE_METRIC_IDS]
