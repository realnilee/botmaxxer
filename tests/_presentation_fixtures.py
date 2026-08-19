"""Shared synthetic AnalysisResult builders for Phase 5B HTML/renderer tests.
Not a test module itself (underscore-prefixed)."""
from __future__ import annotations

from cv_pipeline.presentation_types import AnalysisResult, MetricPresentation


def make_metric(
    metric_id: str = "canthal_tilt",
    *,
    display_name: str = "Кантальный тилт",
    raw_value: float | None = 7.4,
    normalized_score: float | None = 81.0,
    status: str = "ok",
    confidence: str | None = "high",
    evidence_tier: str = "moderate",
    category: str | None = "harmony",
    scored: bool = True,
    experimental: bool = False,
    modifiability: str = "non_modifiable",
    interpretation: str = "Пояснение метрики.",
    confidence_note: str = "",
    visualization_type: str = "angle",
    annotation_id: str | None = "annotation:canthal_tilt",
    reference_source: str = "Ing et al. 2007",
) -> MetricPresentation:
    return MetricPresentation(
        metric_id=metric_id, display_name=display_name, raw_value=raw_value, unit="degrees",
        normalized_score=normalized_score, status=status, confidence=confidence, evidence_tier=evidence_tier,
        category=category, scored=scored, experimental=experimental, modifiability=modifiability,
        interpretation=interpretation, confidence_note=confidence_note, visualization_type=visualization_type,
        annotation_id=annotation_id, reference_source=reference_source,
    )


def empty_result(**overrides) -> AnalysisResult:
    base = dict(
        analysis_engine_version="t", scoring_model_version="t", front_photo=None, profile_photo=None,
        metrics=(), psl=None, potential=None, findings=(), limitations=("disclaimer",), warnings=(),
    )
    base.update(overrides)
    return AnalysisResult(**base)
