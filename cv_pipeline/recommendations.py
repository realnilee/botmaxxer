"""Phase 14: Recommendation Engine -- a presentation/domain layer over an
ALREADY-COMPUTED AnalysisResult. Computes nothing that isn't already sitting
on it: no analyze_face(), no MediaPipe, no image reads, no metric
recalculation, no new scoring formula, no SQLite, no Telegram, no PDF
renderer knowledge. See docs/06_face_engine_redesign.md sec.26.

Deliberately reuses cv_pipeline.interpretation's EXISTING Finding
classification (Phase 4) rather than inventing a second, parallel
strength/weakness threshold system: `build_findings` already produces one
Finding per CORE (scored) metric that resolved to a usable value,
classified strength/weakness/neutral against ITS OWN established 70/40
score_0_100 thresholds, already excluding NOT_APPLICABLE/
LANDMARK_UNAVAILABLE/PHOTO_INVALID metrics and informational/experimental
ones (via MetricDefinition.include_in_score) -- see interpretation.py's own
module docstring: "generating a strength/weakness Finding for a folklore
ratio would imply an evidence-backed judgment that does not exist." This
module does not re-derive that judgment from raw scores; it only RANKS the
existing findings (evidence-tier/confidence-aware, see _is_low_confidence)
and RENDERS them into short, neutral Russian text -- exactly the piece
Finding's own docstring left undone ("title_key/description_key are lookup
keys for a future localized text-template layer").

`findings` is part of AnalysisResult and round-trips through
cv_pipeline.analysis_schema like every other field, so a HISTORICAL
AnalysisResult (loaded from SQLite, Phase 12) carries the SAME findings it
had when first analyzed -- generate_recommendations() never needs to call
analyze_face()/re-run the pipeline to produce recommendations for an old
analysis, see tests/test_recommendations_service.py's fail-if-called test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cv_pipeline.lang import t
from cv_pipeline.presentation_types import AnalysisResult, MetricPresentation
from cv_pipeline.scoring_types import Finding

MAX_ITEMS_PER_LIST = 3

KIND_PRIORITY = "priority"
KIND_STRENGTH = "strength"

# Phase 13 sec.19-style neutral vocabulary only -- "zone of attention" /
# "room for improvement" / "strength", never "defect"/"norm"/"needs
# treatment". Keyed by Finding.severity ("high"/"medium"/"low"), itself
# already computed by interpretation.py from normalized_score distance to
# its strength/weakness threshold -- not re-derived here.
_PRIORITY_SEVERITY_TEXT_RU = {
    "high": t(
        "Зона повышенного внимания — показатель заметно ниже остальных.",
        "Area of increased attention — this score is noticeably lower than the others.",
    ),
    "medium": t("Есть пространство для улучшения этого показателя.", "There is room to improve this metric."),
    "low": t(
        "Показатель немного ниже остальных — есть пространство для роста.",
        "This score is slightly lower than the others — there is room to grow.",
    ),
}
_STRENGTH_SEVERITY_TEXT_RU = {
    "high": t(
        "Одна из сильных сторон — показатель заметно выше остальных.",
        "One of your strengths — this score is noticeably higher than the others.",
    ),
    "medium": t("Сильная сторона — показатель выше среднего уровня.", "A strength — this score is above average."),
    "low": t("Показатель немного выше остальных.", "This score is slightly higher than the others."),
}


@dataclass(frozen=True)
class RecommendationItem:
    """One ranked entry in either RecommendationResult.priorities or
    .strengths. NOT the same type as cv_pipeline.scoring_types's existing
    RecommendationCandidate -- that type models a future ACTION/
    intervention recommendation (action_type, safety_level, expected_effect
    for e.g. "skincare routine"), which this phase explicitly does not
    produce (sec.12/19: no procedures, no medical/surgical suggestions).
    Reusing it here would mean inventing fake safety_level/action_type
    values for data that isn't an action at all -- see
    docs/06_face_engine_redesign.md sec.26 for the full reasoning. This
    type is deliberately smaller: just enough to render a highlighted
    metric, its category/score, and a neutral description."""

    metric_id: str
    priority: int  # 1-based rank WITHIN this list (1 = shown first) -- not a cross-list ordinal
    kind: str  # KIND_PRIORITY | KIND_STRENGTH
    severity: str  # Finding.severity, reused as-is ("high" | "medium" | "low")
    title: str  # MetricPresentation.display_name -- no new copy invented
    description: str  # neutral severity sentence + MetricPresentation.interpretation, if present
    current_score: Optional[float]  # MetricPresentation.normalized_score, unmodified
    category: Optional[str]  # MetricPresentation.category (structural/harmony/presentation)
    evidence_tier: str  # MetricPresentation.evidence_tier, unmodified


@dataclass(frozen=True)
class RecommendationResult:
    priorities: tuple[RecommendationItem, ...]  # up to MAX_ITEMS_PER_LIST, worst-first
    strengths: tuple[RecommendationItem, ...]  # up to MAX_ITEMS_PER_LIST, best-first
    total_priority_candidates: int  # how many weakness-findings were eligible before capping
    total_strength_candidates: int  # how many strength-findings were eligible before capping


def _is_low_confidence(metric: MetricPresentation) -> bool:
    """Sec.7: weak evidence must never present as a confident recommendation.
    Demoted candidates always rank AFTER every normal-confidence one,
    regardless of how extreme their score is -- see _sort_key. Uses fields
    MetricPresentation already carries (evidence_tier, confidence); computes
    no new judgment about the metric itself."""
    return metric.evidence_tier in ("weak", "folklore") or metric.confidence == "low"


def _sort_key(pair: tuple[Finding, MetricPresentation], *, ascending: bool):
    _finding, metric = pair
    score = metric.normalized_score
    has_no_score = score is None
    ordered_score = (score if score is not None else 0.0) if ascending else -(score if score is not None else 0.0)
    return (_is_low_confidence(metric), has_no_score, ordered_score, metric.metric_id)


def _render_item(finding: Finding, metric: MetricPresentation, kind: str, rank: int) -> RecommendationItem:
    templates = _PRIORITY_SEVERITY_TEXT_RU if kind == KIND_PRIORITY else _STRENGTH_SEVERITY_TEXT_RU
    sentence = templates.get(finding.severity, "")
    description = f"{sentence} {metric.interpretation}".strip() if metric.interpretation else sentence
    return RecommendationItem(
        metric_id=finding.metric_id,
        priority=rank,
        kind=kind,
        severity=finding.severity,
        title=metric.display_name,
        description=description,
        current_score=metric.normalized_score,
        category=metric.category,
        evidence_tier=metric.evidence_tier,
    )


def generate_recommendations(analysis: AnalysisResult) -> RecommendationResult:
    """The ONLY entry point. Pure function of AnalysisResult -- no I/O, no
    randomness, no wall-clock reads, deterministic metric_id tie-breaking
    (see _sort_key), safe for empty/malformed input (never raises for
    missing scores, duplicate metric_ids, or a metric_id in `findings` with
    no matching entry in `metrics`)."""
    metrics_by_id = {m.metric_id: m for m in analysis.metrics}  # last-wins on duplicate metric_id, see module docstring
    findings_by_id = {f.metric_id: f for f in analysis.findings}

    priority_candidates: list[tuple[Finding, MetricPresentation]] = []
    strength_candidates: list[tuple[Finding, MetricPresentation]] = []
    for metric_id, finding in findings_by_id.items():
        metric = metrics_by_id.get(metric_id)
        if metric is None or metric.experimental or not metric.scored:
            # experimental/informational metrics are never a headline
            # recommendation (sec.4/sec.8) even if a Finding somehow exists
            # for one -- belt and suspenders on top of interpretation.py's
            # own CORE-only (include_in_score) filter; real `findings` never
            # actually contains one, this only guards adversarial/malformed
            # input (e.g. a hand-built or corrupted-then-repaired result).
            continue
        if finding.type == "weakness":
            priority_candidates.append((finding, metric))
        elif finding.type == "strength":
            strength_candidates.append((finding, metric))
        # finding.type == "neutral" -- not a candidate for either list

    priority_candidates.sort(key=lambda pair: _sort_key(pair, ascending=True))
    strength_candidates.sort(key=lambda pair: _sort_key(pair, ascending=False))

    priorities = tuple(
        _render_item(f, m, KIND_PRIORITY, rank)
        for rank, (f, m) in enumerate(priority_candidates[:MAX_ITEMS_PER_LIST], start=1)
    )
    strengths = tuple(
        _render_item(f, m, KIND_STRENGTH, rank)
        for rank, (f, m) in enumerate(strength_candidates[:MAX_ITEMS_PER_LIST], start=1)
    )

    return RecommendationResult(
        priorities=priorities,
        strengths=strengths,
        total_priority_candidates=len(priority_candidates),
        total_strength_candidates=len(strength_candidates),
    )
