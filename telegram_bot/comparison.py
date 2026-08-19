"""Phase 13: pure domain logic comparing two already-computed AnalysisResult
objects. This module is the ONLY place Phase 13 introduces new "business
logic", and it deliberately computes nothing that isn't already sitting on
the two AnalysisResult objects it's given -- no new scoring engine, no new
metric formulas, no re-running analyze_face(). See
docs/06_face_engine_redesign.md sec.25.

Direction ("did this metric get better or worse?") is the one place a naive
implementation could go wrong: raw_value going up is NOT always an
improvement (e.g. a lower jaw angle can be better for one metric, a higher
one for another). Rather than inventing a new per-metric direction table
(which would be new domain knowledge this phase is explicitly forbidden
from adding), this module reuses MetricPresentation.normalized_score --
already a 0-100 scale where higher is ALWAYS better, for every metric,
regardless of the metric's own raw-value direction (see cv_pipeline's
scoring helpers -- band-score and linear-score functions, called once at
scoring time with each metric's OWN worst/best bounds -- e.g. worst=60.0,
best=15.0 for one particular metric already encodes "lower raw value is
better" for that specific metric). Comparing normalized_score deltas is
therefore the existing, already-computed answer to "did this get better",
not a new interpretation invented here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cv_pipeline.presentation_types import AnalysisResult, MetricPresentation

# Metric-level comparison statuses. "unavailable" covers BOTH "this metric
# only exists in one of the two analyses" and "at least one side has no
# normalized_score" (informational/experimental/not resolvable this photo)
# -- in both cases we cannot honestly say better/worse, so we say so rather
# than guessing.
STATUS_IMPROVED = "improved"
STATUS_UNCHANGED = "unchanged"
STATUS_WORSENED = "worsened"
STATUS_UNAVAILABLE = "unavailable"

# Normalized-score deltas are rounded to this many decimal places before
# classifying improved/unchanged/worsened -- keeps classification stable
# against float noise from JSON round-tripping without inventing a
# product-meaningful "significant change" threshold (1 decimal matches the
# X.X/100 precision already used for Score display everywhere else, see
# telegram_bot/handlers.py::_format_history_score).
_CLASSIFICATION_DECIMALS = 1


@dataclass(frozen=True)
class MetricChange:
    """One row's worth of old-vs-new data for exactly one metric_id."""

    metric_id: str
    display_name: str
    unit: str
    evidence_tier: str
    old_raw_value: Optional[float]
    new_raw_value: Optional[float]
    raw_delta: Optional[float]  # new - old, purely informational -- NEVER used to decide status
    old_normalized_score: Optional[float]
    new_normalized_score: Optional[float]
    status: str  # STATUS_IMPROVED | STATUS_UNCHANGED | STATUS_WORSENED | STATUS_UNAVAILABLE


@dataclass(frozen=True)
class ComparisonResult:
    """Entirely derived data -- never persisted (Phase 13 sec.13): recomputed
    on demand each time from two already-saved AnalysisResult objects."""

    older_analysis_id: int
    newer_analysis_id: int
    old_score: Optional[float]
    new_score: Optional[float]
    score_delta: Optional[float]
    old_psl_tier: Optional[str]
    new_psl_tier: Optional[str]
    metric_changes: tuple[MetricChange, ...]  # sorted by metric_id -- see module docstring on determinism
    improved_count: int
    unchanged_count: int
    worsened_count: int
    unavailable_count: int


def _classify(old_normalized: Optional[float], new_normalized: Optional[float]) -> str:
    if old_normalized is None or new_normalized is None:
        return STATUS_UNAVAILABLE
    delta = round(new_normalized - old_normalized, _CLASSIFICATION_DECIMALS)
    if delta > 0:
        return STATUS_IMPROVED
    if delta < 0:
        return STATUS_WORSENED
    return STATUS_UNCHANGED


def _metric_change(metric_id: str, old_m: Optional[MetricPresentation], new_m: Optional[MetricPresentation]) -> MetricChange:
    # Whichever side is present supplies display metadata (name/unit/evidence
    # tier) -- these don't change between analyses of the same metric_id in
    # practice, but if a metric exists on only one side, that side is the
    # only source available.
    reference = new_m if new_m is not None else old_m
    old_raw = old_m.raw_value if old_m is not None else None
    new_raw = new_m.raw_value if new_m is not None else None
    raw_delta = (new_raw - old_raw) if (old_raw is not None and new_raw is not None) else None
    old_norm = old_m.normalized_score if old_m is not None else None
    new_norm = new_m.normalized_score if new_m is not None else None
    return MetricChange(
        metric_id=metric_id,
        display_name=reference.display_name,
        unit=reference.unit,
        evidence_tier=reference.evidence_tier,
        old_raw_value=old_raw,
        new_raw_value=new_raw,
        raw_delta=raw_delta,
        old_normalized_score=old_norm,
        new_normalized_score=new_norm,
        status=_classify(old_norm, new_norm),
    )


def compare_analysis_results(
    older_analysis_id: int, older: AnalysisResult, newer_analysis_id: int, newer: AnalysisResult,
) -> ComparisonResult:
    """Matches by metric_id, not by list position (Phase 13 sec.4) -- a
    metric present in only one of the two results gets STATUS_UNAVAILABLE
    rather than crashing or being silently dropped. Deterministic: metric_ids
    are compared over their SORTED union, never dict/set iteration order, no
    randomness, no timestamps read (Phase 13 sec.17)."""
    older_by_id = {m.metric_id: m for m in older.metrics}
    newer_by_id = {m.metric_id: m for m in newer.metrics}
    all_metric_ids = sorted(set(older_by_id) | set(newer_by_id))

    changes: list[MetricChange] = []
    counts = {STATUS_IMPROVED: 0, STATUS_UNCHANGED: 0, STATUS_WORSENED: 0, STATUS_UNAVAILABLE: 0}
    for metric_id in all_metric_ids:
        change = _metric_change(metric_id, older_by_id.get(metric_id), newer_by_id.get(metric_id))
        changes.append(change)
        counts[change.status] += 1

    old_score = older.psl.score_0_100 if older.psl is not None else None
    new_score = newer.psl.score_0_100 if newer.psl is not None else None
    score_delta = (new_score - old_score) if (old_score is not None and new_score is not None) else None

    return ComparisonResult(
        older_analysis_id=older_analysis_id,
        newer_analysis_id=newer_analysis_id,
        old_score=old_score,
        new_score=new_score,
        score_delta=score_delta,
        old_psl_tier=older.psl.tier_label if older.psl is not None else None,
        new_psl_tier=newer.psl.tier_label if newer.psl is not None else None,
        metric_changes=tuple(changes),
        improved_count=counts[STATUS_IMPROVED],
        unchanged_count=counts[STATUS_UNCHANGED],
        worsened_count=counts[STATUS_WORSENED],
        unavailable_count=counts[STATUS_UNAVAILABLE],
    )
