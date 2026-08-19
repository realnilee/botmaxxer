"""Phase 4 scoring engine: MetricResult -> CategoryScore -> FacialAestheticScore
-> PSLResult, plus PotentialScore. Pure aggregation -- no landmark/geometry/
image code lives here, and none of the Phase 3.75 measurement layer is
touched (per explicit product instruction). Everything below consumes
`MetricResult` (cv_pipeline.metric_types) and `MetricDefinition` metadata
(cv_pipeline.metric_registry.REGISTRY) only.

ARCHITECTURE SUMMARY (see the Phase 4 report for the full rationale/example
calculation):

  1. Only metrics with `include_in_score=True` AND a "usable" status
     (OK / LOW_CONFIDENCE / OCCLUDED) contribute. INFORMATIONAL and
     EXPERIMENTAL metrics never automatically enter this path -- that is
     enforced by filtering on `include_in_score`, not by a separate rule
     that could drift out of sync.

  2. ANTI-DOUBLE-COUNTING: contributing metrics within a category are
     grouped into connected components using
     metric_registry.metric_correlation_pairs() (metrics sharing >=1
     reference point end up in the same group). A group's blended VALUE is
     a confidence/evidence-weighted average of its members; a group's
     effective WEIGHT is capped at its single best-evidenced member's own
     weight -- so N correlated readings of "basically the same thing" can
     never outweigh what one good independent reading would have
     contributed, without naively dividing by N (which would over-punish a
     group containing one genuinely strong reading).

  3. CATEGORY SCORE = weighted average of its dependency groups' blended
     values, weighted by their (capped) effective weights. Coverage
     (fraction of the category's CORE metrics that produced a usable value)
     and confidence (weighted trust in what WAS measured) are tracked
     separately -- a category can have high confidence in a low-coverage
     measurement, or vice versa.

  4. FACIAL AESTHETIC SCORE = Structural/Harmony/Presentation combined per
     config.CategoryWeights (45/35/20), with Presentation's ability to shift
     the result relative to Structural+Harmony capped at
     config.MAX_PRESENTATION_COMPENSATION_FRACTION. Missing categories
     renormalize the remaining weights rather than being silently treated
     as zero.

  5. PSL SCORE is currently IDENTICAL to the Facial Aesthetic Score --  no
     evidence-based justification was found for any additional nonlinear
     transform, so none was invented (see report sec. F). It is a distinct
     type so a future, real calibration step has somewhere to live without
     touching the measurement-derived score's meaning.

  6. POTENTIAL SCORE re-runs the same aggregation with MODIFIABLE-tagged
     CORE metrics optimistically maximized (currently only
     skin_homogeneity) -- never models surgical/medical change.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

from cv_pipeline.config import EVIDENCE_WEIGHTS, CONFIDENCE_WEIGHT, DEFAULT_CONFIG, EngineConfig, psl_community_tier_label, psl_tier_label, psl_tiers_for_sex
from cv_pipeline.metric_registry import REGISTRY, metric_correlation_pairs
from cv_pipeline.metric_types import Confidence, MetricDefinition, MetricResult, MetricStatus, Sex
from cv_pipeline.scoring_types import (
    Category,
    CategoryScore,
    DependencyGroupContribution,
    FacialAestheticScore,
    PotentialScore,
    PSLResult,
)

_USABLE_STATUSES = (MetricStatus.OK, MetricStatus.LOW_CONFIDENCE, MetricStatus.OCCLUDED)
_CATEGORIES: tuple[Category, ...] = ("structural", "harmony", "presentation")


def merge_metric_results(*metric_result_lists: list[MetricResult]) -> list[MetricResult]:
    """Combines MetricResult lists from potentially multiple analyzed photos
    (e.g. one FacePhotoAnalysis.metrics for front, one for profile) into a
    single list representing everything currently known about this person.

    For each metric_id, prefers whichever result is NOT NOT_APPLICABLE -- by
    construction a metric is NOT_APPLICABLE for at most one of {front,
    profile} since MetricDefinition.view fixes exactly one required view
    per metric (or "either"). If a metric_id is genuinely absent from every
    list (e.g. only a front photo was ever analyzed), it simply does not
    appear in the merged output, which downstream code must treat the same
    as it treats NOT_APPLICABLE (both mean "no data for this metric yet").
    """
    by_id: dict[str, MetricResult] = {}
    for results in metric_result_lists:
        for r in results:
            existing = by_id.get(r.metric_id)
            if existing is None:
                by_id[r.metric_id] = r
            elif existing.status == MetricStatus.NOT_APPLICABLE and r.status != MetricStatus.NOT_APPLICABLE:
                by_id[r.metric_id] = r
    return list(by_id.values())


def _is_finite_usable(result: MetricResult) -> bool:
    if result.status not in _USABLE_STATUSES:
        return False
    if result.score_0_100 is None or not math.isfinite(result.score_0_100):
        return False
    return True


def _connected_components(metric_ids: set[str], pairs: list[tuple[str, str, frozenset[str]]]) -> list[frozenset[str]]:
    """Union-find over `metric_ids`, connected by `pairs` (a, b, shared) --
    metrics with no correlated partner end up as their own size-1 group."""
    parent: dict[str, str] = {m: m for m in metric_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b, _shared in pairs:
        if a in metric_ids and b in metric_ids:
            union(a, b)

    groups: dict[str, set[str]] = {}
    for m in metric_ids:
        groups.setdefault(find(m), set()).add(m)
    return [frozenset(g) for g in groups.values()]


def _metric_weight(result: MetricResult) -> float:
    return EVIDENCE_WEIGHTS[result.evidence_tier] * CONFIDENCE_WEIGHT[result.confidence]


def compute_category_score(
    category: Category,
    metric_results: list[MetricResult],
    *,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
    config: EngineConfig = DEFAULT_CONFIG,
) -> CategoryScore:
    category_definitions = [d for d in registry if d.category_path[0] == category]
    category_core_ids = {d.metric_id for d in category_definitions if d.include_in_score}
    results_by_id = {r.metric_id: r for r in metric_results}

    contributing: list[MetricResult] = []
    excluded: list[str] = []
    for d in category_definitions:
        r = results_by_id.get(d.metric_id)
        if r is None or not d.include_in_score or not _is_finite_usable(r):
            excluded.append(d.metric_id)
        else:
            contributing.append(r)

    coverage = (len(contributing) / len(category_core_ids)) if category_core_ids else 0.0

    if not contributing:
        return CategoryScore(
            category=category, score_0_100=None, confidence=0.0, coverage=coverage,
            status="insufficient_data", effective_weight=0.0,
            contributing_metric_ids=(), excluded_metric_ids=tuple(excluded), dependency_groups=(),
        )

    ids = {r.metric_id for r in contributing}
    all_pairs = metric_correlation_pairs(registry)
    relevant_pairs = [(a, b, shared) for a, b, shared in all_pairs if a in ids and b in ids]
    groups = _connected_components(ids, relevant_pairs)

    dependency_records: list[DependencyGroupContribution] = []
    weighted_value_sum = 0.0
    weighted_conf_sum = 0.0
    total_effective_weight = 0.0

    for group_ids in groups:
        members = [r for r in contributing if r.metric_id in group_ids]
        member_weights = [_metric_weight(m) for m in members]
        raw_sum = sum(member_weights)

        if raw_sum <= 0:
            # every member has zero weight (shouldn't happen given evidence
            # tiers are always > 0, but guard against a future folklore/zero
            # weight tier being scored by mistake)
            effective_weight = 0.0
            blended_value = None
            avg_confidence_weight = 0.0
        elif len(members) == 1:
            effective_weight = raw_sum
            blended_value = members[0].score_0_100
            avg_confidence_weight = CONFIDENCE_WEIGHT[members[0].confidence]
        else:
            cap = max(member_weights)
            effective_weight = min(raw_sum, cap)
            blended_value = sum(w * m.score_0_100 for w, m in zip(member_weights, members)) / raw_sum
            avg_confidence_weight = sum(w * CONFIDENCE_WEIGHT[m.confidence] for w, m in zip(member_weights, members)) / raw_sum

        shared_points: set[str] = set()
        for a, b, shared in relevant_pairs:
            if a in group_ids and b in group_ids:
                shared_points |= shared

        dependency_records.append(
            DependencyGroupContribution(
                metric_ids=tuple(sorted(group_ids)), shared_dependencies=tuple(sorted(shared_points)),
                raw_weight_sum=raw_sum, effective_weight=effective_weight, blended_value=blended_value,
            )
        )

        if blended_value is not None and effective_weight > 0:
            weighted_value_sum += effective_weight * blended_value
            weighted_conf_sum += effective_weight * avg_confidence_weight
            total_effective_weight += effective_weight

    if total_effective_weight <= 0:
        return CategoryScore(
            category=category, score_0_100=None, confidence=0.0, coverage=coverage,
            status="insufficient_data", effective_weight=0.0,
            contributing_metric_ids=(), excluded_metric_ids=tuple(excluded) + tuple(ids), dependency_groups=tuple(dependency_records),
        )

    score = max(0.0, min(100.0, weighted_value_sum / total_effective_weight))
    raw_confidence = weighted_conf_sum / total_effective_weight
    # Coverage-dampened confidence: a category resting on a small slice of
    # its intended CORE metric set should not report full confidence even
    # if what little it has is individually HIGH-confidence -- see Phase 4
    # report sec. D. Heuristic (not derived from data): confidence is
    # scaled by (0.5 + 0.5*coverage), i.e. at most a 50% reduction at the
    # coverage floor, no reduction at full coverage.
    confidence = raw_confidence * (0.5 + 0.5 * coverage)

    # Phase 27 guard: a category whose contributing metrics are ALL
    # folklore-tier must never single-handedly enter the top-level PSL blend,
    # no matter how much coverage that gives it. Concretely: golden_ratio_face
    # (folklore) is the sole SCORED structural metric on a front-only photo
    # (gonial_angle needs profile) -- confirmed on a real photo, this let one
    # debunked-premise metric swing structural from "insufficient_data" to a
    # score that alone moved final PSL by -24.7 points and 2 tiers. Coverage
    # alone doesn't catch this (0.5 clears the 0.34 floor) because coverage
    # measures HOW MANY core metrics resolved, not how much evidence backs
    # them. No existing category can trigger this today (every other core
    # metric is weak/moderate/strong) -- this is specifically why
    # golden_ratio_face's own weight cap wasn't enough on its own.
    all_folklore = all(r.evidence_tier == "folklore" for r in contributing)

    if all_folklore:
        status = "insufficient_data"
        score_out: Optional[float] = None
    elif coverage < config.category_insufficient_data_coverage:
        status = "insufficient_data"
        score_out = None
    elif coverage < config.category_partial_coverage:
        status = "partial"
        score_out = score
    else:
        status = "ok"
        score_out = score

    return CategoryScore(
        category=category, score_0_100=score_out, confidence=confidence, coverage=coverage, status=status,
        effective_weight=0.0,  # filled in by compute_facial_aesthetic_score, which knows the renormalized weight
        contributing_metric_ids=tuple(sorted(r.metric_id for r in contributing)),
        excluded_metric_ids=tuple(excluded), dependency_groups=tuple(dependency_records),
    )


def compute_facial_aesthetic_score(
    metric_results: list[MetricResult],
    *,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
    config: EngineConfig = DEFAULT_CONFIG,
) -> FacialAestheticScore:
    raw_scores = {c: compute_category_score(c, metric_results, registry=registry, config=config) for c in _CATEGORIES}
    weights = {
        "structural": config.category_weights.structural,
        "harmony": config.category_weights.harmony,
        "presentation": config.category_weights.presentation,
    }

    available = {c: cs for c, cs in raw_scores.items() if cs.score_0_100 is not None}

    if not available:
        final_scores = {c: replace(cs, effective_weight=0.0) for c, cs in raw_scores.items()}
        return FacialAestheticScore(
            score_0_100=None, confidence=0.0, status="insufficient_data",
            category_scores=tuple(final_scores[c] for c in _CATEGORIES), presentation_compensation_applied=0.0,
        )

    sh_categories = [c for c in ("structural", "harmony") if c in available]
    presentation_compensation_applied = 0.0

    if sh_categories:
        sh_total_w = sum(weights[c] for c in sh_categories)
        base_score = sum(weights[c] / sh_total_w * available[c].score_0_100 for c in sh_categories)

        if "presentation" in available:
            total_w = sum(weights[c] for c in available)
            pure_score = sum(weights[c] / total_w * available[c].score_0_100 for c in available)
            delta = pure_score - base_score
            cap = config.max_presentation_compensation_fraction * 100.0
            clamped_delta = max(-cap, min(cap, delta))
            presentation_compensation_applied = delta - clamped_delta
            final_score = base_score + clamped_delta
            effective_weights = {c: weights[c] / total_w for c in available}
        else:
            final_score = base_score
            effective_weights = {c: weights[c] / sh_total_w for c in sh_categories}
    else:
        # only Presentation available -- nothing to compensate against
        final_score = available["presentation"].score_0_100
        effective_weights = {"presentation": 1.0}

    final_score = max(0.0, min(100.0, final_score))

    total_w_for_conf = sum(effective_weights.values())
    weighted_confidence = sum(effective_weights[c] * available[c].confidence for c in available) / total_w_for_conf
    # Fewer available categories -> lower confidence, same dampening
    # principle as category-level coverage (0.5 + 0.5 * fraction present).
    coverage_fraction = len(available) / len(_CATEGORIES)
    confidence = weighted_confidence * (0.5 + 0.5 * coverage_fraction)

    if len(available) == len(_CATEGORIES) and all(raw_scores[c].status == "ok" for c in _CATEGORIES):
        status = "ok"
    elif final_score is not None:
        status = "partial"
    else:
        status = "insufficient_data"

    category_scores = tuple(
        replace(raw_scores[c], effective_weight=effective_weights.get(c, 0.0)) for c in _CATEGORIES
    )

    return FacialAestheticScore(
        score_0_100=final_score, confidence=confidence, status=status,
        category_scores=category_scores, presentation_compensation_applied=presentation_compensation_applied,
    )


def compute_psl_result(
    metric_results: list[MetricResult],
    *,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
    config: EngineConfig = DEFAULT_CONFIG,
    analysis_engine_version: str,
    scoring_model_version: str,
    sex: Optional[Sex] = None,
    sex_confidence: Optional[Confidence] = None,
) -> PSLResult:
    """sex/sex_confidence (Phase 27, both optional and default None): when
    provided, selects the tier VOCABULARY via config.psl_tiers_for_sex
    instead of the fixed config.psl_tiers -- never changes score_0_100 or
    the neutral tier_label, only which community_tier_label set is looked
    up (see psl_tiers_for_sex's docstring for the low-confidence/unspecified
    fallback rule). Left as None, behavior is byte-identical to before this
    phase (uses config.psl_tiers directly) -- existing callers that don't
    know about sex detection are unaffected."""
    facial_score = compute_facial_aesthetic_score(metric_results, registry=registry, config=config)
    if sex is not None:
        tiers = psl_tiers_for_sex(sex, sex_confidence if sex_confidence is not None else Confidence.LOW)
        used_sex = sex if sex_confidence != Confidence.LOW else "unspecified"
    else:
        tiers = config.psl_tiers
        used_sex = "unspecified"
    tier_label = psl_tier_label(facial_score.score_0_100, tiers) if facial_score.score_0_100 is not None else None
    community_label = psl_community_tier_label(facial_score.score_0_100, tiers) if facial_score.score_0_100 is not None else None
    return PSLResult(
        score_0_100=facial_score.score_0_100, tier_label=tier_label, community_tier_label=community_label,
        confidence=facial_score.confidence, facial_aesthetic_score=facial_score,
        analysis_engine_version=analysis_engine_version, scoring_model_version=scoring_model_version,
        tier_sex_profile=used_sex,
    )


_POTENTIAL_ASSUMPTIONS = (
    "achievable_score assumes MODIFIABLE-tagged CORE metrics can reach the top of this system's own "
    "scoring band through routine, non-medical care (skincare, grooming, photo presentation) -- it is an "
    "optimistic ceiling, not a predicted outcome or a timeline",
)
_POTENTIAL_LIMITATIONS_BASE = (
    "does not model surgical, medical, orthodontic, or dental intervention",
    "informational/experimental metrics (even PARTIALLY_MODIFIABLE ones, e.g. lip_ratio, jaw_to_face_width_ratio) "
    "are not scored, so they cannot move this number regardless of modifiability",
    "assumes every NON_MODIFIABLE metric stays exactly at its current measured value",
)


def compute_potential_score(
    metric_results: list[MetricResult],
    *,
    registry: tuple[MetricDefinition, ...] = REGISTRY,
    config: EngineConfig = DEFAULT_CONFIG,
) -> PotentialScore:
    current = compute_facial_aesthetic_score(metric_results, registry=registry, config=config)
    definitions_by_id = {d.metric_id: d for d in registry}

    modifiable_ids: list[str] = []
    hypothetical: list[MetricResult] = []
    for r in metric_results:
        d = definitions_by_id.get(r.metric_id)
        if d is not None and d.include_in_score and d.modifiability == "modifiable" and _is_finite_usable(r):
            modifiable_ids.append(r.metric_id)
            hypothetical.append(replace(r, score_0_100=100.0))
        else:
            hypothetical.append(r)

    achievable = compute_facial_aesthetic_score(hypothetical, registry=registry, config=config)

    limitations = _POTENTIAL_LIMITATIONS_BASE
    if not modifiable_ids:
        limitations = limitations + (
            "no CORE metric in this analysis is currently tagged modifiable, so achievable_score equals "
            "current_score -- this is expected, not an error (see Phase 4 report)",
        )

    achievable_score = achievable.score_0_100
    if current.score_0_100 is not None and achievable_score is not None:
        achievable_score = max(achievable_score, current.score_0_100)  # potential can never read as WORSE than current

    return PotentialScore(
        current_score=current.score_0_100, achievable_score=achievable_score,
        confidence=min(current.confidence, achievable.confidence),
        modifiable_metric_ids=tuple(modifiable_ids), assumptions=_POTENTIAL_ASSUMPTIONS, limitations=limitations,
    )
