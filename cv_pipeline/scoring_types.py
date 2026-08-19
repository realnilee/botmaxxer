"""Data model for the Phase 4 scoring/interpretation/recommendation layers.

Phase 3.75 introduced this module as TYPES ONLY; Phase 4 fills in the
aggregation logic (cv_pipeline.scoring_engine) and extends these dataclasses
with the fields that logic actually needs (coverage vs. confidence,
per-group dependency adjustments, potential score, structured findings,
recommendation-candidate interface). Still deliberately data-only: nothing
in this file computes anything.

Target pipeline (two views of the same flow):

    PHOTO -> Measurement -> Aesthetic Analysis -> Interpretation -> Recommendation
    Measurement -> Confidence -> Category Score -> Facial Aesthetic Score -> PSL Score -> Tier -> Potential

Key constraint these types encode: nothing here references raw landmarks or
FaceReferencePoints -- PSLResult is built ONLY from FacialAestheticScore,
which is built ONLY from CategoryScore, which is built ONLY from
MetricResult (cv_pipeline.metric_types). This keeps the aggregator from
reaching back into geometry to "fix" a score, which would defeat the point
of separating measurement from interpretation
(docs/06_face_engine_redesign.md sec.2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cv_pipeline.metric_types import Sex

Category = Literal["structural", "harmony", "presentation"]
CategoryStatus = Literal["ok", "partial", "insufficient_data"]
FindingType = Literal["strength", "weakness", "neutral"]
FindingSeverity = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class DependencyGroupContribution:
    """Phase 4 anti-double-counting record for ONE connected component of
    metrics that share a reference point (see
    metric_registry.metric_correlation_pairs). Kept on CategoryScore for
    transparency/debugging -- exactly what the group's members were, how
    much weight they would have gotten uncapped, and what they actually got.
    """

    metric_ids: tuple[str, ...]  # size 1 for an independent metric, >=2 for a correlated group
    shared_dependencies: tuple[str, ...]  # reference-point names shared by 2+ members; empty for a singleton
    raw_weight_sum: float  # sum of each member's individual evidence x confidence weight, BEFORE capping
    effective_weight: float  # AFTER capping -- what the group actually contributed to the category
    blended_value: float | None  # confidence/evidence-weighted average score of the group's members


@dataclass(frozen=True)
class CategoryScore:
    """One branch of the PSL tree (see config.CategoryWeights)."""

    category: Category
    score_0_100: float | None  # None if status == "insufficient_data"
    confidence: float  # continuous 0..1, aggregate trust in the metrics that DID contribute -- see scoring_engine
    coverage: float  # 0..1, fraction of this category's CORE metrics that resolved to a usable value (unweighted count) -- distinct from confidence, see Phase 4 report sec. D
    status: CategoryStatus
    effective_weight: float  # this category's ACTUAL weight in the facial score after any renormalization (e.g. if another category was fully missing)
    contributing_metric_ids: tuple[str, ...]
    excluded_metric_ids: tuple[str, ...]  # metrics IN this category that did NOT contribute (informational/experimental/NOT_APPLICABLE/LANDMARK_UNAVAILABLE) -- never silently dropped
    dependency_groups: tuple[DependencyGroupContribution, ...]  # anti-double-counting breakdown, see sec. E


@dataclass(frozen=True)
class FacialAestheticScore:
    """Structural/Harmony/Presentation combined -- the pure measurement-
    derived aesthetic number, BEFORE any product-branding framing (PSL is a
    thin wrapper around this, see PSLResult)."""

    score_0_100: float | None
    confidence: float  # continuous 0..1
    status: CategoryStatus
    category_scores: tuple[CategoryScore, ...]
    presentation_compensation_applied: float  # signed points the Presentation category was clamped by (see config.MAX_PRESENTATION_COMPENSATION_FRACTION) -- 0.0 if not clamped


@dataclass(frozen=True)
class PSLResult:
    """The product-facing headline number + tier. score_0_100 is currently
    IDENTICAL to facial_aesthetic_score.score_0_100 -- see Phase 4 report
    sec. F for why no additional transform was introduced. Kept as a
    separate type (not just an alias) so a future calibration step can
    introduce a real transform without changing FacialAestheticScore's
    meaning or the measurement layer."""

    score_0_100: float | None
    tier_label: str | None  # neutral label from config.PSL_TIERS
    community_tier_label: str | None  # LTN/MTN/HTN (or Phase 27 female LTF/MTF/HTF) -style alias -- MUST always be shown with config.PSL_DISCLAIMER_RU
    confidence: float
    facial_aesthetic_score: FacialAestheticScore
    analysis_engine_version: str
    scoring_model_version: str
    # Phase 27: which tier VOCABULARY was actually used (config.psl_tiers_for_sex) --
    # "unspecified" whenever sex was undetected/low-confidence, in which case
    # community_tier_label came from the neutral (no-alias) tier set, never a
    # guessed male/female label. Purely descriptive metadata -- never changes
    # score_0_100/tier_label (the neutral one), only which community alias
    # was looked up. Defaulted for forward-compat with historical records
    # saved before this field existed (see analysis_schema.py's rule: new
    # fields need a default).
    tier_sex_profile: Sex = "unspecified"


@dataclass(frozen=True)
class PotentialScore:
    """Architecture only this phase -- see scoring_engine.compute_potential_score.
    Reflects ONLY what MODIFIABLE-tagged CORE metrics could plausibly reach;
    never models surgical/medical intervention (explicit product instruction)."""

    current_score: float | None
    achievable_score: float | None
    confidence: float
    modifiable_metric_ids: tuple[str, ...]  # CORE metrics whose score was optimistically raised to compute achievable_score
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class Finding:
    """Structured, localization-ready interpretation output -- see
    cv_pipeline.interpretation. Deliberately NOT prose: title_key/
    description_key are lookup keys for a future text-template layer, not
    the Russian text itself."""

    metric_id: str
    type: FindingType
    severity: FindingSeverity
    title_key: str
    description_key: str
    confidence_note: str  # short, human-readable caveat about how much to trust this finding (e.g. "low confidence -- occluded by facial hair")


@dataclass(frozen=True)
class RecommendationCandidate:
    """INTERFACE ONLY this phase -- explicit product instruction: no
    recommendation-generation logic, no medical/surgical suggestions. This
    type exists so a future recommendation engine has a stable shape to
    populate, and so Finding->Recommendation wiring can be reviewed now."""

    target_metric_id: str
    action_type: str  # free-form for now (e.g. "skincare_routine", "grooming") -- no fixed taxonomy yet, deliberately not over-specified before real candidates exist
    expected_effect: str  # qualitative, not a fabricated numeric estimate
    modifiability: Literal["non_modifiable", "partially_modifiable", "modifiable"]
    evidence_level: str  # e.g. "strong" / "moderate" / "weak" / "folklore", same taxonomy as MetricDefinition.evidence_tier
    safety_level: Literal["lifestyle_only", "requires_professional_guidance"]  # no "requires_surgery" tier -- out of scope entirely, not just unlabeled
    confidence: float
    priority: int  # lower = higher priority; ordering only, no fixed scale


@dataclass(frozen=True)
class MetricExplanation:
    """User-facing explainability record for one metric -- pulls together
    what MetricResult already has with the plain-language
    MetricDefinition.user_facing_description (Phase 3.75), so a report
    renderer never has to re-derive "why does this number look like this."
    """

    metric_id: str
    label_ru: str
    raw_value: float | None
    unit: str
    score_0_100: float | None
    confidence: str  # Confidence.value, kept as str here to avoid a hard dependency on the enum for pure display code
    status: str  # MetricStatus.value
    evidence_tier: str
    why_it_matters: str  # from MetricDefinition.user_facing_description
    limitations: str  # from MetricResult.notes / MetricDefinition.notes, plain-language summary
