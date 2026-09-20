"""Central, non-hardcoded configuration.

Everything in this module is a product/engineering knob, not a scientific
constant -- category weights, folklore handling, PSL tier boundaries, gate
thresholds. Keeping them here (instead of scattered literals in scoring/gate
code, which is where they used to live -- see docs/05_technical_audit.md)
means they can be recalibrated against real data later without touching
engine logic. See docs/06_face_engine_redesign.md sec.12-13 and the product
decisions recorded in the chat that approved this phase.

Versioning: AnalysisResult (future phase) will stamp every report with the
three version strings below, so changing scoring methodology later doesn't
silently make old and new reports look like they used the same method.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from cv_pipeline.metric_types import Confidence, Sex
from cv_pipeline.lang import t as _tr

ANALYSIS_ENGINE_VERSION = "2.2.0-phase3.75"  # measurement engine -- Phase 4 (scoring) makes NO measurement-layer changes, so this does not bump
SCORING_MODEL_VERSION = "1.0.0"  # Phase 4: hierarchical Structural/Harmony/Presentation aggregation, anti-double-counting, PSL score/tier, potential score -- first real scoring model (was "0.1.0-unreleased" placeholder)
REFERENCE_DATASET_VERSION = "none"  # no population reference (averageness) dataset wired in -- see docs/06 sec.16 open question 5


@dataclass(frozen=True)
class QualityGateConfig:
    min_width: int = 480
    min_height: int = 480
    blur_threshold: float = 15.0
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    max_overexposed_pct: float = 15.0
    max_underexposed_pct: float = 15.0


@dataclass(frozen=True)
class FramingGateConfig:
    min_face_height_ratio: float = 0.12
    max_face_height_ratio: float = 0.85
    front_yaw_max_degrees: float = 15.0
    three_quarter_yaw_max_degrees: float = 55.0
    # Profile-view tilt thresholds for alignment.estimate_profile_tilt_degrees
    # (a DETECTOR, not a corrector -- see that function's docstring and the
    # Phase 3.75 report for why profile roll cannot be reliably corrected).
    # Both values are heuristic, calibrated against exactly ONE real test
    # photo's lighting-noise envelope (+-40 brightness moved the reading by
    # -4 to +18 deg around a ~-3.9 deg baseline) -- deliberately set well
    # above that noise floor to avoid flagging/rejecting ordinary photos
    # from lighting variation alone. NOT derived from a labeled dataset;
    # revisit once more real profile photos are available.
    profile_tilt_confidence_degrees: float = 20.0  # beyond this: confidence downgrade + soft flag
    profile_tilt_reject_degrees: float = 35.0  # beyond this: hard reject (silhouette implausibly tilted)


@dataclass(frozen=True)
class CategoryWeights:
    """Structural/Harmony/Presentation branch weights for the hierarchical
    PSL aggregation (not yet wired into a computed score this phase -- see
    SCORING_MODEL_VERSION above; this config exists now so Phase 4 doesn't
    have to invent it, per explicit product instruction).

    Product decision, not scientifically derivable -- see
    docs/06_face_engine_redesign.md sec.12 open question 1. Structural gets
    the largest share because it is least sensitive to lighting/grooming/
    day-to-day variation; Presentation gets the smallest share deliberately
    so it CANNOT fully compensate for a weak Structural score (see also
    MAX_PRESENTATION_COMPENSATION below).
    """

    structural: float = 0.45
    harmony: float = 0.35
    presentation: float = 0.20

    def __post_init__(self) -> None:
        total = self.structural + self.harmony + self.presentation
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"CategoryWeights must sum to 1.0, got {total}")


# Cap on how many PSL points Presentation is allowed to add ON TOP OF what
# Structural+Harmony already earned, as a fraction of the max possible swing.
# Concretely: Presentation's contribution to the final score is clipped so it
# can shift the result by at most this fraction of the 0-100 range relative
# to the Structural+Harmony baseline -- prevents "great skin + good grooming"
# from fully masking a weak bone-structure score. Not yet wired into a
# computed aggregation this phase; recorded as a config constant per the
# explicit product requirement ("Presentation не должна полностью
# компенсировать слабую Structural часть").
MAX_PRESENTATION_COMPENSATION_FRACTION = 0.15

EVIDENCE_WEIGHTS: dict[str, float] = {"strong": 1.0, "moderate": 0.7, "weak": 0.3, "folklore": 0.15}

# Single source of truth for "how much does a HIGH/MEDIUM/LOW confidence
# measurement count" -- used by measurement_coverage() (metric_registry.py,
# Phase 3.5) AND by the Phase 4 scoring engine's per-metric weighting. Moved
# here (was a private duplicate-in-spirit constant inside metric_registry.py)
# so the two layers cannot silently drift out of sync.
CONFIDENCE_WEIGHT: dict[Confidence, float] = {Confidence.HIGH: 1.0, Confidence.MEDIUM: 0.6, Confidence.LOW: 0.25}

# All folklore-tier metrics inside one category leaf collectively count as
# ONE weak-ish vote, not N independent votes -- prevents e.g. 8 folklore
# ratios in one leaf from outvoting 1 moderate-evidence metric purely by
# headcount. See docs/06_face_engine_redesign.md sec.7.
ONE_FOLKLORE_SLOT_WEIGHT = 0.3


@dataclass(frozen=True)
class PSLTier:
    label: str
    min_score: float  # inclusive lower bound, 0-100 scale
    community_label: str = ""  # optional LTN/MTN/HTN-style alias, ONLY ever shown with PSL_DISCLAIMER_RU alongside it


# NOT an external/official standard -- this system's own internal scale.
# Phase 4: replaced the old 5-tier LTN/BTN/MTN/HTN/Chadlite placeholder
# (boundaries 0/35/55/75/90, never calibrated against anything) with an
# 8-band NEUTRAL scale as the primary/default presentation -- narrower bands
# near the top (85-92, 93-100) deliberately give more resolution where a
# paying user is most likely to want to distinguish "very good" from
# "exceptional"; this specific non-uniform spacing was proposed in the
# product brief and adopted as-is -- it is NOT independently derived from
# any labeled dataset, same honesty caveat as everything else in this file.
# `community_label` gives an OPTIONAL, coarser looksmax-community-style
# alias for UI copy that wants that framing -- Phase 4 originally avoided
# "Chad"-style meme naming here; Phase 21 explicit product instruction
# reversed that call and asked for the full community vocabulary, one
# distinct label per tier (Sub3/Sub5/LTN/MTN/HTN/Chadlite/Chad/Adam,
# ascending). Still derived from the SAME score via the SAME boundaries,
# never from a category or a separate rule -- only the label text changed.
PSL_TIERS: tuple[PSLTier, ...] = (
    PSLTier("very_low", 0.0, "Sub3"),
    PSLTier("low", 20.0, "Sub5"),
    PSLTier("below_average", 35.0, "LTN"),
    PSLTier("average", 50.0, "MTN"),
    PSLTier("above_average", 65.0, "HTN"),
    PSLTier("high", 75.0, "Chadlite"),
    PSLTier("very_high", 85.0, "Chad"),
    PSLTier("exceptional", 93.0, "Adam"),
)

# Phase 27: sex-aware tier TERMINOLOGY (not thresholds -- explicit product
# instruction: "не подбирать женские пороги случайно. Сначала архитектурная
# поддержка profiles, затем calibration"). Boundaries (min_score) and neutral
# `label` are IDENTICAL to PSL_TIERS -- copying the male numeric scale
# unchanged is a deliberate placeholder, not a claim that male and female
# faces should be judged on the same underlying distribution; there is no
# labeled dataset yet to derive a different female scale from, and inventing
# one would be exactly the "picked at random" thing this phase forbids.
# Only `community_label` differs: LTN/MTN/HTN (Low/Mid/High Tier Normie) and
# Chad/Chadlite/Adam are documented looksmax-community male-coded terms; this
# phase's own memory record ("Looksmax branding slang") is explicit that the
# user wants MORE authentic community slang preserved, not sanitized -- so
# the female set uses the real parallel community terms (Stacy = the
# community's own female equivalent of Chad; LTF/MTF/HTF = the same Low/Mid/
# High-Tier-X pattern with F for Female), not softened placeholders. Sub3/Sub5
# are kept identical -- in this community's own usage those are bare 1-10
# rating-scale terms, not gendered.
PSL_TIERS_FEMALE: tuple[PSLTier, ...] = (
    PSLTier("very_low", 0.0, "Sub3"),
    PSLTier("low", 20.0, "Sub5"),
    PSLTier("below_average", 35.0, "LTF"),
    PSLTier("average", 50.0, "MTF"),
    PSLTier("above_average", 65.0, "HTF"),
    PSLTier("high", 75.0, "Stacylite"),
    PSLTier("very_high", 85.0, "Stacy"),
    PSLTier("exceptional", 93.0, "Eve"),
)

# Used whenever sex is "unspecified" (user declined/wasn't asked) -- same
# neutral `label`s, no community alias at all (empty string), so the UI
# shows a plain tier name instead of guessing a gendered one. Sex is now a
# direct user self-report (asked before the first photo, see
# telegram_bot/handlers.py) rather than detected -- there is no low-
# confidence case to fall back from anymore, but psl_tiers_for_sex keeps its
# sex_confidence parameter for backward compatibility with any caller still
# passing one (e.g. LOW would still fall back here, same as before).
PSL_TIERS_NEUTRAL: tuple[PSLTier, ...] = tuple(PSLTier(t.label, t.min_score, "") for t in PSL_TIERS)

PSL_DISCLAIMER_RU = _tr(
    "PSL-style классификация — внутренняя продуктовая методика этой системы, "
    "не научный или клинический стандарт.",
    "The PSL-style classification is this system’s internal product methodology, "
    "not a scientific or clinical standard.",
)
# Phase 27: separate disclaimer for when a community (Chad/Stacy-style) label
# IS shown, to also flag that per-sex NUMERIC thresholds are not yet
# separately calibrated (architecture-only this phase) -- must always be
# shown alongside PSL_DISCLAIMER_RU, never instead of it.
PSL_SEX_AWARE_DISCLAIMER_RU = _tr(
    "Терминология уровня учитывает определённый пол, но числовые границы шкалы пока общие для всех — "
    "отдельная калибровка по полу ещё не проведена.",
    "The tier terminology takes the selected sex into account, but the numeric boundaries of the scale are "
    "still shared by everyone — a separate calibration by sex has not been done yet.",
)


def psl_tiers_for_sex(sex: Sex, sex_confidence: Confidence) -> tuple[PSLTier, ...]:
    """The single source of truth for 'which tier vocabulary applies' --
    used by both compute_psl_result (scoring_engine.py) and any UI code that
    needs to know in advance. Never used to change the SCORE, only which
    PSLTier.community_label set is looked up against the same score/
    boundaries -- see module docstring above for why thresholds are shared.

    LOW confidence or "unspecified" sex -> neutral (no community label) by
    explicit product instruction: never assert a confident male/female
    community label ("Chad"/"Stacy") on weak evidence, and never let a
    female face default into the male vocabulary just because male happens
    to be the historical default."""
    if sex_confidence == Confidence.LOW or sex == "unspecified":
        return PSL_TIERS_NEUTRAL
    if sex == "female":
        return PSL_TIERS_FEMALE
    return PSL_TIERS


def psl_tier_label(score_0_100: float, tiers: tuple[PSLTier, ...] = PSL_TIERS) -> str:
    label = tiers[0].label
    for tier in tiers:
        if score_0_100 >= tier.min_score:
            label = tier.label
        else:
            break
    return label


def psl_community_tier_label(score_0_100: float, tiers: tuple[PSLTier, ...] = PSL_TIERS) -> str:
    """MUST always be paired with PSL_DISCLAIMER_RU in any user-facing
    surface -- see module docstring."""
    community = tiers[0].community_label
    for tier in tiers:
        if score_0_100 >= tier.min_score:
            community = tier.community_label
        else:
            break
    return community


# Category-level coverage thresholds (Phase 4) -- how much of a category's
# CORE metric set must have resolved to a usable value before we call the
# category "ok" vs "partial" vs "insufficient_data" (see scoring_engine.py).
# Heuristic thresholds, not derived from a dataset -- picked so a category
# resting on a single missing metric (e.g. only 1 core metric assigned, see
# Phase 4 report on Structural's current under-coverage) reads as
# insufficient rather than silently "ok".
CATEGORY_INSUFFICIENT_DATA_COVERAGE = 0.34
CATEGORY_PARTIAL_COVERAGE = 0.67


@dataclass(frozen=True)
class EngineConfig:
    quality: QualityGateConfig = field(default_factory=QualityGateConfig)
    framing: FramingGateConfig = field(default_factory=FramingGateConfig)
    category_weights: CategoryWeights = field(default_factory=CategoryWeights)
    max_presentation_compensation_fraction: float = MAX_PRESENTATION_COMPENSATION_FRACTION
    folklore_slot_weight: float = ONE_FOLKLORE_SLOT_WEIGHT
    evidence_weights: dict[str, float] = field(default_factory=lambda: dict(EVIDENCE_WEIGHTS))
    psl_tiers: tuple[PSLTier, ...] = PSL_TIERS
    category_insufficient_data_coverage: float = CATEGORY_INSUFFICIENT_DATA_COVERAGE
    category_partial_coverage: float = CATEGORY_PARTIAL_COVERAGE


DEFAULT_CONFIG = EngineConfig()
