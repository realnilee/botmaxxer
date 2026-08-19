"""Shared data model for the metric registry -- see
docs/06_face_engine_redesign.md sec.5, 6, 8, 9.

Design intent: a metric is data (a `MetricDefinition`), not a bespoke
function scattered across scoring.py/metrics_face.py/popular_ratios.py with
its evidence tier only living in a docstring. Evaluating a definition against
a real photo produces a `MetricResult` that ALWAYS separates the raw
measurement from the aesthetic score (explicit product requirement -- "не
смешивай эти понятия") and ALWAYS carries an explicit status instead of
silently returning None on failure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Literal, Optional

import numpy as np

from cv_pipeline.reference_points import FaceReferencePoints, View

ReferenceType = Literal[
    "scientific_anatomical",
    "research_attractiveness",
    "aesthetic_heuristic",
    "psl_convention",
    "descriptive_only",
]

EvidenceTier = Literal["strong", "moderate", "weak", "folklore"]

Sex = Literal["male", "female", "unspecified"]
AgeBand = Literal["18_24", "25_34", "35_44", "45_plus", "unspecified"]

# For the future Potential/recommendation engine (NOT computed this phase --
# classification only, per explicit product instruction). non_modifiable =
# skeletal/fixed by adulthood; partially_modifiable = soft tissue that can
# shift via body fat / cosmetic intervention (filler, makeup) without
# training; modifiable = genuinely responsive to routine/behavior change.
Modifiability = Literal["non_modifiable", "partially_modifiable", "modifiable"]


class Confidence(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class MetricStatus(Enum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"  # resolvable but degraded by a generic factor (e.g. high pre-alignment roll, borderline photo quality)
    NOT_APPLICABLE = "not_applicable"  # wrong view/angle for this metric (e.g. profile-only metric on a front photo, or yaw outside the metric's own tolerance)
    LANDMARK_UNAVAILABLE = "landmark_unavailable"  # a required reference point could not be resolved at all
    OCCLUDED = "occluded"  # resolvable, but a specific known occluder (facial hair) is covering the measured region -- more specific than LOW_CONFIDENCE
    EXPERIMENTAL = "experimental"  # the MEASUREMENT METHOD itself (not just the reference range) is not yet validated as reliable -- see MetricDefinition.experimental
    PHOTO_INVALID = "photo_invalid"  # upstream gate rejection, metric never ran


@dataclass(frozen=True)
class ReferenceProfile:
    sex: Sex = "unspecified"
    age_band: AgeBand = "unspecified"
    population: str = "general"


@dataclass(frozen=True)
class ReferenceRange:
    low: float
    high: float
    falloff: float
    reference_type: ReferenceType
    source: str
    unit: str
    notes: str = ""
    reference_population: str = "unspecified"
    sex: Sex = "unspecified"
    age_applicability: str = "unspecified"
    calibration_status: Literal["literature", "product_heuristic", "test_photo_calibrated"] = "literature"

    def __post_init__(self) -> None:
        if self.calibration_status == "test_photo_calibrated" and self.reference_type in (
            "scientific_anatomical",
            "research_attractiveness",
        ):
            raise ValueError(
                "ReferenceRange: a range calibrated on a test photo cannot claim "
                "scientific_anatomical/research_attractiveness reference_type -- "
                "this is exactly the fake-precision pattern the redesign forbids."
            )


@dataclass(frozen=True)
class MetricResult:
    metric_id: str
    label_ru: str
    raw_value: Optional[float]
    unit: str
    score_0_100: Optional[float]
    reference: Optional[ReferenceRange]
    evidence_tier: EvidenceTier
    include_in_score: bool
    confidence: Confidence
    status: MetricStatus
    notes: str = ""


DependencyPoint = str  # a FaceReferencePoints field name, e.g. "chin_pogonion"


@dataclass(frozen=True)
class MetricDefinition:
    metric_id: str
    label_ru: str
    category_path: tuple[str, str, str]  # (branch, leaf, ...) e.g. ("structural", "chin", "mentolabial_angle")
    view: View | Literal["either"]
    unit: str
    evidence_tier: EvidenceTier
    reference_type: ReferenceType
    include_in_score: bool
    dependencies: tuple[DependencyPoint, ...]
    # (reference_points, full_landmarks_px, image_bgr_or_None) -> raw value.
    # image_bgr is only non-None for pixel-level metrics (skin_homogeneity);
    # everything else ignores it.
    raw_fn: Callable[[FaceReferencePoints, np.ndarray, Optional[np.ndarray]], float]
    score_fn: Optional[Callable[[float], float]] = None  # raw value -> 0-100, None if not scored
    reference: Optional[ReferenceRange] = None
    requires_no_facial_hair: bool = False
    experimental: bool = False  # status becomes EXPERIMENTAL, confidence capped at MEDIUM -- the MEASUREMENT METHOD itself is unvalidated/fragile, not just the reference range
    modifiability: Modifiability = "non_modifiable"
    max_yaw_degrees: Optional[float] = None  # tighter-than-gate yaw tolerance for this specific metric; None = inherit the photo-level angle-bucket gate's tolerance
    notes: str = ""  # technical/audit register -- for developers, cites evidence, documents known issues
    user_facing_description: str = ""  # plain-language register -- for the future Interpretation Engine/report UI, never blames the metric ("useless"), explains what/why/limits honestly
