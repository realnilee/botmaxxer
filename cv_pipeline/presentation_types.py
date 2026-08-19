"""Phase 5A presentation data contract -- pure data, no computation.

Everything here is built FROM already-computed objects (MetricResult,
FacePhotoAnalysis, PSLResult, PotentialScore, Finding) by
cv_pipeline.presentation's builder functions. Nothing in this module or its
builders may recompute a score, alter a confidence value, or invent a
number that measurement/scoring didn't already produce -- see the Phase 5A
audit for the explicit list of things a presentation layer must never do.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cv_pipeline.scoring_types import Finding, PotentialScore, PSLResult

VisualizationType = str  # "angle" | "offset" | "region" | "axis" | "ratio" | "none"


@dataclass(frozen=True)
class AnnotationPoint:
    """Phase 5B: moved here from cv_pipeline.annotation (Phase 5A) so a pure
    view module (html_report.py / report_renderer.py) can use the TYPE
    without transitively importing annotation.py's BUILDER logic, which
    legitimately needs metric_registry/reference_points/landmarks to
    resolve geometry -- a renderer must never import those (see
    tests/test_report_renderer.py's static AST check). annotation.py now
    imports this type back from here; nothing about its behavior changed."""

    name: str  # FaceReferencePoints field name, or a synthetic name for region annotations
    x: float
    y: float
    label_ru: str = ""  # Phase 23: human anatomical label (e.g. "Гонион") for on-image display -- "" for older/unlabeled points (backward compat with historical records; renderer falls back to no label rather than the raw internal `name`)


@dataclass(frozen=True)
class Annotation:
    annotation_id: str
    metric_id: str
    view: str
    points: tuple[AnnotationPoint, ...]
    lines: tuple[tuple[str, str], ...]  # pairs of point NAMES (from `points`) to connect
    region_indices: tuple[int, ...]  # landmark indices forming a region hull (skin_homogeneity), empty otherwise -- kept for backward compat, see region_points
    label: str
    visualization_type: str  # "angle" | "offset" | "region" | "axis" | "ratio"
    confidence: str
    dependency_group_id: Optional[str]  # shared id for correlated metrics (e.g. e_line_upper/lower + nasolabial) -- a RENDERER HINT to visually cluster them, not a new metric or a merge of the underlying data
    region_points: tuple[AnnotationPoint, ...] = ()  # RESOLVED (x, y) hull coordinates for region_indices
    # Phase 23: parallel array to `lines`, same length when present -- one
    # role per line ("primary" | "reference" | "perpendicular" | "arm"),
    # a RENDERER HINT for line style (solid/dashed/color), never a new
    # measurement. Empty tuple (the default, and what every historical
    # record has) means "no role info available" -- renderer falls back to
    # a single default style, exactly like an absent dependency_group_id
    # already falls back to "not clustered".
    line_roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmbeddedImage:
    """Phase 5B addition -- OPTIONAL. AnalysisResult carries no image by
    default (the pipeline does not retain photos after processing, an
    established privacy decision from earlier phases); a caller that DOES
    have the source image in hand (e.g. a future bot turnaround, or a
    diagnostic script) may pass it into
    cv_pipeline.presentation.build_analysis_result to get a photo-backed
    HTML report instead of the schematic (coordinate-only) fallback."""

    data_uri: str  # "data:image/jpeg;base64,..." -- MIME type is validated by the builder, never taken from caller-supplied strings
    width: int
    height: int


@dataclass(frozen=True)
class MetricPresentation:
    """One row's worth of display-ready data for exactly one metric. Not
    all fields are meaningful for all metrics -- see field docstrings."""

    metric_id: str
    display_name: str  # MetricDefinition.label_ru
    raw_value: Optional[float]
    unit: str
    normalized_score: Optional[float]  # None if not scored (informational/experimental) OR not resolvable this photo
    status: str  # MetricStatus.value -- always present, even when raw_value is None
    confidence: Optional[str]  # Confidence.value; None only when status makes confidence meaningless (NOT_APPLICABLE)
    evidence_tier: str
    category: Optional[str]  # category_path[0], e.g. "structural" -- None only if a metric somehow has no category (should not happen)
    scored: bool  # == MetricDefinition.include_in_score -- the ONLY authoritative "does this count toward PSL" flag
    experimental: bool
    modifiability: str
    interpretation: str  # MetricDefinition.user_facing_description -- may be empty if not yet written
    confidence_note: str  # short technical caveat, e.g. why confidence is LOW
    visualization_type: VisualizationType
    annotation_id: Optional[str]  # ties to an Annotation (annotation.py), None if no annotation exists yet for this metric
    reference_source: str  # ReferenceRange.source if present, else ""
    # Phase 27 sec.5: the actual "optimal range" numbers, for a plain
    # "Ваш результат: X / Оптимальный диапазон: Y-Z" user-facing line --
    # ReferenceRange.low/high if a reference exists, else None (NEVER a
    # fabricated range -- if MetricDefinition.reference is None, the metric
    # genuinely has no evidence-backed range, and the report must show
    # nothing rather than invent one). Defaulted for forward-compat with
    # historical records saved before this field existed.
    reference_low: Optional[float] = None
    reference_high: Optional[float] = None


@dataclass(frozen=True)
class PhotoMetadata:
    """Display-ready summary of ONE analyzed photo (front or profile).
    Deliberately excludes the raw image array and FaceReferencePoints --
    those stay in cv_pipeline.pipeline.FacePhotoAnalysis; presentation only
    needs the human-relevant subset."""

    view: str
    rejected: bool
    rejection_stage: Optional[str]
    rejection_reasons: tuple[str, ...]
    roll_degrees: Optional[float]
    yaw_degrees: Optional[float]
    detected_angle_bucket: Optional[str]
    has_facial_hair: Optional[bool]
    soft_flags: tuple[str, ...]
    quality_margin: Optional[float]
    profile_tilt_degrees: Optional[float]  # DETECTOR only, see alignment.estimate_profile_tilt_degrees -- never a correction
    measurement_coverage: Optional[float]


@dataclass(frozen=True)
class AnalysisResult:
    """The single object a ReportRenderer consumes. Immutable (frozen
    dataclass) and pure data -- no method on this type may compute
    anything; see cv_pipeline.presentation.build_analysis_result for how
    it's assembled."""

    analysis_engine_version: str
    scoring_model_version: str
    front_photo: Optional[PhotoMetadata]
    profile_photo: Optional[PhotoMetadata]
    metrics: tuple[MetricPresentation, ...]
    psl: Optional[PSLResult]
    potential: Optional[PotentialScore]
    findings: tuple[Finding, ...]
    limitations: tuple[str, ...]  # methodology-level caveats that apply to the WHOLE analysis (e.g. Structural resting on 1 metric)
    warnings: tuple[str, ...]  # photo-level issues surfaced for visibility (e.g. profile roll not corrected, soft framing flags)
    annotations: tuple[Annotation, ...] = ()  # Phase 5B: the actual Annotation objects MetricPresentation.annotation_id refers to
    front_image: Optional[EmbeddedImage] = None  # Phase 5B: OPTIONAL, see EmbeddedImage docstring -- None by default (privacy default: no photo retained)
    profile_image: Optional[EmbeddedImage] = None
