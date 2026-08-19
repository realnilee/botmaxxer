"""Phase 5A renderer interface. A ReportRenderer's ONLY job is
render(AnalysisResult) -> RenderedReport -- it must never call
scoring_engine, metric_registry, or landmark/geometry code, never compute a
score/confidence/status, and never read anything the AnalysisResult doesn't
already carry. This is enforced by convention + tests (see
tests/test_report_renderer.py: PdfReportRenderer's module has no import of
cv_pipeline.scoring_engine), not by a runtime sandbox.

PdfReportRenderer ADAPTS AnalysisResult onto the existing, already-clean
report/pdf_report.py (ReportSection/MetricRow/build_pdf_report) -- that
renderer already computed nothing on its own (confirmed in the Phase 5A
audit), so this is a data-shape adapter, not a rewrite. The legacy
scripts/generate_sample_report.py path (which DOES compute its own scores
via the pre-Phase-2 cv_pipeline.scoring) is untouched and keeps working.

HtmlReportRenderer (Phase 5B) delegates to cv_pipeline.html_report.build_html
-- a real, standalone-HTML implementation, no longer a stub. It writes the
same string to output_path AND returns it via RenderedReport.content, so
callers that only want the in-memory string (e.g. tests) don't need to read
the file back.

PHASE 9 -- PDF annotation parity. `report/pdf_report.py`'s own docstring
already says `ReportSection.image_bgr` is "already annotated with numbered
markers" -- i.e. that renderer was ALWAYS designed to receive a pre-drawn
image plus a flat marker list for CLICKABLE hit-regions only (confirmed by
reading `ClickableImage.draw()`: it never draws a line or a visible number
itself, only `canv.linkRect` invisible hit-regions -- the legacy
`report/annotate.py` did the actual `cv2.line`/`cv2.circle` drawing BEFORE
building a ReportSection). So the correct adapter-only fix is: draw each
metric's existing `Annotation` (points/lines/region_points -- already
resolved geometry, computed once by cv_pipeline.annotation, never
recomputed here) onto a decoded copy of `AnalysisResult.front_image`/
`profile_image` with plain cv2 calls, and hand `report/pdf_report.py`
exactly the pre-annotated-image + marker-list shape it already expects.
`report/pdf_report.py` itself needed ZERO changes -- see docs/06_face_engine_
redesign.md sec.21 for why an adapter-only fix was possible.

A local `_PdfMarker` (not `report.annotate.Marker`) is used deliberately:
`report/annotate.py` transitively imports `cv_pipeline.landmarks`, which
imports mediapipe -- pulling that into `report_renderer.py` would violate
the same "renderer never touches the measurement stack, not even
transitively" rule already enforced for html_report.py (Phase 5B). `Marker`
in `report/pdf_report.py` is consumed by pure duck typing (`ClickableImage`
only ever reads `.number`/`.anchor_px`, confirmed by reading its source) --
`_PdfMarker` is structurally identical, so no import is needed at all.
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np

from cv_pipeline.presentation_types import AnalysisResult, Annotation, EmbeddedImage, MetricPresentation
from cv_pipeline.scoring_types import Finding
from report.pdf_report import MetricRow, ReportSection, build_pdf_report


@dataclass(frozen=True)
class RenderedReport:
    format: str  # "pdf" | "html"
    output_path: Path | None  # both renderers write to disk; None only if a future in-memory-only format is added
    metadata: dict
    content: Optional[str] = None  # in-memory copy of the rendered text (HTML string) -- None for binary formats like PDF


class ReportRenderer(Protocol):
    def render(self, result: AnalysisResult, output_path: Path) -> RenderedReport: ...


_EVIDENCE_TIER_TO_LEGACY_LABEL = {"strong": "strong", "moderate": "moderate", "weak": "weak", "folklore": "folklore"}

# Phase 9: same 3-way visual convention report/annotate.py already used
# (MARKER_COLOR / POPULAR_COLOR), keyed off MetricPresentation's own
# scored/experimental flags -- no metric_registry import needed, these
# fields already live on the presentation object.
_SCORED_COLOR = (60, 60, 235)  # BGR red-orange -- matches legacy MARKER_COLOR
_INFORMATIONAL_COLOR = (200, 60, 190)  # BGR pink/magenta -- matches legacy POPULAR_COLOR
_EXPERIMENTAL_COLOR = (0, 165, 255)  # BGR orange
_MAX_COORDINATE = 1.0e6  # generous bound (no real photo is remotely this large) -- see module docstring's malformed-coordinate handling


def _annotation_color(metric: MetricPresentation) -> tuple[int, int, int]:
    if metric.experimental:
        return _EXPERIMENTAL_COLOR
    if not metric.scored:
        return _INFORMATIONAL_COLOR
    return _SCORED_COLOR


def _metric_row(metric, *, marker_number: Optional[int] = None) -> MetricRow:
    value = f"{metric.raw_value:.2f}{metric.unit}" if metric.raw_value is not None else "нет данных"
    note_parts = []
    if metric.experimental:
        note_parts.append("экспериментальная метрика — не входит в оценку")
    elif not metric.scored:
        note_parts.append("информационная метрика — не входит в оценку")
    if metric.confidence_note:
        note_parts.append(metric.confidence_note)
    if metric.interpretation:
        note_parts.append(metric.interpretation)
    return MetricRow(
        name=f"{metric.display_name} [{metric.status}, confidence={metric.confidence}]",
        value=value,
        evidence=_EVIDENCE_TIER_TO_LEGACY_LABEL.get(metric.evidence_tier, "weak"),
        note=" ".join(note_parts),
        marker_number=marker_number,
    )


@dataclass(frozen=True)
class _PdfMarker:
    """Structurally identical to report.annotate.Marker in the two fields
    report/pdf_report.py's ClickableImage actually reads (.number,
    .anchor_px) -- a local duplicate instead of an import, see module
    docstring for why importing the real Marker would leak mediapipe into
    this renderer transitively."""

    number: int
    anchor_px: tuple[float, float]


def _finite_point(x: float, y: float) -> Optional[tuple[float, float]]:
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if abs(x) > _MAX_COORDINATE or abs(y) > _MAX_COORDINATE:
        return None
    return (x, y)


def _decode_embedded_image(image: Optional[EmbeddedImage]) -> Optional[np.ndarray]:
    """Inverse of cv_pipeline.presentation._encode_image_data_uri. Returns
    None (never raises) for a missing or malformed data_uri -- a corrupted
    embedded image must degrade to 'no photo in this section', not crash
    the whole PDF."""
    if image is None:
        return None
    try:
        header, _, encoded = image.data_uri.partition(",")
        if not header.startswith("data:image/") or "base64" not in header:
            return None
        raw = base64.b64decode(encoded)
        array = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(array, cv2.IMREAD_COLOR)
        return decoded
    except Exception:
        return None


def _draw_annotation(canvas: np.ndarray, annotation: Annotation, color: tuple[int, int, int]) -> Optional[tuple[float, float]]:
    """Draws EXACTLY the geometry `annotation` already carries (points/
    lines/region_points, resolved once by cv_pipeline.annotation) onto
    `canvas` with plain cv2 calls -- no coordinate is computed here, only
    validated (finite, sane magnitude) and cast to int for cv2. Returns the
    representative anchor point for this metric's numbered badge, or None
    if nothing could be safely drawn (e.g. every point was non-finite) --
    the caller must not assign a marker number in that case.

    The only visualization_type-specific branch (region -> filled polygon
    via convex hull) mirrors the SAME single special case html_report.py
    already has for SVG rendering -- every other visualization_type (angle/
    offset/ratio/axis/anything future) is handled by the identical generic
    line+point drawing below, so an unrecognized type never needs its own
    branch and never crashes -- it just draws whatever points/lines it has.
    """
    points_by_name: dict[str, tuple[float, float]] = {}
    for p in annotation.points:
        pt = _finite_point(p.x, p.y)
        if pt is not None:
            points_by_name[p.name] = pt
    for p in annotation.region_points:
        pt = _finite_point(p.x, p.y)
        if pt is not None:
            points_by_name.setdefault(p.name, pt)

    if not points_by_name:
        return None

    if annotation.visualization_type == "region" and len(annotation.region_points) >= 3:
        hull_points = [points_by_name[p.name] for p in annotation.region_points if p.name in points_by_name]
        if len(hull_points) >= 3:
            try:
                hull_input = np.array([[int(x), int(y)] for x, y in hull_points], dtype=np.int32)
                hull = cv2.convexHull(hull_input)
                cv2.polylines(canvas, [hull], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            except Exception:
                pass

    for name_a, name_b in annotation.lines:
        a, b = points_by_name.get(name_a), points_by_name.get(name_b)
        if a is None or b is None:
            continue
        try:
            cv2.line(canvas, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 3, cv2.LINE_AA)
        except Exception:
            continue

    for x, y in points_by_name.values():
        try:
            cv2.circle(canvas, (int(x), int(y)), 5, color, -1, cv2.LINE_AA)
        except Exception:
            continue

    anchor_name = annotation.points[0].name if annotation.points else (annotation.region_points[0].name if annotation.region_points else None)
    if anchor_name is not None and anchor_name in points_by_name:
        return points_by_name[anchor_name]
    return next(iter(points_by_name.values()))


def _draw_number_badge(canvas: np.ndarray, number: int, at: tuple[float, float], color: tuple[int, int, int]) -> None:
    """Visible numbered badge burned into the pixels -- report/pdf_report.py's
    ClickableImage only creates an INVISIBLE clickable hit-region (confirmed
    by reading ClickableImage.draw(): it calls canv.linkRect only, never
    draws a number itself), so without this the photo would have no visible
    marker at all, just dead-looking clickable areas. Small, deliberate
    duplication of report/annotate.py's _draw_number_badge -- see module
    docstring for why importing that module is not an option here."""
    try:
        x, y = int(at[0]), int(at[1])
    except (ValueError, OverflowError):
        return
    radius = 22
    cv2.circle(canvas, (x, y), radius, (255, 255, 255), -1)
    cv2.circle(canvas, (x, y), radius, color, 3)
    text = str(number)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(canvas, text, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)


def _summary_section(result: AnalysisResult) -> ReportSection:
    rows: list[MetricRow] = []
    if result.psl is not None and result.psl.score_0_100 is not None:
        rows.append(MetricRow(
            "Facial Aesthetic Score", f"{result.psl.score_0_100:.1f}/100", "moderate",
            f"PSL tier: {result.psl.tier_label} (community-style: {result.psl.community_tier_label}) -- confidence {result.psl.confidence:.2f}",
        ))
        for cs in result.psl.facial_aesthetic_score.category_scores:
            score_text = f"{cs.score_0_100:.1f}/100" if cs.score_0_100 is not None else "недостаточно данных"
            rows.append(MetricRow(
                cs.category, score_text, "moderate",
                f"confidence={cs.confidence:.2f} coverage={cs.coverage:.2f} status={cs.status} "
                f"metrics={', '.join(cs.contributing_metric_ids) or '-'}",
            ))
    else:
        rows.append(MetricRow("Facial Aesthetic Score", "недостаточно данных", "weak", "см. limitations/warnings ниже"))

    if result.potential is not None and result.potential.current_score is not None:
        rows.append(MetricRow(
            "Potential (modelled)", f"{result.potential.current_score:.1f} -> {result.potential.achievable_score:.1f}",
            "weak", "оценочный потолок по modifiable-метрикам, не гарантия результата",
        ))

    free_text = list(result.limitations) + list(result.warnings)
    return ReportSection(title="Итог", rows=rows, free_text=free_text, headline_score=result.psl.score_0_100 if result.psl else None)


# Phase 17: Finding.title_key/description_key are internal lookup keys --
# cv_pipeline/interpretation.py's own docstring calls them "lookup keys for
# a future localized text-template layer", never meant to reach a user
# directly. This IS that layer. Added HERE, not in interpretation.py, to
# keep that module's documented single responsibility intact ("this module
# only classifies and ranks; it does not render text") -- the same split
# cv_pipeline/recommendations.py (Phase 14) already established for the
# recommendation-summary use case, which this mirrors in spirit (severity
# -> neutral Russian sentence, optionally extended with the metric's own
# MetricPresentation.interpretation) without importing from it: that module
# renders "priority/strength" copy for a curated top-3 list, this renders
# EVERY finding including "neutral" (which recommendations.py never
# handles, since neutral findings are never a candidate there) -- close
# enough in spirit to share the pattern, different enough in shape (a
# third, neutral branch; per-row instead of top-N) that duplicating this
# small a mapping is clearer than threading a cross-module dependency
# between two independent presentation adapters for it.
_FINDING_TYPE_LABEL_RU = {
    "strength": "Сильная сторона",
    "weakness": "Зона внимания",
    "neutral": "В пределах нормы",
}
_FINDING_WEAKNESS_TEXT_RU = {
    "high": "Показатель заметно ниже остальных — зона повышенного внимания.",
    "medium": "Показатель ниже среднего уровня — есть пространство для улучшения.",
    "low": "Показатель немного ниже остальных.",
}
_FINDING_STRENGTH_TEXT_RU = {
    "high": "Один из самых сильных показателей в этой оценке.",
    "medium": "Заметная сильная сторона — показатель выше среднего уровня.",
    "low": "Показатель немного выше остальных.",
}
_FINDING_NEUTRAL_TEXT_RU = "Показатель в пределах обычного диапазона — не сильная сторона и не зона внимания."
# Only reached for a finding.type/severity value outside the known enum --
# cannot happen from real build_findings output (FindingType/FindingSeverity
# are closed Literals), only from adversarial/hand-built input; still must
# never surface a raw key, see module docstring's malformed-input handling.
_FINDING_TEXT_FALLBACK_RU = "Подробное описание для этого показателя недоступно."


def _finding_display_text(finding: Finding, metric: Optional[MetricPresentation]) -> tuple[str, str]:
    """(title, description) in real Russian -- never finding.title_key/
    description_key. `metric` is looked up by finding.metric_id in the
    caller (result.metrics); None only for a finding whose metric_id has no
    matching MetricPresentation, which should not happen from real
    AnalysisResult data but must degrade to a readable fallback rather than
    crash or show the bare metric_id/type/severity to the user."""
    if metric is not None:
        title = metric.display_name
    else:
        title = finding.metric_id.replace("_", " ").strip().capitalize() or "Показатель"

    if finding.type == "weakness":
        sentence = _FINDING_WEAKNESS_TEXT_RU.get(finding.severity, _FINDING_TEXT_FALLBACK_RU)
    elif finding.type == "strength":
        sentence = _FINDING_STRENGTH_TEXT_RU.get(finding.severity, _FINDING_TEXT_FALLBACK_RU)
    elif finding.type == "neutral":
        sentence = _FINDING_NEUTRAL_TEXT_RU
    else:
        sentence = _FINDING_TEXT_FALLBACK_RU

    if metric is not None and metric.interpretation:
        sentence = f"{sentence} {metric.interpretation}".strip()
    return title, sentence


def _findings_row(finding: Finding, metric: Optional[MetricPresentation]) -> MetricRow:
    title, description = _finding_display_text(finding, metric)
    note_parts = [description]
    if finding.confidence_note:
        note_parts.append(finding.confidence_note)
    return MetricRow(
        name=title,
        value=_FINDING_TYPE_LABEL_RU.get(finding.type, "Показатель"),
        evidence="moderate",
        note=" ".join(note_parts),
    )


def _findings_section(result: AnalysisResult) -> ReportSection:
    metrics_by_id = {m.metric_id: m for m in result.metrics}
    rows = [_findings_row(f, metrics_by_id.get(f.metric_id)) for f in result.findings]
    return ReportSection(title="Ключевые наблюдения", rows=rows)


def _metrics_section(result: AnalysisResult) -> ReportSection:
    """No-annotation fallback -- byte-for-byte the pre-Phase-9 behavior,
    kept as the exact rendering used whenever there is nothing to split by
    view (e.g. result.metrics is empty, or no metric has a resolvable
    Annotation) so the empty/degenerate-result regression tests
    (tests/test_report_renderer.py) keep seeing identical output."""
    rows = [_metric_row(m) for m in result.metrics]
    return ReportSection(title="Измерения", rows=rows)


def _photo_metrics_section(
    title: str, entries: list[tuple[MetricPresentation, Optional[Annotation]]], embedded_image: Optional[EmbeddedImage]
) -> ReportSection:
    """One metric = one Annotation = its own drawn geometry + its own
    marker number -- entries are processed strictly one at a time; nothing
    here reads Annotation.dependency_group_id or otherwise merges two
    metrics' geometry, even when they share a group (e.g. nasolabial_angle
    + e_line_upper_lip + e_line_lower_lip each still get their own
    independent lines/points and their own marker number)."""
    canvas = _decode_embedded_image(embedded_image)
    rows: list[MetricRow] = []
    markers: list[_PdfMarker] = []
    next_number = 1
    for metric, annotation in entries:
        marker_number = None
        if canvas is not None and annotation is not None:
            anchor = _draw_annotation(canvas, annotation, _annotation_color(metric))
            if anchor is not None:
                marker_number = next_number
                next_number += 1
                _draw_number_badge(canvas, marker_number, anchor, _annotation_color(metric))
                markers.append(_PdfMarker(number=marker_number, anchor_px=anchor))
        rows.append(_metric_row(metric, marker_number=marker_number))
    return ReportSection(title=title, image_bgr=canvas, markers=markers, rows=rows)  # type: ignore[arg-type]


def _metrics_sections(result: AnalysisResult) -> list[ReportSection]:
    """Splits result.metrics into (front-annotated, profile-annotated,
    everything else) so each photo-backed section can carry its OWN image +
    markers -- report/pdf_report.py's ReportSection only supports one
    image_bgr per section, so metrics whose Annotation.view differs cannot
    share a section without mixing coordinate spaces (explicitly forbidden,
    see module docstring). A metric with no resolvable Annotation (no
    annotation_id, or annotation_id not present in result.annotations --
    e.g. golden_ratio_face/nose_mouth_width_ratio, which Phase 6A left
    without annotations on purpose) falls into the image-less 'other'
    bucket -- same as its pre-Phase-9 rendering, nothing lost, no crash."""
    if not result.metrics:
        return [_metrics_section(result)]

    annotations_by_id = {a.annotation_id: a for a in result.annotations}
    front: list[tuple[MetricPresentation, Optional[Annotation]]] = []
    profile: list[tuple[MetricPresentation, Optional[Annotation]]] = []
    other: list[tuple[MetricPresentation, Optional[Annotation]]] = []

    for metric in result.metrics:
        annotation = annotations_by_id.get(metric.annotation_id) if metric.annotation_id else None
        if annotation is None:
            other.append((metric, None))
        elif annotation.view == "front":
            front.append((metric, annotation))
        elif annotation.view == "profile":
            profile.append((metric, annotation))
        else:
            other.append((metric, annotation))

    sections: list[ReportSection] = []
    if front:
        sections.append(_photo_metrics_section("Измерения — анфас", front, result.front_image))
    if profile:
        sections.append(_photo_metrics_section("Измерения — профиль", profile, result.profile_image))
    if other:
        sections.append(ReportSection(title="Измерения — прочее", rows=[_metric_row(m) for m, _a in other]))
    return sections


class PdfReportRenderer:
    """render() reads ONLY AnalysisResult -- no scoring_engine/metric_registry/
    landmark import anywhere in this class."""

    def render(self, result: AnalysisResult, output_path: Path) -> RenderedReport:
        sections = [_summary_section(result), _findings_section(result), *_metrics_sections(result)]
        build_pdf_report(sections, output_path)
        return RenderedReport(format="pdf", output_path=output_path, metadata={"sections": len(sections)})


class HtmlReportRenderer:
    """render() reads ONLY AnalysisResult -- see cv_pipeline.html_report's
    module docstring for the same no-scoring-imports guarantee, enforced by
    the same static AST test as this class."""

    def render(self, result: AnalysisResult, output_path: Path) -> RenderedReport:
        from cv_pipeline.html_report import build_html

        html_text = build_html(result)
        output_path.write_text(html_text, encoding="utf-8")
        return RenderedReport(format="html", output_path=output_path, metadata={}, content=html_text)
