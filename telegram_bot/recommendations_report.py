"""Phase 14: PDF adapter for RecommendationResult -- the SAME "adapter, not
rewrite" pattern telegram_bot/comparison_report.py (Phase 13) already
established: builds ReportSection/MetricRow and calls the EXISTING
report/pdf_report.py::build_pdf_report (untouched -- the same renderer
cv_pipeline.report_renderer.PdfReportRenderer already uses for the main
report).

ARCHITECTURAL NOTE (Phase 14 sec.15/26): recommendations are rendered as
their OWN, separate PDF rather than an in-place extra section spliced into
PdfReportRenderer's output. PdfReportRenderer.render() builds its
`sections` list entirely from its own PRIVATE (_-prefixed) helper functions
with no public seam for a caller to extend it, and both
cv_pipeline/report_renderer.py and report/pdf_report.py are on this phase's
forbidden-to-modify list. Reaching into report_renderer.py's private
section builders from here to splice in one more section would be exactly
the kind of workaround Phase 14 sec.26 explicitly asks to STOP and report
instead of doing quietly -- a second, standalone PDF sent alongside the
main report is not a new pattern, it's the same one Phase 13 already used
for the comparison report. See docs/06_face_engine_redesign.md sec.26 for
the full note (flagged there as a known architectural tradeoff, not a
silent workaround).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from cv_pipeline.presentation_types import AnalysisResult
from cv_pipeline.lang import t
from cv_pipeline.recommendations import RecommendationItem, RecommendationResult
from report.pdf_report import MetricRow, ReportSection, build_pdf_report

REPORT_TITLE = t("Рекомендации", "Recommendations")


def _fmt_score(score: Optional[float]) -> str:
    return f"{score:.0f}/100" if score is not None else t("н/д", "n/a")


def _row(item: RecommendationItem) -> MetricRow:
    return MetricRow(name=item.title, value=_fmt_score(item.current_score), evidence=item.evidence_tier, note=item.description)


def _summary_section(analysis: AnalysisResult, recommendations: RecommendationResult) -> ReportSection:
    score = analysis.psl.score_0_100 if analysis.psl is not None else None
    tier = analysis.psl.tier_label if analysis.psl is not None else None
    free_text = [
        f"PSL: {tier or t('н/д', 'n/a')}",
        t(
            f"Приоритетных зон: {recommendations.total_priority_candidates} · "
            f"сильных сторон: {recommendations.total_strength_candidates}",
            f"Priority areas: {recommendations.total_priority_candidates} · "
            f"strengths: {recommendations.total_strength_candidates}",
        ),
    ]
    return ReportSection(title=REPORT_TITLE, headline_score=score, free_text=free_text)


def _priorities_section(recommendations: RecommendationResult) -> ReportSection:
    rows = [_row(item) for item in recommendations.priorities]
    free_text = [] if rows else [t("Явных зон повышенного внимания не выявлено.", "No clear priority areas found.")]
    return ReportSection(title=t("🎯 Приоритетные зоны внимания", "🎯 Priority areas"), rows=rows, free_text=free_text)


def _strengths_section(recommendations: RecommendationResult) -> ReportSection:
    rows = [_row(item) for item in recommendations.strengths]
    free_text = [] if rows else [t("Явных сильных сторон не выявлено.", "No clear strengths found.")]
    return ReportSection(title=t("💪 Сильные стороны", "💪 Strengths"), rows=rows, free_text=free_text)


def render_recommendations_report(
    analysis: AnalysisResult, recommendations: RecommendationResult, output_path: Path,
) -> Path:
    sections = [
        _summary_section(analysis, recommendations),
        _priorities_section(recommendations),
        _strengths_section(recommendations),
    ]
    build_pdf_report(sections, output_path, title=REPORT_TITLE)
    return output_path
