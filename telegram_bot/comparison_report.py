"""Phase 13: PDF adapter for ComparisonResult -- structurally the same kind
of adapter cv_pipeline/report_renderer.py already is for AnalysisResult:
this module computes nothing (no scoring, no new metric interpretation),
it only shapes already-computed ComparisonResult/MetricChange data into the
existing report/pdf_report.py primitives (ReportSection, MetricRow,
build_pdf_report) -- the SAME renderer PdfReportRenderer uses, not a
rewrite of it (see docs/06_face_engine_redesign.md sec.25).

Photos: if both sides have an embedded image for a given view (front /
profile), they are placed SIDE BY SIDE via a plain resize + hstack -- no
face alignment, no landmark-based warping, no overlay. If either side is
missing that view's photo, the section falls back to a "Фото недоступно"
text note instead of failing the whole PDF.
"""
from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from cv_pipeline.presentation_types import AnalysisResult, EmbeddedImage
from cv_pipeline.lang import t
from cv_pipeline.ru_labels import psl_tier_label_ru
from report.pdf_report import MetricRow, ReportSection, build_pdf_report
from telegram_bot.comparison import ComparisonResult, MetricChange

REPORT_TITLE = t("Сравнение оценок", "Ratings comparison")

_STATUS_LABELS_RU = {
    "improved": t("Улучшилось", "Improved"),
    "worsened": t("Ухудшилось", "Got worse"),
    "unchanged": t("Без изменений", "Unchanged"),
    "unavailable": t("Недоступно для сравнения", "Not available for comparison"),
}

_SIDE_BY_SIDE_HEIGHT_PX = 700


def _format_date(created_at_iso: str) -> str:
    try:
        return datetime.fromisoformat(created_at_iso).strftime(t("%d.%m.%Y", "%Y-%m-%d"))
    except ValueError:
        return created_at_iso


def _fmt_value(value: Optional[float], unit: str) -> str:
    if value is None:
        return t("нет данных", "no data")
    return f"{value:.2f}{unit}" if unit else f"{value:.2f}"


def _fmt_score(value: Optional[float]) -> str:
    return f"{value:.1f}" if value is not None else t("н/д", "n/a")


def _summary_section(comparison: ComparisonResult, older_created_at: str, newer_created_at: str) -> ReportSection:
    old_date, new_date = _format_date(older_created_at), _format_date(newer_created_at)
    if comparison.old_score is not None and comparison.new_score is not None:
        headline_verdict = f"{_fmt_score(comparison.old_score)} → {_fmt_score(comparison.new_score)}  ({comparison.score_delta:+.1f})"
    else:
        headline_verdict = t("недостаточно данных для сравнения оценки", "not enough data to compare the scores")
    free_text = [
        f"{old_date} vs {new_date}",
        f"PSL: {psl_tier_label_ru(comparison.old_psl_tier)} → {psl_tier_label_ru(comparison.new_psl_tier)}",
        t(
            f"Показателей улучшилось: {comparison.improved_count} · "
            f"без изменений: {comparison.unchanged_count} · "
            f"ухудшилось: {comparison.worsened_count} · "
            f"недоступно: {comparison.unavailable_count}",
            f"Metrics improved: {comparison.improved_count} · "
            f"unchanged: {comparison.unchanged_count} · "
            f"got worse: {comparison.worsened_count} · "
            f"unavailable: {comparison.unavailable_count}",
        ),
    ]
    return ReportSection(
        title=REPORT_TITLE, headline_score=comparison.new_score, headline_verdict=headline_verdict, free_text=free_text,
    )


def _metric_row(change: MetricChange) -> MetricRow:
    label = _STATUS_LABELS_RU.get(change.status, change.status)
    name = f"{change.display_name} [{label}]"
    value = f"{_fmt_value(change.old_raw_value, change.unit)} → {_fmt_value(change.new_raw_value, change.unit)}"
    if change.raw_delta is not None:
        note = f"Δ {change.raw_delta:+.2f}{change.unit}"
    else:
        note = t("метрика недоступна в одной из оценок", "metric unavailable in one of the ratings")
    return MetricRow(name=name, value=value, evidence=change.evidence_tier, note=note)


def _metrics_section(comparison: ComparisonResult) -> ReportSection:
    rows = [_metric_row(change) for change in comparison.metric_changes]
    return ReportSection(title=t("Детальное сравнение показателей", "Detailed metric comparison"), rows=rows)


def _decode_embedded_image(image: Optional[EmbeddedImage]) -> Optional[np.ndarray]:
    """Same shape as cv_pipeline.report_renderer's private decoder -- kept
    as a small local copy rather than an import so this module (like
    report_renderer.py itself) never needs to reach into another renderer's
    internals; never raises, degrades to None on any malformed input."""
    if image is None:
        return None
    try:
        header, _, encoded = image.data_uri.partition(",")
        if not header.startswith("data:image/") or "base64" not in header:
            return None
        raw = base64.b64decode(encoded)
        array = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(array, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _side_by_side(old_img: Optional[np.ndarray], new_img: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Plain resize-to-common-height + horizontal stack -- NOT alignment:
    no landmarks, no warping, no overlay. See module docstring."""
    if old_img is None or new_img is None:
        return None

    def _resize(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        scale = _SIDE_BY_SIDE_HEIGHT_PX / h
        return cv2.resize(img, (max(1, int(w * scale)), _SIDE_BY_SIDE_HEIGHT_PX))

    left, right = _resize(old_img), _resize(new_img)
    gap = np.full((_SIDE_BY_SIDE_HEIGHT_PX, 12, 3), 255, dtype=np.uint8)
    return np.hstack([left, gap, right])


def _photo_section(title: str, older_image: Optional[EmbeddedImage], newer_image: Optional[EmbeddedImage]) -> ReportSection:
    composite = _side_by_side(_decode_embedded_image(older_image), _decode_embedded_image(newer_image))
    if composite is None:
        return ReportSection(title=title, free_text=[t("Фото недоступно", "Photo unavailable")])
    return ReportSection(title=title, image_bgr=composite, free_text=[t("Слева — более старая оценка, справа — более новая.", "Left — the older rating, right — the newer one.")])


def render_comparison_report(
    comparison: ComparisonResult,
    *,
    older_result: AnalysisResult,
    newer_result: AnalysisResult,
    older_created_at: str,
    newer_created_at: str,
    output_path: Path,
) -> Path:
    sections = [
        _summary_section(comparison, older_created_at, newer_created_at),
        _metrics_section(comparison),
        _photo_section(t("Фото — анфас", "Photo — front"), older_result.front_image, newer_result.front_image),
        _photo_section(t("Фото — профиль", "Photo — profile"), older_result.profile_image, newer_result.profile_image),
    ]
    build_pdf_report(sections, output_path, title=REPORT_TITLE)
    return output_path
