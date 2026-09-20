"""Phase 5B standalone HTML report builder.

build_html(result: AnalysisResult) -> str is the only entry point a renderer
needs. PURE VIEW CODE: reads AnalysisResult (and the Annotation/
MetricPresentation/PSLResult/PotentialScore/Finding types nested inside it)
and nothing else. Deliberately does NOT import cv_pipeline.scoring_engine,
cv_pipeline.metric_registry, cv_pipeline.reference_points, or
cv_pipeline.landmarks -- enforced by tests/test_report_renderer.py's static
AST check on this file, same as report_renderer.py.

No external CSS/JS/fonts/CDN -- everything (including any embedded photo,
see presentation_types.EmbeddedImage) is inlined so the output file opens
standalone, offline, from disk.

Security: every piece of text that ultimately came from measurement/scoring
data (display names, notes, limitation/warning strings, finding text) is
passed through html.escape() before being placed in the document -- see
tests/test_report_renderer.py's escaping tests.

Phase 19: findings were previously rendered from Finding.title_key/
description_key directly -- internal lookup keys never meant to reach a
user (see cv_pipeline/interpretation.py's own docstring), the same bug
Phase 17 found and fixed in report_renderer.py's PDF path. Fixed here the
same way: a small closed type/severity -> Russian sentence mapping
(_FINDING_*_TEXT_RU below), duplicated rather than imported from
report_renderer.py -- this module stays a fully independent, pure view
module (see architecture note above), matching the existing precedent of
report_renderer.py's own small duplication vs. cv_pipeline/recommendations.py
for the same kind of mapping.
"""
from __future__ import annotations

import html
import math
from typing import Callable, Optional

from cv_pipeline.lang import IS_EN, t
from cv_pipeline.presentation_types import Annotation, AnalysisResult, AnnotationPoint, EmbeddedImage, MetricPresentation
from cv_pipeline.recommendations import RecommendationItem, RecommendationResult, generate_recommendations
from cv_pipeline.ru_labels import psl_tier_label_ru
from cv_pipeline.scoring_types import Finding

_MODIFIABILITY_LABEL_RU = {
    "modifiable": "можно изменить (уход/образ жизни)", "partially_modifiable": "частично изменяемо",
    "non_modifiable": "анатомическая особенность, не меняется",
}
_CATEGORY_LABEL_RU = {"structural": "Структура", "harmony": "Гармония", "presentation": "Подача"}
# Phase 27 sec.8: short, plain-language explanation shown under each
# category name -- explicit product instruction: "не делать длинные научные
# абзацы", one or two sentences, no methodology jargon.
_CATEGORY_DESCRIPTION_RU = {
    "structural": "Оценивает выраженность и пропорции челюсти, подбородка, скул и других структурных особенностей лица.",
    "harmony": "Показывает, насколько отдельные черты лица согласованы между собой и образуют визуально сбалансированную композицию.",
    "presentation": "Отражает подачу — уход за кожей и то, что реально можно улучшить без вмешательства в саму структуру лица.",
}
# Phase 27 sec.6: PSL tier "severity" word shown as its own small eyebrow
# label above the community alias (e.g. "ВЫСОКИЙ УРОВЕНЬ" above "Chad") --
# a coarser 4-band grouping of the 8 neutral tiers, purely for that eyebrow
# text; scoring itself is untouched, still driven by the 8-band config.PSL_TIERS.
_TIER_SEVERITY_LABEL_RU = {
    "very_low": "низкий уровень", "low": "низкий уровень",
    "below_average": "ниже среднего", "average": "средний уровень",
    "above_average": "выше среднего", "high": "высокий уровень",
    "very_high": "высокий уровень", "exceptional": "исключительный уровень",
}


def _esc(value: Optional[str]) -> str:
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _fmt_num(value: Optional[float], digits: int = 1) -> str:
    if value is None or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------------------
# SVG annotation rendering
# ---------------------------------------------------------------------------

def _order_polygon_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Angular sort around the centroid -- turns an unordered (or index-
    ordered, not perimeter-ordered) point set into a non-self-intersecting
    polygon outline. Pure math, no geometry-library dependency, safe for a
    roughly star-shaped set like a face-oval or a small perimeter
    approximation."""
    if len(points) < 3:
        return points
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def _render_annotation_svg(annotation: Annotation, embedded_image: Optional[EmbeddedImage]) -> tuple[str, float, float]:
    """Returns (svg_markup, view_w, view_h) -- the caller needs the
    viewBox size again to size the lightbox-fullscreen copy correctly."""
    all_points = list(annotation.points) + list(annotation.region_points)
    if not all_points:
        return '<p class="annotation-empty">Визуализация недоступна.</p>', 0.0, 0.0

    if embedded_image is not None:
        view_w, view_h = embedded_image.width, embedded_image.height
        background = f'<image href="{_esc(embedded_image.data_uri)}" x="0" y="0" width="{view_w}" height="{view_h}" />'
    else:
        xs = [p.x for p in all_points]
        ys = [p.y for p in all_points]
        pad = max(20.0, (max(xs) - min(xs) + max(ys) - min(ys)) * 0.15)
        min_x, max_x = min(xs) - pad, max(xs) + pad
        min_y, max_y = min(ys) - pad, max(ys) + pad
        view_w, view_h = max_x - min_x, max_y - min_y
        # translate points into the schematic's local coordinate space --
        # label_ru is carried over (Phase 23 fix: this used to construct a
        # bare AnnotationPoint(name, x, y), silently dropping the label
        # whenever there was no embedded photo, i.e. every historical/
        # schematic-fallback render).
        all_points = [AnnotationPoint(p.name, p.x - min_x, p.y - min_y, p.label_ru) for p in all_points]
        background = f'<rect x="0" y="0" width="{view_w:.1f}" height="{view_h:.1f}" class="annotation-bg" />'

    points_by_name = {p.name: p for p in all_points}
    # scale-independent stroke/marker/font sizing -- a close-up crop (a few
    # hundred px across) and a full embedded photo (thousands of px across)
    # must both read clearly, not just the fixed-photo-resolution case.
    view_scale = max(view_w, view_h) / 800.0 if max(view_w, view_h) > 0 else 1.0
    point_r = max(3.0, 5.0 * view_scale)
    font_size = max(11.0, 15.0 * view_scale)

    elements = [background]

    if annotation.visualization_type == "region" and annotation.region_points:
        region_coords = _order_polygon_points([(p.x, p.y) for p in points_by_name.values() if p.name.startswith(("oval_", "approx_"))])
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in region_coords)
        elements.append(f'<polygon points="{poly}" class="annotation-region conf-{_esc(annotation.confidence)}" />')

    line_roles = annotation.line_roles if len(annotation.line_roles) == len(annotation.lines) else ()
    for i, (a_name, b_name) in enumerate(annotation.lines):
        a, b = points_by_name.get(a_name), points_by_name.get(b_name)
        if a is None or b is None:
            continue
        role = line_roles[i] if line_roles else "primary"
        elements.append(
            f'<line x1="{a.x:.1f}" y1="{a.y:.1f}" x2="{b.x:.1f}" y2="{b.y:.1f}" '
            f'class="annotation-line annotation-line-{_esc(role)} conf-{_esc(annotation.confidence)}" />'
        )

    # Phase 24 fix: points closer together than ~12x their own radius (e.g.
    # the 4 eye-corner points canthal_tilt/eye_spacing_ratio draw -- two
    # points ~40-60px apart within ONE eye, verified via a real headless-
    # Chrome screenshot to overlap into unreadable text under the old fixed
    # "always up-and-right" placement) alternate to "below-left" instead,
    # so two nearby labels don't render on top of each other. A real
    # collision-avoidance layout engine would be overkill for the 2-4
    # points any single annotation ever has -- this greedy alternation is
    # enough for that scale and was verified visually, not just asserted.
    collision_radius = point_r * 12.0
    annotation_center_x = sum(pp.x for pp in points_by_name.values()) / len(points_by_name)
    placed_label_anchors: list[tuple[float, float]] = []
    for p in annotation.points:
        pt = points_by_name[p.name]
        elements.append(f'<circle cx="{pt.x:.1f}" cy="{pt.y:.1f}" r="{point_r:.1f}" class="annotation-point conf-{_esc(annotation.confidence)}" />')
        if pt.label_ru:
            near_existing = any(
                (pt.x - ax) ** 2 + (pt.y - ay) ** 2 < collision_radius ** 2 for ax, ay in placed_label_anchors
            )
            # Push away from the annotation's own horizontal center (not
            # just up/down) -- e.g. the two INNER eye-corner points sit on
            # opposite sides of the midline but close together, so pushing
            # each one further toward its OWN side keeps them apart even
            # though up/down alternation alone (points-of-the-same-eye
            # case) doesn't separate them.
            pushed_right = pt.x >= annotation_center_x
            dx = point_r * 1.6 if pushed_right else -point_r * 1.6
            anchor = "start" if pushed_right else "end"
            dy = -point_r * 1.6 if not near_existing else point_r * 3.2
            lx, ly = pt.x + dx, pt.y + dy
            placed_label_anchors.append((pt.x, pt.y))
            elements.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="{font_size:.1f}" class="annotation-label" text-anchor="{anchor}" '
                f'paint-order="stroke" stroke="var(--card-bg)" stroke-width="3">{_esc(pt.label_ru)}</text>'
            )

    svg_body = "".join(elements)
    svg = (
        f'<svg viewBox="0 0 {view_w:.1f} {view_h:.1f}" class="annotation-svg" role="img" '
        f'aria-label="Визуализация измерения: {_esc(annotation.label)}">{svg_body}</svg>'
    )
    return svg, view_w, view_h


# Phase 23 sec.9: plain-language value line under each annotation, e.g.
# "Гониальный угол = 121.1°" or "Δ = 4.2% от длины лица" -- so the number
# the metric produced is visible right next to the picture that produced
# it, not just buried in the card's separate raw-value line above.
def _annotation_value_line(m: MetricPresentation) -> str:
    if m.raw_value is None:
        return ""
    unit_ru = {"degrees": "°", "ratio": "", "std-dev": ""}.get(m.unit, "")
    if m.unit == "ratio":
        return f"{_esc(m.display_name)} = {_fmt_num(m.raw_value, 3)}"
    return f"{_esc(m.display_name)} = {_fmt_num(m.raw_value, 1)}{unit_ru}"


_LIGHTBOX_ID_COUNTER = {"n": 0}


def _annotation_card(annotation: Annotation, embedded_image: Optional[EmbeddedImage], metric: Optional[MetricPresentation] = None) -> str:
    svg, view_w, view_h = _render_annotation_svg(annotation, embedded_image)
    if view_w <= 0:
        return f'<div class="annotation-card">{svg}</div>'
    _LIGHTBOX_ID_COUNTER["n"] += 1
    uid = f"ann-{_LIGHTBOX_ID_COUNTER['n']}"
    value_line = _annotation_value_line(metric) if metric is not None else ""
    value_html = f'<p class="annotation-value">{value_line}</p>' if value_line else ""
    return f"""<div class="annotation-card">
  <button type="button" class="annotation-zoom-trigger" data-lightbox-target="{uid}" aria-label="Открыть изображение крупнее">
    {svg}
  </button>
  <template id="{uid}">{svg}</template>
  <p class="annotation-caption">{_esc(annotation.label)}</p>
  {value_html}
</div>"""


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _render_header(result: AnalysisResult) -> str:
    # Phase 19: matches report/pdf_report.py's own default document title
    # ("Отчёт по внешности") exactly -- both formats now agree on what the
    # report is actually called.
    # Phase 20 sec.8: the disclaimer previously read "Это не медицинская
    # консультация и не диагноз" -- a clinical-consultation framing the
    # user explicitly disliked. Replaced with a neutral statement of what
    # the report actually is (photo-derived visual/aesthetic metrics) and
    # what affects it (photo quality/angle/conditions), with no medical or
    # diagnostic language at all -- not softened wording of the same claim,
    # a genuinely different, narrower claim that doesn't need "not a
    # diagnosis" framing because it never implied one.
    return f"""
<header class="report-header">
  <h1>Отчёт по внешности</h1>
  <p class="header-meta">Движок {_esc(result.analysis_engine_version)} &middot; Модель оценки {_esc(result.scoring_model_version)}</p>
  <p class="header-disclaimer" role="note">Отчёт отражает визуальные и эстетические показатели, рассчитанные по фотографии. Результат зависит от качества, ракурса и условий съёмки.</p>
</header>
"""


def _render_overall(result: AnalysisResult) -> str:
    psl = result.psl
    if psl is None or psl.score_0_100 is None:
        return """
<section class="card overall-card" aria-labelledby="overall-heading">
  <h2 id="overall-heading">Эстетическая оценка лица</h2>
  <p class="insufficient-data">Недостаточно данных для расчёта итоговой оценки.</p>
</section>
"""
    # Phase 21 (explicit product instruction, reversing an earlier draft of
    # this same phase): psl.community_tier_label (Sub3/Sub5/LTN/MTN/HTN/
    # Chadlite/Chad/Adam, or the Phase 27 female LTF/MTF/HTF/Stacylite/Stacy/Eve
    # set -- see cv_pipeline/config.py's PSLTier docstring) IS shown, not
    # instead of the neutral tier_label -- user explicitly asked for the
    # community alias to stay visible. Phase 27 sec.6: moved out of the
    # inline "(...)" parenthetical into its own visually separate block --
    # score number, then a distinct tier block below it (severity eyebrow +
    # community alias as its own headline), not "72.6 (Chad)" as one line.
    tier_ru = _esc(psl_tier_label_ru(psl.tier_label))
    severity_ru = _esc(_TIER_SEVERITY_LABEL_RU.get(psl.tier_label, tier_ru))
    community = getattr(psl, "community_tier_label", "") or ""
    # community_tier_label MUST be shown ALONGSIDE the neutral tier_ru, never
    # instead of it (Phase 21 product instruction, still true) -- the
    # community alias (if any) is the big headline, tier_ru is a smaller
    # caption right under it; with no community alias (neutral/low-confidence
    # sex detection), tier_ru alone is the headline.
    community_line = f'<p class="tier-community-name">{_esc(community)}</p>' if community else ""
    tier_block = f"""
    <div class="tier-block">
      <p class="tier-severity">{severity_ru.upper()}</p>
      {community_line}
      <p class="tier-name">{tier_ru}</p>
    </div>"""
    # the user's own front photo, shown as a small portrait alongside the
    # score so the overall card reads as "your result", not an abstract
    # number -- reuses the SAME EmbeddedImage already produced for the
    # per-metric annotation backgrounds (see image_for()/EmbeddedImage in
    # build_html and _render_annotation_svg above), no new encoding path.
    # None whenever the report wasn't generated with embed_images=True or
    # was reconstructed from history (front_image is always stripped before
    # persisting, see telegram_bot/services.py::_strip_embedded_images) --
    # the portrait is simply omitted rather than showing a placeholder.
    portrait_html = (
        f'<img class="overall-portrait" src="{_esc(result.front_image.data_uri)}" alt="Ваше фото" width="{result.front_image.width}" height="{result.front_image.height}" />'
        if result.front_image is not None
        else ""
    )
    return f"""
<section class="card overall-card" aria-labelledby="overall-heading">
  <h2 id="overall-heading">Эстетическая оценка лица</h2>
  <div class="overall-score-row">
    {portrait_html}
    <div class="score-block">
      <p class="score-eyebrow">PSL SCORE</p>
      <div class="score-number reveal-score">{_fmt_num(psl.score_0_100)}<span class="score-scale">/100</span></div>
    </div>
    {tier_block}
  </div>
  <p class="overall-confidence">Уверенность в оценке: {_confidence_readout(psl.confidence)}</p>
</section>
"""


def _confidence_readout(value: Optional[float]) -> str:
    if value is None:
        return "н/д"
    pct = f"{value * 100:.0f}%"
    return f'<span class="confidence-readout">{pct}</span>'


def _render_categories(result: AnalysisResult) -> str:
    if result.psl is None:
        return ""
    metrics_by_id = {m.metric_id: m for m in result.metrics}
    cards = []
    for i, cs in enumerate(result.psl.facial_aesthetic_score.category_scores):
        # (bugfix while touching this code) score_text used to get a bare
        # "/100" suffix appended even for the "недостаточно данных" text --
        # only a real number gets the /100 scale marker.
        score_text = f'{_fmt_num(cs.score_0_100)}<span class="score-scale">/100</span>' if cs.score_0_100 is not None else '<span class="insufficient-data">недостаточно данных</span>'
        # Phase 27 sec.7: no raw metric_id joins in user-facing text -- shown
        # (if at all) as real Russian display names via MetricPresentation,
        # never the internal identifier. contributing_metric_ids/coverage/
        # status stay available on the underlying PSLResult for developer
        # diagnostics -- just not rendered as jargon-y "Покрытие: 67%" here.
        contributing_names = [_esc(metrics_by_id[m].display_name) for m in cs.contributing_metric_ids if m in metrics_by_id]
        category_label = _esc(_CATEGORY_LABEL_RU.get(cs.category, cs.category))
        description = _esc(_CATEGORY_DESCRIPTION_RU.get(cs.category, ""))
        based_on = f'<p class="category-based-on">На основе: {", ".join(contributing_names)}</p>' if contributing_names else ""
        cards.append(f"""
    <div class="card category-card reveal-card" style="--reveal-delay: {i * 90}ms" aria-labelledby="cat-{_esc(cs.category)}-heading">
      <h3 id="cat-{_esc(cs.category)}-heading">{category_label}</h3>
      <p class="category-description">{description}</p>
      <p class="category-score">{score_text}</p>
      {based_on}
    </div>""")
    return f"""
<section class="categories-section" aria-labelledby="categories-heading">
  <h2 id="categories-heading">Основные категории</h2>
  <div class="card-grid">{"".join(cards)}</div>
</section>
"""


def _render_potential(result: AnalysisResult) -> str:
    p = result.potential
    if p is None or p.current_score is None:
        return ""
    delta = (p.achievable_score - p.current_score) if p.achievable_score is not None else None
    metrics_by_id = {m.metric_id: m for m in result.metrics}
    modifiable_names = [_esc(metrics_by_id[m].display_name) for m in p.modifiable_metric_ids if m in metrics_by_id]
    modifiable = ", ".join(modifiable_names) or "нет поддерживаемых изменяемых показателей в этой оценке"
    return f"""
<section class="card potential-card" aria-labelledby="potential-heading">
  <h2 id="potential-heading">Потенциал (модельная оценка)</h2>
  <div class="potential-row">
    <div><span class="potential-label">Сейчас</span><span class="potential-value">{_fmt_num(p.current_score)}</span></div>
    <div class="potential-arrow" aria-hidden="true">&rarr;</div>
    <div><span class="potential-label">Потенциал</span><span class="potential-value">{_fmt_num(p.achievable_score)}</span></div>
    <div><span class="potential-label">Δ</span><span class="potential-value">{_fmt_num(delta) if delta is not None else "—"}</span></div>
  </div>
  <p class="potential-note">Модельная оценка потенциала учитывает только поддерживаемые изменяемые показатели ({modifiable}). Не гарантированный и не прогнозируемый результат.</p>
</section>
"""


# Phase 19: mirrors cv_pipeline/report_renderer.py's Phase 17 fix exactly
# (same closed FindingType/FindingSeverity enum, same Russian sentences) --
# see this module's docstring for why it's a local duplicate, not an import.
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
# cannot happen from real build_findings output (closed Literals), only from
# adversarial/hand-built input; must still never surface a raw key.
_FINDING_TEXT_FALLBACK_RU = "Подробное описание для этого показателя недоступно."


def _finding_display_text(finding: Finding, metric: Optional[MetricPresentation]) -> tuple[str, str]:
    """(title, description) in real Russian -- never finding.title_key/
    description_key. See cv_pipeline.report_renderer._finding_display_text,
    which this mirrors."""
    if metric is not None:
        title = metric.display_name
    else:
        title = finding.metric_id.replace("_", " ").strip().capitalize() or t("Показатель", "Metric")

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


def _render_findings(result: AnalysisResult) -> str:
    if not result.findings:
        return ""
    metrics_by_id = {m.metric_id: m for m in result.metrics}
    rows = []
    for f in result.findings:
        title, description = _finding_display_text(f, metrics_by_id.get(f.metric_id))
        type_label = _FINDING_TYPE_LABEL_RU.get(f.type, t("Показатель", "Metric"))
        rows.append(f"""
    <li class="finding finding-{_esc(f.type)} severity-{_esc(f.severity)}">
      <span class="finding-type-badge">{_esc(type_label)}</span>
      <span class="finding-title">{_esc(title)}</span>
      <span class="finding-desc">{_esc(description)}</span>
      <span class="finding-confidence">{_esc(f.confidence_note)}</span>
    </li>""")
    return f"""
<section class="card findings-card" aria-labelledby="findings-heading">
  <h2 id="findings-heading">Ключевые наблюдения</h2>
  <ul class="findings-list">{"".join(rows)}</ul>
</section>
"""


def _score_html(m: MetricPresentation) -> str:
    if m.normalized_score is not None:
        return f'<span class="metric-score">{_fmt_num(m.normalized_score)}/100</span>'
    # Phase 23 sec.11: a bare "не оценивается" reads as "something went
    # wrong" -- distinguishing WHY a metric has no score (deliberately
    # informational vs. explicitly experimental/unvalidated) is a wording
    # fix only, no metric moves in or out of Score by this change.
    if m.experimental:
        return '<span class="metric-score metric-score-none">Экспериментально — не входит в оценку</span>'
    return '<span class="metric-score metric-score-none">Информационный показатель — не влияет на итоговый Score</span>'


def _unit_suffix_ru(unit: str) -> str:
    return {"degrees": "°", "ratio": "", "std-dev": ""}.get(unit, f" {unit}" if unit else "")


def _reference_range_html(m: MetricPresentation) -> str:
    """Phase 27 sec.5: 'Ваш результат: X / Оптимальный диапазон: Y-Z' --
    ONLY when a real ReferenceRange backs this metric (MetricPresentation.
    reference_low/high, sourced from MetricDefinition.reference). Never
    fabricated: a metric with no reference (e.g. facial_thirds, midface_ratio
    -- see metric_registry.py, no evidence-backed range exists for these)
    shows no range line at all, not a fake one."""
    if m.reference_low is None or m.reference_high is None:
        return ""
    suffix = _unit_suffix_ru(m.unit)
    digits = 3 if m.unit == "ratio" else 1
    low_s, high_s = _fmt_num(m.reference_low, digits), _fmt_num(m.reference_high, digits)
    return f'<p class="metric-reference">Оптимальный диапазон: {low_s}&ndash;{high_s}{suffix}</p>'


def _your_result_html(m: MetricPresentation) -> str:
    if m.raw_value is None:
        return '<p class="metric-your-result">Ваш результат: нет данных</p>'
    suffix = _unit_suffix_ru(m.unit)
    digits = 3 if m.unit == "ratio" else 1
    return f'<p class="metric-your-result">Ваш результат: {_fmt_num(m.raw_value, digits)}{suffix}</p>'


# Phase 27 sec.7: plain-language caveat for a degraded measurement, shown
# INSTEAD OF the removed evidence-tier/confidence/status badge row (which
# read as internal QA tooling, not user-facing copy -- explicit product
# instruction to strip evidence tier / developer confidence terminology /
# calibration status labels from the user view while keeping them available
# in the underlying data for developer/test use, see MetricPresentation.
# evidence_tier/confidence, still populated, just not rendered here).
# m.confidence_note (MetricResult.notes) is ALREADY a real, specific,
# plain-Russian sentence when non-empty (e.g. "фото близко к порогу
# качества") -- shown as-is; this dict only covers the STATUS itself for
# the rarer case a status is degraded with no specific note attached.
_STATUS_CAVEAT_RU = {
    "occluded": "Точность этого измерения снижена — часть контура перекрыта (например, волосами).",
    "low_confidence": "Измерение менее надёжно, чем обычно, для этого конкретного фото.",
    "experimental": "Метод измерения пока не полностью проверен.",
}


def _metric_row(m: MetricPresentation, annotations_by_id: dict[str, Annotation], embedded_image: Optional[EmbeddedImage]) -> str:
    score_html = _score_html(m)
    annotation = annotations_by_id.get(m.annotation_id) if m.annotation_id else None
    annotation_html = _annotation_card(annotation, embedded_image, m) if annotation is not None else '<p class="annotation-unavailable">Визуальная аннотация недоступна для этой метрики.</p>'
    interpretation_html = f'<p class="metric-interpretation">{_esc(m.interpretation)}</p>' if m.interpretation else ""
    note_html = f'<p class="metric-note">{_esc(m.confidence_note)}</p>' if m.confidence_note else ""
    if not note_html and m.status in _STATUS_CAVEAT_RU:
        note_html = f'<p class="metric-note">{_esc(_STATUS_CAVEAT_RU[m.status])}</p>'
    return f"""
  <article class="card metric-card reveal-card" aria-labelledby="metric-{_esc(m.metric_id)}-heading">
    <h4 id="metric-{_esc(m.metric_id)}-heading">{_esc(m.display_name)}</h4>
    <div class="metric-values">{score_html}</div>
    {_your_result_html(m)}
    {_reference_range_html(m)}
    <p class="metric-modifiability">{_esc(_MODIFIABILITY_LABEL_RU.get(m.modifiability, m.modifiability))}</p>
    {interpretation_html}
    {note_html}
    {annotation_html}
  </article>"""


# Phase 21 sec.8/9: result.limitations/.warnings are produced by
# cv_pipeline/presentation.py::_build_limitations_and_warnings -- a
# FORBIDDEN file this phase must not edit. That function's own source was
# read (not guessed) to build this table: it has exactly two STATIC
# (never-interpolated) limitation strings, one static warning string, and
# two small templates ("<view>: <already-Russian soft_flag text>" and
# "<view> photo was rejected at stage '<stage>': <reasons>", the latter
# structurally unreachable from any AnalysisResult that actually reaches
# this renderer -- handlers.py never sends/saves a result with a rejected
# photo -- but translated anyway for defensive correctness, same "never a
# raw leak, even on a path that shouldn't happen" standard as everywhere
# else in this renderer). This is a presentation-layer TRANSLATION of
# already-decided text, not a re-derivation of WHAT limitations apply --
# the same non-hacky boundary already established for PSL tiers/Finding
# text, not the "dirty adapter" workaround the phase explicitly forbids.
_LIMITATION_TEXT_RU = {
    "Potential estimate is based only on currently supported modifiable metrics -- it is a modelled "
    "ceiling, not a guaranteed or predicted outcome.": (
        "Оценка потенциала учитывает только поддерживаемые изменяемые показатели — это модельный "
        "потолок, не гарантированный и не прогнозируемый результат."
    ),
    "Structural category currently rests on a single core metric (gonial_angle) -- its weight (45%) "
    "reflects a product decision about how much structure should matter, not the number of independent "
    "skeletal measurements behind it.": (
        "Категория «Структура» сейчас опирается всего на один основной показатель (гониальный угол) — "
        "её вес (45%) отражает продуктовое решение о значимости структуры, а не число независимых "
        "измерений скелета."
    ),
}
_WARNING_TEXT_RU = {
    "Profile roll correction is not applied (no reliable single-photo method exists for a pure profile "
    "view) -- profile-derived measurements assume an approximately upright head position.": (
        "Коррекция наклона для профиля не применяется (нет надёжного способа сделать это по одному "
        "фото) — измерения по профилю предполагают примерно вертикальное положение головы."
    ),
}
_VIEW_LABEL_RU = {"front": "анфас", "profile": "профиль"}
# Mirrors telegram_bot/services.py's _STAGE_LABELS_RU exactly -- small
# local duplicate, not an import (telegram_bot -> cv_pipeline is the wrong
# direction anyway; this renderer must stay independent, see module docstring).
_REJECTION_STAGE_LABEL_RU = {
    "quality": "качество фото", "face_detection": "лицо не найдено",
    "angle_mismatch": "неверный ракурс", "excessive_tilt": "сильный наклон",
}


def _translate_limitation(text: str) -> str:
    return _LIMITATION_TEXT_RU.get(text, text)  # PSL_DISCLAIMER_RU is already Russian -- falls through unchanged


def _translate_warning(text: str) -> str:
    if text in _WARNING_TEXT_RU:
        return _WARNING_TEXT_RU[text]
    for view_key, view_label in _VIEW_LABEL_RU.items():
        soft_flag_prefix = f"{view_key}: "
        if text.startswith(soft_flag_prefix):
            return f"{view_label}: {text[len(soft_flag_prefix):]}"  # the flag text itself is already Russian
        reject_prefix = f"{view_key} photo was rejected at stage '"
        if text.startswith(reject_prefix):
            stage, _, reasons = text[len(reject_prefix):].partition("': ")
            stage_label = _REJECTION_STAGE_LABEL_RU.get(stage, stage)
            return t(
                f"{view_label}: фото отклонено на этапе «{stage_label}» — {reasons}",
                f"{view_label}: photo rejected at stage “{stage_label}” — {reasons}",
            )
    return text


def _render_limitations(result: AnalysisResult) -> str:
    if not result.limitations and not result.warnings:
        return ""
    lim_items = "".join(f"<li>{_esc(_translate_limitation(l))}</li>" for l in result.limitations)
    warn_items = "".join(f"<li>{_esc(_translate_warning(w))}</li>" for w in result.warnings)
    lim_block = f'<h3>Ограничения</h3><ul>{lim_items}</ul>' if result.limitations else ""
    warn_block = f'<h3>Предупреждения</h3><ul>{warn_items}</ul>' if result.warnings else ""
    return f"""
<section class="card limitations-card" aria-labelledby="limitations-heading">
  <h2 id="limitations-heading">Ограничения и предупреждения</h2>
  {lim_block}
  {warn_block}
</section>
"""


def _render_methodology() -> str:
    # Phase 20 sec.8: the old last bullet ("This report is not a medical,
    # dental, or surgical assessment and does not constitute a diagnosis")
    # is dropped, not reworded -- see _render_header's docstring for why a
    # narrower claim doesn't need that framing at all. The remaining
    # bullets are unchanged in MEANING (methodology honesty about PSL/
    # confidence/coverage/informational-experimental scope), only translated.
    return """
<section class="card methodology-card" aria-labelledby="methodology-heading">
  <h2 id="methodology-heading">Методология</h2>
  <ul>
    <li>PSL-уровень (и его community-алиас в скобках, например «Chad» или «HTN») — внутренняя продуктовая классификация этой системы, не внешний калиброванный или научный стандарт привлекательности.</li>
    <li>Уверенность (высокая / средняя / низкая, либо процент на уровне категории или итоговой оценки) отражает, насколько надёжно значение удалось измерить по присланным фото — она никогда не умножается на саму оценку.</li>
    <li>Покрытие отражает, какая часть предполагаемого набора измерений реально дала пригодный результат.</li>
    <li>Дополнительные и экспериментальные показатели показаны для полноты картины и прозрачности, но не влияют на итоговую оценку.</li>
    <li>Результат зависит от качества фото, ракурса и условий съёмки.</li>
  </ul>
</section>
"""


_CSS = """
:root {
  --bg: #f7f7fb; --card-bg: #ffffff; --text: #1a1a2e; --muted: #6b7280; --border: #e5e7eb;
  --accent: #4338ca; --ok: #15803d; --warn: #c2650a; --bad: #b91c1c;
  --conf-high: #15803d; --conf-medium: #c2650a; --conf-low: #b91c1c;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #14141f; --card-bg: #1e1e2e; --text: #eceefc; --muted: #a1a1b5; --border: #33334a; }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 0 1rem 3rem; background: var(--bg); color: var(--text); font-family: -apple-system, "Segoe UI", Roboto, sans-serif; line-height: 1.5; }
main { max-width: 1100px; margin: 0 auto; }
h1, h2, h3, h4 { line-height: 1.25; }
h1 { font-size: 1.8rem; margin: 1rem 0 0.25rem; }
h2 { font-size: 1.3rem; margin: 0 0 0.75rem; }
h3 { font-size: 1.05rem; }
h4 { font-size: 1rem; margin: 0 0 0.4rem; }
.report-header { padding-top: 1rem; }
.header-meta { color: var(--muted); font-size: 0.85rem; margin: 0.1rem 0; }
.header-disclaimer { font-size: 0.85rem; color: var(--muted); font-style: italic; }
.card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; }
.card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }
.overall-score-row { display: flex; align-items: center; gap: 2rem; flex-wrap: wrap; }
.overall-portrait { width: 84px; height: 84px; border-radius: 12px; object-fit: cover; border: 1px solid var(--border); flex-shrink: 0; }
.score-block { display: flex; flex-direction: column; gap: 0.1rem; }
.score-eyebrow { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; color: var(--muted); margin: 0; }
.score-number { font-size: 3rem; font-weight: 700; color: var(--accent); line-height: 1; }
.score-scale { font-size: 1.1rem; color: var(--muted); font-weight: 400; }
/* Phase 27 sec.6: PSL tier as its OWN visually distinct block -- not
   "72.6 (Chad)" inline text. A left divider separates it from the score
   number; severity is a small eyebrow, the community alias (if any) is the
   big headline, and the neutral tier name is always shown too (Phase 21
   requirement -- see _render_overall). */
.tier-block { padding-left: 1.5rem; border-left: 2px solid var(--border); display: flex; flex-direction: column; gap: 0.1rem; }
.tier-severity { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; color: var(--muted); margin: 0; }
.tier-community-name { font-size: 1.9rem; font-weight: 700; color: var(--accent); margin: 0; line-height: 1.1; }
.tier-name { font-size: 0.95rem; color: var(--muted); margin: 0; }
.overall-confidence { font-size: 0.82rem; color: var(--muted); margin: 0.9rem 0 0; }
.category-description { font-size: 0.85rem; color: var(--muted); margin: 0 0 0.5rem; }
.category-score { font-size: 2rem; font-weight: 700; margin: 0.25rem 0; }
.category-based-on { font-size: 0.78rem; color: var(--muted); margin: 0.4rem 0 0; }
.insufficient-data { color: var(--warn); font-weight: 600; }
.metric-card { display: flex; flex-direction: column; gap: 0.4rem; }
.metric-values { display: flex; align-items: baseline; gap: 0.75rem; }
.metric-score { font-size: 1.4rem; font-weight: 700; }
.metric-score-none { font-size: 0.95rem; font-weight: 500; color: var(--muted); }
.metric-your-result { font-size: 0.9rem; color: var(--text); margin: 0; }
.metric-reference { font-size: 0.82rem; color: var(--muted); margin: 0; }
.metric-modifiability, .metric-interpretation, .metric-note { font-size: 0.82rem; color: var(--muted); margin: 0; }
.dependency-group { border-left: 3px solid var(--accent); padding-left: 0.75rem; margin-bottom: 1rem; }
.dependency-group-note { font-size: 0.8rem; color: var(--accent); margin: 0 0 0.5rem; }
.annotation-card { margin-top: 0.4rem; }
.annotation-svg { width: 100%; height: auto; max-height: 220px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); }
.annotation-bg { fill: color-mix(in srgb, var(--accent) 6%, var(--card-bg)); }
.annotation-caption { font-size: 0.75rem; color: var(--muted); margin: 0.2rem 0 0; }
.annotation-value { font-size: 0.85rem; color: var(--text); font-weight: 600; margin: 0.15rem 0 0; }
.annotation-unavailable { font-size: 0.78rem; color: var(--muted); font-style: italic; }
.annotation-point { fill: var(--accent); }
.annotation-point.conf-low { fill: var(--conf-low); }
.annotation-point.conf-medium { fill: var(--conf-medium); }
.annotation-label { fill: var(--text); font-family: -apple-system, "Segoe UI", Roboto, sans-serif; }
/* Phase 23 sec.9: distinguishable line roles -- "arm"/"primary" (the actual
   measured segment) stays solid+bold; "reference" (baseline/denominator)
   is dashed+thinner so it visually reads as context, not the measurement
   itself; "perpendicular" (E-line offset) is a short dotted tick. */
.annotation-line { stroke: var(--accent); stroke-width: 3; }
.annotation-line-arm, .annotation-line-primary { stroke-width: 4; }
.annotation-line-reference { stroke-dasharray: 8 6; stroke-width: 2.5; opacity: 0.75; }
.annotation-line-perpendicular { stroke-dasharray: 2 4; stroke-width: 2.5; stroke: var(--warn); }
.annotation-line.conf-low { stroke: var(--conf-low); }
.annotation-line.conf-medium { stroke: var(--conf-medium); }
.annotation-region { fill: color-mix(in srgb, var(--accent) 20%, transparent); stroke: var(--accent); stroke-width: 2; }
.annotation-zoom-trigger { display: block; width: 100%; padding: 0; border: none; background: none; cursor: zoom-in; }
.annotation-zoom-trigger:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.annotation-zoom-trigger template { display: none; }
#lightbox-overlay { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.85); z-index: 1000; padding: 3vh 3vw; cursor: zoom-out; }
#lightbox-overlay.open { display: flex; align-items: center; justify-content: center; }
#lightbox-overlay svg { max-width: 100%; max-height: 94vh; cursor: default; background: var(--card-bg); border-radius: 8px; }
#lightbox-close { position: fixed; top: 1.2rem; right: 1.5rem; z-index: 1001; background: none; border: none; color: #fff; font-size: 2rem; line-height: 1; cursor: pointer; padding: 0.25rem 0.6rem; }
.potential-row { display: flex; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
.potential-label { display: block; font-size: 0.75rem; color: var(--muted); }
.potential-value { font-size: 1.5rem; font-weight: 700; }
.potential-arrow { font-size: 1.5rem; color: var(--muted); }
.potential-note { font-size: 0.82rem; color: var(--muted); margin-top: 0.6rem; }
.findings-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 0.5rem; }
.finding { border: 1px solid var(--border); border-radius: 8px; padding: 0.5rem 0.75rem; display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: baseline; }
.finding-strength { border-left: 4px solid var(--ok); }
.finding-weakness { border-left: 4px solid var(--bad); }
.finding-neutral { border-left: 4px solid var(--muted); }
.finding-type-badge { text-transform: uppercase; font-size: 0.7rem; font-weight: 700; color: var(--muted); }
.finding-title { font-weight: 600; }
.finding-desc { color: var(--muted); font-size: 0.85rem; }
.finding-confidence { font-size: 0.75rem; color: var(--muted); margin-left: auto; }
.section-note { color: var(--muted); font-size: 0.85rem; }
.recommendations-card h3 { margin: 1rem 0 0.5rem; }
.recommendations-card h3:first-of-type { margin-top: 0.25rem; }
.recommendation-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 0.5rem; }
.recommendation-item { border: 1px solid var(--border); border-radius: 8px; padding: 0.5rem 0.75rem; }
.recommendation-item-head { display: flex; justify-content: space-between; align-items: baseline; gap: 0.5rem; }
.recommendation-title { font-weight: 600; }
.recommendation-score { color: var(--muted); font-size: 0.85rem; }
.recommendation-desc { color: var(--muted); font-size: 0.85rem; margin: 0.25rem 0 0; }
.limitations-card ul { margin: 0.25rem 0 0.75rem; padding-left: 1.2rem; font-size: 0.88rem; }
.methodology-card ul { padding-left: 1.2rem; font-size: 0.85rem; color: var(--muted); }
footer { text-align: center; color: var(--muted); font-size: 0.75rem; margin-top: 2rem; }
@media (max-width: 480px) {
  .score-number { font-size: 2.2rem; }
  .overall-score-row { gap: 0.75rem; }
  .overall-portrait { width: 64px; height: 64px; }
  .card { padding: 1rem; }
  .tier-block { padding-left: 1rem; }
}

/* Phase 27 sec.10: report reveal animations -- score counts/fades in,
   category and metric cards appear in a staggered sequence (via the
   --reveal-delay custom property set inline per card), tier block settles
   in just after the score. Deliberately simple (opacity+transform only, no
   JS-driven animation library) -- see module docstring for why this file
   stays pure HTML/CSS. Every rule lives inside the no-preference query, so
   a user with prefers-reduced-motion:reduce (the default for this query
   otherwise) sees the final state immediately with no animation at all --
   nothing here can affect layout or any computed value either way. */
@media (prefers-reduced-motion: no-preference) {
  .reveal-score { animation: reveal-rise 0.5s cubic-bezier(0.16, 1, 0.3, 1) both; }
  .tier-block { animation: reveal-fade 0.5s ease-out 0.15s both; }
  .reveal-card { animation: reveal-rise 0.45s cubic-bezier(0.16, 1, 0.3, 1) both; animation-delay: var(--reveal-delay, 0ms); }
  .overall-card { animation: reveal-fade 0.4s ease-out both; }
}
@keyframes reveal-rise {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes reveal-fade {
  from { opacity: 0; }
  to { opacity: 1; }
}
"""

# Phase 23 sec.10: HTML-only fullscreen viewer for annotation images -- each
# annotation is an inline SVG (vector, so this reuses the exact same markup
# at a larger size instead of a separate raster asset: "не ухудшать
# качество" is automatic, there is no second lossy copy to generate). No
# external library, no CDN -- matches this module's existing "everything
# inlined" constraint. PDF/Telegram delivery is untouched; per the phase's
# own explicit allowance, a non-interactive format honestly doesn't get an
# interactive viewer rather than a bolted-on approximation of one.
_LIGHTBOX_JS = """
(function () {
  var overlay = document.getElementById('lightbox-overlay');
  var closeBtn = document.getElementById('lightbox-close');
  if (!overlay || !closeBtn) return;

  function openFor(trigger) {
    var targetId = trigger.getAttribute('data-lightbox-target');
    var tpl = targetId ? document.getElementById(targetId) : null;
    if (!tpl) return;
    var existing = overlay.querySelector('svg');
    if (existing) existing.remove();
    var svg = tpl.content.firstElementChild.cloneNode(true);
    overlay.appendChild(svg);
    overlay.classList.add('open');
    closeBtn.focus();
  }

  function close() {
    overlay.classList.remove('open');
    var svg = overlay.querySelector('svg');
    if (svg) svg.remove();
  }

  document.addEventListener('click', function (event) {
    var trigger = event.target.closest ? event.target.closest('.annotation-zoom-trigger') : null;
    if (trigger) { openFor(trigger); return; }
    if (event.target === overlay) close();
  });
  closeBtn.addEventListener('click', close);
  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape') close();
  });
})();
"""


def build_html(result: AnalysisResult) -> str:
    annotations_by_id = {a.annotation_id: a for a in result.annotations}

    # per-metric embedded image resolved by the annotation's own view, so
    # front-view annotations overlay front_image and profile-view ones
    # overlay profile_image (never crossed).
    def image_for(metric: MetricPresentation) -> Optional[EmbeddedImage]:
        annotation = annotations_by_id.get(metric.annotation_id) if metric.annotation_id else None
        if annotation is None:
            return None
        return result.front_image if annotation.view == "front" else result.profile_image

    core_html = _render_core_metrics(result, annotations_by_id, image_for)
    info_html = _render_informational_metrics(result, annotations_by_id, image_for)
    exp_html = _render_experimental_metrics(result, annotations_by_id, image_for)
    # Phase 20 sec.5/18: recommendations are now rendered INSIDE the HTML
    # report -- generate_recommendations() is a pure function of the
    # AnalysisResult already sitting in front of us (no analyze_face, no
    # scoring, no I/O -- see cv_pipeline/recommendations.py's own module
    # docstring), the exact same computation telegram_bot/services.py's
    # build_recommendations() already calls. Calling it here means a
    # HISTORICAL AnalysisResult (reconstructed from SQLite, Phase 12) gets
    # its recommendations rendered identically to a fresh one with zero
    # changes needed in services.py/handlers.py's history-reopen path.
    recommendations_html = _render_recommendations(generate_recommendations(result))

    body = (
        _render_header(result)
        + _render_overall(result)
        + _render_categories(result)
        + _render_potential(result)
        + _render_findings(result)
        + recommendations_html
        + core_html
        + info_html
        + exp_html
        + _render_limitations(result)
        + _render_methodology()
        + '<footer>Отчёт сформирован автоматически по фотографии &middot; этот файл только показывает уже посчитанные данные.</footer>'
    )

    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Отчёт по внешности</title>
<style>{_CSS}</style>
</head>
<body>
<main>
{body}
</main>
<div id="lightbox-overlay" role="dialog" aria-modal="true" aria-label="Увеличенное изображение">
  <button type="button" id="lightbox-close" aria-label="Закрыть">&times;</button>
</div>
<script>
{_LIGHTBOX_JS}
</script>
</body>
</html>
"""


_RECOMMENDATION_EMPTY_PRIORITY_RU = "Явных зон повышенного внимания не выявлено."
_RECOMMENDATION_EMPTY_STRENGTH_RU = "Явных сильных сторон не выявлено."


def _render_recommendation_item(item: RecommendationItem) -> str:
    score_html = f'<span class="recommendation-score">{_fmt_num(item.current_score)}/100</span>' if item.current_score is not None else ""
    return f"""
    <li class="recommendation-item">
      <div class="recommendation-item-head"><span class="recommendation-title">{_esc(item.title)}</span>{score_html}</div>
      <p class="recommendation-desc">{_esc(item.description)}</p>
    </li>"""


def _render_recommendations(recommendations: RecommendationResult) -> str:
    """RecommendationItem.title/.description are ALREADY fully-resolved
    Russian text (MetricPresentation.display_name + a neutral severity
    sentence, see cv_pipeline/recommendations.py) -- generate_recommendations()
    itself skips any Finding whose metric_id has no matching MetricPresentation,
    so a raw metric_id structurally cannot reach this function. Always
    renders the section (even with 0 items on one/both sides) -- an empty
    priorities or strengths list gets an honest "none found" line, mirroring
    telegram_bot/recommendations_report.py's existing PDF pattern, rather
    than silently disappearing."""
    if recommendations.priorities:
        priorities_html = f'<ul class="recommendation-list">{"".join(_render_recommendation_item(i) for i in recommendations.priorities)}</ul>'
    else:
        priorities_html = f'<p class="section-note">{_RECOMMENDATION_EMPTY_PRIORITY_RU}</p>'
    if recommendations.strengths:
        strengths_html = f'<ul class="recommendation-list">{"".join(_render_recommendation_item(i) for i in recommendations.strengths)}</ul>'
    else:
        strengths_html = f'<p class="section-note">{_RECOMMENDATION_EMPTY_STRENGTH_RU}</p>'
    return f"""
<section class="card recommendations-card" aria-labelledby="recommendations-heading">
  <h2 id="recommendations-heading">🎯 Рекомендации</h2>
  <h3>Зоны внимания</h3>
  {priorities_html}
  <h3>💪 Сильные стороны</h3>
  {strengths_html}
</section>
"""


def _render_core_metrics(result: AnalysisResult, annotations_by_id: dict[str, Annotation], image_for: Callable[[MetricPresentation], Optional[EmbeddedImage]]) -> str:
    core = [m for m in result.metrics if m.scored]
    if not core:
        return ""
    grouped: dict[Optional[str], list[MetricPresentation]] = {}
    for m in core:
        annotation = annotations_by_id.get(m.annotation_id) if m.annotation_id else None
        group_id = annotation.dependency_group_id if annotation else None
        grouped.setdefault(group_id, []).append(m)

    blocks = []
    for group_id, members in grouped.items():
        cards = "".join(_metric_row(m, annotations_by_id, image_for(m)) for m in members)
        if group_id is not None and len(members) > 1:
            names = ", ".join(_esc(m.display_name) for m in members)
            blocks.append(f'<div class="dependency-group"><p class="dependency-group-note">Связанные измерения (используют общие опорные точки, учитываются как один взвешенный вклад в оценке): {names}</p><div class="card-grid">{cards}</div></div>')
        else:
            blocks.append(f'<div class="card-grid">{cards}</div>')

    return f"""
<section class="metrics-section" aria-labelledby="core-metrics-heading">
  <h2 id="core-metrics-heading">Основные показатели</h2>
  {"".join(blocks)}
</section>
"""


def _render_informational_metrics(result: AnalysisResult, annotations_by_id: dict[str, Annotation], image_for: Callable[[MetricPresentation], Optional[EmbeddedImage]]) -> str:
    info = [m for m in result.metrics if not m.scored and not m.experimental]
    if not info:
        return ""
    cards = "".join(_metric_row(m, annotations_by_id, image_for(m)) for m in info)
    return f"""
<section class="metrics-section" aria-labelledby="informational-heading">
  <h2 id="informational-heading">Дополнительные показатели</h2>
  <p class="section-note">Не входят в итоговую оценку — показаны для интереса и полноты картины, доказательность у каждого своя (см. бейдж под названием).</p>
  <div class="card-grid">{cards}</div>
</section>
"""


def _render_experimental_metrics(result: AnalysisResult, annotations_by_id: dict[str, Annotation], image_for: Callable[[MetricPresentation], Optional[EmbeddedImage]]) -> str:
    experimental = [m for m in result.metrics if m.experimental]
    if not experimental:
        return ""
    cards = "".join(_metric_row(m, annotations_by_id, image_for(m)) for m in experimental)
    return f"""
<section class="metrics-section" aria-labelledby="experimental-heading">
  <h2 id="experimental-heading">Экспериментальные показатели</h2>
  <p class="section-note">Метод измерения ещё не валидирован — не входит в итоговую оценку.</p>
  <div class="card-grid">{cards}</div>
</section>
"""


# The English report: swap the lookup tables above and localize the finished
# document -- see cv_pipeline/html_report_en.py. No-op for the Russian bot.
if IS_EN:
    from cv_pipeline import html_report_en as _html_report_en

    _html_report_en.apply_overrides(globals())
    _build_html_ru = build_html

    def build_html(result: AnalysisResult) -> str:  # noqa: F811 -- deliberate wrapper of the function above
        return _html_report_en.localize_html(_build_html_ru(result))
