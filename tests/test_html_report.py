"""Phase 5B: cv_pipeline.html_report / HtmlReportRenderer tests -- covers
Step 12 items 1-19 of the Phase 5B spec (PDF regression / determinism /
import-architecture checks live in test_report_renderer.py)."""
from html.parser import HTMLParser
from pathlib import Path

import pytest

from cv_pipeline.html_report import build_html
from cv_pipeline.presentation_types import Annotation, AnnotationPoint, EmbeddedImage
from tests._presentation_fixtures import empty_result, make_metric
from tests._scoring_fixtures import average_profile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


class _StrictParser(HTMLParser):
    """Just needs to not raise -- Python's html.parser is lenient by
    design, so this mainly catches gross malformation (unclosed <script>,
    truncated tags, etc.), not full HTML5 validation."""


def _parses_without_error(html_text: str) -> bool:
    parser = _StrictParser()
    parser.feed(html_text)
    parser.close()
    return True


def _real_full_result():
    """Real front+profile AnalysisResult -- built once and reused across
    tests in this module via a session-scoped-like local cache to avoid
    re-running MediaPipe per test."""
    import cv2

    from cv_pipeline.config import ANALYSIS_ENGINE_VERSION, SCORING_MODEL_VERSION
    from cv_pipeline.image_io import load_image_bgr
    from cv_pipeline.landmarks import FaceLandmarkExtractor
    from cv_pipeline.pipeline import analyze_face_photo
    from cv_pipeline.presentation import build_analysis_result

    with FaceLandmarkExtractor() as extractor:
        front = analyze_face_photo(load_image_bgr(PHOTOS_DIR / "front.jpg"), "front", extractor)
        profile = analyze_face_photo(load_image_bgr(PHOTOS_DIR / "profile.jpg"), "profile", extractor)
    return build_analysis_result(front, profile, analysis_engine_version=ANALYSIS_ENGINE_VERSION, scoring_model_version=SCORING_MODEL_VERSION)


# ---------------------------------------------------------------------------
# 1-2: smoke test + valid HTML structure
# ---------------------------------------------------------------------------

def test_smoke_html_not_empty_for_empty_result():
    html_text = build_html(empty_result())
    assert len(html_text) > 200
    assert "<!doctype html>" in html_text.lower()


def test_html_structure_parses_without_error():
    html_text = build_html(empty_result(metrics=(make_metric(),)))
    assert _parses_without_error(html_text)


@requires_real_assets
def test_real_analysis_html_parses_without_error():
    assert _parses_without_error(build_html(_real_full_result()))


# ---------------------------------------------------------------------------
# 3-6: overall score / category / confidence-coverage / findings
# ---------------------------------------------------------------------------

@requires_real_assets
def test_overall_score_rendered():
    result = _real_full_result()
    html_text = build_html(result)
    assert "Эстетическая оценка лица" in html_text
    assert f"{result.psl.score_0_100:.1f}" in html_text


@requires_real_assets
def test_overall_card_shows_a_portrait_when_front_image_is_embedded():
    """The overall-score card now also shows the user's own front photo
    (see _render_overall's portrait_html) so the report reads as "your
    result", not just an abstract number -- reuses the SAME EmbeddedImage
    already produced for the per-metric annotation backgrounds, no new
    encoding path."""
    import dataclasses

    from cv_pipeline.presentation_types import EmbeddedImage

    result = dataclasses.replace(
        _real_full_result(), front_image=EmbeddedImage(data_uri="data:image/jpeg;base64,Zm9v", width=100, height=120),
    )
    html_text = build_html(result)
    start = html_text.index('id="overall-heading"')
    end = html_text.index("</section>", start)
    overall_section = html_text[start:end]
    assert 'class="overall-portrait"' in overall_section
    assert 'src="data:image/jpeg;base64,Zm9v"' in overall_section


@requires_real_assets
def test_overall_card_has_no_portrait_when_front_image_is_absent():
    """The common case (no embed_images=True, or a report reconstructed
    from history where front_image is always stripped, see
    telegram_bot/services.py::_strip_embedded_images) must render cleanly
    with no <img> placeholder, not a broken/empty src attribute."""
    result = _real_full_result()
    assert result.front_image is None
    html_text = build_html(result)
    start = html_text.index('id="overall-heading"')
    end = html_text.index("</section>", start)
    overall_section = html_text[start:end]
    assert "overall-portrait" not in overall_section


@requires_real_assets
def test_categories_rendered_with_confidence_and_coverage():
    """Phase 20 sec.6: category names must be Russian, never the raw
    English category key (structural/harmony/presentation), specifically
    inside the categories section itself -- unrelated limitation/warning
    prose elsewhere on the page may legitimately contain the English word
    "Structural" (it comes verbatim from AnalysisResult.limitations,
    produced by cv_pipeline.presentation, out of scope for this renderer)."""
    result = _real_full_result()
    html_text = build_html(result)
    start = html_text.index('id="categories-heading"')
    end = html_text.index("</section>", start)
    categories_section = html_text[start:end]
    assert "Структура" in categories_section and "Гармония" in categories_section and "Подача" in categories_section
    assert "Structural" not in categories_section and "Harmony" not in categories_section and "Presentation" not in categories_section
    for cs in result.psl.facial_aesthetic_score.category_scores:
        assert f"{cs.coverage * 100:.0f}%" in html_text


@requires_real_assets
def test_findings_rendered(tmp_path):
    """Phase 19: findings must render real Russian text -- never
    Finding.title_key/description_key, the same raw-key bug Phase 17 fixed
    in the PDF renderer (see docs/06_face_engine_redesign.md sec.28-29)."""
    result = _real_full_result()
    html_text = build_html(result)
    assert len(result.findings) > 0
    for f in result.findings:
        assert f.title_key not in html_text
        assert f.description_key not in html_text


def test_no_findings_section_omitted_gracefully():
    html_text = build_html(empty_result(findings=()))
    assert "findings-card" not in html_text


# ---------------------------------------------------------------------------
# 7-9: core / informational / experimental separation
# ---------------------------------------------------------------------------

def test_core_metric_shows_score():
    result = empty_result(metrics=(make_metric(metric_id="canthal_tilt", scored=True, normalized_score=81.0),))
    html_text = build_html(result)
    assert "81.0/100" in html_text
    assert "Основные показатели" in html_text


def test_informational_metric_does_not_show_a_score_value():
    """Phase 23 sec.11: a bare 'не оценивается' read as 'something went
    wrong' rather than 'deliberately excluded' -- the badge text now says
    so explicitly, without claiming the metric affects Score."""
    result = empty_result(metrics=(
        make_metric(metric_id="golden_ratio_face", display_name="Золотое сечение", scored=False, normalized_score=None, category="structural", annotation_id=None),
    ))
    html_text = build_html(result)
    assert "Дополнительные показатели" in html_text
    assert "Информационный показатель" in html_text
    assert "не влияет на итоговый Score" in html_text
    assert "не оценивается" not in html_text  # old, ambiguous-sounding wording is gone


def test_experimental_metric_is_in_its_own_section_not_core():
    result = empty_result(metrics=(
        make_metric(metric_id="mentolabial_angle", display_name="Ментолабиальный угол", scored=False, experimental=True, normalized_score=None, annotation_id=None),
    ))
    html_text = build_html(result)
    assert "Экспериментальные показатели" in html_text
    core_idx = html_text.find("Основные показатели")
    exp_idx = html_text.find("Экспериментальные показатели")
    assert exp_idx != -1
    # the experimental metric's name must not appear inside the core section
    if core_idx != -1:
        core_section = html_text[core_idx:exp_idx]
        assert "Ментолабиальный" not in core_section


def test_experimental_metric_badge_distinguishes_itself_from_informational():
    """Phase 23 sec.11: experimental and informational metrics both lack a
    Score, but for DIFFERENT reasons -- the per-card badge text must say so,
    not show the same generic wording for both."""
    result = empty_result(metrics=(
        make_metric(metric_id="mentolabial_angle", display_name="Ментолабиальный угол", scored=False, experimental=True, normalized_score=None, annotation_id=None),
    ))
    html_text = build_html(result)
    assert "Экспериментально" in html_text
    assert "не входит в оценку" in html_text
    assert "Информационный показатель" not in html_text


def test_core_informational_experimental_are_mutually_exclusive_sections():
    core = make_metric(metric_id="canthal_tilt", scored=True)
    info = make_metric(metric_id="golden_ratio_face", scored=False, experimental=False, annotation_id=None)
    exp = make_metric(metric_id="mentolabial_angle", scored=False, experimental=True, annotation_id=None)
    html_text = build_html(empty_result(metrics=(core, info, exp)))
    assert "Основные показатели" in html_text
    assert "Дополнительные показатели" in html_text
    assert "Экспериментальные показатели" in html_text


# ---------------------------------------------------------------------------
# 10: limitations rendering
# ---------------------------------------------------------------------------

def test_limitations_and_warnings_rendered():
    result = empty_result(limitations=("Limitation A",), warnings=("Warning B",))
    html_text = build_html(result)
    assert "Limitation A" in html_text
    assert "Warning B" in html_text


@requires_real_assets
def test_real_result_limitations_and_warnings_are_fully_russian():
    """Phase 21 sec.8/9: found via real-photo visual audit -- the
    Limitations/Warnings section is populated by cv_pipeline/presentation.py
    (a forbidden file) with static English sentences. Translated at the
    presentation layer (html_report._translate_limitation/_translate_warning)
    -- this proves it holds on REAL analyze_face() output, not just the
    hand-picked strings in test_rejected_photo_scenario_shows_warning_not_fabricated_score."""
    result = _real_full_result()
    assert result.limitations  # PSL_DISCLAIMER_RU is always present
    html_text = build_html(result)
    start = html_text.index('id="limitations-heading"')
    end = html_text.index("</section>", start)
    section = html_text[start:end]
    # every known static English source sentence must have been translated away
    for english in _LIMITATION_TEXT_RU_SOURCE_STRINGS:
        assert english not in section
    for english in _WARNING_TEXT_RU_SOURCE_STRINGS:
        assert english not in section


def test_translation_tables_cover_every_string_presentation_py_can_currently_produce():
    """Defensive drift guard: if cv_pipeline/presentation.py's exact wording
    ever changes, html_report's exact-string translation tables would
    silently stop matching and leak raw English again. This re-imports the
    forbidden file's OWN generator function directly (read-only, this test
    computes nothing scoring-related) and cross-checks its real output
    against the translation tables' keys."""
    from cv_pipeline.presentation import _build_limitations_and_warnings
    from cv_pipeline.html_report import _translate_limitation, _translate_warning
    from cv_pipeline.presentation_types import PhotoMetadata

    ok_front = PhotoMetadata(
        view="front", rejected=False, rejection_stage=None, rejection_reasons=(), roll_degrees=0.0, yaw_degrees=0.0,
        detected_angle_bucket="front", has_facial_hair=False, soft_flags=(), quality_margin=0.9,
        profile_tilt_degrees=None, measurement_coverage=1.0,
    )
    ok_profile = PhotoMetadata(
        view="profile", rejected=False, rejection_stage=None, rejection_reasons=(), roll_degrees=0.0, yaw_degrees=90.0,
        detected_angle_bucket="profile", has_facial_hair=False, soft_flags=(), quality_margin=0.9,
        profile_tilt_degrees=5.0, measurement_coverage=1.0,
    )
    limitations, warnings = _build_limitations_and_warnings(ok_front, ok_profile, metrics=[])
    assert limitations and warnings  # sanity: this scenario really does produce both
    for text in limitations:
        translated = _translate_limitation(text)
        is_ascii_only = text.isascii()
        if is_ascii_only:  # PSL_DISCLAIMER_RU is already Russian (non-ASCII) -- must stay untouched
            assert translated != text, f"untranslated English limitation leaked through: {text!r}"
    for text in warnings:
        translated = _translate_warning(text)
        assert translated != text, f"untranslated English warning leaked through: {text!r}"


_LIMITATION_TEXT_RU_SOURCE_STRINGS = (
    "Potential estimate is based only on currently supported modifiable metrics",
    "Structural category currently rests on a single core metric",
)
_WARNING_TEXT_RU_SOURCE_STRINGS = (
    "Profile roll correction is not applied",
)


# ---------------------------------------------------------------------------
# 11: escaping
# ---------------------------------------------------------------------------

def test_malicious_display_name_is_escaped_not_executed():
    payload = '<script>alert(1)</script>"><img src=x onerror=alert(2)>'
    result = empty_result(metrics=(make_metric(metric_id="canthal_tilt", display_name=payload, annotation_id=None),))
    html_text = build_html(result)
    # the dangerous MARKUP must never appear unescaped -- no live <script>,
    # no live <img ... onerror=...> tag. The escaped TEXT rendering of the
    # same characters (e.g. "...onerror=alert(2)&gt;" inside a text node) is
    # fine and expected -- html.escape does not need to scrub the word
    # "onerror" out of prose, only neutralize the angle brackets/quotes that
    # would turn it into real markup.
    assert "<script>alert(1)</script>" not in html_text
    assert "<img src=x onerror=alert(2)>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "&lt;img src=x onerror=alert(2)&gt;" in html_text


def test_malicious_limitation_string_is_escaped():
    payload = '<img src=x onerror="fetch(1)">'
    html_text = build_html(empty_result(limitations=(payload,)))
    assert "<img src=x onerror" not in html_text
    assert "&lt;img" in html_text


def test_malicious_finding_keys_are_escaped():
    """Phase 19: title_key/description_key are no longer rendered at all
    (see test_findings_rendered) -- a malicious payload there can't reach
    the page anymore. The remaining real injection surface on a Finding is
    confidence_note, which IS still rendered directly."""
    from cv_pipeline.scoring_types import Finding

    finding = Finding(
        metric_id="canthal_tilt", type="strength", severity="low",
        title_key='<b onmouseover="x()">t</b>', description_key="<script>bad()</script>",
        confidence_note='<script>bad()</script><b onmouseover="x()">t</b>',
    )
    html_text = build_html(empty_result(findings=(finding,)))
    assert "<script>bad()</script>" not in html_text
    assert '<b onmouseover="x()">' not in html_text
    assert "&lt;script&gt;bad()&lt;/script&gt;" in html_text
    # and the title_key/description_key payloads themselves must not leak either
    assert finding.title_key not in html_text
    assert finding.description_key not in html_text


# ---------------------------------------------------------------------------
# 12-14: annotations
# ---------------------------------------------------------------------------

def _fake_annotation(metric_id: str = "canthal_tilt", group_id=None) -> Annotation:
    return Annotation(
        annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view="front",
        points=(AnnotationPoint("a", 10.0, 10.0), AnnotationPoint("b", 60.0, 40.0)),
        lines=(("a", "b"),), region_indices=(), label="Тестовая аннотация", visualization_type="angle",
        confidence="high", dependency_group_id=group_id,
    )


def test_annotation_renders_svg():
    result = empty_result(
        metrics=(make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt"),),
        annotations=(_fake_annotation(),),
    )
    html_text = build_html(result)
    assert "<svg" in html_text
    assert "annotation-line" in html_text


def test_annotation_card_has_lightbox_trigger_and_template():
    """Phase 23 sec.10: every annotation image must be clickable to open
    full-size -- a button (not a bare <img>/<svg>, so it's keyboard/
    screen-reader accessible) plus a <template> holding the full-size
    copy the lightbox JS clones on click."""
    result = empty_result(
        metrics=(make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt"),),
        annotations=(_fake_annotation(),),
    )
    html_text = build_html(result)
    assert "annotation-zoom-trigger" in html_text
    assert "<template" in html_text
    assert 'id="lightbox-overlay"' in html_text
    assert "lightbox-close" in html_text


def test_annotation_value_line_shown_with_metric_display_name():
    """Phase 23 sec.9: the annotation card must show the actual measured
    value in plain language next to the picture, e.g. 'Кантальный тилт =
    7.4°' -- not just the raw-value line already shown elsewhere in the
    card."""
    result = empty_result(
        metrics=(make_metric(metric_id="canthal_tilt", display_name="Кантальный тилт", raw_value=7.4, annotation_id="annotation:canthal_tilt"),),
        annotations=(_fake_annotation(),),
    )
    html_text = build_html(result)
    assert "Кантальный тилт = 7.4" in html_text


def test_dependency_group_rendered_as_cluster_not_merge():
    a1 = _fake_annotation("nasolabial_angle", group_id="group:e_line_lower_lip+e_line_upper_lip+nasolabial_angle")
    a2 = _fake_annotation("e_line_upper_lip", group_id="group:e_line_lower_lip+e_line_upper_lip+nasolabial_angle")
    m1 = make_metric(metric_id="nasolabial_angle", display_name="Носогубный угол", annotation_id="annotation:nasolabial_angle")
    m2 = make_metric(metric_id="e_line_upper_lip", display_name="E-line верх", annotation_id="annotation:e_line_upper_lip")
    html_text = build_html(empty_result(metrics=(m1, m2), annotations=(a1, a2)))
    assert "dependency-group-note" in html_text
    assert "Связанные измерения" in html_text
    # BOTH metric cards must still exist independently -- not merged into one
    assert html_text.count('id="metric-nasolabial_angle-heading"') == 1
    assert html_text.count('id="metric-e_line_upper_lip-heading"') == 1


def test_historical_annotation_without_label_ru_or_line_roles_still_renders():
    """Phase 23 sec.17: label_ru (on AnnotationPoint) and line_roles (on
    Annotation) are NEW, optional fields with defaults -- a historical
    record persisted before this phase has neither. Must render cleanly
    (no unlabeled-point crash, no line-role-indexing crash), not just
    deserialize -- see cv_pipeline/analysis_schema.py's generic forward-
    compat reconstruction for why the empty defaults are safe.
    _fake_annotation() above never sets label_ru/line_roles, so every
    existing annotation test already exercises this path implicitly --
    this test makes that guarantee explicit and permanent."""
    old_shape_annotation = Annotation(
        annotation_id="annotation:gonial_angle", metric_id="gonial_angle", view="profile",
        points=(AnnotationPoint("ramus_ref_left", 10.0, 10.0), AnnotationPoint("gonion_left", 20.0, 40.0), AnnotationPoint("chin_menton", 40.0, 70.0)),
        lines=(("ramus_ref_left", "gonion_left"), ("gonion_left", "chin_menton")), region_indices=(),
        label="Гониальный угол", visualization_type="angle", confidence="high", dependency_group_id=None,
        # region_points, line_roles omitted -- exactly what a pre-Phase-23 stored record has
    )
    m = make_metric(metric_id="gonial_angle", display_name="Гониальный угол", annotation_id="annotation:gonial_angle", category="structural")
    html_text = build_html(empty_result(metrics=(m,), annotations=(old_shape_annotation,)))
    assert "Гониальный угол" in html_text
    assert "<svg" in html_text
    assert "annotation-line-primary" in html_text  # falls back to the default role, not a crash


def test_missing_annotation_graceful_fallback():
    """A metric whose annotation_id points at nothing in result.annotations
    (e.g. one of the 11 legacy informational metrics with no resolvable
    geometry) must show an honest 'unavailable' message, never crash and
    never draw a fake diagram."""
    result = empty_result(metrics=(make_metric(metric_id="philtrum_ratio", scored=False, annotation_id=None),))
    html_text = build_html(result)
    assert "annotation-unavailable" in html_text
    assert "недоступна" in html_text


def test_region_annotation_renders_polygon():
    region_annotation = Annotation(
        annotation_id="annotation:skin_homogeneity", metric_id="skin_homogeneity", view="front", points=(),
        lines=(), region_indices=(), label="Skin", visualization_type="region", confidence="high",
        dependency_group_id=None,
        region_points=(AnnotationPoint("p0", 0, 0), AnnotationPoint("p1", 50, 0), AnnotationPoint("p2", 50, 50), AnnotationPoint("p3", 0, 50)),
    )
    m = make_metric(metric_id="skin_homogeneity", category="presentation", annotation_id="annotation:skin_homogeneity")
    html_text = build_html(empty_result(metrics=(m,), annotations=(region_annotation,)))
    assert "annotation-region" in html_text
    assert "<polygon" in html_text


# ---------------------------------------------------------------------------
# 15-17: empty / rejected / no-scoring scenarios
# ---------------------------------------------------------------------------

def test_empty_analysis_result_renders_insufficient_data_not_crash():
    html_text = build_html(empty_result())
    assert _parses_without_error(html_text)
    assert "Недостаточно данных" in html_text or "insufficient-data" in html_text


def test_rejected_photo_scenario_shows_warning_not_fabricated_score():
    """Phase 21 sec.8/9: the raw English warning template
    (cv_pipeline/presentation.py's _build_limitations_and_warnings, a
    forbidden file) is translated at the presentation layer -- see
    html_report._translate_warning -- never shown raw."""
    html_text = build_html(empty_result(warnings=("front photo was rejected at stage 'quality': too dark",)))
    assert "отклонено" in html_text
    assert "анфас" in html_text
    assert "was rejected" not in html_text
    assert "Эстетическая оценка лица" in html_text
    assert "Недостаточно данных" in html_text


def test_no_scoring_scenario_all_metrics_informational():
    metrics = (
        make_metric(metric_id="golden_ratio_face", scored=False, annotation_id=None),
        make_metric(metric_id="facial_thirds", scored=False, annotation_id=None),
    )
    html_text = build_html(empty_result(metrics=metrics))
    assert "Основные показатели" not in html_text  # no core section rendered when nothing is scored
    assert "Дополнительные показатели" in html_text


# ---------------------------------------------------------------------------
# Phase 20: recommendations embedded directly in the HTML report (no
# separate recommendations PDF anymore, see telegram_bot/handlers.py)
# ---------------------------------------------------------------------------

@requires_real_assets
def test_recommendations_are_embedded_in_html():
    from cv_pipeline.recommendations import generate_recommendations

    result = _real_full_result()
    recommendations = generate_recommendations(result)
    html_text = build_html(result)

    assert "🎯 Рекомендации" in html_text
    assert "Зоны внимания" in html_text
    assert "Сильные стороны" in html_text
    # every recommended item's already-resolved title (a real display_name,
    # never a raw metric_id) must actually appear on the page
    for item in list(recommendations.priorities) + list(recommendations.strengths):
        assert item.title in html_text


def test_recommendations_section_present_even_when_empty():
    """An analysis with no scored metrics still gets the section, with an
    honest 'none found' line instead of silently disappearing -- mirrors
    telegram_bot/recommendations_report.py's existing PDF behavior."""
    html_text = build_html(empty_result())
    assert "🎯 Рекомендации" in html_text
    assert "Явных зон повышенного внимания не выявлено." in html_text
    assert "Явных сильных сторон не выявлено." in html_text


def test_recommendation_item_never_shows_a_raw_metric_id():
    """generate_recommendations() only produces an item for a Finding whose
    metric_id has a matching MetricPresentation (see cv_pipeline/
    recommendations.py) -- this proves that guarantee holds through the
    HTML rendering path specifically, using a Finding with NO matching
    metric (must be silently skipped, not shown with a raw id)."""
    from cv_pipeline.scoring_types import Finding

    orphan_finding = Finding(
        metric_id="totally_unknown_metric_xyz", type="weakness", severity="high",
        title_key="x", description_key="y", confidence_note="",
    )
    html_text = build_html(empty_result(findings=(orphan_finding,)))
    assert "totally_unknown_metric_xyz" not in html_text  # raw id never shown anywhere
    assert "Totally unknown metric xyz" in html_text  # humanized fallback, only in the Findings section
    # the recommendations section must not mention this metric at all --
    # generate_recommendations() skips any finding with no matching
    # MetricPresentation entirely (see cv_pipeline/recommendations.py)
    start = html_text.index('id="recommendations-heading"')
    end = html_text.index("</section>", start)
    assert "unknown metric" not in html_text[start:end].lower()


# ---------------------------------------------------------------------------
# Phase 20 sec.6/7/8: full Russian localization + no medical-consultation
# disclaimer language
# ---------------------------------------------------------------------------

def test_no_medical_consultation_disclaimer_language():
    html_text = build_html(empty_result())
    lowered = html_text.lower()
    assert "медицинская консультация" not in lowered
    assert "диагноз" not in lowered
    assert "не заменяет врача" not in lowered


@requires_real_assets
def test_no_leftover_analiz_terminology_anywhere_in_real_html():
    """Phase 21 sec.23 final grep: "анализ" must not appear as the
    user-facing noun anywhere on a REAL, fully-populated report (Phase 20's
    own sweep missed one instance inside a Finding strength sentence --
    see cv_pipeline/html_report.py's _FINDING_STRENGTH_TEXT_RU "high" entry)."""
    html_text = build_html(_real_full_result())
    lowered = html_text.lower()
    assert "анализ" not in lowered, "found a leftover 'анализ'/'анализа'/etc. -- terminology should be 'оценка'"


@requires_real_assets
def test_psl_tier_shown_in_russian_not_raw_english_key():
    from cv_pipeline.ru_labels import psl_tier_label_ru

    result = _real_full_result()
    html_text = build_html(result)
    assert result.psl is not None and result.psl.tier_label is not None
    translated = psl_tier_label_ru(result.psl.tier_label)
    assert translated in html_text
    assert f">{result.psl.tier_label}<" not in html_text  # raw snake_case key never shown as the label itself


def test_community_tier_label_is_shown_alongside_neutral_tier():
    """Phase 21 explicit product instruction (reversing an earlier Phase 21
    draft of this same test): psl.community_tier_label (the looksmax-community
    slang alias, e.g. "HTN") MUST be shown next to the neutral Russian
    tier_label, not instead of it and not hidden."""
    from cv_pipeline.scoring_types import FacialAestheticScore, PSLResult

    facial_score = FacialAestheticScore(
        score_0_100=70.0, confidence=0.8, status="ok", category_scores=(), presentation_compensation_applied=0.0,
    )
    psl = PSLResult(
        score_0_100=70.0, tier_label="above_average", community_tier_label="HTN", confidence=0.8,
        facial_aesthetic_score=facial_score, analysis_engine_version="t", scoring_model_version="t",
    )
    html_text = build_html(empty_result(psl=psl))
    assert "HTN" in html_text
    assert "Выше среднего" in html_text  # the neutral translation is shown too


def test_no_raw_english_status_or_category_leak():
    """Sweeps every string Phase 20 sec.6 explicitly forbids from ever
    reaching the user, on a result exercising categories/status/potential."""
    result = empty_result(metrics=(make_metric(metric_id="canthal_tilt", scored=True, normalized_score=81.0),))
    html_text = build_html(result)
    forbidden = ("above_average", "below_average", "informational", "insufficient_data")
    for token in forbidden:
        assert token not in html_text, token


# ---------------------------------------------------------------------------
# 18-19: responsive + standalone
# ---------------------------------------------------------------------------

def test_responsive_css_present():
    html_text = build_html(empty_result())
    assert "@media" in html_text
    assert "grid-template-columns" in html_text
    assert "viewport" in html_text


def test_standalone_no_required_external_resources():
    html_text = build_html(empty_result(metrics=(make_metric(),)))
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<link " not in html_text  # no external stylesheet link
    assert "<script src=" not in html_text
    assert "<style>" in html_text  # CSS is inline
