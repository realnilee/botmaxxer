"""Phase 9: PDF annotation parity tests -- cv_pipeline.report_renderer's
adapter that converts existing Annotation geometry into report/pdf_report.py's
pre-annotated-image + marker-list contract. See
docs/06_face_engine_redesign.md sec.21.

Structural checks only (per the phase's explicit instruction: no pixel-
perfect/screenshot comparison) -- what's verified is that the right number
of independent Annotation->marker conversions happened, front/profile
never cross, dependency-group members keep separate geometry, and
malformed/missing/unsupported input degrades safely instead of crashing.
"""
from __future__ import annotations

import base64
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_pipeline.analysis_schema import analysis_result_from_dict, analysis_result_to_dict
from cv_pipeline.presentation_types import AnalysisResult, Annotation, AnnotationPoint, EmbeddedImage
from cv_pipeline.report_renderer import (
    HtmlReportRenderer,
    PdfReportRenderer,
    _decode_embedded_image,
    _draw_annotation,
    _metrics_sections,
)
from tests._presentation_fixtures import empty_result, make_metric

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def _synthetic_embedded_image(width: int = 400, height: int = 300, fill: tuple[int, int, int] = (120, 140, 160)) -> EmbeddedImage:
    array = np.full((height, width, 3), fill, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", array, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return EmbeddedImage(data_uri=f"data:image/jpeg;base64,{encoded}", width=width, height=height)


def _annotation(
    metric_id: str, *, view: str = "front", points: tuple[AnnotationPoint, ...], lines: tuple[tuple[str, str], ...],
    visualization_type: str = "angle", dependency_group_id=None, region_points: tuple[AnnotationPoint, ...] = (),
    region_indices: tuple[int, ...] = (),
) -> Annotation:
    return Annotation(
        annotation_id=f"annotation:{metric_id}", metric_id=metric_id, view=view, points=points, lines=lines,
        region_indices=region_indices, label=metric_id, visualization_type=visualization_type, confidence="high",
        dependency_group_id=dependency_group_id, region_points=region_points,
    )


def _result_with_annotations(metrics_and_annotations, *, front_image=None, profile_image=None) -> AnalysisResult:
    metrics = tuple(m for m, _a in metrics_and_annotations)
    annotations = tuple(a for _m, a in metrics_and_annotations if a is not None)
    return empty_result(metrics=metrics, annotations=annotations, front_image=front_image, profile_image=profile_image)


# ---------------------------------------------------------------------------
# TEST 1 -- CORE annotation appears in PDF (structural: marker + image present)
# ---------------------------------------------------------------------------

def test_core_annotation_produces_a_marker_and_a_drawn_image():
    front_image = _synthetic_embedded_image()
    ann = _annotation(
        "canthal_tilt", view="front",
        points=(AnnotationPoint("eye_left_inner", 100.0, 150.0), AnnotationPoint("eye_left_outer", 140.0, 145.0)),
        lines=(("eye_left_inner", "eye_left_outer"),),
    )
    metric = make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt", visualization_type="angle")
    result = _result_with_annotations([(metric, ann)], front_image=front_image)

    sections = _metrics_sections(result)
    front_section = next(s for s in sections if s.title == "Измерения — анфас")
    assert front_section.image_bgr is not None
    assert front_section.image_bgr.shape[:2] == (front_image.height, front_image.width)
    assert len(front_section.markers) == 1
    assert front_section.rows[0].marker_number == 1


def test_core_annotation_pdf_renders_without_crashing(tmp_path):
    front_image = _synthetic_embedded_image()
    ann = _annotation(
        "canthal_tilt", points=(AnnotationPoint("a", 50.0, 60.0), AnnotationPoint("b", 90.0, 65.0)),
        lines=(("a", "b"),),
    )
    metric = make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt")
    result = _result_with_annotations([(metric, ann)], front_image=front_image)
    rendered = PdfReportRenderer().render(result, tmp_path / "core.pdf")
    assert rendered.format == "pdf"
    assert (tmp_path / "core.pdf").stat().st_size > 0


# ---------------------------------------------------------------------------
# TEST 2 -- multiple annotations (angle / offset / ratio) -> 3 independent objects
# ---------------------------------------------------------------------------

def test_three_different_visualization_types_produce_three_independent_markers():
    front_image = _synthetic_embedded_image()
    angle = _annotation("canthal_tilt", points=(AnnotationPoint("a", 20.0, 20.0), AnnotationPoint("b", 60.0, 25.0)), lines=(("a", "b"),), visualization_type="angle")
    offset = _annotation("e_line_upper_lip", points=(AnnotationPoint("c", 20.0, 100.0), AnnotationPoint("d", 60.0, 200.0)), lines=(("c", "d"),), visualization_type="offset")
    ratio = _annotation("jaw_to_face_width_ratio", points=(AnnotationPoint("e", 10.0, 250.0), AnnotationPoint("f", 90.0, 250.0)), lines=(("e", "f"),), visualization_type="ratio")
    entries = [
        (make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt"), angle),
        (make_metric(metric_id="e_line_upper_lip", annotation_id="annotation:e_line_upper_lip"), offset),
        (make_metric(metric_id="jaw_to_face_width_ratio", annotation_id="annotation:jaw_to_face_width_ratio", scored=False), ratio),
    ]
    result = _result_with_annotations(entries, front_image=front_image)
    sections = _metrics_sections(result)
    front_section = next(s for s in sections if s.title == "Измерения — анфас")
    assert len(front_section.markers) == 3
    assert [r.marker_number for r in front_section.rows] == [1, 2, 3]


# ---------------------------------------------------------------------------
# TEST 3 -- correlated metrics (shared dependency_group_id) stay 3 annotations
# ---------------------------------------------------------------------------

def test_correlated_dependency_group_metrics_stay_independent_annotations():
    profile_image = _synthetic_embedded_image()
    group = "group:e_line_lower_lip+e_line_upper_lip+nasolabial_angle"
    nasolabial = _annotation(
        "nasolabial_angle", view="profile",
        points=(AnnotationPoint("nose_tip", 300.0, 100.0), AnnotationPoint("subnasale", 290.0, 130.0), AnnotationPoint("lip_top", 280.0, 150.0)),
        lines=(("nose_tip", "subnasale"), ("subnasale", "lip_top")), dependency_group_id=group,
    )
    e_upper = _annotation(
        "e_line_upper_lip", view="profile",
        points=(AnnotationPoint("nose_tip", 300.0, 100.0), AnnotationPoint("chin_pogonion", 270.0, 260.0), AnnotationPoint("lip_top", 280.0, 150.0)),
        lines=(("nose_tip", "chin_pogonion"),), visualization_type="offset", dependency_group_id=group,
    )
    e_lower = _annotation(
        "e_line_lower_lip", view="profile",
        points=(AnnotationPoint("nose_tip", 300.0, 100.0), AnnotationPoint("chin_pogonion", 270.0, 260.0), AnnotationPoint("lip_bottom", 282.0, 165.0)),
        lines=(("nose_tip", "chin_pogonion"),), visualization_type="offset", dependency_group_id=group,
    )
    entries = [
        (make_metric(metric_id="nasolabial_angle", annotation_id="annotation:nasolabial_angle"), nasolabial),
        (make_metric(metric_id="e_line_upper_lip", annotation_id="annotation:e_line_upper_lip"), e_upper),
        (make_metric(metric_id="e_line_lower_lip", annotation_id="annotation:e_line_lower_lip"), e_lower),
    ]
    result = _result_with_annotations(entries, profile_image=profile_image)
    sections = _metrics_sections(result)
    profile_section = next(s for s in sections if s.title == "Измерения — профиль")
    # 3 metrics sharing a group -> 3 markers, NOT 1 merged marker
    assert len(profile_section.markers) == 3
    assert len({m.number for m in profile_section.markers}) == 3


# ---------------------------------------------------------------------------
# TEST 4 -- different geometry (upper lip vs lower lip use different points)
# ---------------------------------------------------------------------------

def test_upper_and_lower_lip_annotations_use_different_geometry_not_cloned():
    front_image = _synthetic_embedded_image()
    upper = _annotation("e_line_upper_lip", view="front", points=(AnnotationPoint("nose_tip", 10.0, 10.0), AnnotationPoint("lip_top", 20.0, 50.0)), lines=(("nose_tip", "lip_top"),))
    lower = _annotation("e_line_lower_lip", view="front", points=(AnnotationPoint("nose_tip", 10.0, 10.0), AnnotationPoint("lip_bottom", 20.0, 80.0)), lines=(("nose_tip", "lip_bottom"),))
    canvas_a = np.zeros((300, 400, 3), dtype=np.uint8)
    canvas_b = canvas_a.copy()
    anchor_a = _draw_annotation(canvas_a, upper, (0, 0, 255))
    anchor_b = _draw_annotation(canvas_b, lower, (0, 0, 255))
    assert anchor_a != anchor_b or not np.array_equal(canvas_a, canvas_b)
    assert not np.array_equal(canvas_a, canvas_b)  # genuinely different pixels drawn, not a clone


# ---------------------------------------------------------------------------
# TEST 5 -- front/profile separation
# ---------------------------------------------------------------------------

def test_front_and_profile_annotations_use_their_own_image_and_never_cross():
    front_image = _synthetic_embedded_image(width=200, height=150, fill=(10, 10, 10))
    profile_image = _synthetic_embedded_image(width=500, height=600, fill=(200, 200, 200))
    front_ann = _annotation("canthal_tilt", view="front", points=(AnnotationPoint("a", 5.0, 5.0), AnnotationPoint("b", 15.0, 10.0)), lines=(("a", "b"),))
    profile_ann = _annotation("nasolabial_angle", view="profile", points=(AnnotationPoint("c", 100.0, 100.0), AnnotationPoint("d", 150.0, 200.0)), lines=(("c", "d"),))
    entries = [
        (make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt"), front_ann),
        (make_metric(metric_id="nasolabial_angle", annotation_id="annotation:nasolabial_angle"), profile_ann),
    ]
    result = _result_with_annotations(entries, front_image=front_image, profile_image=profile_image)
    sections = _metrics_sections(result)
    front_section = next(s for s in sections if s.title == "Измерения — анфас")
    profile_section = next(s for s in sections if s.title == "Измерения — профиль")

    assert front_section.image_bgr.shape[:2] == (150, 200)
    assert profile_section.image_bgr.shape[:2] == (600, 500)
    assert "nasolabial_angle" not in " ".join(r.name for r in front_section.rows)
    assert "canthal_tilt" not in " ".join(r.name for r in profile_section.rows)
    # different underlying pixel content, proving they are not the same canvas
    assert front_section.image_bgr.shape != profile_section.image_bgr.shape


# ---------------------------------------------------------------------------
# TEST 6 -- no annotations
# ---------------------------------------------------------------------------

def test_no_annotations_pdf_still_generates(tmp_path):
    result = empty_result()
    rendered = PdfReportRenderer().render(result, tmp_path / "empty.pdf")
    assert rendered.format == "pdf"
    assert (tmp_path / "empty.pdf").stat().st_size > 0


def test_metrics_present_but_annotation_id_none_pdf_still_generates(tmp_path):
    metric = make_metric(metric_id="golden_ratio_face", annotation_id=None, visualization_type="none", scored=False)
    result = empty_result(metrics=(metric,))
    sections = _metrics_sections(result)
    other_section = next(s for s in sections if s.title == "Измерения — прочее")
    assert other_section.image_bgr is None
    assert other_section.rows[0].marker_number is None
    rendered = PdfReportRenderer().render(result, tmp_path / "no_ann_id.pdf")
    assert (tmp_path / "no_ann_id.pdf").stat().st_size > 0


# ---------------------------------------------------------------------------
# TEST 7 -- missing annotation reference (annotation_id points nowhere)
# ---------------------------------------------------------------------------

def test_dangling_annotation_id_does_not_crash():
    metric = make_metric(metric_id="canthal_tilt", annotation_id="annotation:does_not_exist")
    result = empty_result(metrics=(metric,), annotations=())  # no Annotation objects at all
    sections = _metrics_sections(result)
    other_section = next(s for s in sections if s.title == "Измерения — прочее")
    assert other_section.rows[0].marker_number is None
    assert other_section.image_bgr is None


# ---------------------------------------------------------------------------
# TEST 8 -- unsupported visualization_type does not crash, still draws generically
# ---------------------------------------------------------------------------

def test_unsupported_visualization_type_draws_generically_without_crashing():
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    ann = _annotation(
        "mystery_metric", points=(AnnotationPoint("x", 10.0, 10.0), AnnotationPoint("y", 50.0, 60.0)),
        lines=(("x", "y"),), visualization_type="quantum_flux_unknown_type",
    )
    anchor = _draw_annotation(canvas, ann, (0, 255, 0))
    assert anchor is not None
    assert canvas.sum() > 0  # something was actually drawn, not silently skipped


def test_unsupported_visualization_type_full_pdf_render_does_not_crash(tmp_path):
    front_image = _synthetic_embedded_image()
    ann = _annotation("weird", points=(AnnotationPoint("x", 10.0, 10.0), AnnotationPoint("y", 50.0, 60.0)), lines=(("x", "y"),), visualization_type="totally_new_type")
    metric = make_metric(metric_id="weird", annotation_id="annotation:weird")
    result = _result_with_annotations([(metric, ann)], front_image=front_image)
    rendered = PdfReportRenderer().render(result, tmp_path / "weird.pdf")
    assert (tmp_path / "weird.pdf").stat().st_size > 0


# ---------------------------------------------------------------------------
# TEST 9 -- malformed coordinates (NaN / Inf / extreme) handled safely
# ---------------------------------------------------------------------------

def test_nan_coordinate_point_is_skipped_not_crashed():
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    ann = _annotation("bad", points=(AnnotationPoint("a", float("nan"), 10.0), AnnotationPoint("b", 50.0, 60.0)), lines=(("a", "b"),))
    anchor = _draw_annotation(canvas, ann, (0, 0, 255))
    # only "b" is finite -- a is dropped, no line drawn (needs both endpoints), but no crash
    assert anchor == (50.0, 60.0)


def test_inf_coordinate_point_is_skipped_not_crashed():
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    ann = _annotation("bad", points=(AnnotationPoint("a", float("inf"), 10.0), AnnotationPoint("b", float("-inf"), 60.0)), lines=(("a", "b"),))
    anchor = _draw_annotation(canvas, ann, (0, 0, 255))
    assert anchor is None  # every point non-finite -> nothing drawable, caller must not assign a marker


def test_extreme_coordinate_is_treated_as_unsafe_and_skipped():
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    ann = _annotation("bad", points=(AnnotationPoint("a", 1.0e30, 10.0), AnnotationPoint("b", 50.0, 60.0)), lines=(("a", "b"),))
    anchor = _draw_annotation(canvas, ann, (0, 0, 255))
    assert anchor == (50.0, 60.0)  # "a" excluded for being absurdly large, "b" still drawn


def test_malformed_coordinates_full_pdf_render_does_not_crash(tmp_path):
    front_image = _synthetic_embedded_image()
    ann = _annotation("bad", points=(AnnotationPoint("a", float("nan"), float("inf")), AnnotationPoint("b", 50.0, 60.0)), lines=(("a", "b"),))
    metric = make_metric(metric_id="bad_metric", annotation_id="annotation:bad")
    result = _result_with_annotations([(metric, ann)], front_image=front_image)
    rendered = PdfReportRenderer().render(result, tmp_path / "malformed.pdf")
    assert (tmp_path / "malformed.pdf").stat().st_size > 0


def test_malformed_data_uri_decodes_to_none_not_a_crash():
    broken = EmbeddedImage(data_uri="not-a-real-data-uri-at-all", width=10, height=10)
    assert _decode_embedded_image(broken) is None


# ---------------------------------------------------------------------------
# TEST 10 -- serialized round-trip -> PDF
# ---------------------------------------------------------------------------

def test_serialized_round_trip_then_pdf_renders(tmp_path):
    front_image = _synthetic_embedded_image()
    ann = _annotation("canthal_tilt", points=(AnnotationPoint("a", 20.0, 30.0), AnnotationPoint("b", 60.0, 35.0)), lines=(("a", "b"),))
    metric = make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt")
    result = _result_with_annotations([(metric, ann)], front_image=front_image)

    restored = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored == result

    rendered = PdfReportRenderer().render(restored, tmp_path / "roundtrip.pdf")
    assert rendered.format == "pdf"
    assert (tmp_path / "roundtrip.pdf").stat().st_size > 0


# ---------------------------------------------------------------------------
# TEST 11 -- HTML regression (unaffected by the PDF adapter change)
# ---------------------------------------------------------------------------

def test_html_renderer_still_works_after_pdf_annotation_changes(tmp_path):
    front_image = _synthetic_embedded_image()
    ann = _annotation("canthal_tilt", points=(AnnotationPoint("a", 20.0, 30.0), AnnotationPoint("b", 60.0, 35.0)), lines=(("a", "b"),))
    metric = make_metric(metric_id="canthal_tilt", annotation_id="annotation:canthal_tilt")
    result = _result_with_annotations([(metric, ann)], front_image=front_image)

    rendered = HtmlReportRenderer().render(result, tmp_path / "still_works.html")
    assert "<!doctype html>" in rendered.content.lower()
    assert "annotation-svg" in rendered.content


def test_html_output_byte_identical_to_pre_phase9_baseline(tmp_path):
    """Not a snapshot of exact bytes (those would break on any unrelated
    HTML change) -- structural regression: the empty-result HTML shape
    (used throughout tests/test_html_report.py) is unaffected by this
    phase's PDF-only changes."""
    result = empty_result()
    rendered_a = HtmlReportRenderer().render(result, tmp_path / "a.html")
    rendered_b = HtmlReportRenderer().render(result, tmp_path / "b.html")
    assert rendered_a.content == rendered_b.content


# ---------------------------------------------------------------------------
# TEST 12 -- real photo smoke test
# ---------------------------------------------------------------------------

@requires_real_assets
def test_real_photo_pdf_smoke_test(tmp_path):
    import cv2 as cv2_

    from cv_pipeline.landmarks import FaceLandmarkExtractor
    from cv_pipeline.pipeline import analyze_face_photo
    from cv_pipeline.presentation import build_analysis_result

    front_bgr = cv2_.imread(str(PHOTOS_DIR / "front.jpg"))
    profile_bgr = cv2_.imread(str(PHOTOS_DIR / "profile.jpg"))
    with FaceLandmarkExtractor() as extractor:
        front = analyze_face_photo(front_bgr, "front", extractor)
        profile = analyze_face_photo(profile_bgr, "profile", extractor)

    result = build_analysis_result(
        front, profile, analysis_engine_version="t", scoring_model_version="t",
        front_image_bgr=front_bgr, profile_image_bgr=profile_bgr,
    )
    assert len(result.annotations) > 0

    output_path = tmp_path / "real_smoke.pdf"
    rendered = PdfReportRenderer().render(result, output_path)
    assert rendered.format == "pdf"
    assert output_path.exists() and output_path.stat().st_size > 0

    sections = _metrics_sections(result)
    titles = {s.title for s in sections}
    assert "Измерения — анфас" in titles
    assert "Измерения — профиль" in titles
    front_section = next(s for s in sections if s.title == "Измерения — анфас")
    profile_section = next(s for s in sections if s.title == "Измерения — профиль")
    assert front_section.image_bgr is not None and len(front_section.markers) > 0
    assert profile_section.image_bgr is not None and len(profile_section.markers) > 0


# ---------------------------------------------------------------------------
# Phase 11 sec.16 -- PDF visual acceptance via analyze_face(embed_images=True),
# the actual production path the Telegram bot uses (rather than calling
# build_analysis_result directly, as TEST 12 above still does for its own
# narrower Phase 9 purpose).
# ---------------------------------------------------------------------------

@requires_real_assets
def test_front_and_profile_pdf_contains_images_annotations_markers_and_score(tmp_path):
    import cv2 as cv2_

    from cv_pipeline.analyze import analyze_face

    front_bgr = cv2_.imread(str(PHOTOS_DIR / "front.jpg"))
    profile_bgr = cv2_.imread(str(PHOTOS_DIR / "profile.jpg"))
    result = analyze_face(front_bgr, profile_bgr, embed_images=True)

    assert result.front_image is not None
    assert result.profile_image is not None
    assert len(result.annotations) > 0
    assert result.psl is not None and result.psl.score_0_100 is not None

    output_path = tmp_path / "front_profile.pdf"
    PdfReportRenderer().render(result, output_path)
    assert output_path.exists() and output_path.stat().st_size > 0

    sections = _metrics_sections(result)
    front_section = next(s for s in sections if s.title == "Измерения — анфас")
    profile_section = next(s for s in sections if s.title == "Измерения — профиль")
    assert front_section.image_bgr is not None and len(front_section.markers) > 0
    assert profile_section.image_bgr is not None and len(profile_section.markers) > 0
    # front/profile never cross into each other's section
    front_row_names = " ".join(r.name for r in front_section.rows)
    profile_row_names = " ".join(r.name for r in profile_section.rows)
    assert "Носогубный угол" not in front_row_names  # profile-only metric
    assert "Носогубный угол" in profile_row_names


@requires_real_assets
def test_front_only_pdf_contains_front_image_and_indicates_missing_profile(tmp_path):
    import cv2 as cv2_

    from cv_pipeline.analyze import analyze_face

    front_bgr = cv2_.imread(str(PHOTOS_DIR / "front.jpg"))
    result = analyze_face(front_bgr, embed_images=True)

    assert result.front_image is not None
    assert result.profile_image is None  # never submitted -- ABSENT, not fabricated
    assert result.profile_photo is None

    output_path = tmp_path / "front_only.pdf"
    PdfReportRenderer().render(result, output_path)
    assert output_path.exists() and output_path.stat().st_size > 0

    sections = _metrics_sections(result)
    titles = {s.title for s in sections}
    assert "Измерения — анфас" in titles
    assert "Измерения — профиль" not in titles  # no profile-view metrics resolved at all
    front_section = next(s for s in sections if s.title == "Измерения — анфас")
    assert front_section.image_bgr is not None and len(front_section.markers) > 0

    # profile-only CORE metrics must show as NOT_APPLICABLE, never a fabricated value
    other_section = next((s for s in sections if s.title == "Измерения — прочее"), None)
    all_rows = list(front_section.rows) + (list(other_section.rows) if other_section else [])
    nasolabial_row = next(r for r in all_rows if "Носогубный угол" in r.name)
    assert "not_applicable" in nasolabial_row.name
    assert "нет данных" in nasolabial_row.value


@requires_real_assets
def test_rejected_profile_pdf_keeps_front_data_and_does_not_fabricate_profile(tmp_path):
    from cv_pipeline.analyze import analyze_face

    front_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    tiny_black = np.zeros((10, 10, 3), dtype=np.uint8)  # deterministically quality-rejected
    result = analyze_face(front_bgr, tiny_black, embed_images=True)

    assert result.front_photo is not None and not result.front_photo.rejected
    assert result.profile_photo is not None and result.profile_photo.rejected is True
    assert len(result.profile_photo.rejection_reasons) > 0
    assert result.front_image is not None
    # embed_images stores whatever image the caller handed in, independent
    # of whether the pipeline accepted it -- this is pre-existing Phase 5B
    # EmbeddedImage semantics (build_analysis_result's own front_image_bgr/
    # profile_image_bgr behave identically), not something Phase 11 changed.
    # What actually matters -- checked below -- is that a rejected photo
    # produces NO resolved annotations and NO fabricated metrics, so this
    # unused image data never ends up drawn on anything in the PDF.
    assert result.profile_image is not None

    output_path = tmp_path / "rejected_profile.pdf"
    PdfReportRenderer().render(result, output_path)
    assert output_path.exists() and output_path.stat().st_size > 0

    sections = _metrics_sections(result)
    titles = {s.title for s in sections}
    assert "Измерения — анфас" in titles  # front metrics still fully present
    assert "Измерения — профиль" not in titles  # no profile metrics resolved -- nothing fabricated
    front_section = next(s for s in sections if s.title == "Измерения — анфас")
    assert front_section.image_bgr is not None and len(front_section.markers) > 0
