"""Phase 5A/5B: cv_pipeline.report_renderer tests -- neither PdfReportRenderer
nor HtmlReportRenderer may compute a score/confidence/landmark, both must
render real, non-empty output, and rendering must be deterministic given the
same AnalysisResult."""
import ast
from pathlib import Path

import pytest

from cv_pipeline.presentation_types import AnalysisResult
from cv_pipeline.report_renderer import HtmlReportRenderer, PdfReportRenderer, RenderedReport, _findings_section
from cv_pipeline.scoring_types import Finding
from tests._presentation_fixtures import make_metric

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_RENDERER_SOURCE = PROJECT_ROOT / "cv_pipeline" / "report_renderer.py"
HTML_REPORT_SOURCE = PROJECT_ROOT / "cv_pipeline" / "html_report.py"
PDF_REPORT_SOURCE = PROJECT_ROOT / "report" / "pdf_report.py"
FORBIDDEN_MODULES = {"cv_pipeline.scoring_engine", "cv_pipeline.metric_registry", "cv_pipeline.reference_points", "cv_pipeline.landmarks"}
# Phase 9: report_renderer.py now does its own cv2 drawing (Annotation ->
# PDF marker conversion) -- widen the DIRECT-import ban to cover the
# measurement-layer modules that annotation-drawing code could plausibly
# have needed (it doesn't). cv_pipeline.html_report is deliberately NOT
# in this set: HtmlReportRenderer (same file, unrelated pre-existing Phase
# 5B class, not touched this phase) legitimately imports it.
PHASE9_FORBIDDEN_MODULES = FORBIDDEN_MODULES | {
    "cv_pipeline.annotation", "cv_pipeline.pipeline", "mediapipe", "report.annotate",
}
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"
requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def _imported_modules(source_path: Path) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
    return imported


def _empty_result(**overrides) -> AnalysisResult:
    base = dict(
        analysis_engine_version="t", scoring_model_version="t", front_photo=None, profile_photo=None,
        metrics=(), psl=None, potential=None, findings=(), limitations=("disclaimer",), warnings=(),
    )
    base.update(overrides)
    return AnalysisResult(**base)


# ---------------------------------------------------------------------------
# 20: architecture -- neither renderer module may import measurement/scoring code
# ---------------------------------------------------------------------------

def test_pdf_renderer_module_does_not_import_scoring_engine():
    imported = _imported_modules(REPORT_RENDERER_SOURCE)
    assert not (imported & FORBIDDEN_MODULES), imported & FORBIDDEN_MODULES


# ---------------------------------------------------------------------------
# Phase 9: report_renderer.py draws Annotation geometry itself now (PDF
# annotation parity) -- widen the architecture guard to the same
# transitive-purity bar html_report.py already met, and confirm
# report/pdf_report.py still has zero knowledge of AnalysisResult/
# Annotation/scoring/registry (the adapter boundary this phase relies on).
# ---------------------------------------------------------------------------

def test_pdf_renderer_module_meets_the_widened_phase9_import_ban():
    imported = _imported_modules(REPORT_RENDERER_SOURCE)
    assert not (imported & PHASE9_FORBIDDEN_MODULES), imported & PHASE9_FORBIDDEN_MODULES


def test_report_renderer_adds_no_new_direct_mediapipe_dependent_import():
    """report_renderer.py's OWN import list (direct, not transitive) adds
    nothing mediapipe-touching for the new annotation-drawing code -- see
    test_known_preexisting_mediapipe_transitive_leak_via_pdf_report below
    for why a live 'mediapipe not in sys.modules' check does NOT hold for
    this module, and why that is not a Phase 9 regression."""
    imported = _imported_modules(REPORT_RENDERER_SOURCE)
    assert not (imported & {"mediapipe", "cv_pipeline.landmarks", "cv_pipeline.annotation", "cv_pipeline.pipeline"})


def test_known_preexisting_mediapipe_transitive_leak_via_pdf_report():
    """DOCUMENTS a real gap found during the Phase 9 audit -- NOT something
    this phase introduced or could fix within its adapter-only/no-
    report/pdf_report.py-rewrite constraints. report/pdf_report.py has no
    `from __future__ import annotations`, so its own
    `from report.annotate import Marker` (used only for the
    `ReportSection.markers: list[Marker]` type hint, never for isinstance/
    construction) is eagerly evaluated -- and report/annotate.py
    transitively imports cv_pipeline.landmarks, which imports mediapipe.
    This means `import cv_pipeline.report_renderer` has ALWAYS loaded
    mediapipe (since Phase 5A first wired PdfReportRenderer to
    report/pdf_report.py), independent of anything Phase 9 changed. See
    Known Limitations in the Phase 9 report / docs/06_face_engine_redesign.md
    sec.21."""
    import subprocess
    import sys

    script = "import sys; import cv_pipeline.report_renderer; print('mediapipe' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=str(PROJECT_ROOT))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "True", (
        "if this now says False, the pre-existing report.pdf_report -> report.annotate -> "
        "cv_pipeline.landmarks chain was broken (a good thing!) -- update this test's expectation, "
        "it was pinning down a known gap, not asserting a desired one"
    )


def test_pdf_report_module_still_has_no_domain_layer_knowledge():
    """report/pdf_report.py must remain the pure renderer it was before
    Phase 9 -- no AnalysisResult/Annotation/scoring/registry import, proving
    the annotation-parity fix stayed entirely inside the report_renderer.py
    adapter layer."""
    imported = _imported_modules(PDF_REPORT_SOURCE)
    forbidden = {
        "cv_pipeline.presentation_types", "cv_pipeline.presentation", "cv_pipeline.scoring_engine",
        "cv_pipeline.metric_registry", "cv_pipeline.reference_points", "cv_pipeline.annotation", "cv_pipeline.pipeline",
    }
    assert not (imported & forbidden), imported & forbidden


def test_html_report_module_does_not_import_scoring_engine():
    """html_report.py does the actual HTML building (report_renderer.py just
    delegates to it) -- the import ban applies here too, and it must not
    even import cv_pipeline.annotation (Phase 5B finding: that module's
    BUILDER functions need metric_registry/reference_points/landmarks;
    Annotation/AnnotationPoint were moved to presentation_types.py
    specifically so a pure view module never has to import the builder)."""
    imported = _imported_modules(HTML_REPORT_SOURCE)
    assert not (imported & FORBIDDEN_MODULES), imported & FORBIDDEN_MODULES
    assert "cv_pipeline.annotation" not in imported


# ---------------------------------------------------------------------------
# PDF renderer -- unchanged behavior, regression guard
# ---------------------------------------------------------------------------

def test_pdf_renderer_produces_a_file(tmp_path):
    result = _empty_result()
    output_path = tmp_path / "report.pdf"
    rendered = PdfReportRenderer().render(result, output_path)
    assert rendered.format == "pdf"
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_pdf_renderer_handles_insufficient_data_result_without_crashing(tmp_path):
    result = _empty_result(warnings=("front photo was rejected at stage 'quality': too dark",))
    output_path = tmp_path / "report.pdf"
    rendered = PdfReportRenderer().render(result, output_path)
    assert output_path.exists()


def test_pdf_rendering_size_is_deterministic_for_same_input(tmp_path):
    result = _empty_result()
    path_a = tmp_path / "a.pdf"
    path_b = tmp_path / "b.pdf"
    PdfReportRenderer().render(result, path_a)
    PdfReportRenderer().render(result, path_b)
    size_a, size_b = path_a.stat().st_size, path_b.stat().st_size
    assert abs(size_a - size_b) < max(size_a, size_b) * 0.05


# ---------------------------------------------------------------------------
# 21: PDF regression -- still works after HTML was implemented
# ---------------------------------------------------------------------------

def test_pdf_renderer_still_works_after_html_renderer_implementation(tmp_path):
    """Explicit regression guard for the Phase 5B constraint 'PDF renderer
    не переписывать / continues to work'."""
    from cv_pipeline.presentation import build_analysis_result

    result = build_analysis_result(None, None, analysis_engine_version="t", scoring_model_version="t")
    output_path = tmp_path / "report.pdf"
    rendered = PdfReportRenderer().render(result, output_path)
    assert rendered.format == "pdf"
    assert output_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# HTML renderer -- real implementation (Phase 5B, no longer a stub)
# ---------------------------------------------------------------------------

def test_html_renderer_produces_real_standalone_html(tmp_path):
    output_path = tmp_path / "report.html"
    rendered = HtmlReportRenderer().render(_empty_result(), output_path)
    assert rendered.format == "html"
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == rendered.content
    assert "<!doctype html>" in rendered.content.lower()


def test_html_renderer_class_implements_protocol_shape():
    renderer = HtmlReportRenderer()
    assert hasattr(renderer, "render")


# ---------------------------------------------------------------------------
# 22: determinism -- same AnalysisResult -> same HTML
# ---------------------------------------------------------------------------

def test_html_rendering_is_byte_identical_for_same_input(tmp_path):
    result = _empty_result()
    rendered_a = HtmlReportRenderer().render(result, tmp_path / "a.html")
    rendered_b = HtmlReportRenderer().render(result, tmp_path / "b.html")
    assert rendered_a.content == rendered_b.content


def test_rendered_report_is_a_real_dataclass_not_a_dict():
    result = RenderedReport(format="pdf", output_path=Path("x.pdf"), metadata={})
    assert result.format == "pdf"
    assert result.content is None


# ---------------------------------------------------------------------------
# Phase 17: Findings section renders real Russian text -- never
# Finding.title_key/description_key, never a raw type/severity/metric_id
# leak. See docs/06_face_engine_redesign.md sec.28.
# ---------------------------------------------------------------------------

def _finding(metric_id: str = "gonial_angle", type_: str = "weakness", severity: str = "high", confidence_note: str = "") -> Finding:
    return Finding(
        metric_id=metric_id, type=type_, severity=severity,
        title_key=f"{metric_id}_{type_}", description_key=f"{metric_id}_{type_}_desc",
        confidence_note=confidence_note,
    )


def test_findings_section_never_shows_raw_title_key_or_description_key():
    """The exact bug found in Phase 16: [weakness/high] gonial_angle_weakness
    / gonial_angle_weakness_desc shown raw to the user."""
    finding = _finding()
    metric = make_metric(metric_id="gonial_angle", display_name="Гониальный угол")
    result = _empty_result(metrics=(metric,), findings=(finding,))

    row = _findings_section(result).rows[0]

    assert finding.title_key not in row.name
    assert finding.title_key not in row.note
    assert finding.description_key not in row.name
    assert finding.description_key not in row.note
    assert row.name == "Гониальный угол"


def test_findings_section_uses_real_russian_text_for_known_type_severity():
    finding = _finding(type_="strength", severity="high")
    metric = make_metric(metric_id="gonial_angle", display_name="Гониальный угол", interpretation="Пояснение метрики.")
    result = _empty_result(metrics=(metric,), findings=(finding,))

    row = _findings_section(result).rows[0]

    assert row.value == "Сильная сторона"
    assert "Один из самых сильных показателей" in row.note
    assert "Пояснение метрики." in row.note


def test_findings_section_includes_confidence_note_in_the_row():
    finding = _finding(confidence_note="низкая уверенность из-за качества фото")
    metric = make_metric(metric_id="gonial_angle", display_name="Гониальный угол")
    result = _empty_result(metrics=(metric,), findings=(finding,))

    row = _findings_section(result).rows[0]
    assert "низкая уверенность из-за качества фото" in row.note


def test_findings_section_covers_every_type_severity_combination_with_real_text():
    metric = make_metric(metric_id="gonial_angle", display_name="Гониальный угол")
    for type_ in ("strength", "weakness", "neutral"):
        for severity in ("high", "medium", "low"):
            finding = _finding(type_=type_, severity=severity)
            result = _empty_result(metrics=(metric,), findings=(finding,))
            row = _findings_section(result).rows[0]
            assert row.note, (type_, severity)
            assert finding.title_key not in row.name, (type_, severity)
            assert finding.description_key not in row.note, (type_, severity)


def test_findings_section_unknown_metric_id_degrades_to_readable_fallback_not_a_crash():
    """A Finding whose metric_id has no matching MetricPresentation in
    result.metrics -- cannot happen from real build_analysis_result output,
    but must not crash an already-decided AnalysisResult, and must not show
    the bare, unhumanized metric_id/type/severity."""
    finding = _finding(metric_id="totally_unknown_metric", type_="weakness", severity="high")
    result = _empty_result(metrics=(), findings=(finding,))

    section = _findings_section(result)  # must not raise

    assert len(section.rows) == 1
    row = section.rows[0]
    assert row.name == "Totally unknown metric"  # humanized, not raw "totally_unknown_metric"
    assert row.note


def test_findings_section_unknown_severity_value_degrades_to_fallback_not_a_crash():
    finding = _finding(type_="weakness", severity="catastrophic")  # not a real FindingSeverity value
    metric = make_metric(metric_id="gonial_angle", display_name="Гониальный угол")
    result = _empty_result(metrics=(metric,), findings=(finding,))

    row = _findings_section(result).rows[0]  # must not raise (no KeyError)

    assert "catastrophic" not in row.note
    assert row.note


def test_findings_section_title_is_no_longer_the_bare_english_debug_label():
    section = _findings_section(_empty_result())
    assert section.title != "Findings"


def test_findings_section_empty_findings_still_renders_an_empty_section():
    section = _findings_section(_empty_result(findings=()))
    assert section.rows == []


def test_pdf_renderer_full_render_with_findings_produces_a_valid_pdf():
    """End-to-end through the real, public PdfReportRenderer().render() --
    not just the private _findings_section unit -- proving the fix works
    through the actual render path the product uses."""
    finding = _finding(type_="weakness", severity="high")
    metric = make_metric(metric_id="gonial_angle", display_name="Гониальный угол")
    result = _empty_result(metrics=(metric,), findings=(finding,))

    output_path = Path("scratch_findings_pdf_test.pdf")
    try:
        rendered = PdfReportRenderer().render(result, output_path)
        assert rendered.format == "pdf"
        assert output_path.exists() and output_path.stat().st_size > 0
    finally:
        output_path.unlink(missing_ok=True)


def test_rendering_findings_does_not_mutate_the_analysis_result():
    """Phase 17 sec.7: AnalysisResult before rendering == after rendering --
    the fix must change presentation only, never scoring/measurement data."""
    import dataclasses

    finding = _finding()
    metric = make_metric(metric_id="gonial_angle", display_name="Гониальный угол")
    result = _empty_result(metrics=(metric,), findings=(finding,))
    snapshot = dataclasses.replace(result)

    output_path = Path("scratch_findings_mutation_test.pdf")
    try:
        PdfReportRenderer().render(result, output_path)
    finally:
        output_path.unlink(missing_ok=True)

    assert result == snapshot


@requires_real_assets
def test_real_photo_main_pdf_findings_have_no_raw_key_leakage(tmp_path):
    """Real-photo regression (Phase 17 sec.8D): a genuine analyze_face()
    result must produce Findings rows with real Russian text, no raw
    metric_id/title_key/description_key leakage."""
    import cv2

    from cv_pipeline.analyze import analyze_face
    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    profile = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    with FaceLandmarkExtractor() as extractor:
        result = analyze_face(front, profile, extractor=extractor, embed_images=True)

    assert len(result.findings) > 0  # a real analysis has real findings to check

    section = _findings_section(result)
    assert len(section.rows) == len(result.findings)
    for finding, row in zip(result.findings, section.rows):
        assert finding.title_key not in row.name
        assert finding.title_key not in row.note
        assert finding.description_key not in row.name
        assert finding.description_key not in row.note
        # every metric_id in a real result has a matching MetricPresentation,
        # so the row name should be the real display_name, never the raw metric_id
        assert row.name != finding.metric_id

    output_path = tmp_path / "real_main_report.pdf"
    rendered = PdfReportRenderer().render(result, output_path)
    assert rendered.format == "pdf"
    assert output_path.exists() and output_path.stat().st_size > 0
