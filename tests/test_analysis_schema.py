"""Phase 8: tests for cv_pipeline.analysis_schema -- the persistence/
serialization boundary around AnalysisResult. See
docs/06_face_engine_redesign.md sec.20.

Covers, per the phase's explicit requirements: dict/JSON round-trip on an
empty result, a maximally-complete synthetic result (core + informational +
experimental metrics, PSL, category scores, dependency groups, potential,
findings, annotations with nested points/lines, photo metadata including a
rejected photo, an embedded image) and a real analyze_face() result;
rejected-vs-absent photo semantics; tuple restoration; schema_version
policy (current/missing/unsupported-major/malformed); unknown-field
tolerance; missing-required-field and corrupted-nested-object errors;
historical (registry-unknown) metric_id tolerance; and HTML renderer
compatibility of a restored result.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from cv_pipeline.analysis_schema import (
    ANALYSIS_RESULT_SCHEMA_VERSION,
    InvalidAnalysisResultError,
    UnsupportedAnalysisSchemaError,
    analysis_result_from_dict,
    analysis_result_from_json,
    analysis_result_to_dict,
    analysis_result_to_json,
)
from cv_pipeline.presentation import build_analysis_result, build_metric_presentation
from cv_pipeline.presentation_types import Annotation, AnnotationPoint, AnalysisResult, EmbeddedImage, PhotoMetadata
from cv_pipeline.scoring_engine import compute_potential_score, compute_psl_result
from cv_pipeline.interpretation import build_findings
from tests._presentation_fixtures import empty_result
from tests._scoring_fixtures import average_profile, make_result

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def _synthetic_full_result() -> AnalysisResult:
    """A maximally-complete AnalysisResult built entirely from EXISTING
    scoring/presentation builders (compute_psl_result, compute_potential_score,
    build_findings, build_metric_presentation) plus hand-built Annotation/
    PhotoMetadata/EmbeddedImage -- no real photo or MediaPipe model needed,
    so this fixture (and every test that uses it) runs unconditionally."""
    core = average_profile()  # all 7 CORE metrics, score=55, confidence=HIGH
    informational = [make_result("golden_ratio_face", None, raw_value=1.58), make_result("midface_ratio", 0.0, raw_value=1.37)]
    experimental = [make_result("mentolabial_angle", 40.0, raw_value=93.2)]
    merged = core + informational + experimental

    psl = compute_psl_result(merged, analysis_engine_version="schema-test-engine", scoring_model_version="schema-test-scoring")
    potential = compute_potential_score(merged)
    findings = tuple(build_findings(merged))
    metrics = tuple(build_metric_presentation(r) for r in merged)

    annotation = Annotation(
        annotation_id="annotation:canthal_tilt", metric_id="canthal_tilt", view="front",
        points=(AnnotationPoint("eye_left_inner", 100.0, 200.0), AnnotationPoint("eye_left_outer", 140.0, 195.0)),
        lines=(("eye_left_inner", "eye_left_outer"),), region_indices=(), label="Кантальный тилт",
        visualization_type="angle", confidence="high", dependency_group_id=None,
    )
    region_annotation = Annotation(
        annotation_id="annotation:skin_homogeneity", metric_id="skin_homogeneity", view="front",
        points=(), lines=(), region_indices=(1, 2, 3), label="Однородность кожи",
        visualization_type="region", confidence="medium", dependency_group_id=None,
        region_points=(AnnotationPoint("oval_1", 10.0, 20.0), AnnotationPoint("oval_2", 30.0, 40.0)),
    )

    front_photo = PhotoMetadata(
        view="front", rejected=False, rejection_stage=None, rejection_reasons=(),
        roll_degrees=1.2, yaw_degrees=3.4, detected_angle_bucket="front", has_facial_hair=False,
        soft_flags=("минорный флаг",), quality_margin=0.8, profile_tilt_degrees=None, measurement_coverage=0.95,
    )
    profile_photo = PhotoMetadata(
        view="profile", rejected=True, rejection_stage="quality", rejection_reasons=("image too dark",),
        roll_degrees=None, yaw_degrees=None, detected_angle_bucket=None, has_facial_hair=None,
        soft_flags=(), quality_margin=None, profile_tilt_degrees=None, measurement_coverage=None,
    )

    embedded = EmbeddedImage(data_uri="data:image/jpeg;base64,AAAA", width=100, height=200)

    return AnalysisResult(
        analysis_engine_version="schema-test-engine", scoring_model_version="schema-test-scoring",
        front_photo=front_photo, profile_photo=profile_photo, metrics=metrics, psl=psl, potential=potential,
        findings=findings, limitations=("some limitation",), warnings=("some warning",),
        annotations=(annotation, region_annotation), front_image=embedded, profile_image=None,
    )


# ---------------------------------------------------------------------------
# 1: empty result
# ---------------------------------------------------------------------------

def test_empty_result_dict_round_trip():
    result = empty_result()
    restored = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored == result


def test_empty_result_json_round_trip():
    result = empty_result()
    restored = analysis_result_from_json(analysis_result_to_json(result))
    assert restored == result


# ---------------------------------------------------------------------------
# 2: full synthetic result
# ---------------------------------------------------------------------------

def test_full_synthetic_result_dict_round_trip():
    result = _synthetic_full_result()
    restored = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored == result


def test_full_synthetic_result_json_round_trip():
    result = _synthetic_full_result()
    restored = analysis_result_from_json(analysis_result_to_json(result))
    assert restored == result
    # spot-check the fields the phase explicitly calls out
    assert restored.psl.score_0_100 == result.psl.score_0_100
    assert restored.psl.facial_aesthetic_score.category_scores == result.psl.facial_aesthetic_score.category_scores
    assert restored.potential == result.potential
    assert restored.findings == result.findings
    assert any(m.experimental for m in restored.metrics)
    assert any(not m.scored for m in restored.metrics)
    assert any(m.scored for m in restored.metrics)


# ---------------------------------------------------------------------------
# 3/4/5: rejected front / rejected profile / front-only -- ABSENT vs REJECTED
# ---------------------------------------------------------------------------

def test_rejected_front_photo_metadata_survives_round_trip():
    result = empty_result(front_photo=PhotoMetadata(
        view="front", rejected=True, rejection_stage="quality", rejection_reasons=("too dark", "too small"),
        roll_degrees=None, yaw_degrees=None, detected_angle_bucket=None, has_facial_hair=None,
        soft_flags=(), quality_margin=None, profile_tilt_degrees=None, measurement_coverage=None,
    ))
    restored = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored.front_photo is not None
    assert restored.front_photo.rejected is True
    assert restored.front_photo.rejection_stage == "quality"
    assert restored.front_photo.rejection_reasons == ("too dark", "too small")
    assert isinstance(restored.front_photo.rejection_reasons, tuple)


def test_rejected_profile_photo_metadata_survives_round_trip():
    result = empty_result(profile_photo=PhotoMetadata(
        view="profile", rejected=True, rejection_stage="face_detection", rejection_reasons=("лицо не найдено",),
        roll_degrees=None, yaw_degrees=None, detected_angle_bucket=None, has_facial_hair=None,
        soft_flags=(), quality_margin=None, profile_tilt_degrees=None, measurement_coverage=None,
    ))
    restored = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored.profile_photo is not None
    assert restored.profile_photo.rejected is True
    assert restored.profile_photo.rejection_stage == "face_detection"


def test_absent_photo_stays_none_not_a_rejected_placeholder():
    """front=None (never submitted) must round-trip to None, never to a
    PhotoMetadata(rejected=...) -- the two states must never collapse."""
    result = build_analysis_result(None, None, analysis_engine_version="t", scoring_model_version="t")
    restored = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored.front_photo is None
    assert restored.profile_photo is None
    assert restored == result


def test_front_only_result_profile_stays_absent_after_round_trip():
    result = _synthetic_full_result()
    result = dataclasses.replace(result, profile_photo=None)
    restored = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored.profile_photo is None
    assert restored.front_photo is not None


# ---------------------------------------------------------------------------
# 6: full real-photo result via analyze_face()
# ---------------------------------------------------------------------------

@requires_real_assets
def test_real_analyze_face_result_round_trips():
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    profile = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    result = analyze_face(front, profile)

    restored_dict = analysis_result_from_dict(analysis_result_to_dict(result))
    assert restored_dict == result

    restored_json = analysis_result_from_json(analysis_result_to_json(result))
    assert restored_json == result
    assert len(restored_json.metrics) == 20
    assert len(restored_json.annotations) == 19  # Phase 27: golden_ratio_face gained a real annotation


# ---------------------------------------------------------------------------
# 7: JSON string round-trip (dedicated, on top of the coverage above)
# ---------------------------------------------------------------------------

def test_json_string_round_trip_produces_valid_json_text():
    result = _synthetic_full_result()
    text = analysis_result_to_json(result)
    assert isinstance(text, str)
    parsed = json.loads(text)  # must be valid JSON on its own, independent of our reader
    assert parsed["schema_version"] == ANALYSIS_RESULT_SCHEMA_VERSION
    restored = analysis_result_from_json(text)
    assert restored == result


# ---------------------------------------------------------------------------
# 8: tuple restoration (explicit, isolated)
# ---------------------------------------------------------------------------

def test_tuple_fields_are_real_tuples_not_lists_after_round_trip():
    result = _synthetic_full_result()
    restored = analysis_result_from_json(analysis_result_to_json(result))
    assert isinstance(restored.metrics, tuple)
    assert isinstance(restored.limitations, tuple)
    assert isinstance(restored.warnings, tuple)
    assert isinstance(restored.findings, tuple)
    assert isinstance(restored.annotations, tuple)
    annotation = next(a for a in restored.annotations if a.metric_id == "canthal_tilt")
    assert isinstance(annotation.points, tuple)
    assert isinstance(annotation.lines, tuple)
    assert isinstance(annotation.lines[0], tuple)  # nested tuple-of-tuples (Annotation.lines: tuple[tuple[str, str], ...])
    assert annotation.lines[0] == ("eye_left_inner", "eye_left_outer")
    region_annotation = next(a for a in restored.annotations if a.metric_id == "skin_homogeneity")
    assert isinstance(region_annotation.region_indices, tuple)
    assert isinstance(region_annotation.region_points, tuple)


# ---------------------------------------------------------------------------
# 9: schema_version policy
# ---------------------------------------------------------------------------

def test_current_schema_version_is_accepted():
    result = empty_result()
    data = analysis_result_to_dict(result)
    assert data["schema_version"] == ANALYSIS_RESULT_SCHEMA_VERSION
    analysis_result_from_dict(data)  # must not raise


def test_missing_schema_version_is_rejected():
    result = empty_result()
    data = analysis_result_to_dict(result)
    del data["schema_version"]
    with pytest.raises(UnsupportedAnalysisSchemaError):
        analysis_result_from_dict(data)


def test_unsupported_major_schema_version_is_rejected():
    result = empty_result()
    data = analysis_result_to_dict(result)
    data["schema_version"] = "2.0"
    with pytest.raises(UnsupportedAnalysisSchemaError):
        analysis_result_from_dict(data)


def test_malformed_schema_version_is_rejected():
    result = empty_result()
    data = analysis_result_to_dict(result)
    for bad_version in ("garbage", "1", "", 1.0, None):
        data["schema_version"] = bad_version
        with pytest.raises(UnsupportedAnalysisSchemaError):
            analysis_result_from_dict(data)


# ---------------------------------------------------------------------------
# 10: unknown fields are tolerated
# ---------------------------------------------------------------------------

def test_unknown_top_level_field_is_ignored():
    result = empty_result()
    data = analysis_result_to_dict(result)
    data["a_field_from_a_future_schema_1_x"] = {"anything": "at all"}
    restored = analysis_result_from_dict(data)
    assert restored == result


def test_unknown_nested_field_is_ignored():
    result = _synthetic_full_result()
    data = analysis_result_to_dict(result)
    data["metrics"][0]["a_future_metric_field"] = 12345
    restored = analysis_result_from_dict(data)
    assert restored == result


def test_historical_record_missing_tier_sex_profile_defaults_to_unspecified():
    """Phase 27 added PSLResult.tier_sex_profile -- a record saved before
    that field existed (dict simply has no such key, exactly what a real
    pre-Phase-27 database row looks like) must still deserialize, with the
    field defaulting to 'unspecified' rather than raising."""
    result = _synthetic_full_result()
    data = analysis_result_to_dict(result)
    assert "tier_sex_profile" in data["psl"]  # sanity: the current serializer does write it
    del data["psl"]["tier_sex_profile"]
    restored = analysis_result_from_dict(data)
    assert restored.psl.tier_sex_profile == "unspecified"


# ---------------------------------------------------------------------------
# 11: missing required field
# ---------------------------------------------------------------------------

def test_missing_required_top_level_field_raises_invalid_result_error():
    result = empty_result()
    data = analysis_result_to_dict(result)
    del data["metrics"]
    with pytest.raises(InvalidAnalysisResultError):
        analysis_result_from_dict(data)


def test_missing_required_nested_field_raises_invalid_result_error():
    result = _synthetic_full_result()
    data = analysis_result_to_dict(result)
    del data["metrics"][0]["metric_id"]
    with pytest.raises(InvalidAnalysisResultError):
        analysis_result_from_dict(data)


# ---------------------------------------------------------------------------
# 12: corrupted nested object
# ---------------------------------------------------------------------------

def test_corrupted_annotation_point_raises_invalid_result_error_not_a_raw_exception():
    result = _synthetic_full_result()
    # round-trip through JSON first so nested tuples become mutable lists,
    # same shape a real persistence layer would hand back
    data = json.loads(analysis_result_to_json(result))
    data["annotations"][0]["points"][0] = "not-a-dict-at-all"
    with pytest.raises(InvalidAnalysisResultError):
        analysis_result_from_dict(data)


def test_wrong_type_for_scalar_field_is_a_shape_error_not_silently_accepted_where_it_matters():
    """A dataclass-typed field given a non-mapping value must be rejected
    cleanly -- e.g. psl given a bare string instead of an object."""
    result = _synthetic_full_result()
    data = analysis_result_to_dict(result)
    data["psl"] = "not-an-object"
    with pytest.raises(InvalidAnalysisResultError):
        analysis_result_from_dict(data)


def test_non_mapping_top_level_payload_raises_invalid_result_error():
    with pytest.raises(InvalidAnalysisResultError):
        analysis_result_from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_malformed_json_string_raises_invalid_result_error_not_json_decode_error():
    with pytest.raises(InvalidAnalysisResultError):
        analysis_result_from_json("{not valid json")


# ---------------------------------------------------------------------------
# 13: historical (registry-unknown) metric_id
# ---------------------------------------------------------------------------

def test_unknown_historical_metric_id_does_not_break_deserialization():
    result = _synthetic_full_result()
    data = analysis_result_to_dict(result)
    data["metrics"][0]["metric_id"] = "a_metric_that_was_renamed_or_removed_since"
    restored = analysis_result_from_dict(data)  # must NOT raise -- no registry validation, see module docstring
    assert restored.metrics[0].metric_id == "a_metric_that_was_renamed_or_removed_since"


# ---------------------------------------------------------------------------
# 14: renderer compatibility
# ---------------------------------------------------------------------------

def test_restored_result_renders_to_html_without_extra_conversion(tmp_path):
    from cv_pipeline.report_renderer import HtmlReportRenderer

    result = _synthetic_full_result()
    restored = analysis_result_from_json(analysis_result_to_json(result))

    rendered = HtmlReportRenderer().render(restored, tmp_path / "restored.html")
    assert rendered.format == "html"
    assert "<!doctype html>" in rendered.content.lower()
    assert "Кантальный тилт" in rendered.content  # a metric display name made it through the round trip


def test_restored_result_renders_to_pdf_without_extra_conversion(tmp_path):
    from cv_pipeline.report_renderer import PdfReportRenderer

    result = _synthetic_full_result()
    restored = analysis_result_from_json(analysis_result_to_json(result))

    output_path = tmp_path / "restored.pdf"
    rendered = PdfReportRenderer().render(restored, output_path)
    assert rendered.format == "pdf"
    assert output_path.exists() and output_path.stat().st_size > 0


@requires_real_assets
def test_real_result_serialize_deserialize_html_render_end_to_end(tmp_path):
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    profile = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    result = analyze_face(front, profile)

    restored = analysis_result_from_json(analysis_result_to_json(result))

    from cv_pipeline.report_renderer import HtmlReportRenderer

    rendered = HtmlReportRenderer().render(restored, tmp_path / "real_restored.html")
    assert "Эстетическая оценка лица" in rendered.content
    assert "Основные показатели" in rendered.content


# ---------------------------------------------------------------------------
# Static architecture guard: analysis_schema.py is a pure adapter, no
# business-logic imports -- same AST-parsing pattern as
# tests/test_report_renderer.py / tests/test_analyze.py.
# ---------------------------------------------------------------------------

def _imported_modules(source_path: Path) -> set[str]:
    import ast

    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
    return imported


def test_analysis_schema_module_has_no_business_logic_imports():
    source = PROJECT_ROOT / "cv_pipeline" / "analysis_schema.py"
    imported = _imported_modules(source)
    forbidden = {
        "cv_pipeline.scoring_engine", "cv_pipeline.metric_registry", "cv_pipeline.reference_points",
        "cv_pipeline.pipeline", "cv_pipeline.annotation", "cv_pipeline.html_report", "cv_pipeline.report_renderer",
        "cv_pipeline.analyze",
    }
    assert not (imported & forbidden), imported & forbidden
