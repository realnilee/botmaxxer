"""Phase 5A: AnalysisResult / MetricPresentation / PhotoMetadata construction."""
from cv_pipeline.presentation_types import AnalysisResult, MetricPresentation, PhotoMetadata


def test_metric_presentation_constructs():
    mp = MetricPresentation(
        metric_id="canthal_tilt", display_name="Кантальный тилт", raw_value=7.4, unit="degrees",
        normalized_score=81.0, status="ok", confidence="high", evidence_tier="moderate", category="harmony",
        scored=True, experimental=False, modifiability="non_modifiable", interpretation="...",
        confidence_note="", visualization_type="angle", annotation_id="annotation:canthal_tilt", reference_source="Ing et al. 2007",
    )
    assert mp.scored is True
    assert mp.normalized_score == 81.0


def test_photo_metadata_constructs_for_rejected_photo():
    pm = PhotoMetadata(
        view="front", rejected=True, rejection_stage="quality", rejection_reasons=("too dark",),
        roll_degrees=None, yaw_degrees=None, detected_angle_bucket=None, has_facial_hair=None,
        soft_flags=(), quality_margin=None, profile_tilt_degrees=None, measurement_coverage=None,
    )
    assert pm.rejected is True
    assert pm.rejection_reasons == ("too dark",)


def test_analysis_result_constructs_minimal():
    result = AnalysisResult(
        analysis_engine_version="t", scoring_model_version="t", front_photo=None, profile_photo=None,
        metrics=(), psl=None, potential=None, findings=(), limitations=(), warnings=(),
    )
    assert result.metrics == ()
    assert result.psl is None


def test_analysis_result_is_immutable():
    result = AnalysisResult(
        analysis_engine_version="t", scoring_model_version="t", front_photo=None, profile_photo=None,
        metrics=(), psl=None, potential=None, findings=(), limitations=(), warnings=(),
    )
    try:
        result.analysis_engine_version = "changed"
        assert False, "AnalysisResult must be frozen"
    except AttributeError:
        pass
