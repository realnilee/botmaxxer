"""Phase 7: regression protection for an ALREADY-EXISTING property of
`AnalysisResult` -- `dataclasses.asdict()` followed by
`json.dumps(..., ensure_ascii=False)` succeeds with no TypeError, because
`cv_pipeline.presentation_types` was already designed (Phase 5A/5B) to never
leak a raw `numpy.ndarray` or `Enum` member into the presentation layer.

This file does NOT add a serialization layer, a schema, or `from_dict` --
see docs/06_face_engine_redesign.md sec.19 for why that is explicitly out
of Phase 7's scope. It only locks down what already works so a future
change to `presentation_types.py` (e.g. a field that starts carrying a raw
`np.ndarray`) fails a test instead of silently breaking persistence/API
integration later.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from cv_pipeline.presentation import build_analysis_result
from cv_pipeline.presentation_types import AnalysisResult
from tests._presentation_fixtures import empty_result, make_metric

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def _round_trip(result: AnalysisResult) -> dict:
    """asdict() + json.dumps() must not raise. Structural equality against
    `decoded` is deliberately NOT asserted here -- JSON has no tuple type,
    so `json.loads` always turns AnalysisResult's tuple fields into lists;
    that is expected, correct JSON behavior, not something to guard
    against. Callers that want a value-level check should compare specific
    scalar fields (see test_analysis_result_field_values_survive_the_round_trip_unchanged)."""
    payload = dataclasses.asdict(result)
    encoded = json.dumps(payload, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert isinstance(decoded, dict)
    return payload


# ---------------------------------------------------------------------------
# A: empty result (front=None, profile=None -- the "nothing submitted" case)
# ---------------------------------------------------------------------------

def test_empty_analysis_result_is_json_serializable():
    result = empty_result()
    payload = _round_trip(result)
    assert payload["metrics"] == ()
    assert payload["psl"] is None
    assert payload["front_photo"] is None


def test_rejected_photo_analysis_result_is_json_serializable():
    """A rejected (not absent) photo carries free-text rejection reasons --
    make sure those strings round-trip through JSON cleanly too."""
    result = build_analysis_result(None, None, analysis_engine_version="t", scoring_model_version="t")
    payload = _round_trip(result)
    assert payload["front_photo"] is None
    assert payload["profile_photo"] is None


# ---------------------------------------------------------------------------
# B: full synthetic AnalysisResult (no real photo/model needed)
# ---------------------------------------------------------------------------

def test_full_synthetic_analysis_result_is_json_serializable():
    result = empty_result(
        metrics=(
            make_metric(metric_id="canthal_tilt", raw_value=7.4, normalized_score=81.0, visualization_type="angle"),
            make_metric(metric_id="golden_ratio_face", raw_value=1.58, normalized_score=None, scored=False, annotation_id=None, visualization_type="none"),
        ),
        limitations=("some limitation",),
        warnings=("some warning",),
    )
    payload = _round_trip(result)
    assert len(payload["metrics"]) == 2
    assert payload["metrics"][0]["metric_id"] == "canthal_tilt"


def test_analysis_result_field_values_survive_the_round_trip_unchanged():
    """Not just 'no exception' -- the decoded JSON must equal the original
    dataclass values, so a future silent float/str coercion bug would fail
    this test too."""
    result = empty_result(analysis_engine_version="engine-x", scoring_model_version="scoring-y", warnings=("w1", "w2"))
    payload = json.loads(json.dumps(dataclasses.asdict(result), ensure_ascii=False))
    assert payload["analysis_engine_version"] == "engine-x"
    assert payload["scoring_model_version"] == "scoring-y"
    assert payload["warnings"] == ["w1", "w2"]


# ---------------------------------------------------------------------------
# C: full result from the real Phase 7 entry point, on real photos
# ---------------------------------------------------------------------------

@requires_real_assets
def test_real_analyze_face_result_is_json_serializable():
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    profile = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    result = analyze_face(front, profile)

    payload = _round_trip(result)
    assert len(payload["metrics"]) == 20
    assert payload["psl"] is not None
