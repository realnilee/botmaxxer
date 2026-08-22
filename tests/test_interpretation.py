"""Phase 4: cv_pipeline.interpretation.build_findings tests."""
from cv_pipeline.interpretation import build_findings
from cv_pipeline.metric_types import Confidence, MetricStatus
from tests._scoring_fixtures import make_result, not_applicable, unavailable


def test_high_score_produces_strength_finding():
    findings = build_findings([make_result("facial_symmetry", 90.0)])
    assert len(findings) == 1
    assert findings[0].type == "strength"
    assert findings[0].metric_id == "facial_symmetry"


def test_low_score_produces_weakness_finding():
    findings = build_findings([make_result("gonial_angle", 10.0)])
    assert findings[0].type == "weakness"


def test_mid_score_produces_neutral_finding():
    findings = build_findings([make_result("canthal_tilt", 55.0)])
    assert findings[0].type == "neutral"


def test_not_applicable_produces_no_finding():
    findings = build_findings([not_applicable("gonial_angle")])
    assert findings == []


def test_unavailable_produces_no_finding():
    findings = build_findings([unavailable("gonial_angle")])
    assert findings == []


def test_informational_metric_never_produces_a_finding():
    """Explicit scope limit: only CORE (scored) metrics generate findings --
    an informational ratio like philtrum_ratio must not produce a
    strength/weakness judgment, evidence-backed or not. (golden_ratio_face
    and facial_thirds used to be this test's example but were promoted into
    scoring in Phase 27/29 respectively, so philtrum_ratio -- the sole
    folklore metric Phase 29 did NOT promote, see its MetricDefinition.notes
    -- is the current valid "informational" example.)"""
    findings = build_findings([make_result("philtrum_ratio", 95.0)])
    assert findings == []


def test_experimental_metric_never_produces_a_finding():
    findings = build_findings([make_result("mentolabial_angle", 95.0)])
    assert findings == []


def test_occluded_status_gets_a_confidence_note_about_occlusion():
    findings = build_findings([make_result("gonial_angle", 80.0, confidence=Confidence.MEDIUM, status=MetricStatus.OCCLUDED)])
    assert "перекрыт" in findings[0].confidence_note or "occlu" in findings[0].confidence_note.lower()


def test_findings_are_sorted_strengths_and_weaknesses_before_neutral():
    findings = build_findings([
        make_result("canthal_tilt", 55.0),  # neutral
        make_result("facial_symmetry", 95.0),  # strength, high severity
        make_result("gonial_angle", 5.0),  # weakness, high severity
    ])
    types = [f.type for f in findings]
    assert types[-1] == "neutral"
    assert set(types[:-1]) == {"strength", "weakness"}


def test_findings_are_deterministic_for_same_input():
    metrics = [make_result("facial_symmetry", 90.0), make_result("gonial_angle", 10.0), make_result("canthal_tilt", 50.0)]
    first = build_findings(metrics)
    second = build_findings(metrics)
    assert first == second


def test_title_and_description_keys_are_lookup_keys_not_prose():
    """Explicit product instruction: structured keys, not Russian prose, at
    this layer."""
    findings = build_findings([make_result("facial_symmetry", 90.0)])
    assert findings[0].title_key == "facial_symmetry_strength"
    assert " " not in findings[0].title_key  # a lookup key, not a sentence
