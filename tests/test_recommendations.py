"""Phase 14: unit tests for cv_pipeline.recommendations -- pure domain
logic over an already-computed AnalysisResult (specifically its `metrics`
and `findings` fields). No I/O, no CV, no persistence. See
docs/06_face_engine_redesign.md sec.26.
"""
from __future__ import annotations

from cv_pipeline.presentation_types import AnalysisResult, MetricPresentation
from cv_pipeline.recommendations import (
    KIND_PRIORITY,
    KIND_STRENGTH,
    MAX_ITEMS_PER_LIST,
    generate_recommendations,
)
from cv_pipeline.scoring_types import Finding
from tests._presentation_fixtures import empty_result, make_metric


def _finding(metric_id: str, type_: str, severity: str = "medium") -> Finding:
    return Finding(
        metric_id=metric_id, type=type_, severity=severity,
        title_key=f"{metric_id}_{type_}", description_key=f"{metric_id}_{type_}_desc",
        confidence_note="",
    )


def _metric(metric_id: str, *, normalized_score, evidence_tier="moderate", confidence="high", experimental=False, scored=True) -> MetricPresentation:
    return make_metric(
        metric_id=metric_id, normalized_score=normalized_score, evidence_tier=evidence_tier,
        confidence=confidence, experimental=experimental, scored=scored,
    )


def _result(metrics, findings) -> AnalysisResult:
    return empty_result(metrics=tuple(metrics), findings=tuple(findings))


# ---------------------------------------------------------------------------
# Empty / degenerate input
# ---------------------------------------------------------------------------

def test_empty_analysis_result_yields_empty_recommendation_result():
    result = generate_recommendations(empty_result())
    assert result.priorities == ()
    assert result.strengths == ()
    assert result.total_priority_candidates == 0
    assert result.total_strength_candidates == 0


# ---------------------------------------------------------------------------
# All strong / all weak / mixed
# ---------------------------------------------------------------------------

def test_all_metrics_strong_yields_only_strengths():
    metrics = [_metric(f"m{i}", normalized_score=90.0 - i) for i in range(5)]
    findings = [_finding(f"m{i}", "strength", "high") for i in range(5)]
    rec = generate_recommendations(_result(metrics, findings))

    assert rec.priorities == ()
    assert len(rec.strengths) == MAX_ITEMS_PER_LIST
    assert rec.total_strength_candidates == 5
    assert all(s.kind == KIND_STRENGTH for s in rec.strengths)


def test_all_metrics_weak_yields_only_priorities():
    metrics = [_metric(f"m{i}", normalized_score=10.0 + i) for i in range(5)]
    findings = [_finding(f"m{i}", "weakness", "high") for i in range(5)]
    rec = generate_recommendations(_result(metrics, findings))

    assert rec.strengths == ()
    assert len(rec.priorities) == MAX_ITEMS_PER_LIST
    assert rec.total_priority_candidates == 5
    assert all(p.kind == KIND_PRIORITY for p in rec.priorities)


def test_mixed_metrics_populate_both_lists():
    metrics = [
        _metric("weak_a", normalized_score=20.0), _metric("weak_b", normalized_score=30.0),
        _metric("strong_a", normalized_score=90.0), _metric("strong_b", normalized_score=80.0),
        _metric("neutral_a", normalized_score=55.0),
    ]
    findings = [
        _finding("weak_a", "weakness"), _finding("weak_b", "weakness"),
        _finding("strong_a", "strength"), _finding("strong_b", "strength"),
        _finding("neutral_a", "neutral"),
    ]
    rec = generate_recommendations(_result(metrics, findings))

    assert {p.metric_id for p in rec.priorities} == {"weak_a", "weak_b"}
    assert {s.metric_id for s in rec.strengths} == {"strong_a", "strong_b"}
    # neutral never appears in either list
    assert "neutral_a" not in {p.metric_id for p in rec.priorities}
    assert "neutral_a" not in {s.metric_id for s in rec.strengths}


# ---------------------------------------------------------------------------
# Priority ordering: lower score -> higher priority (rank 1 first)
# ---------------------------------------------------------------------------

def test_priority_rank_1_is_lowest_score():
    metrics = [_metric("m_low", normalized_score=10.0), _metric("m_mid", normalized_score=30.0)]
    findings = [_finding("m_low", "weakness"), _finding("m_mid", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))

    assert rec.priorities[0].metric_id == "m_low"
    assert rec.priorities[0].priority == 1
    assert rec.priorities[1].metric_id == "m_mid"
    assert rec.priorities[1].priority == 2


def test_strength_rank_1_is_highest_score():
    metrics = [_metric("m_high", normalized_score=95.0), _metric("m_mid", normalized_score=80.0)]
    findings = [_finding("m_high", "strength"), _finding("m_mid", "strength")]
    rec = generate_recommendations(_result(metrics, findings))

    assert rec.strengths[0].metric_id == "m_high"
    assert rec.strengths[0].priority == 1
    assert rec.strengths[1].metric_id == "m_mid"


# ---------------------------------------------------------------------------
# Threshold edges -- MY code trusts Finding.type/severity as given; these
# tests confirm that trust is applied faithfully, not that interpretation.py
# picked the right numeric boundary (that's interpretation.py's own tests).
# ---------------------------------------------------------------------------

def test_neutral_finding_never_included_regardless_of_score():
    metrics = [_metric("m", normalized_score=69.9)]
    findings = [_finding("m", "neutral", "low")]
    rec = generate_recommendations(_result(metrics, findings))
    assert rec.priorities == ()
    assert rec.strengths == ()


def test_weakness_finding_with_score_just_below_a_would_be_boundary_is_a_priority():
    metrics = [_metric("m", normalized_score=39.9)]
    findings = [_finding("m", "weakness", "high")]
    rec = generate_recommendations(_result(metrics, findings))
    assert len(rec.priorities) == 1
    assert rec.priorities[0].current_score == 39.9


def test_strength_finding_with_score_just_above_a_would_be_boundary_is_a_strength():
    metrics = [_metric("m", normalized_score=70.1)]
    findings = [_finding("m", "strength", "low")]
    rec = generate_recommendations(_result(metrics, findings))
    assert len(rec.strengths) == 1
    assert rec.strengths[0].current_score == 70.1


# ---------------------------------------------------------------------------
# Determinism / ties
# ---------------------------------------------------------------------------

def test_output_is_deterministic_across_repeated_calls():
    metrics = [_metric(f"m{i}", normalized_score=float(50 - i)) for i in range(6)]
    findings = [_finding(f"m{i}", "weakness") for i in range(6)]
    result = _result(metrics, findings)

    first = generate_recommendations(result)
    second = generate_recommendations(result)
    assert first == second


def test_tied_scores_broken_by_metric_id():
    metrics = [_metric("zzz", normalized_score=20.0), _metric("aaa", normalized_score=20.0)]
    findings = [_finding("zzz", "weakness"), _finding("aaa", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))
    assert [p.metric_id for p in rec.priorities] == ["aaa", "zzz"]


# ---------------------------------------------------------------------------
# Missing normalized_score -- must not crash
# ---------------------------------------------------------------------------

def test_missing_normalized_score_does_not_crash_and_sorts_after_real_scores():
    metrics = [_metric("has_score", normalized_score=20.0), _metric("no_score", normalized_score=None)]
    findings = [_finding("has_score", "weakness"), _finding("no_score", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))

    assert len(rec.priorities) == 2
    assert rec.priorities[0].metric_id == "has_score"
    assert rec.priorities[1].metric_id == "no_score"
    assert rec.priorities[1].current_score is None


# ---------------------------------------------------------------------------
# Informational / experimental / CORE semantics
# ---------------------------------------------------------------------------

def test_informational_metric_never_becomes_a_recommendation_even_if_a_finding_exists():
    """Defensive: real `findings` never contains an informational metric
    (interpretation.py already filters to CORE-only), but this proves the
    engine itself also refuses to promote one if the invariant is ever
    violated upstream."""
    metrics = [_metric("informational", normalized_score=10.0, scored=False)]
    findings = [_finding("informational", "weakness", "high")]
    rec = generate_recommendations(_result(metrics, findings))
    assert rec.priorities == ()
    assert rec.total_priority_candidates == 0


def test_experimental_metric_never_becomes_a_recommendation():
    metrics = [_metric("experimental_m", normalized_score=95.0, experimental=True)]
    findings = [_finding("experimental_m", "strength", "high")]
    rec = generate_recommendations(_result(metrics, findings))
    assert rec.strengths == ()
    assert rec.total_strength_candidates == 0


def test_core_metric_with_finding_is_used_normally():
    metrics = [_metric("core_m", normalized_score=20.0, scored=True, experimental=False)]
    findings = [_finding("core_m", "weakness", "high")]
    rec = generate_recommendations(_result(metrics, findings))
    assert len(rec.priorities) == 1
    assert rec.priorities[0].metric_id == "core_m"


# ---------------------------------------------------------------------------
# Evidence tier / confidence handling -- demoted, never promoted
# ---------------------------------------------------------------------------

def test_weak_evidence_priority_ranks_after_strong_evidence_even_with_a_worse_score():
    metrics = [
        _metric("weak_evidence_worse_score", normalized_score=5.0, evidence_tier="weak"),
        _metric("strong_evidence_better_score", normalized_score=35.0, evidence_tier="strong"),
    ]
    findings = [_finding("weak_evidence_worse_score", "weakness"), _finding("strong_evidence_better_score", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))

    assert rec.priorities[0].metric_id == "strong_evidence_better_score"
    assert rec.priorities[1].metric_id == "weak_evidence_worse_score"


def test_low_confidence_metric_demoted_like_weak_evidence():
    metrics = [
        _metric("low_confidence_worse_score", normalized_score=5.0, confidence="low"),
        _metric("high_confidence_better_score", normalized_score=35.0, confidence="high"),
    ]
    findings = [_finding("low_confidence_worse_score", "weakness"), _finding("high_confidence_better_score", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))

    assert rec.priorities[0].metric_id == "high_confidence_better_score"
    assert rec.priorities[1].metric_id == "low_confidence_worse_score"


def test_folklore_evidence_treated_same_as_weak():
    metrics = [_metric("m", normalized_score=10.0, evidence_tier="folklore")]
    findings = [_finding("m", "weakness", "high")]
    rec = generate_recommendations(_result(metrics, findings))
    assert len(rec.priorities) == 1  # still included, just would be demoted relative to others


# ---------------------------------------------------------------------------
# Duplicate metric ids / unknown metric id / missing category
# ---------------------------------------------------------------------------

def test_duplicate_metric_ids_in_metrics_tuple_does_not_duplicate_the_recommendation():
    metrics = [
        _metric("dup", normalized_score=10.0),
        _metric("dup", normalized_score=15.0),  # last one wins, see module docstring
    ]
    findings = [_finding("dup", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))
    assert len(rec.priorities) == 1
    assert rec.priorities[0].current_score == 15.0


def test_finding_with_no_matching_metric_is_skipped_not_a_crash():
    """A metric_id present in `findings` but absent from `metrics` (should
    not happen from real build_analysis_result output, but must not crash
    an already-decided AnalysisResult)."""
    findings = [_finding("ghost_metric", "weakness", "high")]
    rec = generate_recommendations(_result([], findings))
    assert rec.priorities == ()
    assert rec.total_priority_candidates == 0


def test_missing_category_does_not_crash():
    metrics = [make_metric(metric_id="m", normalized_score=10.0, category=None)]
    findings = [_finding("m", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))
    assert rec.priorities[0].category is None


# ---------------------------------------------------------------------------
# Maximum 3 priorities / 3 strengths, extras still counted
# ---------------------------------------------------------------------------

def test_more_than_three_weaknesses_caps_at_three_but_counts_all():
    metrics = [_metric(f"m{i}", normalized_score=float(i)) for i in range(6)]
    findings = [_finding(f"m{i}", "weakness") for i in range(6)]
    rec = generate_recommendations(_result(metrics, findings))
    assert len(rec.priorities) == MAX_ITEMS_PER_LIST
    assert rec.total_priority_candidates == 6


def test_more_than_three_strengths_caps_at_three_but_counts_all():
    metrics = [_metric(f"m{i}", normalized_score=float(90 + i)) for i in range(5)]
    findings = [_finding(f"m{i}", "strength") for i in range(5)]
    rec = generate_recommendations(_result(metrics, findings))
    assert len(rec.strengths) == MAX_ITEMS_PER_LIST
    assert rec.total_strength_candidates == 5


def test_same_metric_never_appears_in_both_priorities_and_strengths():
    """A Finding is exactly one of weakness/strength/neutral -- structurally
    impossible for interpretation.py to produce both for the same metric_id
    in one AnalysisResult, but this documents/locks that guarantee from the
    consuming side too."""
    metrics = [_metric("m", normalized_score=20.0)]
    findings = [_finding("m", "weakness")]
    rec = generate_recommendations(_result(metrics, findings))
    priority_ids = {p.metric_id for p in rec.priorities}
    strength_ids = {s.metric_id for s in rec.strengths}
    assert not (priority_ids & strength_ids)


# ---------------------------------------------------------------------------
# Semantic: normalized_score decides, not raw_value
# ---------------------------------------------------------------------------

def test_raw_value_changes_but_normalized_score_same_yields_identical_recommendation():
    metrics_a = [make_metric(metric_id="m", raw_value=1.0, normalized_score=20.0)]
    metrics_b = [make_metric(metric_id="m", raw_value=99.0, normalized_score=20.0)]
    findings = [_finding("m", "weakness", "high")]

    rec_a = generate_recommendations(_result(metrics_a, findings))
    rec_b = generate_recommendations(_result(metrics_b, findings))

    assert rec_a.priorities[0].title == rec_b.priorities[0].title
    assert rec_a.priorities[0].description == rec_b.priorities[0].description
    assert rec_a.priorities[0].current_score == rec_b.priorities[0].current_score == 20.0


# ---------------------------------------------------------------------------
# Safety: no medical/surgical vocabulary in generated text
# ---------------------------------------------------------------------------

def test_generated_text_contains_no_medical_or_surgical_vocabulary():
    metrics = [_metric("m1", normalized_score=10.0), _metric("m2", normalized_score=95.0)]
    findings = [_finding("m1", "weakness", "high"), _finding("m2", "strength", "high")]
    rec = generate_recommendations(_result(metrics, findings))

    forbidden_words = ("операц", "хирург", "филлер", "лечени", "диагноз", "патолог", "дефект", "лекарств")
    all_text = " ".join(
        item.title.lower() + " " + item.description.lower() for item in (*rec.priorities, *rec.strengths)
    )
    for word in forbidden_words:
        assert word not in all_text
