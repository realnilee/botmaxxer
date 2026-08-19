"""Phase 4: data-model-only tests for cv_pipeline.scoring_types -- confirms
the dataclasses construct and hold the shape the aggregation logic
(scoring_engine.py) and its tests rely on."""
from cv_pipeline.scoring_types import (
    CategoryScore,
    DependencyGroupContribution,
    FacialAestheticScore,
    Finding,
    MetricExplanation,
    PotentialScore,
    PSLResult,
    RecommendationCandidate,
)


def _category_score(**overrides) -> CategoryScore:
    base = dict(
        category="structural", score_0_100=72.5, confidence=0.8, coverage=1.0, status="ok",
        effective_weight=0.45, contributing_metric_ids=("gonial_angle",), excluded_metric_ids=(),
        dependency_groups=(),
    )
    base.update(overrides)
    return CategoryScore(**base)


def test_category_score_constructs():
    cs = _category_score()
    assert cs.category == "structural"
    assert cs.score_0_100 == 72.5
    assert cs.confidence == 0.8


def test_category_score_allows_none_when_insufficient_data():
    cs = _category_score(category="presentation", score_0_100=None, confidence=0.0, coverage=0.0, status="insufficient_data", contributing_metric_ids=(), excluded_metric_ids=("skin_homogeneity",))
    assert cs.score_0_100 is None
    assert cs.status == "insufficient_data"


def test_dependency_group_contribution_constructs():
    group = DependencyGroupContribution(
        metric_ids=("e_line_upper_lip", "e_line_lower_lip", "nasolabial_angle"),
        shared_dependencies=("nose_tip", "chin_pogonion", "lip_top"),
        raw_weight_sum=0.9, effective_weight=0.35, blended_value=68.2,
    )
    assert len(group.metric_ids) == 3
    assert group.effective_weight < group.raw_weight_sum


def test_facial_aesthetic_score_references_only_category_scores():
    cs = _category_score()
    score = FacialAestheticScore(
        score_0_100=70.0, confidence=0.75, status="ok", category_scores=(cs,),
        presentation_compensation_applied=0.0,
    )
    field_names = set(FacialAestheticScore.__dataclass_fields__.keys())
    assert field_names == {"score_0_100", "confidence", "status", "category_scores", "presentation_compensation_applied"}


def test_psl_result_wraps_facial_aesthetic_score():
    cs = _category_score()
    fascore = FacialAestheticScore(score_0_100=70.0, confidence=0.75, status="ok", category_scores=(cs,), presentation_compensation_applied=0.0)
    psl = PSLResult(
        score_0_100=70.0, tier_label="above_average", community_tier_label="HTN", confidence=0.75,
        facial_aesthetic_score=fascore, analysis_engine_version="2.2.0-phase3.75", scoring_model_version="1.0.0",
    )
    assert psl.score_0_100 == psl.facial_aesthetic_score.score_0_100


def test_potential_score_constructs():
    p = PotentialScore(
        current_score=70.0, achievable_score=74.0, confidence=0.7,
        modifiable_metric_ids=("skin_homogeneity",),
        assumptions=("skin can be improved toward the ideal band via routine skincare",),
        limitations=("does not model surgical or medical intervention",),
    )
    assert p.achievable_score >= p.current_score


def test_finding_constructs():
    f = Finding(
        metric_id="facial_symmetry", type="strength", severity="low",
        title_key="symmetry_high", description_key="symmetry_high_desc",
        confidence_note="high confidence",
    )
    assert f.type == "strength"


def test_recommendation_candidate_has_no_surgical_safety_tier():
    candidate = RecommendationCandidate(
        target_metric_id="skin_homogeneity", action_type="skincare_routine",
        expected_effect="may improve skin tone evenness over time", modifiability="modifiable",
        evidence_level="strong", safety_level="lifestyle_only", confidence=0.6, priority=1,
    )
    assert candidate.safety_level in ("lifestyle_only", "requires_professional_guidance")


def test_metric_explanation_constructs():
    e = MetricExplanation(
        metric_id="canthal_tilt", label_ru="Кантальный тилт", raw_value=7.4, unit="degrees",
        score_0_100=81.0, confidence="high", status="ok", evidence_tier="moderate",
        why_it_matters="...", limitations="...",
    )
    assert e.raw_value == 7.4
