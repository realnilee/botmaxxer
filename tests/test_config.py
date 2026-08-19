import pytest

from cv_pipeline.config import CategoryWeights, PSLTier, psl_tier_label


def test_category_weights_default_sums_to_one():
    weights = CategoryWeights()
    assert weights.structural + weights.harmony + weights.presentation == pytest.approx(1.0)


def test_category_weights_rejects_non_normalized():
    with pytest.raises(ValueError):
        CategoryWeights(structural=0.5, harmony=0.5, presentation=0.5)


def test_psl_tier_label_boundaries():
    tiers = (PSLTier("LOW", 0.0), PSLTier("MID", 50.0), PSLTier("HIGH", 80.0))
    assert psl_tier_label(0.0, tiers) == "LOW"
    assert psl_tier_label(49.9, tiers) == "LOW"
    assert psl_tier_label(50.0, tiers) == "MID"
    assert psl_tier_label(79.9, tiers) == "MID"
    assert psl_tier_label(100.0, tiers) == "HIGH"
