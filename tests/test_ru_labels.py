"""Phase 20: cv_pipeline.ru_labels -- the single shared PSL tier RU-label
map used identically across Telegram text, HTML, history, and comparison
(see the module's own docstring for why this is centralized instead of
duplicated per-renderer, unlike Phase 19's Finding-text dicts)."""
from __future__ import annotations

import numpy as np

from cv_pipeline.config import PSL_TIERS, psl_tier_label
from cv_pipeline.ru_labels import PSL_TIER_LABEL_RU, psl_tier_label_ru


def test_every_real_psl_tier_has_a_russian_translation():
    """The keys in PSL_TIER_LABEL_RU must exactly match every label
    config.PSL_TIERS can actually produce -- a drift here would silently
    fall back to 'н/д' for a real, valid tier."""
    real_labels = {tier.label for tier in PSL_TIERS}
    assert set(PSL_TIER_LABEL_RU) == real_labels


def test_psl_tier_label_ru_covers_the_full_score_range():
    for score in np.linspace(0.0, 100.0, 201):
        label = psl_tier_label(float(score))
        translated = psl_tier_label_ru(label)
        assert translated != "н/д", (score, label)
        assert translated in PSL_TIER_LABEL_RU.values()


def test_psl_tier_label_ru_handles_missing_and_unknown_gracefully():
    assert psl_tier_label_ru(None) == "н/д"
    assert psl_tier_label_ru("") == "н/д"
    assert psl_tier_label_ru("totally_unknown_tier") == "н/д"


def test_psl_tier_label_ru_never_leaks_the_raw_english_key():
    for raw_label in PSL_TIER_LABEL_RU:
        translated = psl_tier_label_ru(raw_label)
        assert raw_label not in translated  # no english snake_case leaking through
        assert "_" not in translated
