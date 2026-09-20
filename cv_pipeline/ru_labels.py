"""Phase 20: single canonical source of Russian product-facing labels for
concepts that appear in MULTIPLE presentation surfaces (Telegram text,
cv_pipeline.html_report). Pure data, zero logic, zero imports beyond the
standard library -- deliberately NOT importing anything from cv_pipeline.config
or telegram_bot, so both layers can import this without creating a dependency
cycle or pulling in unrelated machinery.

Phase 19 established the precedent of small, duplicated per-renderer RU
dicts for concepts needed in exactly one or two places (Finding text). PSL
tier labels are needed in at least four places (Telegram history/compare
text, HTML report, and previously duplicated ad-hoc `.replace("_", " ")`
formatting) -- per Phase 20's explicit "не допускай разных переводов одного
и того же статуса" requirement, duplicating an 8-entry dict that many times
is exactly the drift risk that instruction warns about, so this one concept
gets a single shared module instead of another local copy.
"""
from __future__ import annotations

from cv_pipeline.lang import t

# Mirrors cv_pipeline.config.PSL_TIERS' `label` values exactly (the English
# snake_case internal tier name) -- kept as a separate dict rather than
# importing config's tuple because a label is a stable string key, not a
# score boundary; this module has zero dependency on config.py's boundaries
# changing. Keys MUST stay in sync with config.PSL_TIERS -- covered by
# tests/test_ru_labels.py's exhaustive cross-check against every
# psl_tier_label() output for the full 0-100 range.
PSL_TIER_LABEL_RU: dict[str, str] = {
    "very_low": t("Очень низкий", "Very low"),
    "low": t("Низкий", "Low"),
    "below_average": t("Ниже среднего", "Below average"),
    "average": t("Средний", "Average"),
    "above_average": t("Выше среднего", "Above average"),
    "high": t("Высокий", "High"),
    "very_high": t("Очень высокий", "Very high"),
    "exceptional": t("Исключительный", "Exceptional"),
}


def psl_tier_label_ru(tier_label: "str | None") -> str:
    """tier_label: PSLResult.tier_label / AnalysisRecord.psl_tier (the raw
    English key) -- returns the one canonical Russian phrase for it, used
    identically in Telegram text, HTML, history, and comparison. An unknown
    or missing key degrades to 'н/д' rather than leaking the raw English
    string -- see docs/06_face_engine_redesign.md sec.30."""
    if not tier_label:
        return t("н/д", "n/a")
    return PSL_TIER_LABEL_RU.get(tier_label, t("н/д", "n/a"))
