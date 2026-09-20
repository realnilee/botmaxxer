"""English version of the HTML report (html_report.py), used only when
BOT_LANG=en.

Two mechanisms, both driven from this one file so the whole English report
can be proofread in one place and the Russian report's code stays untouched:

1. OVERRIDES: the module-level lookup tables in html_report.py (category
   names, finding sentences, ...) are replaced by their English twins via
   apply_overrides().
2. PHRASES: the fixed Russian phrases baked into html_report.py's HTML
   templates are swapped for English ones in the finished document by
   localize_html(). Phrases are matched whole and longest-first, so a short
   phrase can never eat a piece of a longer one. tests/test_english_bot.py
   renders a full report in English and fails if any Cyrillic is left, which
   is what guarantees this table is complete.

This module is pure text: it imports nothing from the scoring/geometry layers
(html_report.py must stay a pure view module).
"""
from __future__ import annotations

OVERRIDES: dict[str, object] = {
    "_MODIFIABILITY_LABEL_RU": {
        "modifiable": "can be changed (care / lifestyle)",
        "partially_modifiable": "partly changeable",
        "non_modifiable": "anatomical feature, does not change",
    },
    "_CATEGORY_LABEL_RU": {"structural": "Structure", "harmony": "Harmony", "presentation": "Presentation"},
    "_CATEGORY_DESCRIPTION_RU": {
        "structural": "Evaluates the prominence and proportions of the jaw, chin, cheekbones and other "
                      "structural features of the face.",
        "harmony": "Shows how well the individual features of the face agree with each other and form a "
                   "visually balanced composition.",
        "presentation": "Reflects presentation — skin care and what can realistically be improved without "
                        "altering the facial structure itself.",
    },
    "_TIER_SEVERITY_LABEL_RU": {
        "very_low": "low level", "low": "low level",
        "below_average": "below average", "average": "average level",
        "above_average": "above average", "high": "high level",
        "very_high": "high level", "exceptional": "exceptional level",
    },
    "_FINDING_TYPE_LABEL_RU": {
        "strength": "Strength", "weakness": "Area of attention", "neutral": "Within normal range",
    },
    "_FINDING_WEAKNESS_TEXT_RU": {
        "high": "This score is noticeably lower than the others — an area of increased attention.",
        "medium": "This score is below average — there is room for improvement.",
        "low": "This score is slightly lower than the others.",
    },
    "_FINDING_STRENGTH_TEXT_RU": {
        "high": "One of the strongest scores in this rating.",
        "medium": "A notable strength — this score is above average.",
        "low": "This score is slightly higher than the others.",
    },
    "_FINDING_NEUTRAL_TEXT_RU": "This score is within the usual range — neither a strength nor an area of attention.",
    "_FINDING_TEXT_FALLBACK_RU": "A detailed description isn’t available for this metric.",
    "_STATUS_CAVEAT_RU": {
        "occluded": "The accuracy of this measurement is reduced — part of the outline is covered (for example, "
                    "by hair).",
        "low_confidence": "This measurement is less reliable than usual for this particular photo.",
        "experimental": "The measurement method isn’t fully validated yet.",
    },
    # The limitation/warning strings the scoring layer produces are ALREADY
    # English -- the Russian tables exist only to translate them, so in
    # English they are simply empty (text passes through unchanged).
    "_LIMITATION_TEXT_RU": {},
    "_WARNING_TEXT_RU": {},
    "_VIEW_LABEL_RU": {"front": "front", "profile": "profile"},
    "_REJECTION_STAGE_LABEL_RU": {
        "quality": "photo quality", "face_detection": "face not found",
        "angle_mismatch": "wrong angle", "excessive_tilt": "head tilted too much",
    },
    "_RECOMMENDATION_EMPTY_PRIORITY_RU": "No clear priority areas found.",
    "_RECOMMENDATION_EMPTY_STRENGTH_RU": "No clear strengths found.",
}

PHRASES: list[tuple[str, str]] = [
    ('lang="ru"', 'lang="en"'),
    ("Визуализация недоступна.", "Visualization unavailable."),
    ("Визуализация измерения: ", "Measurement visualization: "),
    ("Открыть изображение крупнее", "Open a larger image"),
    ("Отчёт по внешности", "Face report"),
    ("Движок ", "Engine "),
    ("Модель оценки ", "Scoring model "),
    (
        "Отчёт отражает визуальные и эстетические показатели, рассчитанные по фотографии. Результат зависит от "
        "качества, ракурса и условий съёмки.",
        "This report reflects visual and aesthetic indicators calculated from a photo. The result depends on "
        "photo quality, angle and shooting conditions.",
    ),
    ("Эстетическая оценка лица", "Aesthetic face score"),
    ("Недостаточно данных для расчёта итоговой оценки.", "Not enough data to calculate the overall score."),
    ('alt="Ваше фото"', 'alt="Your photo"'),
    ("Уверенность в оценке: ", "Confidence in the score: "),
    ("н/д", "n/a"),
    ("недостаточно данных", "not enough data"),
    ("На основе: ", "Based on: "),
    ("Основные категории", "Main categories"),
    ("нет поддерживаемых изменяемых показателей в этой оценке", "no supported modifiable metrics in this rating"),
    ("Потенциал (модельная оценка)", "Potential (model estimate)"),
    ('<span class="potential-label">Сейчас</span>', '<span class="potential-label">Now</span>'),
    ('<span class="potential-label">Потенциал</span>', '<span class="potential-label">Potential</span>'),
    (
        "Модельная оценка потенциала учитывает только поддерживаемые изменяемые показатели (",
        "The modelled potential only accounts for supported modifiable metrics (",
    ),
    (
        "). Не гарантированный и не прогнозируемый результат.",
        "). Not a guaranteed or predicted outcome.",
    ),
    ("Ключевые наблюдения", "Key observations"),
    (
        "Экспериментально — не входит в оценку",
        "Experimental — not included in the score",
    ),
    (
        "Информационный показатель — не влияет на итоговый Score",
        "Informational metric — does not affect the overall Score",
    ),
    ("Оптимальный диапазон: ", "Optimal range: "),
    ("Ваш результат: нет данных", "Your result: no data"),
    ("Ваш результат: ", "Your result: "),
    (
        "Визуальная аннотация недоступна для этой метрики.",
        "No visual annotation is available for this metric.",
    ),
    ("Ограничения и предупреждения", "Limitations and warnings"),
    ("<h3>Ограничения</h3>", "<h3>Limitations</h3>"),
    ("<h3>Предупреждения</h3>", "<h3>Warnings</h3>"),
    ("Методология", "Methodology"),
    (
        "PSL-уровень (и его community-алиас в скобках, например «Chad» или «HTN») — внутренняя продуктовая "
        "классификация этой системы, не внешний калиброванный или научный стандарт привлекательности.",
        "The PSL tier (and its community alias, for example “Chad” or “HTN”) is this system’s internal product "
        "classification, not an externally calibrated or scientific standard of attractiveness.",
    ),
    (
        "Уверенность (высокая / средняя / низкая, либо процент на уровне категории или итоговой оценки) отражает, "
        "насколько надёжно значение удалось измерить по присланным фото — она никогда не умножается на саму "
        "оценку.",
        "Confidence (high / medium / low, or a percentage at the category or overall-score level) reflects how "
        "reliably the value could be measured from the submitted photos — it is never multiplied into the score "
        "itself.",
    ),
    (
        "Покрытие отражает, какая часть предполагаемого набора измерений реально дала пригодный результат.",
        "Coverage reflects what share of the intended set of measurements actually produced a usable result.",
    ),
    (
        "Дополнительные и экспериментальные показатели показаны для полноты картины и прозрачности, но не "
        "влияют на итоговую оценку.",
        "Additional and experimental metrics are shown for completeness and transparency but do not affect the "
        "overall score.",
    ),
    (
        "Результат зависит от качества фото, ракурса и условий съёмки.",
        "The result depends on photo quality, angle and shooting conditions.",
    ),
    (
        "Отчёт сформирован автоматически по фотографии &middot; этот файл только показывает уже посчитанные "
        "данные.",
        "The report was generated automatically from a photo &middot; this file only displays values that have "
        "already been calculated.",
    ),
    ("Увеличенное изображение", "Enlarged image"),
    ('aria-label="Закрыть"', 'aria-label="Close"'),
    ("🎯 Рекомендации", "🎯 Recommendations"),
    ("<h3>Зоны внимания</h3>", "<h3>Areas of attention</h3>"),
    ("💪 Сильные стороны", "💪 Strengths"),
    (
        "Связанные измерения (используют общие опорные точки, учитываются как один взвешенный вклад в оценке): ",
        "Related measurements (they share reference points and count as one weighted contribution to the "
        "score): ",
    ),
    ("Основные показатели", "Core metrics"),
    ("Дополнительные показатели", "Additional metrics"),
    (
        "Не входят в итоговую оценку — показаны для интереса и полноты картины, доказательность у каждого своя "
        "(см. бейдж под названием).",
        "Not included in the overall score — shown for interest and for a fuller picture; the strength of "
        "evidence differs from metric to metric.",
    ),
    ("Экспериментальные показатели", "Experimental metrics"),
    (
        "Метод измерения ещё не валидирован — не входит в итоговую оценку.",
        "The measurement method hasn’t been validated yet — not included in the overall score.",
    ),
]

_PHRASES_LONGEST_FIRST = sorted(PHRASES, key=lambda pair: len(pair[0]), reverse=True)


def apply_overrides(namespace: dict) -> None:
    """Replace html_report.py's Russian lookup tables (its globals) with the
    English ones. A name that doesn't exist there is a typo/stale entry and
    raises immediately."""
    for name, value in OVERRIDES.items():
        if name not in namespace:
            raise RuntimeError(f"html_report_en.OVERRIDES[{name!r}] has no counterpart in html_report.py")
        namespace[name] = value


def localize_html(document: str) -> str:
    for ru, en in _PHRASES_LONGEST_FIRST:
        document = document.replace(ru, en)
    return document
