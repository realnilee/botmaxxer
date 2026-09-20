"""The English bot (BOT_LANG=en): nothing Russian may reach its users.

Language is fixed at import time (cv_pipeline/lang.py), so every check runs in
a fresh subprocess started with BOT_LANG=en. Two guards:

* every module-level text/label of the bot and the report layer contains no
  Cyrillic once imported in English mode, and
* a REAL analysis of the test photos rendered into the full HTML report
  contains no Cyrillic either (this is what proves html_report_en.PHRASES is
  complete).
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.test_telegram_bot import PHOTOS_DIR, PROJECT_ROOT, requires_real_assets


def _run_english(script: str) -> str:
    env = dict(os.environ)
    env.update({"BOT_LANG": "en", "PYTHONPATH": str(PROJECT_ROOT), "PYTHONIOENCODING": "utf-8"})
    env.pop("PAYMENT_PROVIDER", None)
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)], env=env, cwd=PROJECT_ROOT,
        capture_output=True, text=True, encoding="utf-8", timeout=240,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    return completed.stdout


def test_no_russian_text_left_in_any_english_module_constant():
    output = _run_english('''
        import dataclasses, importlib, re

        CYR = re.compile(r"[А-Яа-яЁё]")
        MODULES = [
            "telegram_bot.handlers", "telegram_bot.keyboards", "telegram_bot.services", "telegram_bot.bot",
            "telegram_bot.preview_card", "telegram_bot.comparison_report", "telegram_bot.recommendations_report",
            "cv_pipeline.ru_labels", "cv_pipeline.config", "cv_pipeline.interpretation",
            "cv_pipeline.recommendations", "cv_pipeline.metric_registry", "cv_pipeline.annotation",
            "cv_pipeline.html_report", "cv_pipeline.pipeline",
        ]
        # Legacy / developer-only fields that are allowed to stay Russian.
        SKIP_FIELDS = {"notes"}


        def walk(value, path, out, depth=0):
            if depth > 5:
                return
            if isinstance(value, str):
                if CYR.search(value):
                    out.append((path, value))
            elif isinstance(value, dict):
                for k, v in value.items():
                    walk(v, f"{path}[{k!r}]", out, depth + 1)
            elif isinstance(value, (list, tuple, set, frozenset)):
                for i, v in enumerate(value):
                    walk(v, f"{path}[{i}]", out, depth + 1)
            elif dataclasses.is_dataclass(value) and not isinstance(value, type):
                for f in dataclasses.fields(value):
                    if f.name not in SKIP_FIELDS:
                        walk(getattr(value, f.name), f"{path}.{f.name}", out, depth + 1)


        problems = []
        for name in MODULES:
            module = importlib.import_module(name)
            for attr, value in vars(module).items():
                if attr.startswith("__") or attr.startswith("_POINT_LABEL_EN"):
                    continue
                walk(value, f"{name}.{attr}", problems)
        for path, value in problems:
            print("RUSSIAN:", path, "=", value[:100])
        print("COUNT", len(problems))
    ''')
    assert "COUNT 0" in output, output


@requires_real_assets
def test_full_english_report_from_real_photos_contains_no_russian():
    front, profile = PHOTOS_DIR / "front.jpg", PHOTOS_DIR / "profile.jpg"
    output = _run_english(f'''
        import re
        from cv_pipeline.analyze import analyze_face
        from cv_pipeline.html_report import build_html
        from cv_pipeline.image_io import load_image_bgr
        from cv_pipeline.landmarks import FaceLandmarkExtractor
        from cv_pipeline.recommendations import generate_recommendations

        CYR = re.compile(r"[А-Яа-яЁё]")
        with FaceLandmarkExtractor() as extractor, FaceLandmarkExtractor(
            min_face_detection_confidence=0.1, min_face_presence_confidence=0.1,
        ) as fallback:
            result = analyze_face(
                load_image_bgr({str(front)!r}), load_image_bgr({str(profile)!r}), sex="male",
                extractor=extractor, profile_fallback_extractor=fallback, embed_images=True,
            )
        html = build_html(result)
        assert result.psl is not None and result.psl.score_0_100 is not None
        # The photo is embedded (base64) into every annotation card, which
        # makes the document tens of MB -- drop those before scanning, and
        # show each hit with a little context instead of a regex over it all.
        text = re.sub(r"data:image/[A-Za-z]+;base64,[A-Za-z0-9+/=]+", "", html)
        hits = sorted(set(CYR.findall(text)))
        for m in list(CYR.finditer(text))[:20]:
            print("RUSSIAN:", text[max(0, m.start() - 40): m.end() + 60].replace("\\n", " "))
        recs = generate_recommendations(result)
        for item in list(recs.priorities) + list(recs.strengths):
            assert not CYR.search(item.title + item.description), (item.title, item.description)
        print("LANG_ATTR", 'lang="en"' in html)
        print("HTML_LEN", len(html))
        print("CYR", len(hits))
    ''')
    assert "CYR 0" in output, output
    assert "LANG_ATTR True" in output, output


def test_english_bot_defaults_to_stars_and_english_prices():
    output = _run_english('''
        from telegram_bot import config, keyboards
        print("PROVIDER", config.PAYMENT_PROVIDER)
        print("CURRENCY", keyboards.CURRENCY)
        print("PRICES", keyboards.PRICE_FULL_REPORT_RUB, keyboards.PRICE_FIRST_PURCHASE_RUB,
              [p.price_rub for p in keyboards.PACKS])
    ''')
    assert "PROVIDER stars" in output
    assert "CURRENCY ⭐" in output
    assert "PRICES 150 50 [350, 550, 990]" in output


def test_russian_bot_is_unchanged_by_default():
    from telegram_bot import config, keyboards

    assert config.PAYMENT_PROVIDER == "yookassa"
    assert keyboards.CURRENCY == "₽"
    assert [p.price_rub for p in keyboards.PACKS] == [349, 549, 990]
    assert keyboards.MENU_NEW_ANALYSIS_TEXT == "📸 Новая оценка"


def test_unknown_language_is_rejected_at_startup():
    env = dict(os.environ)
    env.update({"BOT_LANG": "de", "PYTHONPATH": str(PROJECT_ROOT)})
    completed = subprocess.run(
        [sys.executable, "-c", "import cv_pipeline.lang"], env=env, cwd=PROJECT_ROOT,
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert completed.returncode != 0
    assert "BOT_LANG" in completed.stderr
