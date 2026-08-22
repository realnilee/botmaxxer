"""Phase 12: tests for telegram_bot.services' history-related functions --
the boundary between telegram_bot.history's pure SQL layer and
cv_pipeline.analysis_schema's (de)serialization contract
(save_analysis_to_history / list_history / delete_from_history /
render_saved_analysis). See docs/06_face_engine_redesign.md sec.24.

Reuses tests/test_analysis_schema.py's `_synthetic_full_result()` -- a
maximally-complete AnalysisResult (PSL, metrics, annotations, photos,
an embedded image) already proven to round-trip through JSON and render
to a real PDF via PdfReportRenderer (see that file's
test_restored_result_renders_to_pdf_without_extra_conversion) -- so the
tests here can focus on the DB/service boundary itself rather than
re-proving renderer compatibility.
"""
from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import pytest

import telegram_bot.history as history
import telegram_bot.services as services
from telegram_bot.services import (
    SavedAnalysisUnavailableError,
    delete_from_history,
    list_history,
    render_saved_analysis,
    render_saved_analysis_html,
    save_analysis_to_history,
)
from tests._presentation_fixtures import empty_result
from tests.test_analysis_schema import _synthetic_full_result

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


@pytest.fixture
def db_path(tmp_path) -> Path:
    path = tmp_path / "history.sqlite3"
    history.init_db(path)
    return path


def _without_images(result):
    """Pre-launch privacy fix: save_analysis_to_history always strips
    front_image/profile_image before persisting (see
    telegram_bot.services._strip_embedded_images) -- a result reloaded from
    history is therefore never == the original in-memory result if the
    original had embedded images. Tests that check "the round trip
    reconstructs the SAME result" now compare through this helper instead."""
    return dataclasses.replace(result, front_image=None, profile_image=None)


def _looks_like_a_pdf(path: Path) -> bool:
    """Dependency-free "is this openable" proxy -- checks the PDF magic
    header/trailer rather than pulling in a PDF-parsing library the rest
    of this project doesn't otherwise depend on."""
    data = path.read_bytes()
    return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]


# ---------------------------------------------------------------------------
# save / list / delete via services (thin async wrappers over history.py)
# ---------------------------------------------------------------------------

def test_save_and_list_history_round_trips(db_path):
    result = _synthetic_full_result()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    records, total = asyncio.run(list_history(db_path, 1, page=0))
    assert total == 1
    assert len(records) == 1
    assert records[0].id == analysis_id
    assert records[0].overall_score == result.psl.score_0_100
    assert records[0].psl_tier == result.psl.tier_label
    assert records[0].front_available is True
    assert records[0].profile_available is False  # profile_photo is rejected in this fixture


def test_list_history_pagination_matches_page_size(db_path):
    for _ in range(12):
        asyncio.run(save_analysis_to_history(db_path, 1, empty_result()))

    page0, total = asyncio.run(list_history(db_path, 1, page=0))
    page1, _total1 = asyncio.run(list_history(db_path, 1, page=1))
    page2, _total2 = asyncio.run(list_history(db_path, 1, page=2))

    assert total == 12
    assert len(page0) == services.HISTORY_PAGE_SIZE
    assert len(page1) == services.HISTORY_PAGE_SIZE
    assert len(page2) == 2


def test_delete_from_history_removes_it(db_path):
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, empty_result()))
    assert asyncio.run(delete_from_history(db_path, 1, analysis_id)) is True
    records, total = asyncio.run(list_history(db_path, 1, page=0))
    assert total == 0
    assert records == []


# ---------------------------------------------------------------------------
# Ownership at the service layer (defense in depth on top of history.py's
# own WHERE id = ? AND telegram_user_id = ? enforcement -- see test_history.py
# for the exhaustive persistence-layer ownership tests)
# ---------------------------------------------------------------------------

def test_render_saved_analysis_denies_wrong_owner(db_path, tmp_path):
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, _synthetic_full_result()))

    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(render_saved_analysis(db_path, 999, analysis_id, tmp_path / "out.pdf"))
    assert exc_info.value.reason == "not_found"
    assert not (tmp_path / "out.pdf").exists()


def test_delete_from_history_denies_wrong_owner(db_path):
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, empty_result()))
    assert asyncio.run(delete_from_history(db_path, 999, analysis_id)) is False
    _records, total = asyncio.run(list_history(db_path, 1, page=0))
    assert total == 1  # untouched -- the real owner still has it


# ---------------------------------------------------------------------------
# render_saved_analysis: not-found / unsupported-schema / corrupted mapping
# (Phase 12 sec.13: unsupported_schema must get a DISTINCT reason from the
# other two, which handlers.py turns into a distinct user-facing message)
# ---------------------------------------------------------------------------

def test_render_saved_analysis_raises_not_found_for_missing_id(db_path, tmp_path):
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(render_saved_analysis(db_path, 1, 999999, tmp_path / "out.pdf"))
    assert exc_info.value.reason == "not_found"


def test_render_saved_analysis_raises_unsupported_schema_for_future_version(db_path, tmp_path):
    analysis_id = history.save_analysis(
        db_path, 1, schema_version="99.0", analysis_engine_version="e", scoring_model_version="s",
        overall_score=50.0, psl_tier="average", front_available=True, profile_available=False,
        result_json='{"schema_version": "99.0", "analysis_engine_version": "e", "scoring_model_version": "s"}',
    )
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(render_saved_analysis(db_path, 1, analysis_id, tmp_path / "out.pdf"))
    assert exc_info.value.reason == "unsupported_schema"


def test_render_saved_analysis_raises_corrupted_for_malformed_payload(db_path, tmp_path):
    analysis_id = history.save_analysis(
        db_path, 1, schema_version="1.0", analysis_engine_version="e", scoring_model_version="s",
        overall_score=50.0, psl_tier="average", front_available=True, profile_available=False,
        result_json="{not valid json at all",
    )
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(render_saved_analysis(db_path, 1, analysis_id, tmp_path / "out.pdf"))
    assert exc_info.value.reason == "corrupted"


# ---------------------------------------------------------------------------
# render_saved_analysis: reconstructs + re-renders WITHOUT re-running CV
# (Phase 12 sec.7 -- "the most important test")
# ---------------------------------------------------------------------------

def test_render_saved_analysis_never_calls_analyze_face(db_path, tmp_path, monkeypatch):
    """Re-rendering a saved analysis must be pure deserialize + PDF-render,
    never a new MediaPipe/scoring run. Patches cv_pipeline.analyze.analyze_face
    (services.py's only call site of it, used by run_analysis) to blow up
    if invoked at all -- if render_saved_analysis secretly re-ran analysis,
    this would fail loudly instead of silently passing."""

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called when rendering a SAVED analysis")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    result = _synthetic_full_result()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    output_path = tmp_path / "report.pdf"
    returned_path = asyncio.run(render_saved_analysis(db_path, 1, analysis_id, output_path))

    assert returned_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_render_saved_analysis_reconstructs_the_exact_original_result(db_path, monkeypatch):
    """Proves the full DB round trip (to_json -> SQLite -> from_json)
    preserves the AnalysisResult exactly -- the same equality bar Phase 8's
    own in-memory round-trip tests use (tests/test_analysis_schema.py),
    now going through real SQLite storage instead of a bare dict/string."""
    result = _synthetic_full_result()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    captured = {}

    async def _spy_render_pdf(reconstructed, path):
        captured["result"] = reconstructed
        return path

    monkeypatch.setattr(services, "render_pdf", _spy_render_pdf)

    asyncio.run(render_saved_analysis(db_path, 1, analysis_id, Path("unused.pdf")))
    assert captured["result"] == _without_images(result)


# ---------------------------------------------------------------------------
# Phase 12 sec.18: real-photo integration smoke test -- real photo -> real
# analyze_face(embed_images=True) -> real analysis_result_to_json -> SQLite
# -> real analysis_result_from_json -> real PdfReportRenderer -> PDF, and a
# historical re-render is checked for rough equivalence to a fresh one.
# ---------------------------------------------------------------------------

@requires_real_assets
def test_real_photo_analyze_save_reload_and_rerender_to_pdf(db_path, tmp_path):
    import cv2

    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "front.jpg")))[1].tobytes()
    profile_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "profile.jpg")))[1].tobytes()
    front_arr = services.decode_photo_bytes(front_bytes)
    profile_arr = services.decode_photo_bytes(profile_bytes)

    with FaceLandmarkExtractor() as extractor:
        lock = asyncio.Lock()
        result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))
        assert result.front_photo is not None and not result.front_photo.rejected
        assert result.profile_photo is not None and not result.profile_photo.rejected
        assert result.psl is not None and result.psl.score_0_100 is not None
        assert len(result.annotations) > 0
        assert result.front_image is not None
        assert result.profile_image is not None

        # real save -> SQLite -> real reload, no CV re-run for the reload
        analysis_id = asyncio.run(save_analysis_to_history(db_path, 555, result))

        fresh_pdf_path = tmp_path / "fresh.pdf"
        asyncio.run(services.render_pdf(result, fresh_pdf_path))

        saved_pdf_path = tmp_path / "from_history.pdf"

        def _fail_if_analyze_face_called(*_args, **_kwargs):
            raise AssertionError("analyze_face must not be called when re-rendering from history")

        real_analyze_face = services.analyze_face
        services.analyze_face = _fail_if_analyze_face_called
        try:
            asyncio.run(render_saved_analysis(db_path, 555, analysis_id, saved_pdf_path))
        finally:
            services.analyze_face = real_analyze_face

    # existence, non-trivial size, openability
    assert fresh_pdf_path.exists() and fresh_pdf_path.stat().st_size > 0
    assert saved_pdf_path.exists() and saved_pdf_path.stat().st_size > 0
    assert _looks_like_a_pdf(fresh_pdf_path)
    assert _looks_like_a_pdf(saved_pdf_path)

    # Pre-launch privacy fix: save_analysis_to_history strips front_image/
    # profile_image before persisting (see
    # telegram_bot.services._strip_embedded_images), so the reloaded PDF no
    # longer embeds the original photo -- it falls back to the existing
    # schematic (coordinate-only) rendering path instead (the same one
    # already used whenever a photo isn't available, see
    # cv_pipeline/html_report.py's EmbeddedImage docstring). The two PDFs
    # are therefore NOT expected to be close in size anymore -- the old 5%
    # equivalence assertion this replaced tested a guarantee the product no
    # longer makes. What's still guaranteed: the reloaded PDF is smaller
    # (no embedded photo bytes) but still a real, valid, non-trivial PDF.
    fresh_size = fresh_pdf_path.stat().st_size
    saved_size = saved_pdf_path.stat().st_size
    assert saved_size < fresh_size

    # the record reconstructed from storage matches the original AnalysisResult
    # in everything EXCEPT the two image fields, which are always stripped.
    record = history.get_analysis(db_path, 555, analysis_id)
    from cv_pipeline.analysis_schema import analysis_result_from_json
    restored = analysis_result_from_json(record.result_json)
    assert restored == _without_images(result)
    assert restored.front_image is None
    assert restored.profile_image is None


# ---------------------------------------------------------------------------
# Phase 17: a HISTORICAL (SQLite round-tripped) AnalysisResult's Findings
# section must render the same real Russian text as a fresh one -- the
# Phase 16 raw-key-leak bug fixed in cv_pipeline/report_renderer.py applies
# equally whether the AnalysisResult was just computed or reloaded from a
# Phase 12 SQLite record, since both paths go through the exact same
# render_pdf -> PdfReportRenderer -> _findings_section function. See
# docs/06_face_engine_redesign.md sec.28.
# ---------------------------------------------------------------------------

def test_historical_analysis_findings_render_real_text_not_raw_keys(db_path, tmp_path, monkeypatch):
    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called when rendering a SAVED analysis's Findings")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    original = _synthetic_full_result()
    assert len(original.findings) > 0  # the fixture has real findings to check
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, original))

    output_path = tmp_path / "historical_report.pdf"
    asyncio.run(render_saved_analysis(db_path, 1, analysis_id, output_path))

    assert output_path.exists() and output_path.stat().st_size > 0

    # reconstruct the exact AnalysisResult render_saved_analysis used, and
    # inspect the SAME _findings_section the renderer called internally --
    # precise, deterministic, and doesn't require parsing PDF bytes.
    from cv_pipeline.report_renderer import _findings_section

    record = history.get_analysis(db_path, 1, analysis_id)
    from cv_pipeline.analysis_schema import analysis_result_from_json
    restored = analysis_result_from_json(record.result_json)

    section = _findings_section(restored)
    assert len(section.rows) == len(restored.findings)
    for finding, row in zip(restored.findings, section.rows):
        assert finding.title_key not in row.name
        assert finding.title_key not in row.note
        assert finding.description_key not in row.name
        assert finding.description_key not in row.note


# ---------------------------------------------------------------------------
# Phase 19: render_saved_analysis_html -- same ownership/not-found/never-
# calls-analyze_face guarantees render_saved_analysis already has, now for
# the HTML path (SQLite -> AnalysisResult -> HtmlReportRenderer -> .html).
# ---------------------------------------------------------------------------

def _looks_like_html(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    return "<!doctype html>" in text.lower() and "</html>" in text.lower()


def test_render_saved_analysis_html_denies_wrong_owner(db_path, tmp_path):
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, _synthetic_full_result()))

    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(render_saved_analysis_html(db_path, 999, analysis_id, tmp_path / "out.html"))
    assert exc_info.value.reason == "not_found"
    assert not (tmp_path / "out.html").exists()


def test_render_saved_analysis_html_raises_not_found_for_missing_id(db_path, tmp_path):
    with pytest.raises(SavedAnalysisUnavailableError) as exc_info:
        asyncio.run(render_saved_analysis_html(db_path, 1, 999999, tmp_path / "out.html"))
    assert exc_info.value.reason == "not_found"


def test_render_saved_analysis_html_never_calls_analyze_face(db_path, tmp_path, monkeypatch):
    """Same guard as test_render_saved_analysis_never_calls_analyze_face,
    for the HTML path -- reopening a saved analysis as HTML must never
    re-run MediaPipe/scoring."""

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called when rendering a SAVED analysis to HTML")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    result = _synthetic_full_result()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    output_path = tmp_path / "report.html"
    returned_path = asyncio.run(render_saved_analysis_html(db_path, 1, analysis_id, output_path))

    assert returned_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert _looks_like_html(output_path)


def test_render_saved_analysis_html_reconstructs_the_exact_original_result(db_path, monkeypatch):
    result = _synthetic_full_result()
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, result))

    captured = {}

    async def _spy_render_html(reconstructed, path):
        captured["result"] = reconstructed
        return path

    monkeypatch.setattr(services, "render_html", _spy_render_html)

    asyncio.run(render_saved_analysis_html(db_path, 1, analysis_id, Path("unused.html")))
    assert captured["result"] == _without_images(result)


def test_historical_analysis_html_findings_render_real_text_not_raw_keys(db_path, tmp_path, monkeypatch):
    """HTML equivalent of test_historical_analysis_findings_render_real_text_
    not_raw_keys above -- the Phase 19 fix to cv_pipeline/html_report.py
    applies equally to a historical (SQLite round-tripped) AnalysisResult,
    since both paths go through the exact same render_html ->
    HtmlReportRenderer -> build_html -> _render_findings function."""

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("analyze_face must not be called when rendering a SAVED analysis's Findings to HTML")

    monkeypatch.setattr(services, "analyze_face", _fail_if_called)

    original = _synthetic_full_result()
    assert len(original.findings) > 0
    analysis_id = asyncio.run(save_analysis_to_history(db_path, 1, original))

    output_path = tmp_path / "historical_report.html"
    asyncio.run(render_saved_analysis_html(db_path, 1, analysis_id, output_path))

    html_text = output_path.read_text(encoding="utf-8")
    for finding in original.findings:
        assert finding.title_key not in html_text
        assert finding.description_key not in html_text


@requires_real_assets
def test_real_photo_analyze_save_reload_and_rerender_to_html(db_path, tmp_path):
    """Phase 19 sec.7 HTML equivalent of
    test_real_photo_analyze_save_reload_and_rerender_to_pdf -- real photo ->
    real analyze_face(embed_images=True) -> SQLite -> reload -> HTML, with
    no analyze_face call on reload.

    Pre-launch privacy fix: the FRESH report (rendered directly from the
    in-memory `result`, never touching SQLite) still embeds the real photo
    -- that guarantee is unchanged. The RELOADED report (rendered from
    what save_analysis_to_history actually persisted) no longer does --
    see telegram_bot.services._strip_embedded_images. This test now checks
    both halves of that contract instead of assuming they're the same."""
    import cv2

    from cv_pipeline.landmarks import FaceLandmarkExtractor

    front_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "front.jpg")))[1].tobytes()
    profile_bytes = cv2.imencode(".jpg", cv2.imread(str(PHOTOS_DIR / "profile.jpg")))[1].tobytes()
    front_arr = services.decode_photo_bytes(front_bytes)
    profile_arr = services.decode_photo_bytes(profile_bytes)

    with FaceLandmarkExtractor() as extractor:
        lock = asyncio.Lock()
        result = asyncio.run(services.run_analysis(
            front_arr, profile_arr, extractor=extractor, extractor_lock=lock, embed_images=True,
        ))

        # the FRESH report (same result object, never round-tripped through
        # SQLite) still embeds the real photo -- unchanged guarantee.
        fresh_html_path = tmp_path / "fresh.html"
        asyncio.run(services.render_html(result, fresh_html_path))
        fresh_html_text = fresh_html_path.read_text(encoding="utf-8")
        assert "data:image/jpeg;base64," in fresh_html_text

        analysis_id = asyncio.run(save_analysis_to_history(db_path, 555, result))

        saved_html_path = tmp_path / "from_history.html"

        def _fail_if_analyze_face_called(*_args, **_kwargs):
            raise AssertionError("analyze_face must not be called when re-rendering from history to HTML")

        real_analyze_face = services.analyze_face
        services.analyze_face = _fail_if_analyze_face_called
        try:
            asyncio.run(render_saved_analysis_html(db_path, 555, analysis_id, saved_html_path))
        finally:
            services.analyze_face = real_analyze_face

    assert saved_html_path.exists() and saved_html_path.stat().st_size > 0
    html_text = saved_html_path.read_text(encoding="utf-8")
    assert _looks_like_html(saved_html_path)
    # the RELOADED report no longer embeds the original photo -- privacy
    # fix: front_image/profile_image are stripped before persisting.
    assert "data:image/jpeg;base64," not in html_text

    record = history.get_analysis(db_path, 555, analysis_id)
    from cv_pipeline.analysis_schema import analysis_result_from_json
    restored = analysis_result_from_json(record.result_json)
    assert restored.front_image is None
    assert restored.profile_image is None
