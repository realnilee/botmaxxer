"""Adapter layer: Telegram photo bytes -> AnalysisResult -> PDF file,
(Phase 12) AnalysisResult <-> persisted analysis history, (Phase 13) two
persisted analyses -> ComparisonResult -> comparison PDF, (Phase 14)
AnalysisResult -> RecommendationResult -> recommendations PDF, and
(Phase 19) AnalysisResult -> HTML file (fresh or reconstructed from history).

This is the ONLY module in telegram_bot/ that imports anything from
cv_pipeline beyond plain data types -- specifically cv_pipeline.analyze
(the Phase 7 entry point), cv_pipeline.report_renderer (Phase 9's PDF
renderer and Phase 5B/19's HTML renderer), cv_pipeline.image_io
(pre-existing EXIF-safe byte decoder), and (Phase 12) cv_pipeline.
analysis_schema (the existing serialization contract -- NOT reimplemented
here, only called). No scoring formula, metric definition, reference point,
or annotation geometry is referenced here or anywhere else in this package
-- see tests/test_telegram_bot.py's static import guard.

telegram_bot.history (Phase 12) is pure SQLite CRUD and knows nothing
about AnalysisResult or JSON schema -- the to_json()/from_json() boundary
lives HERE, in services.py, matching how run_analysis()/render_pdf()
already own the analyze_face()/PdfReportRenderer boundary.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from pathlib import Path
from typing import Optional

import numpy as np

from cv_pipeline.analyze import analyze_face
from cv_pipeline.metric_types import Sex
from cv_pipeline.analysis_schema import (
    ANALYSIS_RESULT_SCHEMA_VERSION,
    InvalidAnalysisResultError,
    UnsupportedAnalysisSchemaError,
    analysis_result_from_json,
    analysis_result_to_json,
)
from cv_pipeline.image_io import decode_image_bgr
from cv_pipeline.landmarks import FaceLandmarkExtractor
from cv_pipeline.presentation_types import AnalysisResult, PhotoMetadata
from cv_pipeline.recommendations import RecommendationResult, generate_recommendations
from cv_pipeline.report_renderer import HtmlReportRenderer, PdfReportRenderer
from telegram_bot import history
from telegram_bot.comparison import ComparisonResult, compare_analysis_results
from telegram_bot.comparison_report import render_comparison_report
from telegram_bot.recommendations_report import render_recommendations_report
from cv_pipeline.lang import t

logger = logging.getLogger(__name__)

HISTORY_PAGE_SIZE = 5


class PhotoDecodeError(ValueError):
    """Raised when Telegram-supplied bytes are not a decodable image --
    NEVER a quality/rejection judgment (that classification only ever
    comes from AnalysisResult.front_photo/profile_photo, produced by the
    existing pipeline) -- this is strictly "not an image at all"."""


def decode_photo_bytes(data: bytes) -> np.ndarray:
    try:
        return decode_image_bgr(data)
    except Exception as exc:  # Pillow/cv2 can raise several distinct error types for bad bytes
        raise PhotoDecodeError(f"could not decode uploaded photo: {exc}") from exc


_STAGE_LABELS_RU = {
    "quality": t("качество фото", "photo quality"),
    "face_detection": t("лицо не найдено", "face not found"),
    "angle_mismatch": t("неверный ракурс", "wrong angle"),
    "excessive_tilt": t("сильный наклон", "head tilted too much"),
}

# Phase 11 sec.11: researched the ACTUAL current strings cv_pipeline.quality.
# check_photo_quality produces (read directly from cv_pipeline/quality.py,
# not guessed) -- they are English, technical, and carry embedded numbers
# ("image too dark: mean_brightness=32.1 < 40.0"), so an exact-string
# lookup can't work; matching is by FIXED PREFIX (the literal text before
# the numbers, which check_photo_quality hardcodes and therefore is stable
# across photos even though the trailing numbers vary). This is
# presentation-only: it never changes which photos pass or fail, only how
# an ALREADY-DECIDED reason is displayed. Reasons from the other 3
# rejection stages (face_detection/angle_mismatch/excessive_tilt, see
# cv_pipeline/pipeline.py) already ARE human Russian sentences and pass
# through unchanged -- only the quality-stage's English technical prefixes
# are remapped. A reason matching no known prefix (e.g. quality.py's
# wording changes in a future measurement-layer edit this file was never
# told about) falls back to itself rather than crashing or hiding the
# reason -- see format_rejection_message's fallback in _friendly_reason.
_QUALITY_REASON_PREFIXES_RU: tuple[tuple[str, str], ...] = (
    ("resolution too low", t("слишком маленькое изображение", "the image is too small")),
    ("image too blurry", t("фотография смазана или не в фокусе", "the photo is blurry or out of focus")),
    ("image too dark", t("слишком тёмное изображение", "the image is too dark")),
    ("image too bright", t("слишком яркое изображение", "the image is too bright")),
    ("too many overexposed pixels", t("слишком яркое изображение (пересвет)", "the image is too bright (overexposed)")),
    ("too many underexposed pixels", t("слишком тёмное изображение (недосвет)", "the image is too dark (underexposed)")),
)


def _friendly_reason(raw: str) -> str:
    lowered = raw.lower()
    for prefix, friendly in _QUALITY_REASON_PREFIXES_RU:
        if lowered.startswith(prefix):
            return friendly
    return raw  # already-Russian (face_detection/angle_mismatch/excessive_tilt) or unrecognized -- shown as-is


def format_rejection_message(photo: PhotoMetadata) -> str:
    """Pure formatting over an ALREADY-COMPUTED rejection (stage + reasons
    from the existing pipeline, see cv_pipeline.pipeline.PhotoRejection) --
    this never re-derives or second-guesses WHY a photo was rejected, only
    presents it in Russian. `_friendly_reason` maps KNOWN, STABLE English
    prefixes to Russian phrasing (deduplicated, order-preserving) -- see
    module-level comment above for the audit this was based on."""
    stage_label = _STAGE_LABELS_RU.get(photo.rejection_stage or "", photo.rejection_stage or t("неизвестна", "unknown"))
    friendly_reasons = []
    for raw in photo.rejection_reasons:
        friendly = _friendly_reason(raw)
        if friendly not in friendly_reasons:
            friendly_reasons.append(friendly)
    reasons_text = "\n".join(f"• {r}" for r in friendly_reasons) or t("• причина не указана", "• no reason given")
    logger.info("event=rejection stage=%s raw_reasons=%s", photo.rejection_stage, list(photo.rejection_reasons))
    return t(
        f"Не получилось принять эту фотографию ❌\n\nПричина: {stage_label}\n{reasons_text}\n\n"
        "Попробуй другую фотографию.",
        f"I couldn't accept this photo ❌\n\nReason: {stage_label}\n{reasons_text}\n\n"
        "Please try a different photo.",
    )


# Pre-launch hardening: process-wide counter of callers currently INSIDE
# run_analysis's `async with extractor_lock` block or waiting to enter it --
# lets handlers.py tell a user "N people ahead of you" instead of silently
# blocking, without changing the lock's actual serialization semantics
# (still exactly one analyze_face call at a time -- see run_analysis's own
# docstring for why). Deliberately a plain module-level int, not something
# fancier: this whole module already assumes a single asyncio event loop
# (see SessionManager's docstring for the same reasoning), so no additional
# locking is needed to keep the increment/decrement safe -- both happen
# between awaits on that one loop.
_analysis_queue_depth = 0


def current_analysis_queue_depth() -> int:
    """How many run_analysis calls are currently queued or running. Used by
    handlers.py to decide whether to show a queue-position hint -- a depth
    of 1 means "just me, no one ahead", so no message is needed."""
    return _analysis_queue_depth


async def run_analysis(
    front: np.ndarray,
    profile: Optional[np.ndarray],
    *,
    extractor: FaceLandmarkExtractor,
    extractor_lock: asyncio.Lock,
    profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
    embed_images: bool = False,
    sex: Optional[Sex] = None,
) -> AnalysisResult:
    """The ONLY call site of cv_pipeline.analyze.analyze_face in this
    package. Serialized behind extractor_lock -- MediaPipe Tasks API
    detector thread-safety for concurrent .detect() calls on ONE shared
    instance is not documented/guaranteed, and asyncio.to_thread can run
    genuinely concurrent OS threads for simultaneous Telegram updates, so
    the lock (held for the whole to_thread call, not just around the
    detector) is the minimal safe serialization -- see
    docs/06_face_engine_redesign.md sec.22. `profile_fallback_extractor`
    (Phase 22) is touched only inside that same to_thread call, so it needs
    no lock of its own -- extractor_lock already guarantees only one
    analyze_face call (and therefore only one caller of either extractor)
    runs at a time.

    Pre-launch audit (deployment readiness, sec. queue): kept as a single
    global lock rather than a Semaphore(N>1) -- this host has only 2 CPU
    cores, and MediaPipe's .detect() is itself CPU-bound, so N genuinely
    concurrent analyses would mostly just contend for the same 2 cores
    while adding real memory/latency variance, not add real throughput.
    Choosing a semaphore size without measuring actual peak RSS per
    analysis was explicitly out of scope for this pass -- see the
    "known risks" section of the deployment writeup. The queue-depth
    counter above is the mitigation for this pass: users waiting behind
    someone else's analysis get an honest "N ahead of you" instead of a
    silent multi-second hang.

    `embed_images` (Phase 11): forwarded to analyze_face's own
    default-False, backward-compatible parameter -- see cv_pipeline/analyze.py.
    The Telegram report flow sets this True (the resulting photo never
    leaves this same user's own report); every other caller of
    run_analysis (e.g. the front-only quality pre-check in handlers.py)
    leaves it False, matching analyze_face's own default and this
    function's own default.

    `sex`: the user's self-reported answer to the WAITING_FOR_SEX prompt
    (see handlers.py), carried on Session.sex and forwarded unchanged to
    analyze_face -- this function does not ask, validate, or default it in
    any way beyond passing None through when the caller has none yet (e.g.
    handlers.py's front-only quality pre-check runs before the sex prompt
    was ever answered in some code paths)."""
    global _analysis_queue_depth
    _analysis_queue_depth += 1
    try:
        async with extractor_lock:
            return await asyncio.to_thread(
                analyze_face, front, profile, extractor=extractor,
                profile_fallback_extractor=profile_fallback_extractor, embed_images=embed_images, sex=sex,
            )
    finally:
        _analysis_queue_depth -= 1


async def render_pdf(result: AnalysisResult, output_path: Path) -> Path:
    """The ONLY call site of cv_pipeline.report_renderer.PdfReportRenderer
    in this package. Threaded because reportlab's document build (incl.
    JPEG re-encoding of any embedded photo) is synchronous, non-trivial
    CPU work that must not block the event loop."""
    await asyncio.to_thread(PdfReportRenderer().render, result, output_path)
    return output_path


async def render_html(result: AnalysisResult, output_path: Path) -> Path:
    """Phase 19: the ONLY call site of
    cv_pipeline.report_renderer.HtmlReportRenderer in this package -- same
    shape as render_pdf above, threaded for consistency even though
    build_html itself is pure string formatting (no reportlab-style CPU
    cost), so a future heavier HTML build doesn't silently start blocking
    the event loop."""
    await asyncio.to_thread(HtmlReportRenderer().render, result, output_path)
    return output_path


# ---------------------------------------------------------------------------
# Phase 12: analysis history
# ---------------------------------------------------------------------------


class SavedAnalysisUnavailableError(Exception):
    """Raised by render_saved_analysis for any reason a saved analysis
    can't become a PDF again. `reason` is a small closed set
    ("not_found" | "unsupported_schema" | "corrupted") -- just enough for
    handlers.py to show the ONE user-facing distinction Phase 12 sec.13
    explicitly asks for (an unsupported schema_version gets its own
    honest "this old report can't be opened in the current bot version"
    message, everything else gets a generic "couldn't open it" message) --
    never a raw exception message or traceback, which is only ever logged."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _history_metadata(result: AnalysisResult) -> dict:
    """The handful of columns duplicated outside result_json purely for
    cheap list/display -- see telegram_bot/history.py's module docstring:
    result_json (built by analysis_result_to_json, untouched) remains the
    single source of truth; nothing here is derived independently of it."""
    return dict(
        schema_version=ANALYSIS_RESULT_SCHEMA_VERSION,
        analysis_engine_version=result.analysis_engine_version,
        scoring_model_version=result.scoring_model_version,
        overall_score=result.psl.score_0_100 if result.psl is not None else None,
        psl_tier=result.psl.tier_label if result.psl is not None else None,
        front_available=result.front_photo is not None and not result.front_photo.rejected,
        profile_available=result.profile_photo is not None and not result.profile_photo.rejected,
    )


def _strip_embedded_images(result: AnalysisResult) -> AnalysisResult:
    """Privacy fix (pre-launch audit finding): AnalysisResult.front_image/
    profile_image carry the user's actual uploaded photo as a base64 data
    URI (see EmbeddedImage) so the ONE freshly-generated HTML report can
    show it. Persisting that same object to history would mean the user's
    face photo lives forever in analyses.sqlite3 -- never the intent (see
    EmbeddedImage's own "the pipeline does not retain photos after
    processing" docstring), just a bug: save_analysis_to_history used to
    serialize the caller's `result` as-is, images included.

    Only the two image fields are cleared; everything else (metrics, PSL,
    findings, annotations -- which carry coordinates, not pixels) is kept
    unchanged, so a reopened historical report renders exactly as it does
    today for any analysis where a photo was never embedded in the first
    place (e.g. front-only reports already fall back to the schematic,
    coordinate-only diagram for missing views -- see
    cv_pipeline/html_report.py::build_html's image_for helper). No new
    fallback path is introduced here, an existing one is simply now also
    used for the photo-derived visualization on every REOPENED report."""
    if result.front_image is None and result.profile_image is None:
        return result
    return dataclasses.replace(result, front_image=None, profile_image=None)


async def save_analysis_to_history(db_path: Path, telegram_user_id: int, result: AnalysisResult) -> int:
    """Only ever called by handlers._finalize AFTER a successful (non-
    rejected) analysis -- a rejected/incomplete result never reaches this
    function, so no rejected analysis is ever persisted (Phase 12 sec.11).

    The ORIGINAL `result` (images included, if the caller passed
    embed_images=True to run_analysis) is used for `_history_metadata`
    (front_available/profile_available reflect whether a photo was
    successfully analyzed, not whether it's stored) but NEVER serialized
    as-is -- what actually goes into result_json is always the
    image-stripped copy from _strip_embedded_images. See that function's
    docstring."""
    storable_result = _strip_embedded_images(result)
    result_json = analysis_result_to_json(storable_result)
    meta = _history_metadata(result)
    analysis_id = await asyncio.to_thread(history.save_analysis, db_path, telegram_user_id, result_json=result_json, **meta)
    logger.info("event=history_saved user_id=%s analysis_id=%s", telegram_user_id, analysis_id)
    return analysis_id


async def list_history(
    db_path: Path, telegram_user_id: int, *, page: int, page_size: int = HISTORY_PAGE_SIZE
) -> tuple[list[history.AnalysisRecord], int]:
    offset = page * page_size
    records = await asyncio.to_thread(history.list_analyses, db_path, telegram_user_id, limit=page_size, offset=offset)
    total = await asyncio.to_thread(history.count_analyses, db_path, telegram_user_id)
    return records, total


async def delete_from_history(db_path: Path, telegram_user_id: int, analysis_id: int) -> bool:
    deleted = await asyncio.to_thread(history.delete_analysis, db_path, telegram_user_id, analysis_id)
    logger.info("event=history_delete user_id=%s analysis_id=%s deleted=%s", telegram_user_id, analysis_id, deleted)
    return deleted


async def _load_saved_analysis(db_path: Path, telegram_user_id: int, analysis_id: int) -> tuple[history.AnalysisRecord, AnalysisResult]:
    """Shared by render_saved_analysis (Phase 12) and the comparison
    functions below (Phase 13) -- ownership check + deserialize + the
    not_found/unsupported_schema/corrupted error mapping lives in exactly
    ONE place so comparison doesn't duplicate Phase 12's schema-validation
    handling (Phase 13 sec.15: "Не дублировать schema validation").

    Ownership is enforced by telegram_bot.history.get_analysis itself
    (WHERE id = ? AND telegram_user_id = ?) -- this function does not
    additionally re-check it, there is no second, parallel ownership rule
    to keep in sync (Phase 12 sec.8: "не полагаться только на то, что
    callback_data трудно угадать" -- the enforcement lives in the
    persistence layer, not in presentation-layer trust)."""
    record = await asyncio.to_thread(history.get_analysis, db_path, telegram_user_id, analysis_id)
    if record is None:
        logger.info("event=history_view_denied_or_missing user_id=%s analysis_id=%s", telegram_user_id, analysis_id)
        raise SavedAnalysisUnavailableError("not_found")
    try:
        result = analysis_result_from_json(record.result_json)
    except UnsupportedAnalysisSchemaError as exc:
        logger.warning(
            "event=history_unsupported_schema user_id=%s analysis_id=%s stored_schema_version=%s",
            telegram_user_id, analysis_id, record.schema_version,
        )
        raise SavedAnalysisUnavailableError("unsupported_schema") from exc
    except InvalidAnalysisResultError as exc:
        logger.warning(
            "event=history_deserialize_failed user_id=%s analysis_id=%s reason=%s",
            telegram_user_id, analysis_id, type(exc).__name__,
        )
        raise SavedAnalysisUnavailableError("corrupted") from exc
    return record, result


async def render_saved_analysis(db_path: Path, telegram_user_id: int, analysis_id: int, output_path: Path) -> Path:
    """Reconstructs a PAST AnalysisResult from storage and re-renders it to
    PDF -- deliberately does NOT call analyze_face/run_analysis anywhere in
    this function, i.e. no MediaPipe/measurement/scoring re-execution, see
    tests/test_history_service.py's explicit fail-if-called guard."""
    _record, result = await _load_saved_analysis(db_path, telegram_user_id, analysis_id)
    await render_pdf(result, output_path)
    logger.info("event=history_pdf_regenerated user_id=%s analysis_id=%s", telegram_user_id, analysis_id)
    return output_path


async def render_saved_analysis_html(db_path: Path, telegram_user_id: int, analysis_id: int, output_path: Path) -> Path:
    """Phase 19: HTML equivalent of render_saved_analysis above -- same
    ownership-scoped loader, same guarantee of no analyze_face/run_analysis
    call anywhere in this function (see tests/test_history_service.py's
    fail-if-called guard, extended in Phase 19 to cover this function too)."""
    _record, result = await _load_saved_analysis(db_path, telegram_user_id, analysis_id)
    await render_html(result, output_path)
    logger.info("event=history_html_regenerated user_id=%s analysis_id=%s", telegram_user_id, analysis_id)
    return output_path


# ---------------------------------------------------------------------------
# Phase 13: analysis comparison
# ---------------------------------------------------------------------------


class IdenticalAnalysesError(Exception):
    """Raised when the same analysis_id is picked for both sides of a
    comparison (Phase 13 sec.11) -- checked BEFORE any DB lookup, so
    comparing an analysis with itself never generates a PDF."""


async def build_comparison(
    db_path: Path, telegram_user_id: int, older_id: int, newer_id: int,
) -> tuple[ComparisonResult, history.AnalysisRecord, history.AnalysisRecord, AnalysisResult, AnalysisResult]:
    """Loads BOTH analyses through the same ownership-scoped, schema-aware
    loader Phase 12 already uses for single-analysis viewing (no bypass
    lookup, see Phase 13 sec.12) and computes a ComparisonResult from them
    -- purely in-memory, nothing is written back to the database (Phase 13
    sec.13: comparison is derived data, never persisted)."""
    if older_id == newer_id:
        raise IdenticalAnalysesError()
    older_record, older_result = await _load_saved_analysis(db_path, telegram_user_id, older_id)
    newer_record, newer_result = await _load_saved_analysis(db_path, telegram_user_id, newer_id)
    comparison = compare_analysis_results(older_id, older_result, newer_id, newer_result)
    return comparison, older_record, newer_record, older_result, newer_result


async def render_comparison_pdf(
    comparison: ComparisonResult, older_result: AnalysisResult, newer_result: AnalysisResult,
    older_created_at: str, newer_created_at: str, output_path: Path,
) -> Path:
    """The ONLY call site of telegram_bot.comparison_report.render_comparison_report
    -- threaded for the same reason render_pdf() is (reportlab document
    build is synchronous, non-trivial CPU work)."""
    await asyncio.to_thread(
        render_comparison_report, comparison,
        older_result=older_result, newer_result=newer_result,
        older_created_at=older_created_at, newer_created_at=newer_created_at,
        output_path=output_path,
    )
    return output_path


async def render_saved_comparison(
    db_path: Path, telegram_user_id: int, older_id: int, newer_id: int, output_path: Path,
) -> Path:
    """Convenience wrapper combining build_comparison + render_comparison_pdf
    for callers that don't need the intermediate ComparisonResult (e.g.
    tests, or a future non-Telegram caller) -- handlers.py calls the two
    steps separately so it can show the numeric summary before the PDF
    finishes rendering."""
    comparison, older_record, newer_record, older_result, newer_result = await build_comparison(
        db_path, telegram_user_id, older_id, newer_id,
    )
    await render_comparison_pdf(
        comparison, older_result, newer_result, older_record.created_at, newer_record.created_at, output_path,
    )
    logger.info(
        "event=comparison_pdf_generated user_id=%s older_id=%s newer_id=%s", telegram_user_id, older_id, newer_id,
    )
    return output_path


# ---------------------------------------------------------------------------
# Phase 14: recommendation engine
# ---------------------------------------------------------------------------


def build_recommendations(result: AnalysisResult) -> RecommendationResult:
    """Pure, synchronous, in-memory -- generate_recommendations() does no
    I/O and is fast enough not to need asyncio.to_thread (unlike run_analysis/
    render_pdf, which wrap genuinely slow MediaPipe/reportlab work). Kept as
    a thin services.py wrapper anyway (rather than calling
    cv_pipeline.recommendations directly from handlers.py) purely to keep
    the established handlers.py -> services.py -> cv_pipeline layering
    uniform -- see module docstring."""
    return generate_recommendations(result)


async def render_recommendations_pdf(
    result: AnalysisResult, recommendations: RecommendationResult, output_path: Path,
) -> Path:
    """The ONLY call site of telegram_bot.recommendations_report.render_recommendations_report."""
    await asyncio.to_thread(render_recommendations_report, result, recommendations, output_path)
    return output_path


async def build_saved_recommendations(
    db_path: Path, telegram_user_id: int, analysis_id: int,
) -> tuple[AnalysisResult, RecommendationResult]:
    """Historical-analysis path (Phase 14 sec.17): reconstructs a PAST
    AnalysisResult through the SAME ownership-scoped, schema-aware loader
    Phase 12/13 already use (_load_saved_analysis) and derives fresh
    recommendations from it -- deliberately does NOT call analyze_face/
    run_analysis anywhere, see tests/test_recommendations_service.py's
    fail-if-called guard. RecommendationResult itself is never persisted
    (Phase 14 sec.16) -- recomputed here every time from the stored
    AnalysisResult, same principle as Phase 13's ComparisonResult."""
    _record, result = await _load_saved_analysis(db_path, telegram_user_id, analysis_id)
    recommendations = build_recommendations(result)
    return result, recommendations
