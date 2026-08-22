"""Phase 7: the single production-facing entry point. Ties together the
already-existing measurement (pipeline.py) -> scoring (scoring_engine.py,
invoked internally by presentation.py) -> presentation (presentation.py)
pipeline into ONE call, so a caller (Telegram bot, REST handler, script)
never has to re-derive how `analyze_face_photo` + `build_analysis_result`
are supposed to be wired together -- see docs/06_face_engine_redesign.md
sec.19 (Phase 7 audit finding: before this module, that wiring only existed
inside test fixtures).

THIS MODULE IS PURE ORCHESTRATION. It contains no scoring formula, no
measurement/geometry code, and no presentation-building logic of its own --
every real decision (what counts as a usable metric, how categories
aggregate, what a rejected photo looks like in `AnalysisResult`) already
lives in `pipeline.py`/`scoring_engine.py`/`presentation.py` and is used
here exactly as-is, unmodified. See tests/test_analyze.py's static import
guard for the enforced version of this claim.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from cv_pipeline.config import ANALYSIS_ENGINE_VERSION, SCORING_MODEL_VERSION, DEFAULT_CONFIG, EngineConfig
from cv_pipeline.landmarks import FaceLandmarkExtractor
from cv_pipeline.metric_types import Sex
from cv_pipeline.pipeline import FacePhotoResult, analyze_face_photo
from cv_pipeline.presentation import build_analysis_result
from cv_pipeline.presentation_types import AnalysisResult


def analyze_face(
    front: np.ndarray,
    profile: Optional[np.ndarray] = None,
    *,
    sex: Optional[Sex] = None,
    config: EngineConfig = DEFAULT_CONFIG,
    extractor: Optional[FaceLandmarkExtractor] = None,
    profile_fallback_extractor: Optional[FaceLandmarkExtractor] = None,
    embed_images: bool = False,
) -> AnalysisResult:
    """front/profile -> analyze_face_photo() (measurement) -> presentation.
    build_analysis_result() (scoring + presentation) -> AnalysisResult.

    `front` (BGR, e.g. from `cv2.imread`/`cv_pipeline.image_io.load_image_bgr`)
    is required -- same contract as `analyze_face_photo`'s own `image_bgr`
    parameter, which this function calls unchanged. `profile` is optional:
    passing `None` means "no profile photo was submitted" (an ABSENT input)
    and is handled entirely differently from a photo that WAS submitted but
    that the pipeline rejected (quality/angle/face-detection failure) -- the
    latter still goes through `analyze_face_photo`, which returns a
    `FacePhotoResult(status="rejected", rejection=PhotoRejection(...))`,
    and `build_analysis_result` already turns that into a real
    `PhotoMetadata(rejected=True, rejection_stage=..., rejection_reasons=...)`
    entry on the returned `AnalysisResult` -- never silently collapsed to
    the same "absent" state as `profile=None`. This function does not
    invent any new rejection taxonomy; it only calls the existing one.

    `sex`: caller-supplied self-report ("male"/"female"/"unspecified"/None
    all accepted, see cv_pipeline.metric_types.Sex) -- e.g. a Telegram user
    answering "мужчина / женщина" before submitting photos. Forwarded
    unchanged to `build_analysis_result`, which uses it (with
    Confidence.HIGH -- a deliberate self-report is treated as maximally
    trustworthy) ONLY to select PSL tier-label VOCABULARY
    (config.psl_tiers_for_sex) -- it never changes score_0_100 or any
    metric's reference range: no metric in `cv_pipeline.metric_registry.
    REGISTRY` currently reads a sex-conditioned reference range or score
    function, so this stays presentation-only until one does. An earlier
    version of this codebase (Phase 27) auto-detected sex from front-photo
    landmark geometry instead of asking the user; that heuristic was
    removed by explicit product decision (unvalidated, added error/
    uncertainty for something the user can simply be asked) -- self-report
    is now the ONLY source.

    `config`: forwarded unchanged to `analyze_face_photo` (quality/framing
    gates) and to `build_analysis_result` (category weights, PSL tiers,
    etc.) -- this function does not read or interpret any config value
    itself.

    `extractor`: OPTIONAL reuse hook for a caller that already manages a
    `FaceLandmarkExtractor` lifecycle (e.g. a long-lived service that would
    otherwise reload the MediaPipe model on every call). If omitted, one is
    created and closed internally, matching the pattern every existing test
    fixture already uses (`with FaceLandmarkExtractor() as extractor: ...`).
    Passing one in transfers no ownership -- this function never closes an
    `extractor` it did not create itself.

    Versions: `analysis_engine_version`/`scoring_model_version` are ALWAYS
    the current `cv_pipeline.config` constants -- this function does not
    accept them as parameters, precisely so a caller cannot accidentally
    stamp a result with a stale or mistyped version string (a gap the
    Phase 6A follow-up audit flagged: `build_analysis_result` previously
    required these as mandatory caller-supplied arguments).

    `embed_images` (Phase 11, default False -- existing behavior/callers
    are completely unaffected): when True, forwards `front`/`profile`
    unchanged into `build_analysis_result`'s existing `front_image_bgr`/
    `profile_image_bgr` parameters (Phase 5B's `EmbeddedImage`, JPEG data
    URI, no resize -- see presentation_types.EmbeddedImage), so
    `AnalysisResult.front_image`/`profile_image` are populated and a
    photo-backed report (PDF markers on the actual photo, Phase 9; SVG
    photo background, Phase 5B) becomes possible instead of the schematic/
    photo-less fallback. This does NOT change the privacy-by-default
    posture of this function -- False remains the default, and this
    parameter does not cause anything to be written to disk or retained
    beyond the returned AnalysisResult itself; a caller that sets it True
    (e.g. the Telegram bot, which needs the photo in the PDF it hands back
    to the very user who submitted it) is responsible for what it does
    with the resulting AnalysisResult afterward.

    `profile_fallback_extractor` (Phase 22, optional): forwarded unchanged
    to analyze_face_photo's profile call only -- see that function's own
    docstring and cv_pipeline/pipeline.py sec.32 for the diagnostic behind
    it. Omitting it (the default) does not disable the profile-detection
    fix entirely; analyze_face_photo's upscale retry pass still runs using
    `active_extractor` -- it only disables the lower-confidence retry pass,
    which needs a second, differently-configured extractor instance. Never
    used for the front call. Ownership is never transferred (same contract
    as `extractor` above) -- this function never closes it.
    """
    owns_extractor = extractor is None
    active_extractor = extractor if extractor is not None else FaceLandmarkExtractor()
    try:
        front_result: Optional[FacePhotoResult] = analyze_face_photo(front, "front", active_extractor, config=config)
        profile_result: Optional[FacePhotoResult] = (
            analyze_face_photo(
                profile, "profile", active_extractor, config=config,
                profile_fallback_extractor=profile_fallback_extractor,
            )
            if profile is not None else None
        )
    finally:
        if owns_extractor:
            active_extractor.close()

    return build_analysis_result(
        front_result,
        profile_result,
        analysis_engine_version=ANALYSIS_ENGINE_VERSION,
        scoring_model_version=SCORING_MODEL_VERSION,
        config=config,
        front_image_bgr=front if embed_images else None,
        profile_image_bgr=profile if embed_images else None,
        sex=sex,
    )
