"""Phase 7: tests for the new `cv_pipeline.analyze.analyze_face` entry point
-- the single orchestration function tying `analyze_face_photo` (measurement)
and `build_analysis_result` (scoring + presentation) together. See
docs/06_face_engine_redesign.md sec.19.

Static architecture guard at the bottom enforces the Phase 7 constraint that
`analyze.py` is pure orchestration: no scoring/measurement code of its own,
no import of the rendering layer -- same AST-parsing pattern already used by
tests/test_report_renderer.py for the renderer-purity guarantee.
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from cv_pipeline.metric_types import MetricStatus
from cv_pipeline.presentation_types import AnalysisResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"
ANALYZE_SOURCE = PROJECT_ROOT / "cv_pipeline" / "analyze.py"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


class _RejectingStubExtractor:
    """Stands in for a real FaceLandmarkExtractor in rejection tests -- the
    quality gate in `analyze_face_photo` must reject BEFORE ever calling
    `.extract()`, so a stub that raises on `.extract()` lets these tests run
    without the real MediaPipe model file."""

    def extract(self, *_args, **_kwargs):
        raise AssertionError(".extract() must not be called for a photo the quality gate already rejected")


def _tiny_black_image() -> np.ndarray:
    """Deterministically fails check_photo_quality (too small, too dark) --
    see cv_pipeline/quality.py -- without needing a real face or the
    MediaPipe model."""
    return np.zeros((10, 10, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# TEST 1 -- front + profile (real photos)
# ---------------------------------------------------------------------------

@requires_real_assets
def test_front_and_profile_full_result():
    import cv2

    from cv_pipeline.analyze import analyze_face
    from cv_pipeline.config import ANALYSIS_ENGINE_VERSION, SCORING_MODEL_VERSION

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    profile = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    result = analyze_face(front, profile)

    assert isinstance(result, AnalysisResult)
    assert result.front_photo is not None and result.front_photo.rejected is False
    assert result.profile_photo is not None and result.profile_photo.rejected is False
    assert result.psl is not None and result.psl.score_0_100 is not None
    assert result.analysis_engine_version == ANALYSIS_ENGINE_VERSION
    assert result.scoring_model_version == SCORING_MODEL_VERSION
    assert len(result.annotations) > 0
    assert len(result.metrics) == 20  # full REGISTRY, Phase 6A composition unchanged

    # determinism (same input, second call)
    front2 = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    profile2 = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    result_again = analyze_face(front2, profile2)
    assert dataclasses.asdict(result) == dataclasses.asdict(result_again)


# ---------------------------------------------------------------------------
# TEST 2 -- front only
# ---------------------------------------------------------------------------

@requires_real_assets
def test_front_only_result():
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    result = analyze_face(front)

    assert result.front_photo is not None and result.front_photo.rejected is False
    assert result.profile_photo is None  # ABSENT, not rejected -- see module docstring
    assert result.psl is not None and result.psl.score_0_100 is not None

    # profile-only-view metrics must be NOT_APPLICABLE, never a fabricated value
    profile_only_ids = {"gonial_angle", "nasolabial_angle", "e_line_upper_lip", "e_line_lower_lip"}
    for m in result.metrics:
        if m.metric_id in profile_only_ids:
            assert m.status == MetricStatus.NOT_APPLICABLE.value
            assert m.normalized_score is None

    # confidence must not be artificially inflated by the missing view
    full_front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    full_profile = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    from cv_pipeline.analyze import analyze_face as _analyze

    full_result = _analyze(full_front, full_profile)
    assert result.psl.confidence <= full_result.psl.confidence

    # scoring never turns "missing" into "zero"
    assert result.psl.score_0_100 > 0.0

    # must still be JSON-serializable
    import json

    json.dumps(dataclasses.asdict(result), ensure_ascii=False)


# ---------------------------------------------------------------------------
# TEST 3 -- rejected front, profile absent (asset-free)
# ---------------------------------------------------------------------------

def test_rejected_front_photo_preserves_rejection_reasons():
    from cv_pipeline.analyze import analyze_face

    result = analyze_face(_tiny_black_image(), extractor=_RejectingStubExtractor())

    assert result.front_photo is not None
    assert result.front_photo.rejected is True
    assert result.front_photo.rejection_stage == "quality"
    assert len(result.front_photo.rejection_reasons) > 0
    assert result.profile_photo is None  # never submitted -- must stay ABSENT, not "also rejected"
    assert result.psl is None  # no misleading score fabricated from a rejected photo
    assert result.metrics == ()


# ---------------------------------------------------------------------------
# TEST 4 -- rejected profile, front OK (needs a real front photo to isolate
# "one good, one bad" -- the asset-free stub can't pass face detection)
# ---------------------------------------------------------------------------

@requires_real_assets
def test_rejected_profile_photo_preserves_rejection_reasons_front_still_ok():
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    result = analyze_face(front, _tiny_black_image())

    assert result.front_photo is not None and result.front_photo.rejected is False
    assert result.profile_photo is not None
    assert result.profile_photo.rejected is True
    assert result.profile_photo.rejection_stage == "quality"
    assert len(result.profile_photo.rejection_reasons) > 0
    # front-only metrics must still produce a usable, non-misleading result
    assert result.psl is not None and result.psl.score_0_100 is not None


# ---------------------------------------------------------------------------
# TEST 5 -- both rejected (asset-free)
# ---------------------------------------------------------------------------

def test_both_photos_rejected_stays_a_valid_domain_object():
    from cv_pipeline.analyze import analyze_face

    result = analyze_face(_tiny_black_image(), _tiny_black_image(), extractor=_RejectingStubExtractor())

    assert isinstance(result, AnalysisResult)
    assert result.front_photo is not None and result.front_photo.rejected is True
    assert result.profile_photo is not None and result.profile_photo.rejected is True
    assert result.psl is None
    assert result.potential is None
    assert result.metrics == ()
    assert result.findings == ()
    # still a well-formed, JSON-serializable object, not a crash/None
    import json

    json.dumps(dataclasses.asdict(result), ensure_ascii=False)


# ---------------------------------------------------------------------------
# TEST 6 -- determinism, front-only (asset-light duplicate of the front+
# profile determinism check inside TEST 1, kept separate so it still runs
# meaningfully if only front.jpg is available)
# ---------------------------------------------------------------------------

@requires_real_assets
def test_analyze_face_is_deterministic_front_only():
    import cv2

    from cv_pipeline.analyze import analyze_face

    first = analyze_face(cv2.imread(str(PHOTOS_DIR / "front.jpg")))
    second = analyze_face(cv2.imread(str(PHOTOS_DIR / "front.jpg")))
    assert dataclasses.asdict(first) == dataclasses.asdict(second)


# ---------------------------------------------------------------------------
# sex parameter: user self-report, affects ONLY PSL tier vocabulary
# ---------------------------------------------------------------------------

def test_sex_parameter_inert_on_a_rejected_photo():
    """No metrics resolve at all when the photo is rejected before landmark
    extraction -- psl stays None either way, so sex has nothing to act on.
    Covers the same "does not crash / does not fabricate a result" ground
    the old inert-parameter test covered."""
    from cv_pipeline.analyze import analyze_face

    without_sex = analyze_face(_tiny_black_image(), extractor=_RejectingStubExtractor())
    with_sex = analyze_face(_tiny_black_image(), sex="female", extractor=_RejectingStubExtractor())
    assert dataclasses.asdict(without_sex) == dataclasses.asdict(with_sex)


@requires_real_assets
def test_sex_parameter_changes_tier_vocabulary_not_score():
    """A real user self-report (not the removed Phase 27 auto-classifier --
    see cv_pipeline/presentation.py's build_analysis_result docstring) must
    select the matching PSLTier community-label set and stamp
    tier_sex_profile, but must NEVER move score_0_100 or the neutral
    tier_label -- sex is presentation-only, no metric's reference range
    reads it (see cv_pipeline.metric_registry.REGISTRY). `sex="unspecified"`
    (a user who declined to answer, not merely absent) is the one that
    exercises PSL_TIERS_NEUTRAL -- see psl_tiers_for_sex/compute_psl_result:
    `sex=None` takes an entirely separate branch (config.psl_tiers, the
    historically male-labeled default) for backward compatibility with
    pre-Phase-27 callers, so it is NOT equivalent to "unspecified" here."""
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))

    unspecified = analyze_face(front, sex="unspecified")
    male = analyze_face(front, sex="male")
    female = analyze_face(front, sex="female")

    assert unspecified.psl is not None and male.psl is not None and female.psl is not None
    assert unspecified.psl.tier_sex_profile == "unspecified"
    assert male.psl.tier_sex_profile == "male"
    assert female.psl.tier_sex_profile == "female"

    # same underlying score/severity tier regardless of who was asked
    assert male.psl.score_0_100 == female.psl.score_0_100 == unspecified.psl.score_0_100
    assert male.psl.tier_label == female.psl.tier_label == unspecified.psl.tier_label

    # community label vocabulary genuinely differs once a sex is known --
    # "unspecified" carries no community label at all (PSL_TIERS_NEUTRAL),
    # while male/female do and differ from each other.
    assert unspecified.psl.community_tier_label == ""
    assert male.psl.community_tier_label != ""
    assert female.psl.community_tier_label != ""
    assert male.psl.community_tier_label != female.psl.community_tier_label


# ---------------------------------------------------------------------------
# Phase 11: embed_images -- backward-compatible, default-False opt-in
# ---------------------------------------------------------------------------

def test_embed_images_defaults_to_false_and_leaves_images_none():
    from cv_pipeline.analyze import analyze_face

    result = analyze_face(_tiny_black_image(), extractor=_RejectingStubExtractor())
    assert result.front_image is None
    assert result.profile_image is None


@requires_real_assets
def test_embed_images_true_populates_front_and_profile_image():
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    profile = cv2.imread(str(PHOTOS_DIR / "profile.jpg"))
    result = analyze_face(front, profile, embed_images=True)

    assert result.front_image is not None
    assert result.front_image.width == front.shape[1]
    assert result.front_image.height == front.shape[0]
    assert result.front_image.data_uri.startswith("data:image/jpeg;base64,")
    assert result.profile_image is not None
    assert result.profile_image.width == profile.shape[1]


@requires_real_assets
def test_embed_images_true_front_only_leaves_profile_image_none():
    import cv2

    from cv_pipeline.analyze import analyze_face

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    result = analyze_face(front, embed_images=True)

    assert result.front_image is not None
    assert result.profile_image is None


def test_embed_images_true_does_not_change_measurement_or_scoring(monkeypatch):
    """The only difference embed_images makes is whether front_image/
    profile_image are populated -- every other field (metrics, psl,
    findings, annotations) must be byte-identical, proving this is purely
    a presentation add-on, not a second code path through measurement."""
    import cv2

    from cv_pipeline.analyze import analyze_face

    if not (MODEL_PATH.exists() and PHOTOS_DIR.exists()):
        pytest.skip("requires real assets")

    front = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
    without = analyze_face(front, embed_images=False)
    with_embed = analyze_face(front, embed_images=True)

    without_dict = dataclasses.asdict(without)
    with_dict = dataclasses.asdict(with_embed)
    del without_dict["front_image"], with_dict["front_image"]
    assert without_dict == with_dict


# ---------------------------------------------------------------------------
# extractor reuse: an externally-supplied extractor must not be closed by
# analyze_face (ownership stays with the caller)
# ---------------------------------------------------------------------------

def test_externally_supplied_extractor_is_not_closed():
    from cv_pipeline.analyze import analyze_face

    class _TrackingStub(_RejectingStubExtractor):
        closed = False

        def close(self):
            self.closed = True

    stub = _TrackingStub()
    analyze_face(_tiny_black_image(), extractor=stub)
    assert stub.closed is False


# ---------------------------------------------------------------------------
# Static architecture guard: analyze.py is pure orchestration
# ---------------------------------------------------------------------------

def _imported_modules(source_path: Path) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
    return imported


def test_analyze_module_does_not_import_rendering_layer():
    imported = _imported_modules(ANALYZE_SOURCE)
    forbidden = {"cv_pipeline.html_report", "cv_pipeline.report_renderer", "report.pdf_report", "report.annotate"}
    assert not (imported & forbidden), imported & forbidden


def test_analyze_module_does_not_import_scoring_or_measurement_internals():
    """analyze.py orchestrates via pipeline.py/presentation.py only -- it
    must not reach past them into scoring_engine/metric_registry/
    reference_points/annotation directly (those are presentation.py's job)."""
    imported = _imported_modules(ANALYZE_SOURCE)
    forbidden = {"cv_pipeline.scoring_engine", "cv_pipeline.metric_registry", "cv_pipeline.reference_points", "cv_pipeline.annotation"}
    assert not (imported & forbidden), imported & forbidden


def test_analyze_module_contains_no_scoring_arithmetic():
    """Cheap textual guard: none of the scoring-engine-specific function
    names appear as identifiers in analyze.py's source (would indicate
    copy-pasted logic instead of delegation)."""
    source = ANALYZE_SOURCE.read_text(encoding="utf-8")
    forbidden_symbols = ("compute_category_score", "compute_facial_aesthetic_score", "compute_psl_result", "band_score", "linear_score")
    for symbol in forbidden_symbols:
        assert symbol not in source
