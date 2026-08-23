from pathlib import Path

import numpy as np
import pytest

from cv_pipeline.image_io import load_image_bgr
from cv_pipeline.metric_types import MetricStatus
from cv_pipeline.pipeline import analyze_face_photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def test_bad_quality_photo_rejected_before_touching_extractor():
    dark_image = np.full((640, 640, 3), 5, dtype=np.uint8)
    result = analyze_face_photo(dark_image, "front", extractor=None)
    assert result.status == "rejected"
    assert result.rejection.stage == "quality"
    assert any("dark" in r for r in result.rejection.reasons)


@requires_real_assets
class TestOnRealPhotos:
    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    def test_front_photo_ok_and_populates_front_coverage(self, extractor):
        img = load_image_bgr(PHOTOS_DIR / "front.jpg")
        result = analyze_face_photo(img, "front", extractor)
        assert result.status == "ok"
        assert result.analysis.front_measurement_coverage is not None
        assert result.analysis.profile_measurement_coverage is None
        assert abs(result.analysis.roll_degrees) < 15.0  # a normal upright selfie, not near +-180

    def test_profile_photo_ok_and_populates_profile_coverage(self, extractor):
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        assert result.status == "ok"
        assert result.analysis.profile_measurement_coverage is not None
        assert result.analysis.front_measurement_coverage is None

    def test_front_photo_rejected_when_profile_expected(self, extractor):
        img = load_image_bgr(PHOTOS_DIR / "front.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        assert result.status == "rejected"
        assert result.rejection.stage == "angle_mismatch"

    def test_angle_mismatch_rejection_carries_the_actual_yaw_value(self, extractor):
        """Phase 30 fix: PhotoRejection used to have no structured
        yaw_degrees field at all -- the real number that TRIGGERED an
        angle_mismatch rejection was computed but only ever embedded as
        text inside `reasons` (e.g. '...(yaw=61.1°)'), so every downstream
        reader (telegram_bot/handlers.py's event=profile_rejected log line,
        via cv_pipeline.presentation.build_photo_metadata) saw yaw=None
        regardless of the real value, making the log useless for diagnosing
        which angle a rejected photo actually was. A front photo sent when
        profile was expected has a real, near-zero yaw (it IS a front
        photo) -- checked against front_yaw_max_degrees rather than an
        exact value, since the precise number is a MediaPipe pose-matrix
        reading, not a fixed constant this test should hardcode."""
        from cv_pipeline.config import DEFAULT_CONFIG

        img = load_image_bgr(PHOTOS_DIR / "front.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        assert result.status == "rejected"
        assert result.rejection.stage == "angle_mismatch"
        assert result.rejection.yaw_degrees is not None
        assert abs(result.rejection.yaw_degrees) <= DEFAULT_CONFIG.framing.front_yaw_max_degrees

    def test_non_angle_mismatch_rejections_carry_no_yaw(self, extractor):
        """The other rejection stages ("quality", "face_detection",
        "excessive_tilt") never compute a meaningful yaw -- PhotoRejection.
        yaw_degrees must stay None for them, not silently default to some
        other value. A pure-noise image reliably rejects at "quality" or
        "face_detection" before any pose_matrix could exist."""
        noise = np.random.default_rng(7).integers(0, 255, size=(1280, 960, 3), dtype=np.uint8)
        result = analyze_face_photo(noise, "profile", extractor)
        assert result.status == "rejected"
        assert result.rejection.stage in ("quality", "face_detection")
        assert result.rejection.yaw_degrees is None

    def test_build_photo_metadata_surfaces_the_rejection_yaw(self, extractor):
        """The actual observed bug (a real Telegram bot log showing
        'event=profile_rejected stage=angle_mismatch yaw=None') happened at
        THIS layer, not analyze_face_photo directly -- build_photo_metadata
        used to hardcode yaw_degrees=None for every rejected PhotoResult
        regardless of what PhotoRejection carried. This is the same check
        as test_angle_mismatch_rejection_carries_the_actual_yaw_value above,
        but through the actual presentation-layer function
        telegram_bot/handlers.py calls before logging."""
        from cv_pipeline.presentation import build_photo_metadata

        img = load_image_bgr(PHOTOS_DIR / "front.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        metadata = build_photo_metadata(result, "profile")
        assert metadata.rejected is True
        assert metadata.rejection_stage == "angle_mismatch"
        assert metadata.yaw_degrees is not None

    def test_profile_metrics_are_not_degenerate(self, extractor):
        """Regression guard for the Phase 2 roll-alignment bug: applying
        eye-line roll correction to a profile photo (where the far eye is
        unreliable) collapsed facial_convexity_angle to ~179 deg (a
        near-perfectly-straight, geometrically degenerate profile) and
        dropped nasolabial_angle far outside its plausible range. Both must
        stay in a physically plausible band on the real test photo."""
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        by_id = {m.metric_id: m for m in result.analysis.metrics}
        assert 60.0 < by_id["nasolabial_angle"].raw_value < 150.0
        assert by_id["facial_convexity_angle"].raw_value < 178.0

    def test_gonial_angle_low_confidence_when_facial_hair_present(self, extractor):
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        by_id = {m.metric_id: m for m in result.analysis.metrics}
        if result.analysis.has_facial_hair:
            assert by_id["gonial_angle"].confidence.value != "high"

    def test_excessive_profile_tilt_rejects_photo(self, extractor, monkeypatch):
        """Phase 3.75: since profile roll cannot be reliably CORRECTED (see
        alignment.estimate_profile_tilt_degrees), a grossly implausible
        detected tilt must hard-reject rather than silently produce numbers
        from an unknown orientation. Patches the detector (not the image --
        physically rotating the real photo by 40 deg risks MediaPipe simply
        failing to detect a face at all, which would test the wrong thing)
        to isolate the pipeline's threshold-handling logic."""
        import cv_pipeline.pipeline as pipeline_module

        monkeypatch.setattr(pipeline_module, "estimate_profile_tilt_degrees", lambda lm: 42.0)
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        assert result.status == "rejected"
        assert result.rejection.stage == "excessive_tilt"

    def test_moderate_profile_tilt_flags_and_downgrades_but_does_not_reject(self, extractor, monkeypatch):
        import cv_pipeline.pipeline as pipeline_module

        monkeypatch.setattr(pipeline_module, "estimate_profile_tilt_degrees", lambda lm: 25.0)
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        result = analyze_face_photo(img, "profile", extractor)
        assert result.status == "ok"
        assert result.analysis.profile_tilt_degrees == 25.0
        assert any("наклон" in f for f in result.analysis.soft_flags)
        nasolabial = next(m for m in result.analysis.metrics if m.metric_id == "nasolabial_angle")
        assert nasolabial.confidence.value != "high"

    def test_all_metrics_have_raw_value_or_explicit_status(self, extractor):
        """Explicit product requirement: no silent None -- every metric must
        carry a real MetricStatus explaining why raw_value is missing, if it
        is missing."""
        img = load_image_bgr(PHOTOS_DIR / "front.jpg")
        result = analyze_face_photo(img, "front", extractor)
        for m in result.analysis.metrics:
            if m.raw_value is None:
                assert m.status != MetricStatus.OK


def _telegram_like_jpeg_cv2(img: np.ndarray, resize_long_side: int, jpeg_quality: int) -> np.ndarray:
    """Same idea as _telegram_like_jpeg but using cv2's JPEG encoder
    (different chroma subsampling/encoder internals than PIL's) -- the
    Phase 22 follow-up sweep found the residual failure/recovery pattern
    differs meaningfully between the two encoders, so both are exercised
    across this test file rather than assuming PIL alone represents every
    real compressor Telegram might use."""
    import cv2

    from cv_pipeline.image_io import decode_image_bgr

    h, w = img.shape[:2]
    scale = resize_long_side / max(w, h)
    resized = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    return decode_image_bgr(buf.tobytes())


def _telegram_like_jpeg(img: np.ndarray, resize_long_side: int, jpeg_quality: int) -> np.ndarray:
    """Re-encodes a decoded image the same way Telegram's own photo-mode
    compression does (resize long side + JPEG re-encode) -- used to
    reproduce, offline, the exact failure mode the Phase 22 diagnostic
    found (docs/06_face_engine_redesign.md sec.32) without depending on a
    live Telegram upload."""
    import io

    import cv2
    from PIL import Image

    from cv_pipeline.image_io import decode_image_bgr

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    w, h = pil.size
    scale = resize_long_side / max(w, h)
    if scale < 1.0:
        pil = pil.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=jpeg_quality)
    return decode_image_bgr(buf.getvalue())


@requires_real_assets
class TestPhase22ProfileDetectionFallback:
    """Phase 22: profile-view multi-pass detection fallback. Root cause
    (see cv_pipeline/pipeline.py's PROFILE_FALLBACK_UPSCALE_FACTOR
    docstring for the full diagnostic): MediaPipe's face detector, for a
    real ~63deg profile photo, was on a knife's edge -- resizing it the way
    Telegram's own photo-mode compression does (long side ~1280/1024/720px)
    non-monotonically flipped detection between working and failing,
    confirmed on BOTH the offline diagnostic and the live bot log. Front
    was 100% stable across the same variant set and therefore gets none of
    this machinery -- every test below that touches "front" is a
    regression guard for that claim, not a fallback-behavior test."""

    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    @pytest.fixture(scope="class")
    def profile_fallback_extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor(min_face_detection_confidence=0.1, min_face_presence_confidence=0.1) as ex:
            yield ex

    def test_native_profile_uses_primary_pass_no_fallback_needed(self, extractor, profile_fallback_extractor):
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        result = analyze_face_photo(img, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert result.status == "ok"
        assert result.analysis.detection_pass == "primary"

    def test_small_face_in_a_large_frame_recovered_via_face_crop_pass(self, extractor, profile_fallback_extractor):
        """Phase 30 (real user-reported bug, not a synthetic variant like
        the Telegram-compression tests above): a clean, unobstructed,
        near-90-degree profile photo where the face occupies only a small
        fraction of a large (1920x2560) frame -- confirmed to fail BOTH the
        primary and low-confidence extractors at native resolution AND at
        every whole-image upscale factor passes 2-4 already try (none of
        them change the face's size relative to the frame, only the
        frame's absolute size). Pass 5 (crop to a Haar-cascade-located face
        region, then retry MediaPipe on the crop alone) is the only pass
        that recovers this specific photo -- see PROFILE_FALLBACK_CROP_
        MARGIN_RATIO's docstring in pipeline.py for the full diagnosis."""
        img = load_image_bgr(PHOTOS_DIR / "profile2.jpg")
        result = analyze_face_photo(img, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert result.status == "ok"
        assert result.analysis.detected_angle_bucket == "profile"
        assert result.analysis.detection_pass == "profile_fallback_face_crop"

    def test_face_crop_pass_reprojects_landmarks_onto_the_original_image(self, extractor, profile_fallback_extractor):
        """Regression guard for the crop-reprojection math specifically
        (cv_pipeline/pipeline.py's crop_offset_x/y + crop_w/h handling): a
        detection made on a crop must land its landmarks back in the
        ORIGINAL image's pixel space, not the crop's own smaller space --
        if the offset/scale were wrong, gonion/menton would resolve to
        physically implausible (e.g. off-face, or scaled-down-toward-the-
        crop-origin) coordinates while the pipeline still reports success.
        Checked directly against the image bounds and basic anatomical
        ordering, the same style test_jaw_points_sit_on_the_lower_face_
        not_inside_the_cheek (test_front_geometry_calibration.py) already
        uses for a different view."""
        img = load_image_bgr(PHOTOS_DIR / "profile2.jpg")
        result = analyze_face_photo(img, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert result.analysis.detection_pass == "profile_fallback_face_crop"
        points = result.analysis.reference_points
        h, w = img.shape[:2]
        for name in ("gonion_left", "gonion_right", "chin_menton", "nose_tip"):
            point = getattr(points, name)
            assert point is not None
            x, y = point
            assert 0 <= x <= w, f"{name}.x={x} outside original image width {w} -- crop reprojection is wrong"
            assert 0 <= y <= h, f"{name}.y={y} outside original image height {h} -- crop reprojection is wrong"
        # chin sits below the jaw angle -- coarse but real anatomical sanity,
        # would fail if the crop's own coordinate frame leaked through unscaled.
        assert points.chin_menton[1] > points.gonion_left[1]

    def test_telegram_compressed_profile_recovered_via_low_confidence_pass(self, extractor, profile_fallback_extractor):
        """This exact resize+quality combo failed face_detection entirely
        before Phase 22 (confirmed in the diagnostic) and is recovered
        specifically by the lower-confidence retry, not the upscale one."""
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        compressed = _telegram_like_jpeg(img, 1280, 80)
        result = analyze_face_photo(compressed, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert result.status == "ok"
        assert result.analysis.detected_angle_bucket == "profile"
        assert result.analysis.detection_pass == "profile_fallback_low_confidence"

    def test_telegram_compressed_profile_recovered_via_upscale_pass(self, extractor, profile_fallback_extractor):
        """This resize+quality combo (near-lossless 1280px, the closest to
        what a real Telegram 'large' photo size looks like -- and the exact
        shape confirmed in the user's own live bot log) failed
        face_detection before Phase 22 and needs the upscale retry
        specifically -- the low-confidence pass alone does not recover it."""
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        compressed = _telegram_like_jpeg(img, 1280, 95)
        result = analyze_face_photo(compressed, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert result.status == "ok"
        assert result.analysis.detected_angle_bucket == "profile"
        assert result.analysis.detection_pass == "profile_fallback_upscale"

    def test_telegram_compressed_profile_recovered_via_combined_pass(self, extractor, profile_fallback_extractor):
        """Phase 22 follow-up: a wider 128-combination sweep (both PIL and
        cv2 JPEG encoders, resize 720-1280px, quality 60-95) on this same
        real photo found the original 2-pass fallback left a much larger
        residual failure rate (61/128) than the original narrow 6-case
        experiment suggested. Pass 4 -- upscale 2.5x AND low confidence
        TOGETHER -- recovered 33 more of those (down to 28/128). This exact
        cv2-encoded variant is one of the cases that specifically needs
        Pass 4: neither the low-confidence pass alone nor the upscale pass
        alone (verified during diagnosis) recovers it."""
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        compressed = _telegram_like_jpeg_cv2(img, 960, 95)
        result = analyze_face_photo(compressed, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert result.status == "ok"
        assert result.analysis.detected_angle_bucket == "profile"
        assert result.analysis.detection_pass == "profile_fallback_combined"

    def test_combined_pass_never_runs_without_a_fallback_extractor(self, extractor):
        """Pass 4 needs the low-confidence extractor -- omitting
        profile_fallback_extractor must not silently substitute the
        primary extractor for it (that would just be Pass 3 running twice,
        not the actually-evidenced combined behavior)."""
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        compressed = _telegram_like_jpeg_cv2(img, 960, 95)  # known to need Pass 4 specifically
        result = analyze_face_photo(compressed, "profile", extractor)  # no fallback extractor
        assert result.status == "rejected"

    def test_without_fallback_extractor_upscale_pass_alone_still_helps(self, extractor):
        """profile_fallback_extractor is optional (backward-compat contract,
        see analyze_face_photo's docstring) -- omitting it must not disable
        the ENTIRE fix, only the low-confidence pass."""
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        compressed = _telegram_like_jpeg(img, 1024, 80)
        result = analyze_face_photo(compressed, "profile", extractor)  # no fallback extractor at all
        assert result.status == "ok"
        assert result.analysis.detection_pass == "profile_fallback_upscale"

    def test_front_detection_pass_always_primary_on_the_same_compressed_variants(self, extractor, profile_fallback_extractor):
        """The fallback machinery (including Pass 4) is guarded on
        expected_view == 'profile' -- front must never even attempt it, on
        any of the same compressed variants that need it for profile."""
        img = load_image_bgr(PHOTOS_DIR / "front.jpg")
        for resize, q in [(1280, 95), (1280, 80), (1024, 80), (720, 60), (960, 95), (896, 90)]:
            compressed = _telegram_like_jpeg(img, resize, q)
            result = analyze_face_photo(compressed, "front", extractor, profile_fallback_extractor=profile_fallback_extractor)
            assert result.status == "ok"
            assert result.analysis.detection_pass == "primary"

    def test_fallback_does_not_recover_a_photo_with_no_face_at_all(self, extractor, profile_fallback_extractor):
        """Phase 22 sec.11: must not weaken to 'картинка есть -> принимаем'.
        A genuinely faceless image stays rejected even with the fallback
        extractor wired and both extra passes available."""
        random_noise = np.random.default_rng(1).integers(0, 255, size=(1280, 960, 3), dtype=np.uint8)
        result = analyze_face_photo(random_noise, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert result.status == "rejected"
        assert result.rejection.stage in ("quality", "face_detection")

    def test_fallback_upscale_pass_produces_consistent_metrics_vs_native(self, extractor, profile_fallback_extractor):
        """Regression guard for the upscale-pass coordinate-projection: a
        detection made on an upscaled copy re-projects landmarks onto the
        ORIGINAL image's pixel space before any measurement runs (see
        cv_pipeline/pipeline.py's landmarks_px construction). If that
        projection were wrong, metrics would be silently corrupted (wrong
        pixels/geometry) while still 'succeeding' -- a plain pass/fail
        check would miss that, so this compares actual metric values
        against the native-resolution result instead."""
        img = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        native_result = analyze_face_photo(img, "profile", extractor)
        compressed = _telegram_like_jpeg(img, 1280, 95)
        fallback_result = analyze_face_photo(compressed, "profile", extractor, profile_fallback_extractor=profile_fallback_extractor)
        assert fallback_result.analysis.detection_pass == "profile_fallback_upscale"
        native_by_id = {m.metric_id: m for m in native_result.analysis.metrics}
        fallback_by_id = {m.metric_id: m for m in fallback_result.analysis.metrics}
        # gonial_angle/facial_convexity_angle depend on landmarks spread
        # across the whole face oval, not just the lip-corner cluster, so
        # they are the most robust cross-check against a genuine
        # coordinate-space mixup (which would produce a gross, physically
        # implausible difference, not a few-degree one from ordinary
        # compression/upscale landmark jitter -- lip/chin-area angles like
        # nasolabial/mentolabial were measured separately to jitter by
        # several degrees on this same pair even though the projection is
        # correct, so they are not used here to avoid a flaky assertion).
        for metric_id in ("gonial_angle", "facial_convexity_angle"):
            native_value = native_by_id[metric_id].raw_value
            fallback_value = fallback_by_id[metric_id].raw_value
            assert native_value is not None and fallback_value is not None
            assert abs(native_value - fallback_value) < 6.0
