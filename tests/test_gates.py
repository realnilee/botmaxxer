from pathlib import Path

import numpy as np
import pytest

from cv_pipeline.gates import evaluate_face_upload

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


def test_bad_quality_photo_hard_rejects_before_touching_extractor():
    dark_image = np.full((640, 640, 3), 5, dtype=np.uint8)
    # extractor intentionally None: quality check must short-circuit before
    # any attempt to call it, or this test would crash instead of asserting
    report = evaluate_face_upload(dark_image, "front", extractor=None)
    assert report.passed is False
    assert any("dark" in r for r in report.hard_reject_reasons)
    assert report.detected_angle_bucket is None


def test_invalid_expected_bucket_raises():
    image = np.full((640, 640, 3), 128, dtype=np.uint8)
    with pytest.raises(ValueError):
        evaluate_face_upload(image, "sideways", extractor=None)


@requires_real_assets
class TestRealPhotos:
    @pytest.fixture(scope="class")
    def extractor(self):
        import cv2

        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    @staticmethod
    def _load(name: str):
        import cv2

        return cv2.imread(str(PHOTOS_DIR / name))

    def test_front_photo_passes_as_front(self, extractor):
        report = evaluate_face_upload(self._load("front.jpg"), "front", extractor)
        assert report.passed is True
        assert report.detected_angle_bucket == "front"
        assert report.hard_reject_reasons == []

    def test_profile_photo_passes_as_profile(self, extractor):
        report = evaluate_face_upload(self._load("profile.jpg"), "profile", extractor)
        assert report.passed is True
        assert report.detected_angle_bucket == "profile"

    def test_front_photo_rejected_when_profile_expected(self, extractor):
        report = evaluate_face_upload(self._load("front.jpg"), "profile", extractor)
        assert report.passed is False
        assert any("wrong angle" in r for r in report.hard_reject_reasons)

    def test_profile_photo_rejected_when_front_expected(self, extractor):
        report = evaluate_face_upload(self._load("profile.jpg"), "front", extractor)
        assert report.passed is False
        assert any("wrong angle" in r for r in report.hard_reject_reasons)
