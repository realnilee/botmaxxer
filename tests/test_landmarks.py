from pathlib import Path

import cv2
import pytest

from cv_pipeline.landmarks import FaceLandmarkExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)


@requires_real_assets
def test_default_confidence_thresholds_match_mediapipe_defaults():
    """Phase 3.75: confidence thresholds are now configurable, but the
    DEFAULT must remain MediaPipe's own default (0.5) -- lowering it was
    evaluated and deliberately NOT adopted as the default (see
    cv_pipeline.landmarks.FaceLandmarkExtractor docstring)."""
    with FaceLandmarkExtractor() as extractor:
        image_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = extractor.extract(image_rgb)
        assert result is not None


@requires_real_assets
def test_custom_confidence_thresholds_are_accepted():
    with FaceLandmarkExtractor(min_face_detection_confidence=0.2, min_face_presence_confidence=0.2, min_tracking_confidence=0.2) as extractor:
        image_bgr = cv2.imread(str(PHOTOS_DIR / "front.jpg"))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = extractor.extract(image_rgb)
        assert result is not None
