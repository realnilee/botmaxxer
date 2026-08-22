"""MediaPipe Selfie Multiclass Segmenter wrapper -- provides a hairline
(hair/forehead-skin boundary) estimate that cv_pipeline.landmarks'
FaceLandmarker cannot: the 468-point face mesh only covers visible facial
skin, never hair (docs/06_face_engine_redesign.md sec.14, lower_face_ratio
entry -- "MediaPipe doesn't reach true hairline through hair"). Phase 29
adds this SEPARATE model specifically to unblock a real hairline point for
the looksmax-convention 'lower face third' ratio, which needs one.

Same design as landmarks.py/pose.py: Tasks API, official Google model,
Apache 2.0 (commercial-OK, same license class already used project-wide),
model path resolved relative to this file, ASCII-only path required (same
Windows/MediaPipe C++ backend limitation already documented in
landmarks.py's FaceLandmarkExtractor).

Category order verified empirically against the model's own output on a
real test photo (not guessed from docs alone): 0=background, 1=hair,
2=body-skin, 3=face-skin, 4=clothes, 5=others (accessories).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_tasks_vision

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "selfie_multiclass_256x256.tflite"

CATEGORY_BACKGROUND = 0
CATEGORY_HAIR = 1
CATEGORY_BODY_SKIN = 2
CATEGORY_FACE_SKIN = 3
CATEGORY_CLOTHES = 4
CATEGORY_OTHERS = 5


@dataclass
class HairSegmentationResult:
    category_mask: np.ndarray  # shape (H, W), uint8, values are CATEGORY_* constants


class HairSegmenter:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hair segmentation model not found at {model_path}. Download it from "
                "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite "
                "(NOTE: the model path must not contain non-ASCII characters -- MediaPipe's "
                "C++ backend fails to open such paths on Windows, same limitation as "
                "cv_pipeline.landmarks.FaceLandmarkExtractor)."
            )
        options = mp_tasks_vision.ImageSegmenterOptions(
            base_options=mp_tasks_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_tasks_vision.RunningMode.IMAGE,
            output_category_mask=True,
            output_confidence_masks=False,
        )
        self._segmenter = mp_tasks_vision.ImageSegmenter.create_from_options(options)

    def segment(self, image_rgb: np.ndarray) -> HairSegmentationResult:
        """image_rgb: HxWx3 uint8 array in RGB order (same convention as
        FaceLandmarkExtractor.extract) -- caller converts BGR->RGB first."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be an HxWx3 array")
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        result = self._segmenter.segment(mp_image)
        return HairSegmentationResult(category_mask=result.category_mask.numpy_view())

    def close(self) -> None:
        self._segmenter.close()

    def __enter__(self) -> "HairSegmenter":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def estimate_hairline_y(category_mask: np.ndarray, x_px: int, *, search_margin_px: int = 15) -> Optional[float]:
    """Returns the estimated hairline y-coordinate (px) at a given x column
    -- the boundary between hair and face-skin, read from the segmentation
    mask along a single vertical column. Returns None if the column doesn't
    contain both hair and face-skin pixels (e.g. hair fully covers the
    forehead, or the column misses the head entirely).

    `x_px` is caller-supplied (not computed here) so it can be the face's
    own midline_x (from FaceReferencePoints), not just the image's pixel
    center -- a face is rarely centered in its photo.

    Method: within a narrow band of columns around x_px (+/- search_margin_px,
    to tolerate the mask's own pixel-level noise/small gaps rather than
    trusting a single column), find the lowest hair-category pixel that has
    a face-skin-category pixel somewhere below it in the SAME column --
    this is the actual hair/forehead transition, not just "lowest hair
    pixel anywhere" (which could be a stray sideburn pixel far from the
    hairline proper)."""
    h, w = category_mask.shape
    x_lo = max(0, x_px - search_margin_px)
    x_hi = min(w, x_px + search_margin_px + 1)
    candidates = []
    for x in range(x_lo, x_hi):
        col = category_mask[:, x]
        hair_rows = np.where(col == CATEGORY_HAIR)[0]
        skin_rows = np.where(col == CATEGORY_FACE_SKIN)[0]
        if len(hair_rows) == 0 or len(skin_rows) == 0:
            continue
        skin_top = skin_rows.min()
        hair_above_skin = hair_rows[hair_rows < skin_top]
        if len(hair_above_skin) == 0:
            continue
        candidates.append(float(hair_above_skin.max()))
    if not candidates:
        return None
    return float(np.median(candidates))


# Module-level lazy singleton: the segmentation model (~16MB TFLite, real
# init cost -- same class of cost as FaceLandmarkExtractor) must be created
# once and reused, not once per metric evaluation. Unlike FaceLandmarkExtractor
# (explicitly created/owned by the caller and threaded through
# bot.py -> services.py -> analyze.py -> pipeline.py), metric_registry.py's
# raw_fn contract is a fixed 3-argument signature `(points, landmarks_px,
# image_bgr)` shared by ~30 existing metric functions -- adding a 4th
# parameter there would mean touching every one of them for a single new
# metric. A lazy singleton gets the same "create once, reuse for the
# process lifetime" behavior without that blast radius. Explicit
# reset_hair_segmenter() exists for tests that need a fresh instance
# (e.g. after monkeypatching DEFAULT_MODEL_PATH).
_singleton: Optional[HairSegmenter] = None


def get_hair_segmenter() -> HairSegmenter:
    global _singleton
    if _singleton is None:
        _singleton = HairSegmenter()
    return _singleton


def reset_hair_segmenter() -> None:
    """Test-only: drops the cached singleton so the next get_hair_segmenter()
    call creates a fresh instance (e.g. against a different model_path)."""
    global _singleton
    if _singleton is not None:
        _singleton.close()
    _singleton = None
