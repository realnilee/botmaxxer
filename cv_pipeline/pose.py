"""MediaPipe Pose Landmarker wrapper (body keypoints).

Same design as landmarks.py: Tasks API, Apache 2.0/commercial-OK, landmark
names pulled programmatically from mediapipe.solutions.pose.PoseLandmark
(verifiable at runtime) rather than hand-guessed indices.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_tasks_vision

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker.task"

_PoseLandmark = mp.solutions.pose.PoseLandmark
LEFT_SHOULDER = _PoseLandmark.LEFT_SHOULDER.value
RIGHT_SHOULDER = _PoseLandmark.RIGHT_SHOULDER.value
LEFT_HIP = _PoseLandmark.LEFT_HIP.value
RIGHT_HIP = _PoseLandmark.RIGHT_HIP.value
LEFT_KNEE = _PoseLandmark.LEFT_KNEE.value
RIGHT_KNEE = _PoseLandmark.RIGHT_KNEE.value
LEFT_ANKLE = _PoseLandmark.LEFT_ANKLE.value
RIGHT_ANKLE = _PoseLandmark.RIGHT_ANKLE.value
LEFT_EAR = _PoseLandmark.LEFT_EAR.value
RIGHT_EAR = _PoseLandmark.RIGHT_EAR.value
LEFT_ELBOW = _PoseLandmark.LEFT_ELBOW.value
RIGHT_ELBOW = _PoseLandmark.RIGHT_ELBOW.value
LEFT_WRIST = _PoseLandmark.LEFT_WRIST.value
RIGHT_WRIST = _PoseLandmark.RIGHT_WRIST.value
NOSE = _PoseLandmark.NOSE.value


@dataclass
class PoseLandmarksResult:
    landmarks: np.ndarray  # shape (33, 4): x, y normalized [0,1], z relative, visibility
    image_width: int
    image_height: int

    def pixel_coords(self) -> np.ndarray:
        out = self.landmarks.copy()
        out[:, 0] *= self.image_width
        out[:, 1] *= self.image_height
        return out


class PoseLandmarkExtractor:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, num_poses: int = 1):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Pose landmarker model not found at {model_path}. Download it from "
                "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models "
                "(model path must be ASCII-only -- see landmarks.py for why)."
            )
        options = mp_tasks_vision.PoseLandmarkerOptions(
            base_options=mp_tasks_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_tasks_vision.RunningMode.IMAGE,
            num_poses=num_poses,
        )
        self._detector = mp_tasks_vision.PoseLandmarker.create_from_options(options)

    def extract(self, image_rgb: np.ndarray) -> Optional[PoseLandmarksResult]:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be an HxWx3 array")
        height, width = image_rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        result = self._detector.detect(mp_image)
        if not result.pose_landmarks:
            return None
        pose = result.pose_landmarks[0]
        coords = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in pose], dtype=float)
        return PoseLandmarksResult(landmarks=coords, image_width=width, image_height=height)

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "PoseLandmarkExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
