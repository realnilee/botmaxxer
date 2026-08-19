"""MediaPipe Face Landmarker wrapper.

Uses the Tasks API (not the legacy `solutions.face_mesh`), per
docs/01_research_dossier.md section 3: actively maintained, Apache 2.0
(commercial-OK), and gives a pose transformation matrix we can use for
angle verification without a separate solvePnP step.

IMPORTANT / NOT YET VALIDATED:
    - The eye/face-oval/lips index sets below are pulled programmatically
      from mediapipe.solutions.face_mesh's own connection constants, so
      they are guaranteed correct for "which indices form the left eye
      contour" etc. What is NOT yet validated is the sign/axis convention
      of the yaw/pitch/roll angles extracted from the pose transformation
      matrix (e.g. whether positive yaw means the face is turned toward
      camera-left or camera-right) -- that must be checked against a real
      photo with a known pose before trusting the front/profile/3-4
      bucket thresholds. See docs/03_test_plan.md section 1-2.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_tasks_vision

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

# Verified at runtime against the installed mediapipe version, not hand-guessed.
_face_mesh_consts = mp.solutions.face_mesh
LEFT_EYE_INDICES = sorted({i for pair in _face_mesh_consts.FACEMESH_LEFT_EYE for i in pair})
RIGHT_EYE_INDICES = sorted({i for pair in _face_mesh_consts.FACEMESH_RIGHT_EYE for i in pair})
FACE_OVAL_INDICES = sorted({i for pair in _face_mesh_consts.FACEMESH_FACE_OVAL for i in pair})
LIPS_INDICES = sorted({i for pair in _face_mesh_consts.FACEMESH_LIPS for i in pair})
NOSE_INDICES = sorted({i for pair in _face_mesh_consts.FACEMESH_NOSE for i in pair})
LEFT_EYEBROW_INDICES = sorted({i for pair in _face_mesh_consts.FACEMESH_LEFT_EYEBROW for i in pair})
RIGHT_EYEBROW_INDICES = sorted({i for pair in _face_mesh_consts.FACEMESH_RIGHT_EYEBROW for i in pair})


@dataclass
class FaceLandmarksResult:
    landmarks: np.ndarray  # shape (N, 3): normalized (x, y in [0,1]) + relative z
    image_width: int
    image_height: int
    pose_matrix: Optional[np.ndarray] = None  # 4x4 homogeneous transform, canonical->detected face

    def pixel_coords(self) -> np.ndarray:
        """Landmarks as (x_px, y_px, z_relative)."""
        out = self.landmarks.copy()
        out[:, 0] *= self.image_width
        out[:, 1] *= self.image_height
        return out


class FaceLandmarkExtractor:
    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        num_faces: int = 1,
        *,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """The three confidence thresholds default to MediaPipe's own
        library defaults (0.5) -- exposed as constructor parameters, not
        changed, per a Phase 3.75 finding: lowering
        min_face_detection_confidence to 0.1-0.3 recovered SOME (not all)
        of a real profile photo's detection failures under mild image
        perturbation (contrast/blur), but the false-positive-rate tradeoff
        of a lower default cannot be responsibly evaluated from a single
        test photo -- see docs/06_face_engine_redesign.md / Phase 3.75
        report. This constructor exists so that tradeoff can be tuned later
        against a real labeled photo set without an engine change.
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found at {model_path}. Download it from "
                "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models "
                "(NOTE: the model path must not contain non-ASCII characters -- MediaPipe's "
                "C++ backend fails to open such paths on Windows, confirmed during setup)."
            )
        options = mp_tasks_vision.FaceLandmarkerOptions(
            base_options=mp_tasks_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_tasks_vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._detector = mp_tasks_vision.FaceLandmarker.create_from_options(options)

    def extract(self, image_rgb: np.ndarray) -> Optional[FaceLandmarksResult]:
        """image_rgb: HxWx3 uint8 array in RGB order (OpenCV loads BGR -- convert first)."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be an HxWx3 array")
        height, width = image_rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        result = self._detector.detect(mp_image)
        if not result.face_landmarks:
            return None
        face = result.face_landmarks[0]
        coords = np.array([[lm.x, lm.y, lm.z] for lm in face], dtype=float)
        pose_matrix = None
        if result.facial_transformation_matrixes:
            pose_matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=float)
        return FaceLandmarksResult(
            landmarks=coords, image_width=width, image_height=height, pose_matrix=pose_matrix
        )

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> "FaceLandmarkExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def euler_angles_from_pose_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in degrees from a 4x4 pose transform matrix.

    Standard rotation-matrix-to-Euler decomposition (XYZ order) applied to the
    top-left 3x3 rotation block. Axis sign conventions relative to "camera-left
    vs camera-right" are NOT yet empirically verified -- see module docstring.
    """
    r = matrix[:3, :3]
    sy = float(np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        pitch = np.arctan2(r[2, 1], r[2, 2])
        yaw = np.arctan2(-r[2, 0], sy)
        roll = np.arctan2(r[1, 0], r[0, 0])
    else:
        pitch = np.arctan2(-r[1, 2], r[1, 1])
        yaw = np.arctan2(-r[2, 0], sy)
        roll = 0.0
    return float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll))


def classify_angle_bucket(yaw_degrees: float, *, front_max: float = 15.0, three_quarter_max: float = 55.0) -> str:
    """Bucket a photo's yaw into 'front' / 'three_quarter' / 'profile'.

    Thresholds are starting points -- must be tuned against a real labeled
    test-photo set (docs/03_test_plan.md section 1-2) before relying on this
    to gate/retry user uploads.
    """
    abs_yaw = abs(yaw_degrees)
    if abs_yaw <= front_max:
        return "front"
    if abs_yaw <= three_quarter_max:
        return "three_quarter"
    return "profile"
