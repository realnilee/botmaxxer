"""Manual validation: run PoseLandmarkExtractor on the real body test photos."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_pipeline.metrics_body import compute_body_metrics_from_front, compute_posture_from_side
from cv_pipeline.pose import PoseLandmarkExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS = {
    "body_front": PROJECT_ROOT / "test_photos" / "body_front.jpg",
    "body_side": PROJECT_ROOT / "test_photos" / "body_side.jpg",
    "body_back": PROJECT_ROOT / "test_photos" / "body_back.jpg",
}
OUT_DIR = PROJECT_ROOT / "test_photos" / "annotated"
OUT_DIR.mkdir(exist_ok=True)

POSE_NAMES = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER", "RIGHT_EYE_INNER", "RIGHT_EYE",
    "RIGHT_EYE_OUTER", "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT", "LEFT_SHOULDER",
    "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY",
    "RIGHT_PINKY", "LEFT_INDEX", "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB", "LEFT_HIP",
    "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL",
    "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
]


def main() -> None:
    with PoseLandmarkExtractor() as extractor:
        for label, path in PHOTOS.items():
            print(f"\n=== {label}: {path.name} ===")
            image_bgr = cv2.imread(str(path))
            if image_bgr is None:
                print("  cv2.imread failed")
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            result = extractor.extract(image_rgb)
            if result is None:
                print("  NO POSE DETECTED")
                continue
            px = result.pixel_coords()
            print(f"  {px.shape[0]} landmarks, image {result.image_width}x{result.image_height}")
            for name in ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP", "LEFT_ANKLE", "RIGHT_ANKLE"):
                idx = POSE_NAMES.index(name)
                x, y, z, vis = px[idx]
                print(f"  {name}: x={x:.0f} y={y:.0f} visibility={vis:.2f}")

            front_metrics = compute_body_metrics_from_front(px)
            print(f"  front metrics: {front_metrics}")
            side_cva = compute_posture_from_side(px)
            print(f"  side CVA (posture): {side_cva}")

            overlay = image_bgr.copy()
            for i in range(px.shape[0]):
                x, y = px[i, :2].astype(int)
                vis = px[i, 3]
                color = (0, 255, 0) if vis > 0.5 else (0, 0, 255)
                cv2.circle(overlay, (x, y), 6, color, -1)
            out_path = OUT_DIR / f"{label}_annotated.jpg"
            cv2.imwrite(str(out_path), overlay)
            print(f"  saved overlay -> {out_path}")


if __name__ == "__main__":
    main()
