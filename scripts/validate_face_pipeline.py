"""Manual validation script: run the Phase 1 face pipeline against real test
photos in test_photos/ and print diagnostics + save annotated overlays.

Not a unit test -- this is for human eyeballing during development, per
docs/03_test_plan.md section 1 ("проверка на тестовом наборе фото").
Run with: .venv\\Scripts\\python.exe scripts\\validate_face_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_pipeline.landmarks import (
    FACE_OVAL_INDICES,
    LEFT_EYE_INDICES,
    LIPS_INDICES,
    RIGHT_EYE_INDICES,
    FaceLandmarkExtractor,
    classify_angle_bucket,
    euler_angles_from_pose_matrix,
)
from cv_pipeline.face_shape import classify_face_shape, compute_face_shape_ratios
from cv_pipeline.facial_hair import facial_hair_likely
from cv_pipeline.metrics_face import (
    canthal_tilt_degrees,
    facial_symmetry_asymmetry_score,
    gonial_angle_estimate,
    skin_homogeneity_score,
)
from cv_pipeline.quality import check_photo_quality

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS = {
    "front": PROJECT_ROOT / "test_photos" / "front.jpg",
    "profile": PROJECT_ROOT / "test_photos" / "profile.jpg",
    "three_quarter": PROJECT_ROOT / "test_photos" / "three_quarter.jpg",
}
OUT_DIR = PROJECT_ROOT / "test_photos" / "annotated"
OUT_DIR.mkdir(exist_ok=True)


def draw_overlay(image_bgr: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()
    for idx in FACE_OVAL_INDICES:
        x, y = landmarks_px[idx, :2].astype(int)
        cv2.circle(out, (x, y), 2, (0, 255, 0), -1)
    for idx in LEFT_EYE_INDICES:
        x, y = landmarks_px[idx, :2].astype(int)
        cv2.circle(out, (x, y), 2, (255, 0, 0), -1)
    for idx in RIGHT_EYE_INDICES:
        x, y = landmarks_px[idx, :2].astype(int)
        cv2.circle(out, (x, y), 2, (0, 0, 255), -1)
    for idx in LIPS_INDICES:
        x, y = landmarks_px[idx, :2].astype(int)
        cv2.circle(out, (x, y), 2, (0, 255, 255), -1)
    return out


def main() -> None:
    with FaceLandmarkExtractor() as extractor:
        for label, path in PHOTOS.items():
            print(f"\n=== {label}: {path.name} ===")
            if not path.exists():
                print("  MISSING FILE")
                continue
            image_bgr = cv2.imread(str(path))
            if image_bgr is None:
                print("  cv2.imread failed")
                continue

            quality = check_photo_quality(image_bgr)
            print(f"  quality: passed={quality.passed} reasons={quality.reasons}")
            print(
                f"  sharpness={quality.sharpness:.1f} brightness={quality.mean_brightness:.1f} "
                f"res={quality.width}x{quality.height}"
            )

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            result = extractor.extract(image_rgb)
            if result is None:
                print("  NO FACE DETECTED")
                continue

            landmarks_px = result.pixel_coords()
            print(f"  landmarks: {landmarks_px.shape[0]} points")

            if result.pose_matrix is not None:
                yaw, pitch, roll = euler_angles_from_pose_matrix(result.pose_matrix)
                bucket = classify_angle_bucket(yaw)
                print(f"  pose: yaw={yaw:.1f} pitch={pitch:.1f} roll={roll:.1f} -> bucket={bucket}")
            else:
                print("  pose: NOT AVAILABLE")

            try:
                symmetry = facial_symmetry_asymmetry_score(landmarks_px)
                print(f"  symmetry_asymmetry (lower=better): {symmetry:.4f}")
            except Exception as e:
                print(f"  symmetry FAILED: {e}")

            for side_name, eye_idx in (("left", LEFT_EYE_INDICES), ("right", RIGHT_EYE_INDICES)):
                try:
                    tilt = canthal_tilt_degrees(landmarks_px, eye_idx)
                    print(f"  canthal_tilt_{side_name}: {tilt:.1f} deg")
                except Exception as e:
                    print(f"  canthal_tilt_{side_name} FAILED: {e}")

            for side in ("left", "right"):
                try:
                    angle = gonial_angle_estimate(landmarks_px, side=side)
                    print(f"  gonial_angle_{side}: {angle:.1f} deg")
                except Exception as e:
                    print(f"  gonial_angle_{side} FAILED: {e}")

            try:
                skin = skin_homogeneity_score(image_bgr, landmarks_px)
                print(f"  skin_homogeneity (lower=more uniform): {skin:.2f}")
            except Exception as e:
                print(f"  skin_homogeneity FAILED: {e}")

            try:
                has_beard, ratio = facial_hair_likely(image_bgr, landmarks_px)
                print(f"  facial_hair_likely: {has_beard} (edge_ratio={ratio:.2f})")
            except Exception as e:
                print(f"  facial_hair FAILED: {e}")

            try:
                shape_ratios = compute_face_shape_ratios(landmarks_px)
                shape = classify_face_shape(shape_ratios)
                print(
                    f"  face_shape: {shape} "
                    f"(len/cheek={shape_ratios.length_to_cheekbone_ratio:.2f}, "
                    f"jaw/forehead={shape_ratios.jaw_to_forehead_ratio:.2f}, "
                    f"cheek/jaw={shape_ratios.cheekbone_to_jaw_ratio:.2f})"
                )
            except Exception as e:
                print(f"  face_shape FAILED: {e}")

            overlay = draw_overlay(image_bgr, landmarks_px)
            out_path = OUT_DIR / f"{label}_annotated.jpg"
            cv2.imwrite(str(out_path), overlay)
            print(f"  saved overlay -> {out_path}")


if __name__ == "__main__":
    main()
