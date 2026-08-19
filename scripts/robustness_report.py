"""Phase 3.5 robustness matrix: for each SCORED metric, measure how much its
raw value moves under a battery of geometry and image perturbations.

Not a unit test -- human-readable diagnostic output, same role as the other
scripts/validate_*.py scripts. Prints baseline / perturbation / delta /
qualitative stability for every scored metric x every perturbation.

Run with: .venv\\Scripts\\python.exe scripts\\robustness_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from cv_pipeline.alignment import align_roll
from cv_pipeline.image_io import load_image_bgr
from cv_pipeline.landmarks import FaceLandmarkExtractor
from cv_pipeline.metric_registry import REGISTRY, evaluate_metric
from cv_pipeline.reference_points import View, resolve_reference_points
from tests._perturbations import (
    adjust_brightness,
    adjust_contrast,
    crop_and_pad,
    gaussian_blur,
    jpeg_degrade,
    roll_perturb_landmarks,
    scale_landmarks,
    translate_landmarks,
    yaw_perturb_landmarks,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS = {"front": "front.jpg", "profile": "profile.jpg"}


def _values_for_view(landmarks_px: np.ndarray, view: View, image_bgr) -> dict[str, float | None]:
    points = resolve_reference_points(landmarks_px, view=view)
    out = {}
    for d in REGISTRY:
        if not d.include_in_score:
            continue
        result = evaluate_metric(d, points, landmarks_px, view, image_bgr=image_bgr)
        out[d.metric_id] = result.raw_value
    return out


def _stability_label(delta: float | None, scale_hint: float) -> str:
    if delta is None:
        return "N/A (unavailable)"
    ratio = abs(delta) / scale_hint if scale_hint else abs(delta)
    if ratio < 0.05:
        return "STABLE"
    if ratio < 0.20:
        return "MINOR DRIFT"
    return "UNSTABLE"


# rough "what counts as a big change" scale per metric, for the qualitative
# label only (degrees for angles, absolute ratio units for ratios)
SCALE_HINT = {
    "facial_symmetry": 0.02,
    "canthal_tilt": 8.0,
    "gonial_angle": 10.0,
    "nasolabial_angle": 10.0,
    "facial_convexity_angle": 10.0,
    "e_line_upper_lip": 0.03,
    "e_line_lower_lip": 0.03,
    "mentolabial_angle": 10.0,
    "skin_homogeneity": 10.0,
}


def main() -> None:
    with FaceLandmarkExtractor() as extractor:
        for view, filename in PHOTOS.items():
            path = PROJECT_ROOT / "test_photos" / filename
            image_bgr = load_image_bgr(path)
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            detection = extractor.extract(image_rgb)
            raw_landmarks = detection.pixel_coords()
            base_landmarks = align_roll(raw_landmarks).landmarks_px if view == "front" else raw_landmarks
            baseline = _values_for_view(base_landmarks, view, image_bgr)

            print(f"\n{'=' * 100}\n{filename} (view={view})\n{'=' * 100}")
            header = f"{'metric':26s} {'baseline':>10s} {'perturbation':28s} {'value':>10s} {'delta':>9s}  stability"
            print(header)

            perturbations: list[tuple[str, callable]] = []
            center = base_landmarks[:, :2].mean(axis=0)
            perturbations.append(("translate +50px", lambda lm: translate_landmarks(lm, 50, 30)))
            perturbations.append(("scale x1.2", lambda lm: scale_landmarks(lm, 1.2, center)))
            perturbations.append(("scale x0.8", lambda lm: scale_landmarks(lm, 0.8, center)))
            if view == "front":
                for deg in (2, 5, 10):
                    perturbations.append((f"roll +{deg} deg (then re-aligned)", lambda lm, d=deg: align_roll(roll_perturb_landmarks(lm, d, center)).landmarks_px))
            else:
                for deg in (2, 5, 10):
                    perturbations.append((f"roll +{deg} deg (NOT aligned, profile)", lambda lm, d=deg: roll_perturb_landmarks(lm, d, center)))
            for deg in (2, 5, 10):
                perturbations.append((f"yaw ~+{deg} deg (z-based approx)", lambda lm, d=deg: yaw_perturb_landmarks(lm, d, detection.image_width)))

            for label, fn in perturbations:
                perturbed_landmarks = fn(base_landmarks)
                values = _values_for_view(perturbed_landmarks, view, image_bgr)
                for metric_id, base_val in baseline.items():
                    if metric_id == "skin_homogeneity":
                        continue  # pixel-based, landmark perturbation alone doesn't exercise it meaningfully
                    new_val = values.get(metric_id)
                    if base_val is None or new_val is None:
                        continue
                    delta = new_val - base_val
                    stability = _stability_label(delta, SCALE_HINT.get(metric_id, 1.0))
                    print(f"{metric_id:26s} {base_val:10.3f} {label:28s} {new_val:10.3f} {delta:+9.3f}  {stability}")

            # image-space perturbations: full re-detection on modified pixels
            print(f"\n  -- image-space perturbations (full MediaPipe re-detection) --")
            image_perturbations = [
                ("brightness -40", lambda img: adjust_brightness(img, -40)),
                ("brightness +40", lambda img: adjust_brightness(img, 40)),
                ("contrast x0.7", lambda img: adjust_contrast(img, 0.7)),
                ("contrast x1.3", lambda img: adjust_contrast(img, 1.3)),
                ("gaussian blur k=7", lambda img: gaussian_blur(img, 7)),
                ("jpeg quality=30", lambda img: jpeg_degrade(img, 30)),
                ("crop 3% + pad", lambda img: crop_and_pad(img, 0.03)),
            ]
            for label, fn in image_perturbations:
                perturbed_img = fn(image_bgr)
                perturbed_rgb = cv2.cvtColor(perturbed_img, cv2.COLOR_BGR2RGB)
                det2 = extractor.extract(perturbed_rgb)
                if det2 is None:
                    print(f"  {label:28s} -> NO FACE DETECTED (hard failure)")
                    continue
                lm2 = det2.pixel_coords()
                lm2_final = align_roll(lm2).landmarks_px if view == "front" else lm2
                values = _values_for_view(lm2_final, view, perturbed_img)
                for metric_id, base_val in baseline.items():
                    new_val = values.get(metric_id)
                    if base_val is None or new_val is None:
                        continue
                    delta = new_val - base_val
                    stability = _stability_label(delta, SCALE_HINT.get(metric_id, 1.0))
                    print(f"{metric_id:26s} {base_val:10.3f} {label:28s} {new_val:10.3f} {delta:+9.3f}  {stability}")


if __name__ == "__main__":
    main()
