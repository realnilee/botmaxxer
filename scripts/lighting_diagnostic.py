"""Phase 3.75 Part 2: point-level lighting-robustness diagnostic.

Answers "WHICH specific reference point moves" (not just "the angle moved"),
across a wider perturbation battery than Phase 3.5's brightness+-40 check:
brightness, contrast, gamma, blur, sharpen, noise, jpeg, saturation,
shadow/highlight. For each, re-runs full MediaPipe detection on the
perturbed image and reports per-point pixel drift for every named
FaceReferencePoints field, plus the resulting scored-metric raw values.

Not a unit test -- human-readable diagnostic, same role as the other
scripts/validate_*.py / robustness_report.py scripts.

Run with: .venv\\Scripts\\python.exe scripts\\lighting_diagnostic.py
"""
from __future__ import annotations

import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from cv_pipeline.geometry import angle_at_vertex
from cv_pipeline.image_io import load_image_bgr
from cv_pipeline.landmarks import FaceLandmarkExtractor
from cv_pipeline.reference_points import resolve_reference_points
from tests._perturbations import (
    adjust_brightness,
    adjust_contrast,
    adjust_gamma,
    adjust_saturation,
    add_gaussian_noise,
    blow_highlights,
    crush_shadows,
    gaussian_blur,
    jpeg_degrade,
    sharpen,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POINT_FIELDS = [
    "nose_tip", "subnasale", "lip_top", "lip_bottom", "mouth_left", "mouth_right",
    "gonion_left", "gonion_right", "ramus_ref_left", "ramus_ref_right",
    "chin_menton", "chin_pogonion", "glabella", "nasion", "labiomental_sulcus",
    "eye_left_inner", "eye_left_outer", "eye_right_inner", "eye_right_outer",
]

PERTURBATIONS: list[tuple[str, callable]] = [
    ("brightness -40", lambda img: adjust_brightness(img, -40)),
    ("brightness +40", lambda img: adjust_brightness(img, 40)),
    ("contrast x0.7", lambda img: adjust_contrast(img, 0.7)),
    ("contrast x1.3", lambda img: adjust_contrast(img, 1.3)),
    ("gamma 0.6 (brighten midtones)", lambda img: adjust_gamma(img, 0.6)),
    ("gamma 1.6 (darken midtones)", lambda img: adjust_gamma(img, 1.6)),
    ("gaussian blur k=5", lambda img: gaussian_blur(img, 5)),
    ("sharpen amount=1.0", lambda img: sharpen(img, 1.0)),
    ("gaussian noise sigma=10", lambda img: add_gaussian_noise(img, 10.0)),
    ("gaussian noise sigma=25", lambda img: add_gaussian_noise(img, 25.0)),
    ("jpeg quality=50", lambda img: jpeg_degrade(img, 50)),
    ("jpeg quality=30", lambda img: jpeg_degrade(img, 30)),
    ("saturation x0.3 (desaturated)", lambda img: adjust_saturation(img, 0.3)),
    ("saturation x1.8 (oversaturated)", lambda img: adjust_saturation(img, 1.8)),
    ("crush shadows", lambda img: crush_shadows(img, 30.0)),
    ("blow highlights", lambda img: blow_highlights(img, 30.0)),
]


def main() -> None:
    image_bgr = load_image_bgr(PROJECT_ROOT / "test_photos" / "profile.jpg")
    with FaceLandmarkExtractor() as extractor:
        base_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        base_detection = extractor.extract(base_rgb)
        base_landmarks = base_detection.pixel_coords()
        base_points = resolve_reference_points(base_landmarks, view="profile")

        base_values = {name: getattr(base_points, name) for name in POINT_FIELDS}
        base_nasolabial = angle_at_vertex(base_points.nose_tip, base_points.subnasale, base_points.lip_top)
        base_gonial = (
            angle_at_vertex(base_points.ramus_ref_left, base_points.gonion_left, base_points.chin_menton)
            + angle_at_vertex(base_points.ramus_ref_right, base_points.gonion_right, base_points.chin_menton)
        ) / 2

        print(f"BASELINE: nasolabial={base_nasolabial:.1f} deg, gonial={base_gonial:.1f} deg\n")
        print(f"{'perturbation':32s} " + " ".join(f"{n[:10]:>10s}" for n in POINT_FIELDS) + f" {'nasolab':>9s} {'gonial':>8s}")

        drift_totals = {name: 0.0 for name in POINT_FIELDS}
        n_runs = 0

        for label, fn in PERTURBATIONS:
            perturbed = fn(image_bgr)
            perturbed_rgb = cv2.cvtColor(perturbed, cv2.COLOR_BGR2RGB)
            detection = extractor.extract(perturbed_rgb)
            if detection is None:
                print(f"{label:32s} NO FACE DETECTED")
                continue
            landmarks = detection.pixel_coords()
            points = resolve_reference_points(landmarks, view="profile")

            drifts = []
            for name in POINT_FIELDS:
                base_pt = base_values[name]
                new_pt = getattr(points, name)
                if base_pt is None or new_pt is None:
                    drifts.append(float("nan"))
                    continue
                d = float(np.linalg.norm(np.asarray(new_pt) - np.asarray(base_pt)))
                drifts.append(d)
                if not np.isnan(d):
                    drift_totals[name] += d

            nasolabial = angle_at_vertex(points.nose_tip, points.subnasale, points.lip_top)
            gonial = (
                angle_at_vertex(points.ramus_ref_left, points.gonion_left, points.chin_menton)
                + angle_at_vertex(points.ramus_ref_right, points.gonion_right, points.chin_menton)
            ) / 2
            n_runs += 1

            row = " ".join(f"{d:10.1f}" if not np.isnan(d) else f"{'n/a':>10s}" for d in drifts)
            print(f"{label:32s} {row} {nasolabial:9.1f} {gonial:8.1f}")

        print(f"\n{'=' * 60}\nAverage per-point pixel drift across {n_runs} perturbations (descending):\n{'=' * 60}")
        for name, total in sorted(drift_totals.items(), key=lambda kv: -kv[1]):
            print(f"  {name:22s} {total / max(n_runs, 1):8.2f} px avg drift")


if __name__ == "__main__":
    main()
