"""Phase 6A: render the 9 newly-migrated informational-metric annotations
directly onto the real front/profile test photos so they can be visually
inspected (points must land on the face, no outliers, no flipped geometry).
Ad-hoc validation script, not part of the test suite.

Run with: .venv\\Scripts\\python.exe scripts\\phase6a_visual_validation.py
Output: output\\phase6a_front_annotated.png, output\\phase6a_profile_annotated.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_pipeline.annotation import build_annotations
from cv_pipeline.landmarks import FaceLandmarkExtractor
from cv_pipeline.pipeline import analyze_face_photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = PROJECT_ROOT / "test_photos"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

MIGRATED = {
    "facial_thirds", "midface_ratio", "fwhr", "eye_spacing_ratio",
    "jaw_to_face_width_ratio", "lip_ratio", "philtrum_ratio",
    "chin_height_ratio", "lower_face_ratio",
}

_COLORS = [
    (0, 0, 255), (0, 140, 255), (0, 255, 255), (0, 255, 0),
    (255, 128, 0), (255, 0, 0), (255, 0, 255), (128, 0, 255), (180, 180, 0),
]


def _render(view: str, filename: str, out_name: str) -> None:
    image_bgr = cv2.imread(str(PHOTOS_DIR / filename))
    with FaceLandmarkExtractor() as extractor:
        result = analyze_face_photo(image_bgr, view, extractor)
    assert result.status == "ok", result.rejection

    annotations = build_annotations(result.analysis.metrics, result.analysis.reference_points)
    migrated_annotations = [a for a in annotations if a.metric_id in MIGRATED]
    print(f"{filename}: {len(migrated_annotations)} migrated annotations -> {sorted(a.metric_id for a in migrated_annotations)}")

    canvas = image_bgr.copy()
    for i, annotation in enumerate(migrated_annotations):
        color = _COLORS[i % len(_COLORS)]
        points_by_name = {p.name: (int(round(p.x)), int(round(p.y))) for p in annotation.points}
        for a_name, b_name in annotation.lines:
            if a_name in points_by_name and b_name in points_by_name:
                cv2.line(canvas, points_by_name[a_name], points_by_name[b_name], color, 3, cv2.LINE_AA)
        for name, (x, y) in points_by_name.items():
            cv2.circle(canvas, (x, y), 6, color, -1, cv2.LINE_AA)
        # label near the first point
        if points_by_name:
            label_pos = next(iter(points_by_name.values()))
            cv2.putText(canvas, annotation.metric_id, (label_pos[0] + 10, label_pos[1] - 10 - 18 * i % 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    out_path = OUTPUT_DIR / out_name
    cv2.imwrite(str(out_path), canvas)
    print(f"wrote {out_path}")

    # also write ONE image per metric for crisp isolated inspection
    for annotation in migrated_annotations:
        solo = image_bgr.copy()
        points_by_name = {p.name: (int(round(p.x)), int(round(p.y))) for p in annotation.points}
        for a_name, b_name in annotation.lines:
            if a_name in points_by_name and b_name in points_by_name:
                cv2.line(solo, points_by_name[a_name], points_by_name[b_name], (0, 0, 255), 3, cv2.LINE_AA)
        for name, (x, y) in points_by_name.items():
            cv2.circle(solo, (x, y), 7, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(solo, name, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        solo_path = OUTPUT_DIR / f"phase6a_{view}_{annotation.metric_id}.png"
        cv2.imwrite(str(solo_path), solo)


def main() -> None:
    _render("front", "front.jpg", "phase6a_front_annotated.png")
    _render("profile", "profile.jpg", "phase6a_profile_annotated.png")


if __name__ == "__main__":
    main()
