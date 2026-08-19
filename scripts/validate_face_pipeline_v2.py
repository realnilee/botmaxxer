"""Phase 2 manual validation script: run the NEW registry-based pipeline
(cv_pipeline.pipeline.analyze_face_photo) against the real test photos and
print every metric's raw value / score / status / confidence, plus the
dependency report and a before/after comparison against the pre-Phase-2
values recorded in code comments and the Phase 1 audit.

Not a unit test -- this is for human eyeballing, same role as the existing
scripts/validate_face_pipeline.py (which still validates the OLD pipeline
and is left untouched).

Run with: .venv\\Scripts\\python.exe scripts\\validate_face_pipeline_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_pipeline.image_io import load_image_bgr
from cv_pipeline.landmarks import FaceLandmarkExtractor
from cv_pipeline.metric_registry import REGISTRY, dependency_report
from cv_pipeline.pipeline import analyze_face_photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS = {"front": "front.jpg", "profile": "profile.jpg", "three_quarter": "three_quarter.jpg"}

# Known-good values from the pre-Phase-2 code's own real-photo sanity checks
# (docstrings in metrics_face.py / popular_ratios.py) and from the manual
# empirical verification done during this Phase 2 session -- used here only
# as a human-readable comparison, not an assertion.
PRIOR_KNOWN_VALUES = {
    "nasolabial_angle": ("103.9° (metrics_face.py docstring, real profile photo)", "profile"),
    "facial_convexity_angle": ("132.7° OLD method / ~153-156° after Phase 2 point fix (chat verification)", "profile"),
    "gonial_angle": ("not previously verified against a citation on this photo", "profile"),
}


def main() -> None:
    with FaceLandmarkExtractor() as extractor:
        for view, filename in PHOTOS.items():
            print(f"\n{'=' * 70}\n{filename}  (expected view: {view})\n{'=' * 70}")
            path = PROJECT_ROOT / "test_photos" / filename
            if not path.exists():
                print("  MISSING FILE")
                continue
            image_bgr = load_image_bgr(path)
            result = analyze_face_photo(image_bgr, view, extractor)

            if result.status == "rejected":
                print(f"  PHOTO_REJECTED at stage '{result.rejection.stage}':")
                for reason in result.rejection.reasons:
                    print(f"    - {reason}")
                continue

            a = result.analysis
            print(f"  roll={a.roll_degrees:.2f}°  yaw={a.yaw_degrees}  bucket={a.detected_angle_bucket}")
            print(f"  facial_hair_detected={a.has_facial_hair}  soft_flags={a.soft_flags}")
            cov = a.front_measurement_coverage if a.front_measurement_coverage is not None else a.profile_measurement_coverage
            print(f"  measurement_coverage={cov}")
            print(f"  engine_version={a.analysis_engine_version}  scoring_model_version={a.scoring_model_version}")
            print(f"\n  {'metric':28s} {'raw':>10s} {'score':>7s} {'status':16s} {'conf':7s} {'tier':9s} scored notes")
            for m in a.metrics:
                raw = f"{m.raw_value:.3f}" if m.raw_value is not None else "-"
                score = f"{m.score_0_100:.1f}" if m.score_0_100 is not None else "-"
                scored = "Y" if m.include_in_score else "n"
                known = PRIOR_KNOWN_VALUES.get(m.metric_id)
                extra = f"  [prior: {known[0]}]" if known and known[1] == view else ""
                print(f"  {m.metric_id:28s} {raw:>10s} {score:>7s} {m.status.value:16s} {m.confidence.value:7s} {m.evidence_tier:9s} {scored:6s} {m.notes}{extra}")

    print(f"\n{'=' * 70}\nDependency report (which reference points feed how many metrics)\n{'=' * 70}")
    report = dependency_report()
    for point, metric_ids in sorted(report.items(), key=lambda kv: -len(kv[1])):
        print(f"  {point:22s} -> {len(metric_ids)} metric(s): {', '.join(metric_ids)}")

    scored_count = sum(1 for d in REGISTRY if d.include_in_score)
    print(f"\nRegistry: {len(REGISTRY)} metrics total, {scored_count} scored, {len(REGISTRY) - scored_count} informational-only")


if __name__ == "__main__":
    main()
