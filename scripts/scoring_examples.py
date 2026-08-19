"""Phase 4 example outputs -- 4 scenarios requested in the report (sec. L):
1. high-quality strong face (synthetic)
2. average face (synthetic)
3. poor-quality photo (real pipeline rejection path)
4. partial analysis (only one view, synthetic)

Not a test -- human-readable report artifact generator.
Run with: .venv\\Scripts\\python.exe scripts\\scoring_examples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from cv_pipeline.config import ANALYSIS_ENGINE_VERSION, SCORING_MODEL_VERSION
from cv_pipeline.interpretation import build_findings
from cv_pipeline.metric_types import Confidence
from cv_pipeline.pipeline import analyze_face_photo
from cv_pipeline.scoring_engine import compute_potential_score, compute_psl_result
from tests._scoring_fixtures import all_core_at, average_profile, high_profile, only_front_view


def _print_scenario(title: str, metrics) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    psl = compute_psl_result(metrics, analysis_engine_version=ANALYSIS_ENGINE_VERSION, scoring_model_version=SCORING_MODEL_VERSION)
    print(f"PSL score:            {psl.score_0_100}")
    print(f"PSL tier:              {psl.tier_label}  (community-style: {psl.community_tier_label})")
    print(f"PSL confidence:        {psl.confidence}")
    print(f"Facial score status:   {psl.facial_aesthetic_score.status}")
    print(f"Presentation comp.:    {psl.facial_aesthetic_score.presentation_compensation_applied}")
    for cs in psl.facial_aesthetic_score.category_scores:
        print(
            f"  {cs.category:14s} score={cs.score_0_100} confidence={round(cs.confidence, 3) if cs.confidence else cs.confidence} "
            f"coverage={round(cs.coverage, 3)} status={cs.status} weight={round(cs.effective_weight, 3)}"
        )
        print(f"    contributing: {cs.contributing_metric_ids}")
        print(f"    excluded:     {cs.excluded_metric_ids}")

    potential = compute_potential_score(metrics)
    print(f"Potential: current={potential.current_score}  achievable={potential.achievable_score}  modifiable={potential.modifiable_metric_ids}")

    findings = build_findings(metrics)
    print(f"Findings ({len(findings)}):")
    for f in findings:
        print(f"  [{f.type:9s}/{f.severity:6s}] {f.title_key:32s} ({f.confidence_note})")


def main() -> None:
    _print_scenario("Scenario 1: high-quality strong face (synthetic, all HIGH confidence)", high_profile())
    _print_scenario("Scenario 2: average face (synthetic, all HIGH confidence)", average_profile())
    _print_scenario("Scenario 4: partial analysis (only front photo -- profile metrics NOT_APPLICABLE)", only_front_view())

    print(f"\n{'=' * 70}\nScenario 3: poor-quality photo (REAL pipeline rejection path)\n{'=' * 70}")
    dark_image = np.full((640, 640, 3), 5, dtype=np.uint8)
    result = analyze_face_photo(dark_image, "front", extractor=None)
    print(f"pipeline status: {result.status}")
    print(f"rejection stage: {result.rejection.stage}")
    print(f"rejection reasons: {result.rejection.reasons}")
    print("-> no MetricResult list exists to score; PSL is correctly never computed for a rejected photo, not silently defaulted to 0 or 'average'.")


if __name__ == "__main__":
    main()
