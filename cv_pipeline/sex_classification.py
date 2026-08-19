"""Sex classification heuristic (Phase 27).

Why this exists: scoring becoming sex-aware (config.psl_tiers_for_sex, and
any future sex-conditioned ReferenceRange) needs an actual `sex` value from
SOMEWHERE. cv_pipeline.analyze.analyze_face already accepted an optional
`sex` kwarg since an earlier phase, but that was always a caller-supplied
value (e.g. a future user self-report), never something this codebase
measured -- see that function's docstring. This module is the first actual
DETECTOR.

HONESTY NOTE, read before trusting or changing this module's output:
This is a LIGHTWEIGHT GEOMETRIC HEURISTIC (front-view landmark ratios), not
a trained/validated classifier -- same category as facial_hair.py's
edge-density heuristic, and the same caveat applies even more strongly
here: sex dimorphism from 2D landmark geometry alone is a genuinely
contested measurement (the cues used below -- jaw/cheekbone width ratio,
face width-to-height ratio -- each have mixed/weak support in the
craniofacial literature for predicting SELF-REPORTED sex specifically, as
opposed to correlating with it on average across a population). There is
NO labeled dataset in this project to validate true/false positive rates
against (unlike even facial_hair.py's "one real bearded photo" baseline).
Confidence is therefore capped LOW by default and should be treated as the
expected case, not a fallback -- MEDIUM only fires when multiple
independent signals agree strongly, and HIGH is never returned by this
version at all (would overclaim a validated capability that does not
exist). Revisit with a real labeled photo set before trusting this for
anything beyond picking tier VOCABULARY (never used to change a numeric
score/threshold -- see config.psl_tiers_for_sex).
"""
from __future__ import annotations

from dataclasses import dataclass

from cv_pipeline.geometry import distance
from cv_pipeline.metric_types import Confidence, Sex
from cv_pipeline.reference_points import FaceReferencePoints


@dataclass(frozen=True)
class SexClassificationResult:
    sex: Sex
    confidence: Confidence
    jaw_cheekbone_ratio: float  # jaw width / cheekbone width -- higher tends male in the dimorphism literature (contested, see module docstring)
    face_width_height_ratio: float  # cheekbone width / (chin_menton to brow) height -- higher tends male (same caveat)
    composite_score: float  # 0..1, >0.5 leans male, <0.5 leans female -- NOT a probability, just this heuristic's own internal scale


def classify_sex(points: FaceReferencePoints) -> SexClassificationResult:
    """FRONT VIEW ONLY. Raises ValueError if called on non-front points (the
    two geometric cues both need cheekbone_left/right + jaw_left/right +
    brow_left/right, which are only resolved meaningfully on a front-ish
    photo -- see reference_points.py)."""
    if points.view != "front":
        raise ValueError(f"classify_sex: requires view='front', got {points.view!r}")

    jaw_width = distance(points.jaw_left, points.jaw_right)
    cheekbone_width = distance(points.cheekbone_left, points.cheekbone_right)
    if cheekbone_width == 0:
        raise ValueError("classify_sex: degenerate cheekbone width")
    jaw_cheekbone_ratio = jaw_width / cheekbone_width

    brow_top = points.brow_left if points.brow_left[1] <= points.brow_right[1] else points.brow_right
    face_height = abs(points.chin_menton[1] - brow_top[1])
    if face_height == 0:
        raise ValueError("classify_sex: degenerate face height")
    face_width_height_ratio = cheekbone_width / face_height

    # Both signals normalized around the MEDIAN measured value of this
    # project's own n=16 front calibration dataset (Phase 25/26), same
    # honesty pattern as REF_GOLDEN_RATIO_FACE -- NOT a claimed population
    # sex-differentiation threshold (no such validated threshold exists, see
    # module docstring). This centering makes the heuristic "balanced
    # against this specific dataset's distribution," which is a completely
    # DIFFERENT claim from "accurately predicts sex" -- the true/false
    # positive rate against actual self-reported sex is UNKNOWN, because
    # this dataset's real sexes were never labeled. Scale = ~1 std-dev of
    # that same distribution (jaw/cheek std=0.035, cheek/height std=0.057).
    jaw_signal = _sigmoid((jaw_cheekbone_ratio - 0.677) / 0.035)
    width_signal = _sigmoid((face_width_height_ratio - 1.003) / 0.057)
    composite = (jaw_signal + width_signal) / 2.0

    if composite >= 0.5:
        sex: Sex = "male"
        agreement = jaw_signal >= 0.5 and width_signal >= 0.5
    else:
        sex = "female"
        agreement = jaw_signal < 0.5 and width_signal < 0.5

    # Confidence NEVER reaches HIGH from this heuristic (see module
    # docstring) -- MEDIUM only when both independent signals agree AND the
    # composite is reasonably far from the undecided midpoint; LOW (the
    # expected default) otherwise, including every case near 0.5.
    distance_from_midpoint = abs(composite - 0.5)
    if agreement and distance_from_midpoint >= 0.15:
        confidence = Confidence.MEDIUM
    else:
        confidence = Confidence.LOW

    return SexClassificationResult(
        sex=sex, confidence=confidence, jaw_cheekbone_ratio=jaw_cheekbone_ratio,
        face_width_height_ratio=face_width_height_ratio, composite_score=composite,
    )


def _sigmoid(x: float) -> float:
    import math

    return 1.0 / (1.0 + math.exp(-x))
