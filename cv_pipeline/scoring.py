"""Composite "looksmax" scoring: turns evidence-graded metrics into 0-100
sub-scores and combines them into a single headline number.

LEGACY MODULE -- SUPERSEDED for anything in cv_pipeline.metric_registry.REGISTRY.
This is the pre-Phase-2 flat scoring layer, kept working ONLY because
scripts/generate_sample_report.py (the old demo PDF script) still imports
from it -- it is NOT wired into cv_pipeline.pipeline.analyze_face_photo and
must not be treated as authoritative for any metric that also exists in the
registry. Concretely: this module's `score_facial_convexity` uses the OLD
menton/brow-arch points and a band centered on a single test photo's own
output, and labels the result "moderate" evidence -- metric_registry.py's
`score_facial_convexity` uses the corrected glabella/pogonion points, a
literature-informed band, and (as of Phase 3.5) demotes the metric to
informational/"weak" after a citation check found no valid attractiveness
study for it. If you are working on the NEW pipeline (cv_pipeline.pipeline,
cv_pipeline.metric_registry), ignore this file entirely. If you are asked to
change scoring behavior, change metric_registry.py, not this file, unless
the explicit task is "fix the old demo script."

HONESTY NOTE (applies to this legacy module only) -- read before changing
thresholds or trusting the output:
The sub-score bands below are PROVISIONAL. Where the dossier cites a
literature reference range (gonial angle ~130 deg, nasolabial ~90-120 deg),
the band center/width comes from that citation. Where no such range exists
(skin homogeneity absolute scale, symmetry absolute scale), the band is an
undocumented judgment call, NOT a population percentile -- we have no
labeled dataset to calibrate against (see docs/02_implementation_plan.md
open questions). This module produces OUR composite index, not THE
scientifically correct attractiveness score. It must always be presented to
users framed that way -- see report/pdf_report.py's verdict copy.

Folklore-tier metrics (golden ratio, hairstyle-face-shape matching,
shoulder-to-hip "Adonis" ratio) are deliberately EXCLUDED from the
composite -- shown separately in the report, never contribute to the number.
"""
from __future__ import annotations

from dataclasses import dataclass

EVIDENCE_WEIGHTS = {"strong": 1.0, "moderate": 0.7, "weak": 0.3, "folklore": 0.15}


def _linear_score(value: float, worst: float, best: float) -> float:
    """Maps value linearly onto [0,100], clipped, where `best` -> 100 and
    `worst` -> 0 (worst can be > or < best)."""
    if best == worst:
        raise ValueError("_linear_score: best == worst")
    t = (value - worst) / (best - worst)
    return float(max(0.0, min(100.0, t * 100.0)))


def _band_score(value: float, low: float, high: float, falloff: float) -> float:
    """100 anywhere inside [low, high]; falls off linearly outside the band,
    reaching 0 at `falloff` degrees/units beyond the nearer edge."""
    if low <= value <= high:
        return 100.0
    distance = (low - value) if value < low else (value - high)
    return float(max(0.0, 100.0 * (1 - distance / falloff)))


@dataclass
class SubScore:
    key: str
    label: str
    score_0_100: float
    evidence: str  # 'strong' | 'moderate' | 'weak' (folklore never enters this)


def score_skin_homogeneity(value: float) -> float:
    """Lower std (more uniform) = better. Provisional band: <=15 -> 100 (very
    uniform), >=60 -> 0. Real test photos of one person under different
    lighting measured 36.5-43.4 -- i.e. THIS scale is highly lighting
    sensitive; treat the resulting score as noisy, not precise."""
    return _linear_score(value, worst=60.0, best=15.0)


def score_symmetry(value: float) -> float:
    """Lower asymmetry score = better. Provisional band: 0 -> 100, 0.15 -> 0."""
    return _linear_score(value, worst=0.15, best=0.0)


def score_canthal_tilt(value_degrees: float) -> float:
    """Positive (upward) tilt has some literature support as preferred,
    strongest for female faces (dossier sec.1) -- scored the same way
    regardless of declared sex here since we don't collect that in the MVP;
    treat the score as less certain for male faces. Target ~8 deg, falls off
    over +/-25 deg."""
    return _band_score(value_degrees, low=4.0, high=12.0, falloff=25.0)


def score_gonial_angle(value_degrees: float, ideal: float = 130.0) -> float:
    """Literature center ~130 deg (dossier sec.1, male-oriented citation --
    female-cited range 122-135 is close enough that a shared target is a
    reasonable simplification for a first version). Falls off over 25 deg."""
    return _band_score(value_degrees, low=ideal - 5, high=ideal + 5, falloff=25.0)


def score_nasolabial_angle(value_degrees: float) -> float:
    """Literature-cited normal range ~90-120 deg (dossier addendum). Falls
    off over 20 deg beyond the band."""
    return _band_score(value_degrees, low=90.0, high=120.0, falloff=20.0)


def score_tilt_symmetry(value_degrees: float, falloff: float = 15.0) -> float:
    """Generic 'closer to 0 is better' scorer for shoulder/pelvic tilt."""
    return _band_score(value_degrees, low=-1.0, high=1.0, falloff=falloff)


def score_craniovertebral_angle(value_degrees: float) -> float:
    """Literature flags <50 deg as a common forward-head-posture threshold
    (dossier sec.2) -> scored as 0; plateaus at 100 from ~75 deg (upright)."""
    return _linear_score(value_degrees, worst=45.0, best=75.0)


def score_golden_ratio_face(value: float) -> float:
    # NOTE: measured from face-oval top (~forehead, MediaPipe doesn't reach
    # true hairline through hair) to chin, not true hairline-to-chin -- band
    # is centered on what THIS measurement method actually produces on a
    # real photo (1.20), not the textbook 1.618 hairline-based figure, so
    # the score isn't systematically pessimistic for everyone.
    return _band_score(value, low=1.05, high=1.35, falloff=0.4)


def score_facial_thirds(value: float) -> float:
    return _band_score(value, low=0.85, high=1.15, falloff=0.5)


def score_midface_ratio(value: float) -> float:
    # centered on a real-photo sanity value (2.08), not a made-up 1.0 --
    # bizygomatic width is anatomically larger than brow-to-subnasale height
    return _band_score(value, low=1.8, high=2.3, falloff=0.5)


def score_fwhr(value: float) -> float:
    return _band_score(value, low=1.7, high=2.2, falloff=0.6)


def score_eye_spacing(value: float) -> float:
    return _band_score(value, low=0.85, high=1.15, falloff=0.5)


def score_nose_mouth_ratio(value: float) -> float:
    return _band_score(value, low=1.4, high=1.7, falloff=0.5)


def score_jaw_to_face_width(value: float) -> float:
    return _band_score(value, low=0.72, high=0.88, falloff=0.3)


def score_lip_ratio(value: float) -> float:
    return _band_score(value, low=1.4, high=1.8, falloff=0.6)


def score_facial_convexity(value_degrees: float) -> float:
    # centered on a real-photo sanity value (132.7 deg), not the textbook
    # nasion/hairline-referenced figure -- see metrics_face.facial_convexity_angle
    return _band_score(value_degrees, low=115.0, high=150.0, falloff=25.0)


def score_philtrum_ratio(value: float) -> float:
    return _band_score(value, low=0.03, high=0.09, falloff=0.05)


def score_chin_height_ratio(value: float) -> float:
    return _band_score(value, low=0.35, high=0.55, falloff=0.15)


def score_lower_face_ratio(value: float) -> float:
    return _band_score(value, low=0.75, high=0.95, falloff=0.15)


def score_arm_symmetry(value: float) -> float:
    return _linear_score(value, worst=0.15, best=0.0)


def score_forearm_to_upperarm(value: float) -> float:
    return _band_score(value, low=0.9, high=1.1, falloff=0.3)


def score_standing_lean_angle(value_degrees: float) -> float:
    return _band_score(value_degrees, low=-5.0, high=5.0, falloff=15.0)


def score_knee_plumb_offset(value: float) -> float:
    return _band_score(value, low=-0.05, high=0.05, falloff=0.15)


def score_shoulder_to_hip(value: float) -> float:
    # centered on a real-photo sanity value (~1.79), not the textbook 1.618 --
    # this measures bideltoid/hip WIDTH, not the circumference-based ratio
    # the 1.618 figure is usually quoted for (see metrics_body.py docstring)
    return _band_score(value, low=1.5, high=2.0, falloff=0.5)


@dataclass
class CompositeScore:
    overall_0_100: float | None
    sub_scores: list[SubScore]
    missing: list[str]  # metric keys that couldn't be scored (None/unavailable)


def compute_composite_score(sub_scores: list[SubScore], missing: list[str] | None = None) -> CompositeScore:
    if not sub_scores:
        return CompositeScore(overall_0_100=None, sub_scores=[], missing=missing or [])
    total_weight = sum(EVIDENCE_WEIGHTS[s.evidence] for s in sub_scores)
    weighted_sum = sum(EVIDENCE_WEIGHTS[s.evidence] * s.score_0_100 for s in sub_scores)
    overall = weighted_sum / total_weight if total_weight else None
    return CompositeScore(overall_0_100=overall, sub_scores=sub_scores, missing=missing or [])


def verdict_text_ru(overall_0_100: float) -> str:
    if overall_0_100 >= 75:
        return (
            "По измеренным параметрам показатели сильные сразу по нескольким направлениям. "
            "Это не значит, что улучшать нечего — просто база хорошая."
        )
    if overall_0_100 >= 55:
        return (
            "По измеренным параметрам показатели в целом хорошие, есть конкретные точки роста — "
            "смотри разбор по каждому пункту ниже."
        )
    if overall_0_100 >= 35:
        return (
            "Показатели средние по нескольким метрикам. Ниже — конкретные и достижимые направления работы, "
            "без нужды в чём-то радикальном."
        )
    return (
        "По большинству измеренных геометрических параметров есть, что подтянуть. Важно: это узкий набор "
        "измерений по фото, а не оценка тебя как человека — воспринимай как чек-лист, а не приговор."
    )
