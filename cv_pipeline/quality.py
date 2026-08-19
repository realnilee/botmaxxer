"""Photo quality gate: blur, exposure, resolution checks.

Runs BEFORE any landmark/scoring work so we reject unusable photos early
and cheaply. See docs/01_research_dossier.md section 3 for the rationale
behind each check.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class QualityReport:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    sharpness: float = 0.0
    mean_brightness: float = 0.0
    pct_overexposed: float = 0.0
    pct_underexposed: float = 0.0
    width: int = 0
    height: int = 0


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def laplacian_variance(image: np.ndarray) -> float:
    """Higher = sharper. Classic no-reference blur metric."""
    gray = _to_gray(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _center_crop(gray: np.ndarray, frac: float) -> np.ndarray:
    """Returns the central `frac` fraction (by width and height) of `gray`.
    frac >= 1.0 returns the image unchanged."""
    if frac >= 1.0:
        return gray
    h, w = gray.shape[:2]
    ch, cw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return gray[y0 : y0 + ch, x0 : x0 + cw]


def exposure_stats(image: np.ndarray, *, center_frac: float = 1.0) -> tuple[float, float, float]:
    """Returns (mean_brightness, pct_overexposed, pct_underexposed), 0-255 / 0-100 scales.

    center_frac restricts the measurement to the central `center_frac` fraction
    of the frame (by width and height); default 1.0 measures the whole frame,
    which is what direct callers of this function get unless they opt in.
    check_photo_quality passes a narrower fraction -- see its docstring for why.
    """
    gray = _to_gray(image)
    region = _center_crop(gray, center_frac)
    total = region.size
    mean_brightness = float(region.mean())
    pct_over = float(np.count_nonzero(region >= 250)) / total * 100.0
    pct_under = float(np.count_nonzero(region <= 5)) / total * 100.0
    return mean_brightness, pct_over, pct_under


def check_photo_quality(
    image: np.ndarray,
    *,
    min_width: int = 480,
    min_height: int = 480,
    blur_threshold: float = 15.0,
    min_brightness: float = 40.0,
    max_brightness: float = 220.0,
    max_overexposed_pct: float = 15.0,
    max_underexposed_pct: float = 15.0,
    exposure_center_frac: float = 0.5,
) -> QualityReport:
    """Cheap, classical-CV checks to reject unusable photos before scoring.

    blur_threshold=15.0 is calibrated against 6 real phone photos (in-focus,
    ~1900x2500px selfies), which measured sharpness 33-68, vs. 8.7 for the
    same photo with only a mild 3x3 Gaussian blur applied -- NOT against the
    synthetic checkerboard fixture used in earlier unit tests, whose absurd
    hard-edge contrast produced Laplacian variance in the tens of thousands
    and was useless as a real-world calibration reference. Still only 6
    photos from one camera/lighting setup -- revisit with a broader photo
    set in beta (docs/03_test_plan.md section 1). Laplacian variance is also
    resolution-dependent in general; this threshold has not been validated
    against very different resolutions/cameras.

    exposure_center_frac=0.5 (Phase 25): brightness/over/under-exposure are
    measured over the central 50% of the frame (by width and height), not
    the whole image. Portrait photos very commonly use a plain bright/white
    or dark studio background that fills a large share of the frame outside
    the subject; whole-frame measurement let that background dominate the
    statistic even when the face itself was perfectly exposed. Confirmed
    against real calibration photos (Phase 25): 7/16 real front-view photos
    from varied sources were being rejected this way, and visual inspection
    of the most extreme cases (up to 42.7% "overexposed") showed sharp,
    well-lit, correctly-exposed faces in every case -- the flagged pixels
    were background, not face. 0.5 was chosen (over the also-tested 0.6)
    because it was the narrowest fraction that cleared every confirmed-good
    photo in the dataset; sharpness (laplacian_variance) is NOT changed --
    no evidence of an analogous whole-frame problem there.
    """
    height, width = image.shape[:2]
    reasons: list[str] = []

    if width < min_width or height < min_height:
        reasons.append(
            f"resolution too low: {width}x{height}, need >= {min_width}x{min_height}"
        )

    sharpness = laplacian_variance(image)
    if sharpness < blur_threshold:
        reasons.append(f"image too blurry: sharpness={sharpness:.1f} < {blur_threshold}")

    mean_brightness, pct_over, pct_under = exposure_stats(image, center_frac=exposure_center_frac)
    if mean_brightness < min_brightness:
        reasons.append(f"image too dark: mean_brightness={mean_brightness:.1f} < {min_brightness}")
    elif mean_brightness > max_brightness:
        reasons.append(f"image too bright: mean_brightness={mean_brightness:.1f} > {max_brightness}")

    if pct_over > max_overexposed_pct:
        reasons.append(f"too many overexposed pixels: {pct_over:.1f}% > {max_overexposed_pct}%")
    if pct_under > max_underexposed_pct:
        reasons.append(f"too many underexposed pixels: {pct_under:.1f}% > {max_underexposed_pct}%")

    return QualityReport(
        passed=not reasons,
        reasons=reasons,
        sharpness=sharpness,
        mean_brightness=mean_brightness,
        pct_overexposed=pct_over,
        pct_underexposed=pct_under,
        width=width,
        height=height,
    )


def quality_margin(
    report: QualityReport,
    *,
    blur_threshold: float = 15.0,
    min_brightness: float = 40.0,
    max_brightness: float = 220.0,
    max_overexposed_pct: float = 15.0,
    max_underexposed_pct: float = 15.0,
) -> float:
    """0.0 = right at the reject threshold on at least one check, 1.0 =
    comfortably clear of every threshold. Feeds the metric-registry
    confidence model (Phase 3.5 addition) so a photo that BARELY passed the
    quality gate doesn't get the same measurement confidence as a crisp,
    well-lit one -- gate pass/fail is binary, but landmark reliability is
    not, and confidence should track the latter.

    Each check's margin is (how far past the threshold / threshold), clipped
    to [0,1]; the overall margin is the WEAKEST check (min), since one
    badly-marginal property (e.g. borderline blur) can degrade landmarks
    even if everything else about the photo is fine.
    """
    if not report.passed:
        return 0.0

    sharpness_margin = min(1.0, max(0.0, (report.sharpness - blur_threshold) / blur_threshold)) if blur_threshold else 1.0

    if report.mean_brightness <= min_brightness or report.mean_brightness >= max_brightness:
        brightness_margin = 0.0
    else:
        mid = (min_brightness + max_brightness) / 2.0
        half_range = (max_brightness - min_brightness) / 2.0
        brightness_margin = max(0.0, 1.0 - abs(report.mean_brightness - mid) / half_range) if half_range else 1.0

    over_margin = min(1.0, max(0.0, (max_overexposed_pct - report.pct_overexposed) / max_overexposed_pct)) if max_overexposed_pct else 1.0
    under_margin = min(1.0, max(0.0, (max_underexposed_pct - report.pct_underexposed) / max_underexposed_pct)) if max_underexposed_pct else 1.0

    return min(sharpness_margin, brightness_margin, over_margin, under_margin)
