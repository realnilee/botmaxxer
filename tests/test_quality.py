import numpy as np
import cv2
import pytest

from cv_pipeline.quality import check_photo_quality, exposure_stats, laplacian_variance, quality_margin


def _checkerboard(size: int = 640, square: int = 10) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(0, size, square):
        for x in range(0, size, square):
            if ((x // square) + (y // square)) % 2 == 0:
                img[y : y + square, x : x + square] = 255
    return img


def test_laplacian_variance_sharp_greater_than_blurry():
    sharp = _checkerboard()
    blurry = cv2.GaussianBlur(sharp, (25, 25), 10)
    assert laplacian_variance(sharp) > laplacian_variance(blurry)


def test_exposure_stats_mid_gray():
    img = np.full((100, 100, 3), 128, dtype=np.uint8)
    mean_brightness, pct_over, pct_under = exposure_stats(img)
    assert mean_brightness == pytest.approx(128, abs=1)
    assert pct_over == pytest.approx(0.0)
    assert pct_under == pytest.approx(0.0)


def test_exposure_stats_blown_out():
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    mean_brightness, pct_over, pct_under = exposure_stats(img)
    assert pct_over == pytest.approx(100.0)


def test_good_photo_passes():
    # moderate-contrast texture (not pure black/white) so exposure checks pass
    # like a real, reasonably lit photo would
    img = np.full((640, 640, 3), 140, dtype=np.uint8)
    checker = _checkerboard() // 6  # 0/42 instead of 0/255
    img = cv2.add(img, checker)
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 20, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    report = check_photo_quality(img)
    assert report.passed, report.reasons


def test_blurry_photo_rejected():
    img = cv2.GaussianBlur(_checkerboard(), (31, 31), 15)
    report = check_photo_quality(img, blur_threshold=80.0)
    assert not report.passed
    assert any("blurry" in r for r in report.reasons)


def test_low_resolution_rejected():
    img = _checkerboard(size=200)
    report = check_photo_quality(img, min_width=480, min_height=480)
    assert not report.passed
    assert any("resolution" in r for r in report.reasons)


def test_dark_photo_rejected():
    img = np.full((640, 640, 3), 10, dtype=np.uint8)
    report = check_photo_quality(img)
    assert not report.passed
    assert any("too dark" in r for r in report.reasons)


def test_bright_photo_rejected():
    img = np.full((640, 640, 3), 245, dtype=np.uint8)
    report = check_photo_quality(img)
    assert not report.passed
    assert any("too bright" in r or "overexposed" in r for r in report.reasons)


def _bright_bordered_photo(inner_size: int = 320, total_size: int = 640) -> np.ndarray:
    """Simulates a portrait with a blown-out white studio background and a
    moderately-lit, textured face region in the center -- the pattern found
    in real Phase 25 calibration photos that the whole-frame exposure check
    was falsely rejecting."""
    img = np.full((total_size, total_size, 3), 255, dtype=np.uint8)
    inner = np.full((inner_size, inner_size, 3), 140, dtype=np.uint8)
    checker = _checkerboard(size=inner_size, square=10) // 6
    inner = cv2.add(inner, checker)
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 20, inner.shape, dtype=np.uint8)
    inner = cv2.add(inner, noise)
    off = (total_size - inner_size) // 2
    img[off : off + inner_size, off : off + inner_size] = inner
    return img


def test_exposure_stats_center_frac_ignores_background():
    img = _bright_bordered_photo()
    _, pct_over_full, _ = exposure_stats(img)
    _, pct_over_center, _ = exposure_stats(img, center_frac=0.5)
    assert pct_over_full > 50.0
    assert pct_over_center < 5.0


def test_bright_background_portrait_passes_quality_gate():
    """Regression for a Phase 25 finding: real calibration photos with plain
    bright/white studio backgrounds (a common, legitimate photo style) were
    falsely rejected because exposure was measured over the WHOLE frame,
    letting the background dominate the statistic even when the face itself
    was well-exposed (confirmed by visual inspection of the real photos)."""
    img = _bright_bordered_photo()

    whole_frame_report = check_photo_quality(img, exposure_center_frac=1.0)
    assert not whole_frame_report.passed, (
        "sanity check: whole-frame measurement should still be fooled by the bright border"
    )

    report = check_photo_quality(img)
    assert report.passed, report.reasons


def test_quality_margin_positive_for_bright_background_portrait():
    img = _bright_bordered_photo()
    report = check_photo_quality(img)
    assert report.passed
    assert quality_margin(report) > 0.0


def test_center_crop_does_not_mask_genuinely_bad_exposure_in_subject_region():
    """Negative control: the center-crop fix must not blanket-pass every
    photo -- if the SUBJECT region itself (not just the background) is
    blown out, the gate must still reject it."""
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    img[160:480, 160:480] = 255  # center 50% (matches default exposure_center_frac)
    report = check_photo_quality(img)
    assert not report.passed
    assert any("overexposed" in r for r in report.reasons)
