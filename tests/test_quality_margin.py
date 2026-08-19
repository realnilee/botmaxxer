import pytest

from cv_pipeline.quality import QualityReport, quality_margin


def _report(**overrides) -> QualityReport:
    base = dict(passed=True, reasons=[], sharpness=40.0, mean_brightness=130.0, pct_overexposed=1.0, pct_underexposed=1.0, width=1000, height=1000)
    base.update(overrides)
    return QualityReport(**base)


def test_quality_margin_failed_report_is_zero():
    assert quality_margin(_report(passed=False, reasons=["too dark"])) == 0.0


def test_quality_margin_comfortable_photo_is_high():
    assert quality_margin(_report()) > 0.9


def test_quality_margin_borderline_sharpness_is_low():
    # just barely above the 15.0 blur threshold
    assert quality_margin(_report(sharpness=15.5)) < 0.1


def test_quality_margin_brightness_at_extreme_is_zero():
    assert quality_margin(_report(mean_brightness=40.0)) == 0.0
    assert quality_margin(_report(mean_brightness=220.0)) == 0.0


def test_quality_margin_is_the_weakest_check():
    """One badly-marginal property should drag the overall margin down even
    if everything else is comfortable."""
    good_except_sharpness = _report(sharpness=15.2)
    assert quality_margin(good_except_sharpness) < 0.05
