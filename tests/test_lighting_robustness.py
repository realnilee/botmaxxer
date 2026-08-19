"""Phase 3.75 Part 2: lighting/image-quality robustness regression tests.

Captures the diagnostic findings from scripts/lighting_diagnostic.py as
durable pytest assertions: profile-view MediaPipe detection is far more
fragile than front-view under mild perturbations that are NOT caught by the
existing blur/brightness/exposure quality gate, and jaw-contour reference
points drift substantially more than eye-region ones under lighting noise.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from cv_pipeline.geometry import robust_extreme_point
from cv_pipeline.image_io import load_image_bgr
from cv_pipeline.landmarks import FACE_OVAL_INDICES
from cv_pipeline.pipeline import analyze_face_photo
from cv_pipeline.quality import check_photo_quality
from tests._perturbations import adjust_contrast, add_gaussian_noise, adjust_saturation, jpeg_degrade, sharpen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
PHOTOS_DIR = PROJECT_ROOT / "test_photos"

requires_real_assets = pytest.mark.skipif(
    not MODEL_PATH.exists() or not PHOTOS_DIR.exists(),
    reason="requires the downloaded MediaPipe model + real test photos (not committed to every checkout)",
)

# The 5 perturbations found (Phase 3.75) to PASS the existing quality gate
# yet still break MediaPipe detection on the real profile test photo.
GATE_PASSING_DETECTION_BREAKERS = {
    "contrast x0.7": lambda img: adjust_contrast(img, 0.7),
    "jpeg quality=30": lambda img: jpeg_degrade(img, 30),
    "noise sigma=10": lambda img: add_gaussian_noise(img, 10.0),
    "saturation x1.8": lambda img: adjust_saturation(img, 1.8),
    "sharpen amount=1.0": lambda img: sharpen(img, 1.0),
}


@requires_real_assets
class TestProfileDetectionFragility:
    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    @pytest.mark.parametrize("label,fn", list(GATE_PASSING_DETECTION_BREAKERS.items()))
    def test_perturbation_passes_quality_gate_on_profile_photo(self, label, fn):
        """Documents the gap: these perturbations are NOT caught by
        blur/brightness/exposure checks -- confirms the failure (when it
        happens) is a detector-level issue, not something the existing gate
        should be expected to have already prevented."""
        profile = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        perturbed = fn(profile)
        report = check_photo_quality(perturbed)
        assert report.passed, f"{label} was expected to pass the quality gate (that's the point of this finding) but got: {report.reasons}"

    @pytest.mark.parametrize("label,fn", list(GATE_PASSING_DETECTION_BREAKERS.items()))
    def test_front_photo_survives_the_same_perturbations(self, extractor, label, fn):
        """Confirms the fragility is PROFILE-specific, not a general property
        of these perturbations or a bug in the perturbation helpers -- the
        identical transform applied to a front photo of the same subject,
        same session, must still detect successfully."""
        front = load_image_bgr(PHOTOS_DIR / "front.jpg")
        perturbed = fn(front)
        rgb = cv2.cvtColor(perturbed, cv2.COLOR_BGR2RGB)
        detection = extractor.extract(rgb)
        assert detection is not None, f"front photo unexpectedly failed detection under {label}"

    def test_pipeline_rejects_cleanly_when_profile_detection_fails(self, extractor):
        """MediaPipe's CPU inference is deterministic for a fixed model and
        input array, so this specific perturbation (confirmed during Phase
        3.75 diagnosis to break detection on the real profile test photo)
        is expected to reject every run, not flake -- the pipeline must
        never crash and must always return a structured rejection with a
        real reason, never a partial/garbage result."""
        profile = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        perturbed = adjust_saturation(profile, 1.8)
        result = analyze_face_photo(perturbed, "profile", extractor)
        assert result.status == "rejected"
        assert result.rejection.stage in ("quality", "face_detection")
        assert result.rejection.reasons


@requires_real_assets
class TestDependencyLevelDrift:
    @pytest.fixture(scope="class")
    def extractor(self):
        from cv_pipeline.landmarks import FaceLandmarkExtractor

        with FaceLandmarkExtractor() as ex:
            yield ex

    def test_jaw_contour_points_drift_more_than_eye_points_under_brightness(self, extractor):
        """Phase 3.75 point-level diagnostic finding: gonion (jaw contour,
        low-contrast soft edge, beard-affected) drifts far more under
        lighting perturbation than eye-corner points (high-contrast,
        well-defined features). This is presented as evidence that the
        instability is a landmark-DETECTOR reliability issue on specific
        anatomical regions, not a reference-point-selection algorithm bug
        (increasing robust_extreme_point's k was tested and did NOT
        reduce this drift -- see the Phase 3.75 report)."""
        from cv_pipeline.reference_points import resolve_reference_points
        from tests._perturbations import adjust_brightness

        image_bgr = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        base_detection = extractor.extract(rgb)
        base_points = resolve_reference_points(base_detection.pixel_coords(), view="profile")

        perturbed = adjust_brightness(image_bgr, -40)
        perturbed_rgb = cv2.cvtColor(perturbed, cv2.COLOR_BGR2RGB)
        detection = extractor.extract(perturbed_rgb)
        assert detection is not None
        points = resolve_reference_points(detection.pixel_coords(), view="profile")

        gonion_drift = np.linalg.norm(points.gonion_right - base_points.gonion_right)
        eye_drift = np.linalg.norm(points.eye_right_inner - base_points.eye_right_inner)
        assert gonion_drift > eye_drift * 2, (
            f"expected jaw-contour drift ({gonion_drift:.1f}px) to substantially exceed "
            f"eye-region drift ({eye_drift:.1f}px) -- if this now fails, the known instability "
            f"pattern may have changed and gonial_angle's risk assessment should be revisited"
        )

    def test_increasing_robust_extreme_point_k_does_not_reduce_gonion_drift(self, extractor):
        """Confirms this IS a model-level landmark repositioning issue, not
        a 'which single candidate wins the argmax' discontinuity (which
        would be fixable by averaging more candidates) -- root-cause
        evidence for why no further reference_points.py change was made."""
        from tests._perturbations import adjust_brightness

        image_bgr = load_image_bgr(PHOTOS_DIR / "profile.jpg")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        base_detection = extractor.extract(rgb)
        base_lm = base_detection.pixel_coords()

        perturbed = adjust_brightness(image_bgr, -40)
        perturbed_rgb = cv2.cvtColor(perturbed, cv2.COLOR_BGR2RGB)
        pert_detection = extractor.extract(perturbed_rgb)
        assert pert_detection is not None
        pert_lm = pert_detection.pixel_coords()

        def gonion_at_k(landmarks_px: np.ndarray, k: int) -> np.ndarray:
            oval = landmarks_px[FACE_OVAL_INDICES, :2]
            midline_x = float(oval[:, 0].mean())
            chin = oval[int(np.argmax(oval[:, 1]))]
            lower_half = oval[:, 1] > (oval[:, 1].min() + (chin[1] - oval[:, 1].min()) * 0.5)
            right_mask = oval[:, 0] > midline_x
            candidates = oval[right_mask & lower_half]
            return robust_extreme_point(candidates, np.abs(candidates[:, 0] - midline_x), k=min(k, len(candidates)))

        drift_k3 = np.linalg.norm(gonion_at_k(pert_lm, 3) - gonion_at_k(base_lm, 3))
        drift_k9 = np.linalg.norm(gonion_at_k(pert_lm, 9) - gonion_at_k(base_lm, 9))
        # k=9 must not be meaningfully BETTER (smaller) than k=3 -- if it
        # were, that would argue for raising k in reference_points.py.
        assert drift_k9 >= drift_k3 * 0.8
