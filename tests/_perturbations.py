"""Shared perturbation utilities for Phase 3.5 robustness testing.

Not a test module itself (underscore-prefixed so pytest doesn't collect it)
-- imported by test_robustness_matrix.py and scripts/robustness_report.py.

Two perturbation classes, deliberately kept separate because they test
different things:

  LANDMARK-SPACE (translate/scale/roll/yaw): exact, mathematically-defined
  rigid transforms applied directly to already-extracted landmarks. These
  test whether a metric's FORMULA is invariant where it should be
  (translation/scale always; roll after alignment; yaw is expected to
  degrade real metrics since it changes which anatomy is actually visible).

  YAW uses MediaPipe's own relative-z output (already present in
  FaceLandmarksResult, not fabricated) rotated around the vertical axis --
  a lightweight rigid rotation of points MediaPipe already gives us, NOT a
  3D face reconstruction. z is documented by MediaPipe as using roughly the
  same normalization scale as x, so it's rescaled by image_width before
  rotating -- this is an APPROXIMATION (MediaPipe's z is a rough relative
  depth estimate, not metrically calibrated), not a physically exact yaw
  simulation, and is reported as such.

  IMAGE-SPACE (brightness/contrast/blur/jpeg/crop): applied to actual pixels,
  followed by a full re-run of MediaPipe detection -- these test the whole
  pipeline's real-world robustness, not just formula math.
"""
from __future__ import annotations

import cv2
import numpy as np

from cv_pipeline.alignment import rotation_matrix_2d


def translate_landmarks(landmarks_px: np.ndarray, dx: float, dy: float) -> np.ndarray:
    out = landmarks_px.copy()
    out[:, 0] += dx
    out[:, 1] += dy
    return out


def scale_landmarks(landmarks_px: np.ndarray, factor: float, center: np.ndarray) -> np.ndarray:
    out = landmarks_px.copy()
    out[:, :2] = (landmarks_px[:, :2] - center) * factor + center
    return out


def roll_perturb_landmarks(landmarks_px: np.ndarray, degrees: float, center: np.ndarray) -> np.ndarray:
    rot = rotation_matrix_2d(degrees)
    out = landmarks_px.copy()
    xy = landmarks_px[:, :2] - center
    out[:, :2] = xy @ rot.T + center
    return out


def yaw_perturb_landmarks(landmarks_px: np.ndarray, degrees: float, image_width: int) -> np.ndarray:
    """Rigidly rotates the landmark cloud's REAL (x, z) coordinates around
    the vertical axis by `degrees`, using MediaPipe's own relative-z output
    rescaled to the same pixel-ish scale as x (MediaPipe convention: z uses
    roughly the same normalization as x). This is a legitimate small-angle
    yaw approximation built from data MediaPipe already provides for THIS
    face -- not a fabricated 3D model -- but it IS an approximation: z is a
    rough relative-depth estimate, not metrically calibrated, so treat
    results as directional evidence of yaw sensitivity, not exact figures.
    """
    z_px = landmarks_px[:, 2] * image_width
    center_x = float(landmarks_px[:, 0].mean())
    center_z = float(z_px.mean())
    theta = np.radians(degrees)
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    xz = np.stack([landmarks_px[:, 0] - center_x, z_px - center_z], axis=1)
    rotated = xz @ rot.T
    out = landmarks_px.copy()
    out[:, 0] = rotated[:, 0] + center_x
    return out


def adjust_brightness(image_bgr: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(image_bgr.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def adjust_contrast(image_bgr: np.ndarray, factor: float) -> np.ndarray:
    mean = image_bgr.astype(np.float32).mean()
    out = (image_bgr.astype(np.float32) - mean) * factor + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_blur(image_bgr: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(image_bgr, (ksize, ksize), 0)


def jpeg_degrade(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg_degrade: encode failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def adjust_gamma(image_bgr: np.ndarray, gamma: float) -> np.ndarray:
    """Standard output=input**(1/gamma) curve: gamma < 1 darkens midtones,
    gamma > 1 brightens them (distinct from a flat brightness offset --
    affects shadows/highlights asymmetrically, non-linearly)."""
    inv_gamma = 1.0 / gamma
    table = (np.linspace(0, 1, 256) ** inv_gamma * 255).astype(np.uint8)
    return cv2.LUT(image_bgr, table)


def sharpen(image_bgr: np.ndarray, amount: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=3)
    return cv2.addWeighted(image_bgr, 1 + amount, blurred, -amount, 0)


def add_gaussian_noise(image_bgr: np.ndarray, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(0)  # fixed seed -- reproducible perturbation, not a randomness test
    noise = rng.normal(0, sigma, image_bgr.shape)
    return np.clip(image_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def adjust_saturation(image_bgr: np.ndarray, factor: float) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def crush_shadows(image_bgr: np.ndarray, amount: float = 30.0) -> np.ndarray:
    """Simulates a harsh-shadow lighting look: pixels below mid-gray get
    pulled further toward black, a different distortion than a flat
    brightness/contrast shift."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = (gray < 128).astype(np.float32)[:, :, None]
    return np.clip(image_bgr.astype(np.float32) - mask * amount, 0, 255).astype(np.uint8)


def blow_highlights(image_bgr: np.ndarray, amount: float = 30.0) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = (gray >= 128).astype(np.float32)[:, :, None]
    return np.clip(image_bgr.astype(np.float32) + mask * amount, 0, 255).astype(np.uint8)


def crop_and_pad(image_bgr: np.ndarray, crop_frac: float) -> np.ndarray:
    """Crops `crop_frac` off each edge, then pads back to the original size
    with edge-replication -- approximates 'user framed the shot slightly
    tighter/off-center' without changing the array shape downstream code
    expects."""
    h, w = image_bgr.shape[:2]
    cy, cx = int(h * crop_frac), int(w * crop_frac)
    cropped = image_bgr[cy : h - cy, cx : w - cx]
    return cv2.copyMakeBorder(cropped, cy, cy, cx, cx, cv2.BORDER_REPLICATE)
