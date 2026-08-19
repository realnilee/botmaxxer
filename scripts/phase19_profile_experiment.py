"""Phase 19 sec.11-13: experiment A+B for the profile-photo investigation.

A: test_photos/profile.jpg, completely untouched -> analyze_face. Known-good
   baseline (offline, bypasses Telegram entirely).
B: the SAME source file, resized + re-JPEG-encoded to simulate Telegram's own
   photo-mode compression (long side clamped, quality re-encode via Pillow --
   no other transformation) -> analyze_face. If B reproduces the SAME
   face_detection-stage rejection A does not have, that is direct evidence
   compression (not something else) is the mechanism.

Experiment C (real Bot API round-trip) is NOT done in this script -- it
requires an actual Telegram client uploading the photo to the live bot, then
reading the live bot's own log for the resulting resolution/outcome; see the
Phase 19 final report for that measurement and how it was captured.

Never touches scoring/metric_registry/reference_points -- this only calls
analyze_face, exactly like telegram_bot/services.py::run_analysis does.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from cv_pipeline.analyze import analyze_face
from cv_pipeline.image_io import decode_image_bgr
from cv_pipeline.landmarks import FaceLandmarkExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILE_PATH = PROJECT_ROOT / "test_photos" / "profile.jpg"
FRONT_PATH = PROJECT_ROOT / "test_photos" / "front.jpg"

# Telegram's documented/observed "photo" mode behavior: downscale so neither
# side exceeds ~1280px (long-standing behavior for normal, non-HD-toggle
# uploads) and re-encode as JPEG. Quality is not publicly documented; 80 is
# the commonly-cited approximate figure for Bot API photo delivery. Both are
# treated as an ASSUMPTION to be tested against the real measurement (C),
# not asserted as fact -- see this script's printed comparison and the final
# report's sec.10 for whether B's assumption actually matches C's real data.
TELEGRAM_MAX_SIDE = 1280
TELEGRAM_JPEG_QUALITY = 80


def _describe(label: str, image_bgr: np.ndarray, jpeg_bytes: bytes) -> dict:
    h, w = image_bgr.shape[:2]
    return {
        "label": label,
        "width": w,
        "height": h,
        "jpeg_bytes": len(jpeg_bytes),
    }


def _simulate_telegram_compression(original_bytes: bytes) -> bytes:
    pil_image = Image.open(io.BytesIO(original_bytes)).convert("RGB")
    w, h = pil_image.size
    scale = min(1.0, TELEGRAM_MAX_SIDE / max(w, h))
    if scale < 1.0:
        pil_image = pil_image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=TELEGRAM_JPEG_QUALITY)
    return buf.getvalue()


def _run_case(label: str, front_bgr: np.ndarray, profile_bgr: np.ndarray, extractor: FaceLandmarkExtractor) -> dict:
    started = time.monotonic()
    result = analyze_face(front_bgr, profile_bgr, extractor=extractor)
    elapsed = time.monotonic() - started
    profile_photo = result.profile_photo
    outcome = {
        "label": label,
        "elapsed_s": round(elapsed, 3),
        "rejected": profile_photo.rejected if profile_photo is not None else None,
        "rejection_stage": profile_photo.rejection_stage if profile_photo is not None else None,
        "rejection_reasons": list(profile_photo.rejection_reasons) if profile_photo is not None else None,
    }
    return outcome


def main() -> None:
    original_bytes = PROFILE_PATH.read_bytes()
    compressed_bytes = _simulate_telegram_compression(original_bytes)

    original_bgr = decode_image_bgr(original_bytes)
    compressed_bgr = decode_image_bgr(compressed_bytes)
    front_bgr = decode_image_bgr(FRONT_PATH.read_bytes())

    measurements = [
        _describe("A_original", original_bgr, original_bytes),
        _describe("B_simulated_telegram_compression", compressed_bgr, compressed_bytes),
    ]

    with FaceLandmarkExtractor() as extractor:
        outcomes = [
            _run_case("A_original", front_bgr, original_bgr, extractor),
            _run_case("B_simulated_telegram_compression", front_bgr, compressed_bgr, extractor),
        ]

    report = {"measurements": measurements, "outcomes": outcomes}
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
