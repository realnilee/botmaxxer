"""Phase 19: follow-up sweep after the first A/B run showed simulated
Telegram-style compression (1280px/q80) reproduces a REJECTION but at
stage=angle_mismatch (yaw drifts from ~90 to ~53), not the stage=face_detection
seen in the real Phase 18 live logs. Sweeps several plausible (max_side,
quality) combinations to see whether stronger degradation reaches the SAME
failure mode actually observed live, or whether angle_mismatch is in fact
the real mechanism and the live logs' face_detection needs a different
explanation (e.g. a smaller real Telegram max side, or something EXIF/
orientation-related that a max-side+quality resize alone doesn't capture).
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from cv_pipeline.analyze import analyze_face
from cv_pipeline.image_io import decode_image_bgr
from cv_pipeline.landmarks import FaceLandmarkExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILE_PATH = PROJECT_ROOT / "test_photos" / "profile.jpg"
FRONT_PATH = PROJECT_ROOT / "test_photos" / "front.jpg"

COMBOS = [
    (1280, 80), (1280, 60), (1024, 80), (1024, 60),
    (800, 80), (800, 60), (640, 80), (640, 50), (512, 50), (400, 40),
]


def _compress(original_bytes: bytes, max_side: int, quality: int) -> bytes:
    pil_image = Image.open(io.BytesIO(original_bytes)).convert("RGB")
    w, h = pil_image.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        pil_image = pil_image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def main() -> None:
    original_bytes = PROFILE_PATH.read_bytes()
    front_bgr = decode_image_bgr(FRONT_PATH.read_bytes())

    results = []
    with FaceLandmarkExtractor() as extractor:
        for max_side, quality in COMBOS:
            jpeg_bytes = _compress(original_bytes, max_side, quality)
            profile_bgr = decode_image_bgr(jpeg_bytes)
            h, w = profile_bgr.shape[:2]
            result = analyze_face(front_bgr, profile_bgr, extractor=extractor)
            pp = result.profile_photo
            results.append({
                "max_side": max_side, "quality": quality,
                "actual_w": w, "actual_h": h, "jpeg_bytes": len(jpeg_bytes),
                "rejected": pp.rejected if pp else None,
                "stage": pp.rejection_stage if pp else None,
            })

    print(json.dumps(results, indent=2, ensure_ascii=False))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
