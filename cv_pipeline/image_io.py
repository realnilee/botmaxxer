"""EXIF-safe image loading.

`cv2.imread` ignores EXIF orientation entirely -- a photo taken in portrait
on a phone but stored with a rotation flag (extremely common: iOS/Android
camera apps routinely write the flag instead of physically rotating pixels)
would silently decode sideways or upside-down. Every downstream measurement
that assumes "up" in the array is "up" on the face (roll estimation, yaw
bucket classification, every angle metric) would then be wrong with no
error raised. docs/06_face_engine_redesign.md sec.2 lists this as a required
pre-alignment step, not an optional nicety.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image_bgr(path: Path | str) -> np.ndarray:
    """EXIF-aware drop-in replacement for cv2.imread. Returns HxWx3 BGR uint8."""
    pil_image = Image.open(path)
    return _pil_to_bgr(pil_image)


def decode_image_bgr(data: bytes) -> np.ndarray:
    """Same EXIF handling for in-memory upload bytes (Telegram-style upload
    bytes, not wired to Telegram yet -- but the pipeline should not care
    whether bytes came from disk or a future bot upload)."""
    pil_image = Image.open(io.BytesIO(data))
    return _pil_to_bgr(pil_image)


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    transposed = ImageOps.exif_transpose(pil_image)
    if transposed is None:
        raise ValueError("image_io: could not decode image (exif_transpose returned None)")
    rgb = np.array(transposed.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
