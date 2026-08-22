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

# Pre-launch hardening: Pillow's own default MAX_IMAGE_PIXELS (~89.5M px,
# a DecompressionBombWarning threshold, not a hard error) is a generic
# library default, not a value chosen for this project's actual needs. A
# real Telegram photo this bot analyzes is at most a few thousand pixels on
# a side; nothing legitimate approaches this cap. Set as a hard ceiling
# (DecompressionBombError raised, not just a warning that could be missed
# in logs) via MAX_IMAGE_PIXELS -- 40 megapixels comfortably covers any
# real phone-camera photo (even a 108MP sensor's output would be far
# beyond what anyone sends a face-analysis bot at full resolution) while
# still rejecting a maliciously crafted, memory-exhausting image.
Image.MAX_IMAGE_PIXELS = 40_000_000


def load_image_bgr(path: Path | str) -> np.ndarray:
    """EXIF-aware drop-in replacement for cv2.imread. Returns HxWx3 BGR uint8."""
    try:
        pil_image = Image.open(path)
    except Exception as exc:
        # Image.open() itself raises for a file whose header Pillow can't
        # identify at all (PIL.UnidentifiedImageError) or that exceeds
        # MAX_IMAGE_PIXELS (PIL.Image.DecompressionBombError) -- both
        # BEFORE any pixel data is touched. See _pil_to_bgr's docstring for
        # the second, lazier failure mode this doesn't cover.
        raise ValueError(f"image_io: could not open image ({type(exc).__name__}: {exc})") from exc
    return _pil_to_bgr(pil_image)


def decode_image_bgr(data: bytes) -> np.ndarray:
    """Same EXIF handling for in-memory upload bytes (Telegram-style upload
    bytes, not wired to Telegram yet -- but the pipeline should not care
    whether bytes came from disk or a future bot upload)."""
    try:
        pil_image = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"image_io: could not open image ({type(exc).__name__}: {exc})") from exc
    return _pil_to_bgr(pil_image)


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    # Pillow's Image.open() (wrapped by the two callers above) is lazy --
    # it reads the header but doesn't decode pixel data until the first
    # real access (exif_transpose below is that first access). A
    # truncated/corrupted body surfaces here instead, as one of several
    # Pillow/numpy exception types depending on exactly what's wrong --
    # mapped to the SAME ValueError type the callers above use, so this
    # module has a single, predictable failure mode regardless of which
    # stage actually caught the problem (telegram_bot.services.
    # decode_photo_bytes already wraps ANY exception from here into its own
    # PhotoDecodeError, so this is about a clean, honest message at THIS
    # layer, not new error-handling behavior at the caller).
    try:
        transposed = ImageOps.exif_transpose(pil_image)
    except Exception as exc:
        raise ValueError(f"image_io: could not decode image ({type(exc).__name__}: {exc})") from exc
    if transposed is None:
        raise ValueError("image_io: could not decode image (exif_transpose returned None)")
    rgb = np.array(transposed.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
