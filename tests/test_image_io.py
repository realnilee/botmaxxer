from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cv_pipeline.image_io import decode_image_bgr, load_image_bgr

_EXIF_ORIENTATION_TAG = 0x0112


def _make_test_jpeg(tmp_path: Path, orientation: int, width: int = 80, height: int = 40) -> Path:
    """A small asymmetric image (red stripe on the left half) with an EXIF
    orientation tag -- exercises the real-world 'phone wrote a rotation flag
    instead of rotating pixels' case (very common on iOS/Android uploads)."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, : width // 2] = [255, 0, 0]  # left half red
    img = Image.fromarray(arr, mode="RGB")
    path = tmp_path / "test.jpg"
    exif = Image.Exif()
    exif[_EXIF_ORIENTATION_TAG] = orientation
    img.save(path, exif=exif)
    return path


def test_load_image_bgr_applies_exif_rotation(tmp_path):
    # orientation 6 = "rotate 90 deg CW to display upright" -- a source
    # stored 80x40 (WxH) should be returned as 40x80 (WxH) after correction.
    path = _make_test_jpeg(tmp_path, orientation=6, width=80, height=40)
    result = load_image_bgr(path)
    assert result.shape[:2] == (80, 40)  # (height, width) swapped vs. the 40x80 source


def test_load_image_bgr_no_exif_is_unchanged(tmp_path):
    arr = np.zeros((40, 80, 3), dtype=np.uint8)
    arr[:, :40] = [0, 0, 255]
    img = Image.fromarray(arr, mode="RGB")
    path = tmp_path / "plain.jpg"
    img.save(path)
    result = load_image_bgr(path)
    assert result.shape[:2] == (40, 80)


def test_decode_image_bgr_from_bytes(tmp_path):
    arr = np.full((20, 30, 3), 100, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    path = tmp_path / "bytes.jpg"
    img.save(path)
    data = path.read_bytes()
    result = decode_image_bgr(data)
    assert result.shape[:2] == (20, 30)


# ---------------------------------------------------------------------------
# Pre-launch hardening: explicit MAX_IMAGE_PIXELS ceiling + a single,
# predictable error type for anything Pillow can't decode.
# ---------------------------------------------------------------------------


def test_decode_image_bgr_raises_value_error_for_undecodable_bytes():
    with pytest.raises(ValueError):
        decode_image_bgr(b"this is not an image at all, just some random bytes")


def test_decode_image_bgr_raises_value_error_for_truncated_jpeg(tmp_path):
    arr = np.full((200, 200, 3), 50, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    path = tmp_path / "truncated.jpg"
    img.save(path)
    full_bytes = path.read_bytes()
    # cut the file off partway through the compressed data -- Pillow's
    # lazy decode only fails once pixel data is actually read (see
    # _pil_to_bgr's docstring), which exif_transpose triggers.
    truncated = full_bytes[: len(full_bytes) // 2]
    with pytest.raises(ValueError):
        decode_image_bgr(truncated)


def test_max_image_pixels_ceiling_is_set_to_a_finite_value_below_pillow_default():
    """40MP, not Pillow's generic ~89.5MP default -- see image_io.py's
    module-level MAX_IMAGE_PIXELS comment for why 40MP was chosen (covers
    any realistic phone-camera upload for a face-analysis bot with
    headroom, while still rejecting a maliciously oversized image)."""
    from cv_pipeline import image_io

    assert image_io.Image.MAX_IMAGE_PIXELS == 40_000_000


def test_image_exceeding_max_pixels_is_rejected(tmp_path, monkeypatch):
    from cv_pipeline import image_io

    # avoid actually allocating an 40M+ pixel array in the test -- lower
    # the ceiling instead, well below a small real image, to exercise the
    # exact same Pillow DecompressionBombError code path deterministically
    # and fast.
    monkeypatch.setattr(image_io.Image, "MAX_IMAGE_PIXELS", 100)
    arr = np.zeros((50, 50, 3), dtype=np.uint8)  # 2500px > the 100px cap above
    img = Image.fromarray(arr, mode="RGB")
    path = tmp_path / "oversized.jpg"
    img.save(path)
    # Pillow raises DecompressionBombError at Image.open() time -- load_image_bgr
    # wraps it into the same single ValueError type every other decode
    # failure in this module produces.
    with pytest.raises(ValueError):
        load_image_bgr(path)
