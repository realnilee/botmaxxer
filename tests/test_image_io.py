from pathlib import Path

import numpy as np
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
