"""Tests for reference.py."""
import numpy as np
import pytest
from PIL import Image, ImageOps

import reference


@pytest.mark.parametrize("orientation", range(1, 9))
def test_orient_array_matches_pil(orientation):
    rng = np.random.default_rng(orientation)
    a = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    im = Image.fromarray(a)
    ex = im.getexif()
    ex[reference.EXIF_ORIENTATION] = orientation
    im.info["exif"] = ex.tobytes()
    ref = np.asarray(ImageOps.exif_transpose(im))
    assert np.array_equal(reference.orient_array(a, orientation), ref)


def test_to_8bit_rounds():
    v = np.arange(65536, dtype=np.uint16)
    expected = np.floor(v / 257 + 0.5).astype(np.uint8)
    assert np.array_equal(reference.to_8bit(v), expected)


def test_png16_roundtrip_with_icc(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 65536, (9, 11, 4), dtype=np.int64).astype(np.uint16)
    icc = b"\x00" * 128
    p = tmp_path / "x.png"
    reference.write_png(p, a, icc=icc)
    s = reference.decode(p)
    assert s.bits == 16 and s.icc == icc
    assert np.array_equal(s.pixels, a[..., :3]) and np.array_equal(s.alpha, a[..., 3])
