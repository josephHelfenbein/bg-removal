#!/usr/bin/env python3
"""Write five synthetic test images, each covering a different tricky input.

Each one is a shaded ball and a box on a textured background:

    01_jpeg_exif6.jpg   JPEG stored sideways with EXIF orientation 6
    02_png16_p3.png     16-bit PNG tagged Display P3 (macOS system profile;
                        elsewhere an sRGB profile, so no conversion happens)
    03_png_rgba.png     8-bit PNG with a soft source alpha
    04_gray.png         8-bit gray PNG
    05_tiff16.tif       16-bit TIFF, Deflate

The output is the same on every run, so the tests are repeatable.

    make_synthetic.py OUT_DIR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from reference import EXIF_ORIENTATION, write_png

DISPLAY_P3 = Path("/System/Library/ColorSync/Profiles/Display P3.icc")


def scene(w: int, h: int, seed: int) -> np.ndarray:
    """H x W x 3 floats in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u, v = xx / w, yy / h

    noise = rng.standard_normal((h // 16 + 2, w // 16 + 2)).astype(np.float32)
    noise = np.asarray(Image.fromarray(noise).resize((w, h), Image.BICUBIC))
    img = np.stack([0.35 + 0.3 * u + 0.05 * noise,
                    0.45 + 0.2 * v + 0.05 * noise,
                    0.30 + 0.1 * np.sin(12 * np.pi * (u + v)) + 0.05 * noise], axis=-1)

    # Ball with simple diffuse shading and a soft edge about 1.5 px wide.
    cx, cy, r = 0.42 * w, 0.55 * h, 0.27 * min(w, h)
    dx, dy = (xx - cx) / r, (yy - cy) / r
    d2 = dx * dx + dy * dy
    coverage = np.clip((1 - np.sqrt(d2)) * r / 1.5, 0, 1)[..., None]
    shade = np.clip(0.2 + 0.8 * (-0.4 * dx - 0.5 * dy + 0.77 * np.sqrt(np.clip(1 - d2, 0, 1))), 0, 1)
    ball = shade[..., None] * rng.uniform(0.3, 1.0, 3)
    img = img * (1 - coverage) + ball * coverage

    box = ((xx >= 0.65 * w) & (xx < 0.85 * w) & (yy >= 0.30 * h) & (yy < 0.80 * h))[..., None]
    box_color = np.stack([0.85 - 0.3 * v, 0.80 - 0.2 * u, np.full_like(u, 0.25)], axis=-1)
    img = np.where(box, box_color, img)
    return np.clip(img, 0, 1)


def to_u8(a: np.ndarray) -> np.ndarray:
    return np.floor(a * 255 + 0.5).astype(np.uint8)


def to_u16(a: np.ndarray) -> np.ndarray:
    return np.floor(a * 65535 + 0.5).astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    # Orientation 6 means "rotate 90 degrees clockwise to display", so store
    # the image rotated the other way.
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = 6
    stored = np.ascontiguousarray(np.rot90(to_u8(scene(1200, 1600, seed=1)), 1))
    Image.fromarray(stored).save(out / "01_jpeg_exif6.jpg", quality=92, exif=exif.tobytes())

    # Without macOS's profile the image is still tagged, so the ICC tests have
    # something to carry through, but the P3 conversion isn't exercised.
    if DISPLAY_P3.exists():
        icc = DISPLAY_P3.read_bytes()
    else:
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        print(f"warning: {DISPLAY_P3} not found, 02_png16_p3.png is tagged sRGB instead", file=sys.stderr)
    write_png(out / "02_png16_p3.png", to_u16(scene(1500, 1000, seed=2)), icc=icc)

    w, h = 1024, 768
    yy, xx = np.mgrid[0:h, 0:w]
    vignette = np.clip((1.25 - np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))) / 0.2, 0, 1)
    write_png(out / "03_png_rgba.png", np.dstack([to_u8(scene(w, h, seed=3)), to_u8(vignette)]))

    write_png(out / "04_gray.png", to_u8(scene(900, 1200, seed=4) @ [0.299, 0.587, 0.114]))

    bgr = np.ascontiguousarray(to_u16(scene(2000, 1333, seed=5))[:, :, ::-1])
    cv2.imwrite(str(out / "05_tiff16.tif"), bgr, [cv2.IMWRITE_TIFF_COMPRESSION, 8])

    for p in sorted(out.iterdir()):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
