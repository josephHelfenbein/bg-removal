#!/usr/bin/env python3
"""Write the golden data the C++ tests compare against.

    make_golden.py OUT_DIR [--a0]

OUT_DIR/decode/    one small file per decoder case, plus what the Python
                   reference decoder makes of it (PNM, alpha as a separate
                   PGM, ICC bytes). Files named bad_* must be rejected.
OUT_DIR/resize/    random images and PIL's BILINEAR resize of each.
OUT_DIR/synthetic/ the make_synthetic.py images, and model_image/ with the
                   1024x1024 sRGB copy the Python reference feeds the model.
OUT_DIR/upsample/  a random 1024x1024 float32 alpha and refine_ref's plain
                   bilinear resize of it to a few sizes.
OUT_DIR/a0/        with --a0: the reference A0 for each synthetic image as
                   raw little-endian float32, from the infer_ref cache
                   (computed on CPU if it isn't cached yet), and in nobg/
                   the alpha refine_ref --no-refine writes for it.

PNM samples are big-endian when maxval is 65535, as the format says. Does
nothing if OUT_DIR was already written by the same version of this script.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

import common
import refine_ref

TOOLS = Path(__file__).resolve().parent
DISPLAY_P3 = Path("/System/Library/ColorSync/Profiles/Display P3.icc")


def write_pnm(path: Path, a: np.ndarray) -> None:
    a = a if a.ndim == 3 else a[..., None]
    h, w, c = a.shape
    maxval = 65535 if a.dtype == np.uint16 else 255
    header = f"{'P5' if c == 1 else 'P6'}\n{w} {h}\n{maxval}\n".encode()
    data = a.astype(">u2" if maxval == 65535 else np.uint8).tobytes()
    path.write_bytes(header + data)


def pattern(w: int, h: int, channels: int, seed: int, bits: int = 8) -> np.ndarray:
    """Gradients plus noise: smooth enough to compress, busy enough to catch off-by-ones."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(w, h)
    planes = [xx, yy, 1 - xx * yy, (xx + yy) / 2]
    pick = {1: [3], 2: [3, 2], 3: [0, 1, 2], 4: [0, 1, 2, 3]}[channels]
    base = np.stack([planes[i] for i in pick], axis=-1)
    a = np.clip(base * 0.8 + rng.random((h, w, channels)) * 0.2, 0, 1)
    M = 65535 if bits == 16 else 255
    return np.floor(a * M + 0.5).astype(np.uint16 if bits == 16 else np.uint8)


def exif_bytes(orientation: int) -> bytes:
    ex = Image.Exif()
    ex[common.EXIF_ORIENTATION] = orientation
    ex[0x010F] = "bgremove test"  # Make, so the block has more than one tag
    return ex.tobytes()


def p3_profile() -> bytes:
    """Display P3 from macOS. Elsewhere any profile will do, since the decode
    tests only check that the bytes come through."""
    if DISPLAY_P3.exists():
        return DISPLAY_P3.read_bytes()
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def decode_cases(out: Path) -> list[str]:
    """Writes the fixtures and returns the cases.txt lines ("file ok" or "file error").

    Files that must be rejected are named bad_*.
    """
    out.mkdir(parents=True, exist_ok=True)
    rgb8, rgba8 = pattern(37, 23, 3, 1), pattern(37, 23, 4, 2)
    gray8, ga8 = pattern(37, 23, 1, 3), pattern(37, 23, 2, 4)
    rgb16, rgba16 = pattern(29, 19, 3, 5, 16), pattern(29, 19, 4, 6, 16)
    gray16, ga16 = pattern(29, 19, 1, 7, 16), pattern(29, 19, 2, 8, 16)
    gray = Image.fromarray(gray8[..., 0])
    im = Image.fromarray(rgb8)
    frames = [im, Image.fromarray(255 - rgb8)]
    icc = p3_profile()

    # PNG
    for name, a in [("png_rgb8", rgb8), ("png_rgba8", rgba8), ("png_gray8", gray8), ("png_ga8", ga8),
                    ("png_rgb16", rgb16), ("png_rgba16", rgba16), ("png_gray16", gray16), ("png_ga16", ga16)]:
        common.write_png(out / f"{name}.png", a)
    common.write_png(out / "png_rgb16_p3.png", rgb16, icc=icc)
    palette = im.quantize(64)
    palette.save(out / "png_palette.png")
    palette.save(out / "png_palette_trns.png", transparency=bytes(range(0, 256, 4)))
    Image.fromarray(gray8[..., 0] > 128).save(out / "png_gray1.png")
    Image.fromarray(gray8[..., 0] // 17 * 17).save(out / "png_gray4.png", bits=4)
    gray.save(out / "png_gray_trns.png", transparency=int(gray8[0, 0, 0]))
    im.save(out / "png_rgb_trns.png", transparency=tuple(int(v) for v in rgb8[0, 0]))
    for o in range(1, 9):
        im.save(out / f"png_orient{o}.png", exif=exif_bytes(o))
    frames[0].save(out / "bad_png_animated.png", save_all=True, append_images=frames[1:])
    png = (out / "png_rgb8.png").read_bytes()
    (out / "bad_png_truncated.png").write_bytes(png[: len(png) // 2])

    # JPEG. Pillow and the C++ side both use libjpeg-turbo 3.2, so the pixels match exactly.
    im.save(out / "jpeg_444.jpg", quality=90, subsampling=0)
    im.save(out / "jpeg_420.jpg", quality=90, subsampling=2)
    im.save(out / "jpeg_progressive.jpg", quality=85, progressive=True)
    gray.save(out / "jpeg_gray.jpg", quality=90)
    for o in range(1, 9):
        im.save(out / f"jpeg_orient{o}.jpg", quality=90, exif=exif_bytes(o))
    # A profile over 64 KB gets split across several APP2 markers.
    big_icc = icc + bytes(np.random.default_rng(9).integers(0, 256, 150_000, dtype=np.uint8))
    im.save(out / "jpeg_big_icc.jpg", quality=90, icc_profile=big_icc)
    im.convert("CMYK").save(out / "bad_jpeg_cmyk.jpg", quality=90)
    jpeg = (out / "jpeg_444.jpg").read_bytes()
    (out / "bad_jpeg_truncated.jpg").write_bytes(jpeg[: len(jpeg) * 2 // 3])

    # WebP
    im.save(out / "webp_lossless.webp", lossless=True)
    Image.fromarray(rgba8).save(out / "webp_lossless_rgba.webp", lossless=True, icc_profile=icc, exif=exif_bytes(3))
    im.save(out / "webp_lossy.webp", quality=80)
    frames[0].save(out / "bad_webp_animated.webp", save_all=True, append_images=frames[1:])

    # TIFF
    im.save(out / "tiff_rgb8.tif")
    im.save(out / "tiff_rgb8_lzw.tif", compression="tiff_lzw")
    Image.fromarray(rgba8).save(out / "tiff_rgba8.tif", compression="tiff_adobe_deflate")
    gray.save(out / "tiff_gray8.tif")
    im.save(out / "tiff_orient6.tif", tiffinfo={274: 6})
    im.save(out / "tiff_icc.tif", icc_profile=icc)
    frames[0].save(out / "tiff_multipage.tif", save_all=True, append_images=frames[1:])
    cv2.imwrite(str(out / "tiff_rgb16.tif"), np.ascontiguousarray(rgb16[..., ::-1]), [cv2.IMWRITE_TIFF_COMPRESSION, 8])
    cv2.imwrite(str(out / "tiff_gray16.tif"), gray16[..., 0], [cv2.IMWRITE_TIFF_COMPRESSION, 8])
    im.convert("CMYK").save(out / "bad_tiff_cmyk.tif")

    # Not one of the four formats
    im.save(out / "bad_other.gif")
    im.save(out / "bad_other.bmp")
    (out / "bad_other.heic").write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + bytes(64))
    (out / "bad_empty.png").write_bytes(b"")

    lines = []
    for p in sorted(out.iterdir()):
        if p.name.startswith("bad_"):
            lines.append(f"{p.name} error")
            continue
        src = common.decode(p)
        write_pnm(out / f"{p.stem}.pnm", src.pixels)
        if src.alpha is not None:
            write_pnm(out / f"{p.stem}.alpha.pgm", src.alpha)
        if src.icc:
            (out / f"{p.stem}.icc").write_bytes(src.icc)
        lines.append(f"{p.name} ok")
    return lines


def resize_cases(out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    cases = [(1500, 1000, 3, 1024, 1024), (37, 23, 1, 1024, 1024), (2000, 3000, 3, 1024, 1024),
             (5000, 10, 3, 1024, 1024), (640, 480, 3, 300, 1200), (1024, 1024, 3, 1024, 1024),
             (1024, 700, 1, 1024, 1024)]
    lines = []
    for i, (w, h, c, ow, oh) in enumerate(cases):
        a = pattern(w, h, c, 100 + i)
        im = Image.fromarray(a[..., 0] if c == 1 else a)
        write_pnm(out / f"{i}_src.pnm", a)
        write_pnm(out / f"{i}_dst.pnm", np.asarray(im.resize((ow, oh), Image.BILINEAR)))
        lines.append(f"{i} {ow} {oh}")
    return lines


def upsample_cases(out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    a0 = np.random.default_rng(11).random((1024, 1024), dtype=np.float32)
    a0.astype("<f4").tofile(out / "a0.f32")
    lines = []
    for w, h in [(37, 23), (1500, 1000), (1024, 1024), (700, 2100)]:
        refine_ref.bilinear_resize(a0, h, w).astype("<f4").tofile(out / f"{w}x{h}.f32")
        lines.append(f"{w} {h}")
    return lines


def synthetic_cases(out: Path, with_a0: bool) -> None:
    syn = out / "synthetic"
    subprocess.run([sys.executable, str(TOOLS / "make_synthetic.py"), str(syn)], check=True, capture_output=True)
    (out / "model_image").mkdir(exist_ok=True)
    for p in sorted(syn.iterdir()):
        write_pnm(out / "model_image" / f"{p.stem}.ppm", np.asarray(common.model_image(common.decode(p))))
    if not with_a0:
        return
    (out / "a0").mkdir(exist_ok=True)
    (out / "nobg").mkdir(exist_ok=True)
    params = common.load_params()
    model = None
    for p in sorted(syn.iterdir()):
        cache = common.a0_cache_path(p)
        if cache.exists():
            a0 = np.load(cache)
        else:
            model = model or common.load_model("cpu")
            a0 = common.run_model(model, common.model_input(common.decode(p)), "cpu")
        a0.astype("<f4").tofile(out / "a0" / f"{p.stem}.f32")
        src = common.decode(p)
        _, _, aq = refine_ref.refine(src, a0, params, no_refine=True)
        write_pnm(out / "nobg" / f"{p.stem}.alpha.pgm", aq)


def stamp(with_a0: bool) -> str:
    h = hashlib.sha256()
    for f in ("make_golden.py", "common.py", "refine_ref.py", "make_synthetic.py", "MODEL.lock"):
        h.update((TOOLS / f).read_bytes())
    h.update(b"a0" if with_a0 else b"")
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--a0", action="store_true", help="also write reference A0 (needs the model)")
    args = ap.parse_args()
    marker = args.out / "stamp"
    if marker.exists() and marker.read_text() == stamp(args.a0):
        return 0
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "decode").mkdir(parents=True)
    (args.out / "decode" / "cases.txt").write_text("\n".join(decode_cases(args.out / "decode")) + "\n")
    (args.out / "resize").mkdir()
    (args.out / "resize" / "cases.txt").write_text("\n".join(resize_cases(args.out / "resize")) + "\n")
    (args.out / "upsample" / "cases.txt").parent.mkdir()
    (args.out / "upsample" / "cases.txt").write_text("\n".join(upsample_cases(args.out / "upsample")) + "\n")
    synthetic_cases(args.out, args.a0)
    marker.write_text(stamp(args.a0))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
