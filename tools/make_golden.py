#!/usr/bin/env python3
"""Write the expected results the C++ tests compare against.

    make_golden.py OUT_DIR [--a0]

The C++ is a port of the Python code in this folder, so most tests run both
on the same inputs and check that they agree. ctest runs this first.

OUT_DIR/decode/    small image files covering each decoder case, and what
                   the Python reference decodes them to. bad_* must be refused.
OUT_DIR/resize/    random images and Pillow's resize of each.
OUT_DIR/synthetic/ the make_synthetic.py images, and the 1024x1024 copy of
                   each that the model sees.
OUT_DIR/upsample/  a random model-sized alpha scaled up to a few sizes.
OUT_DIR/refine/    images with a made-up model output (so no model is needed)
                   and the reference's refined result, with two settings.
OUT_DIR/a0/        with --a0: the real model's output for each synthetic
                   image, from PyTorch on the CPU (cached in work/a0_cache/,
                   since it takes a while), plus the reference's unrefined
                   (nobg/) and refined (refined/) results.

Does nothing if OUT_DIR was already written by the same version of this
script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageFilter

import pinned_model
import reference
import refine_ref
from make_synthetic import scene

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
    ex[reference.EXIF_ORIENTATION] = orientation
    ex[0x010F] = "bgremove test"  # Make, so the block has more than one tag
    return ex.tobytes()


def p3_profile() -> bytes:
    """Display P3 on macOS. Elsewhere any profile will do, since the decode
    tests only check that it comes through intact."""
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
        reference.write_png(out / f"{name}.png", a)
    reference.write_png(out / "png_rgb16_p3.png", rgb16, icc=icc)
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
        src = reference.decode(p)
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


def to8(a: np.ndarray) -> np.ndarray:
    return np.floor(a * 255 + 0.5).astype(np.uint8)


def scene_alpha(w: int, h: int) -> np.ndarray:
    """The true alpha of make_synthetic.scene: the ball's soft edge and the box."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 0.27 * min(w, h)
    d = np.hypot((xx - 0.42 * w) / r, (yy - 0.55 * h) / r)
    ball = np.clip((1 - d) * r / 1.5, 0, 1)
    box = (xx >= 0.65 * w) & (xx < 0.85 * w) & (yy >= 0.30 * h) & (yy < 0.80 * h)
    return np.maximum(ball, box)


def fake_composites(out: Path, count: int, seed: int = 0) -> list[tuple[str, Path, np.ndarray]]:
    """A few small composites of a wavy blob over a patterned background:
    (name, image file, the true alpha as float64)."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    composites = []
    for i in range(count):
        h, w = 240 + 16 * i, 320
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        cx, cy = rng.uniform(0.35, 0.65) * w, rng.uniform(0.35, 0.65) * h
        edge = 0.3 * h * (1 + 0.15 * np.sin(5 * np.arctan2(yy - cy, xx - cx) + i))
        alpha = np.clip((edge - np.hypot(xx - cx, yy - cy)) / 6 + 0.5, 0, 1)
        fg = np.stack([0.8 - 0.4 * yy / h, 0.3 + 0.4 * xx / w, np.full_like(xx, 0.2 + 0.2 * i)], -1)
        bg = 0.5 + 0.3 * np.sin(np.stack([xx / 7, yy / 11, (xx + yy) / 13], -1))
        image = fg * alpha[..., None] + bg * (1 - alpha[..., None])
        name = f"fake_{i:02d}"
        reference.write_png(out / f"{name}.png", to8(np.clip(image, 0, 1)))
        composites.append((name, out / f"{name}.png", to8(alpha).astype(np.float64) / 255))
    return composites


def fake_a0(alpha_gt: np.ndarray, seed: int = 0) -> np.ndarray:
    """A made-up model output: the true alpha shrunk to 1024x1024, blurred
    and noisy, like the real thing but without needing the model."""
    im = Image.fromarray(to8(alpha_gt))
    im = im.resize((pinned_model.MODEL_SIZE, pinned_model.MODEL_SIZE), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    a = np.asarray(im, np.float32) / 255
    a += np.random.default_rng(seed).normal(0, 0.02, a.shape).astype(np.float32)
    return np.clip(a, 0, 1)


def refine_cases(out: Path) -> list[str]:
    """Returns cases.txt lines: case source params output_bits (0 = source depth) refine mode."""
    out.mkdir(parents=True, exist_ok=True)
    sources = fake_composites(out / "fake", 3)  # (case name, file, true alpha)
    w, h = 1300, 900  # big enough for several 256-row strips
    img, gt = scene(w, h, seed=21), scene_alpha(w, h)
    yy, xx = np.mgrid[0:h, 0:w]
    vignette = np.clip((1.25 - np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))) / 0.2, 0, 1)
    variants = {
        "big_rgb8": to8(img),
        "big_rgb16": np.floor(img * 65535 + 0.5).astype(np.uint16),
        "big_gray": to8(img @ [0.299, 0.587, 0.114]),
        "big_rgba": np.dstack([to8(img), to8(vignette)]),
    }
    for name, a in variants.items():
        reference.write_png(out / f"{name}.png", a)
        sources.append((name, out / f"{name}.png", gt))

    base = reference.load_params()
    psets = {"default": base,
             "alt": dict(base, subsample_factor=2, radius_1024=4, eps=1e-3, fallback=False, soft_pass=False,
                         blur_size_1=30, blur_size_2=4)}
    for name, p in psets.items():
        (out / f"{name}.json").write_text(json.dumps(p, indent=2) + "\n")

    a0s, files = {}, {}
    for case, file, gt in sources:
        a0s[case], files[case] = fake_a0(gt), file
        a0s[case].astype("<f4").tofile(out / f"{case}.a0.f32")
    # Every case with both param sets, plus 8 -> 16 and 16 -> 8 bit output,
    # and --refine colors (plain alpha, estimated colors).
    jobs = [(case, pset, 0, "full") for case in a0s for pset in psets]
    jobs += [("big_rgb8", "default", 16, "full"), ("big_rgb16", "default", 8, "full")]
    jobs += [("big_rgb8", "default", 0, "colors"), ("big_rgba", "alt", 0, "colors")]
    lines = []
    for case, pset, bits, mode in jobs:
        src = reference.decode(files[case])
        alpha, F, aq = refine_ref.refine(src, a0s[case], psets[pset], out_bits=bits or None,
                                         plain_alpha=mode == "colors")
        tag = f"{case}_{pset}" + (f"_d{bits}" if bits else "") + ("" if mode == "full" else f"_{mode}")
        alpha.astype("<f4").tofile(out / f"{tag}.alpha.f32")
        reference.write_png(out / f"{tag}.png", refine_ref.compose(src, F, aq, bits or None))
        lines.append(f"{case} {files[case].relative_to(out)} {pset} {bits} {mode}")
    return lines


def synthetic_cases(out: Path, with_a0: bool) -> None:
    syn = out / "synthetic"
    subprocess.run([sys.executable, str(TOOLS / "make_synthetic.py"), str(syn)], check=True, capture_output=True)
    (out / "model_image").mkdir(exist_ok=True)
    for p in sorted(syn.iterdir()):
        write_pnm(out / "model_image" / f"{p.stem}.ppm", np.asarray(reference.model_image(reference.decode(p))))
    if not with_a0:
        return
    for d in ("a0", "nobg", "refined"):
        (out / d).mkdir(exist_ok=True)
    params = reference.load_params()
    model = None
    for p in sorted(syn.iterdir()):
        cache = reference.a0_cache_path(p)
        if cache.exists():
            a0 = np.load(cache)
        else:
            model = model or pinned_model.load_model()
            a0 = pinned_model.run_model(model, reference.model_input(reference.decode(p)))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, a0)
        a0.astype("<f4").tofile(out / "a0" / f"{p.stem}.f32")
        src = reference.decode(p)
        _, _, aq = refine_ref.refine(src, a0, params, no_refine=True)
        write_pnm(out / "nobg" / f"{p.stem}.alpha.pgm", aq)
        _, F, aq = refine_ref.refine(src, a0, params)
        reference.write_png(out / "refined" / f"{p.stem}.png", refine_ref.compose(src, F, aq))


def stamp(with_a0: bool) -> str:
    h = hashlib.sha256()
    for f in ("make_golden.py", "pinned_model.py", "reference.py", "refine_ref.py", "make_synthetic.py",
              "MODEL.lock"):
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
    (args.out / "refine").mkdir()
    (args.out / "refine" / "cases.txt").write_text("\n".join(refine_cases(args.out / "refine")) + "\n")
    synthetic_cases(args.out, args.a0)
    marker.write_text(stamp(args.a0))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
