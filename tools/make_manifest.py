#!/usr/bin/env python3
"""Build manifest CSVs for a dataset you have already downloaded and unpacked.

Images, alpha mattes and (optionally) foregrounds live in three directories
under ROOT. Each image is matched to its alpha/fg file by a key, which is the
image's file stem, or the first group of --key-regex applied to the stem.
The presets cover the usual layouts, and any of their values can be
overridden with flags:

  preset   --images             --alpha            --fg      --key-regex
  d646     Test/Image           Test/GT            Test/FG   ^(.*)_\\d+$
  aim500   original             mask
  am2k     validation/original  validation/mask
  generic  (set them yourself)

Manifests are written to ROOT/manifest_test.csv. With --split-tune K, K keys
go to manifest_tune.csv instead. For D646 the keys are foregrounds, so
--split-tune 10 gives 200 tuning and 800 test images. The keys are picked by
a seeded shuffle.

`fake` writes a few small synthetic composites with exact alpha and fg, for
dry runs.

P3M-500-NP is refused because the pinned weights were trained on it.

    make_manifest.py d646 $BGREMOVE_DATA/Distinctions-646 --split-tune 10
    make_manifest.py generic DIR --images im --alpha gt --fg fg
    make_manifest.py fake work/fake --count 3
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

import numpy as np

import common
from datasets import Sample, write_manifest

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")

PRESETS = {
    "d646": {"images": "Test/Image", "alpha": "Test/GT", "fg": "Test/FG", "key_regex": r"^(.*)_\d+$"},
    "aim500": {"images": "original", "alpha": "mask"},
    "am2k": {"images": "validation/original", "alpha": "validation/mask"},
    "generic": {},
}


def by_stem(d: Path) -> dict[str, Path]:
    if not d.is_dir():
        sys.exit(f"error: {d} is not a directory")
    return {p.stem: p for p in sorted(d.iterdir()) if p.suffix.lower() in IMAGE_EXTS}


def group_by_key(root: Path, images: str, alpha: str, fg: str | None, key_regex: str | None):
    alphas = by_stem(root / alpha)
    fgs = by_stem(root / fg) if fg else {}
    rx = re.compile(key_regex) if key_regex else None
    groups: dict[str, list[Sample]] = {}
    unmatched = 0
    for stem, img in by_stem(root / images).items():
        m = rx.match(stem) if rx else None
        key = m.group(1) if m else (None if rx else stem)
        if key not in alphas:
            unmatched += 1
            continue
        groups.setdefault(key, []).append(Sample(img, alphas[key], fgs.get(key)))
    if unmatched:
        print(f"warning: skipped {unmatched} images with no matching alpha", file=sys.stderr)
    return groups


def _to_u8(a: np.ndarray) -> np.ndarray:
    return np.floor(np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_fake(out: Path, count: int, seed: int = 0) -> list[Sample]:
    rng = np.random.default_rng(seed)
    for d in ("image", "alpha", "fg"):
        (out / d).mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(count):
        h, w = 240 + 16 * i, 320
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        cx, cy = rng.uniform(0.35, 0.65) * w, rng.uniform(0.35, 0.65) * h
        edge = 0.3 * h * (1 + 0.15 * np.sin(5 * np.arctan2(yy - cy, xx - cx) + i))
        alpha = np.clip((edge - np.hypot(xx - cx, yy - cy)) / 6 + 0.5, 0, 1)
        fg = np.stack([0.8 - 0.4 * yy / h, 0.3 + 0.4 * xx / w, np.full_like(xx, 0.2 + 0.2 * i)], -1)
        bg = 0.5 + 0.3 * np.sin(np.stack([xx / 7, yy / 11, (xx + yy) / 13], -1))
        image = fg * alpha[..., None] + bg * (1 - alpha[..., None])
        name = f"fake_{i:02d}.png"
        common.write_png(out / "image" / name, _to_u8(image))
        common.write_png(out / "alpha" / name, _to_u8(alpha))
        common.write_png(out / "fg" / name, _to_u8(fg))
        samples.append(Sample(out / "image" / name, out / "alpha" / name, out / "fg" / name))
    return samples


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preset", choices=[*PRESETS, "fake"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--images")
    ap.add_argument("--alpha")
    ap.add_argument("--fg")
    ap.add_argument("--key-regex")
    ap.add_argument("--split-tune", type=int, default=0, metavar="K")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count", type=int, default=3, help="number of fake images")
    args = ap.parse_args()

    if any(re.sub(r"[^a-z0-9]", "", part.lower()) == "p3m500np" for part in args.root.resolve().parts):
        print("error: P3M-500-NP is in the pinned model's training set (see tools/MODEL.lock)", file=sys.stderr)
        return 2

    if args.preset == "fake":
        samples = make_fake(args.root, args.count, args.seed)
        write_manifest(args.root / "manifest.csv", samples)
        print(f"{args.root / 'manifest.csv'}: {len(samples)} images")
        return 0

    layout = {"images": None, "alpha": None, "fg": None, "key_regex": None, **PRESETS[args.preset]}
    for k in layout:
        if getattr(args, k) is not None:
            layout[k] = getattr(args, k) or None
    if not layout["images"] or not layout["alpha"]:
        ap.error("--images and --alpha are required")
    groups = group_by_key(args.root, **layout)
    keys = sorted(groups)

    splits = {"test": keys}
    if args.split_tune:
        if args.split_tune >= len(keys):
            ap.error(f"only {len(keys)} keys, can't put {args.split_tune} in the tuning split")
        shuffled = keys[:]
        random.Random(args.seed).shuffle(shuffled)
        tune = set(shuffled[:args.split_tune])
        splits = {"tune": sorted(tune), "test": [k for k in keys if k not in tune]}
    for name, ks in splits.items():
        samples = [s for k in ks for s in groups[k]]
        path = args.root / f"manifest_{name}.csv"
        write_manifest(path, samples)
        print(f"{path}: {len(samples)} images, {len(ks)} keys")
    return 0


if __name__ == "__main__":
    sys.exit(main())
