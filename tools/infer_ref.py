#!/usr/bin/env python3
"""Reference FP32 inference with the pinned BiRefNet weights.

Computes A0 (1024x1024, sigmoid applied) for each image and caches it as
.npy, keyed by the file's SHA-256, so nothing downstream has to rerun the
model. Also writes an 8-bit preview of each A0.

    infer_ref.py IMAGE_OR_DIR_OR_MANIFEST... [--device auto|cpu|mps] [--force]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import common
import datasets

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def collect_inputs(items: list[str]) -> list[Path]:
    """Expand directories (not recursively) and manifest CSVs into image paths."""
    out = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS)
        elif p.suffix.lower() == ".csv":
            out += [s.image for s in datasets.read_manifest(p)]
        else:
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--preview-dir", type=Path, default=common.WORK_DIR / "previews")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"],
                    help="auto picks mps when it's available")
    ap.add_argument("--force", action="store_true", help="recompute cached results")
    args = ap.parse_args()

    paths = collect_inputs(args.inputs)
    if not paths:
        print("no input images", file=sys.stderr)
        return 2
    device = common.pick_device(args.device)
    model = None
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        t0 = time.perf_counter()
        cache = common.a0_cache_path(path)
        if cache.exists() and not args.force:
            a0, how = np.load(cache), "cached"
        else:
            if model is None:
                model = common.load_model(device)
            a0, how = common.run_model(model, common.model_input(common.decode(path)), device), device
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp.npy")
            np.save(tmp, a0)
            tmp.replace(cache)
        preview = args.preview_dir / f"{path.stem}_a0.png"
        Image.fromarray(np.floor(a0 * 255 + 0.5).astype(np.uint8)).save(preview)
        print(f"{path}: {how}, {time.perf_counter() - t0:.2f}s, mean {a0.mean():.4f} "
              f"-> {cache.name}, {preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
