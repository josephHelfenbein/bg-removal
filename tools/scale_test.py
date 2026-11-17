#!/usr/bin/env python3
"""Time the CLI on 1, 12 and 50 MP images and check output size and peak memory.

The test images are make_synthetic scenes rendered small and upscaled, so
writing them doesn't take gigabytes of NumPy temporaries. Each run uses
--timings; the table shows the stage times and peak RSS, and the script fails
if an output's size doesn't match its input or peak RSS reaches 8 GB.

    scale_test.py --exe build/bgremove --model work/models/birefnet_general_1024.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import common
from make_synthetic import scene

PEAK_RSS_LIMIT_MB = 8 * 1024


def test_image(path: Path, megapixels: float) -> tuple[int, int]:
    w = int(round(math.sqrt(megapixels * 1e6 * 3 / 2)))
    h = int(round(w * 2 / 3))
    if not path.exists():
        small = scene(max(64, w // 4), max(64, h // 4), seed=31)
        im = Image.fromarray(np.floor(small * 255 + 0.5).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        im.save(path, quality=92)
    return w, h


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--sizes", type=float, nargs="+", default=[1, 12, 50], metavar="MP")
    ap.add_argument("--out", type=Path, default=common.WORK_DIR / "scale")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = []
    for mp in args.sizes:
        src = args.out / f"scene_{mp:g}mp.jpg"
        w, h = test_image(src, mp)
        variants = [("png", []), ("tiff 16-bit", ["--depth", "16"])] if mp >= 50 else [("png", [])]
        for label, extra in variants:
            ext = ".tif" if "tiff" in label else ".png"
            out = args.out / f"scene_{mp:g}mp_nobg{ext}"
            cmd = [str(args.exe), str(src), "-o", str(out), "--model", str(args.model), "--overwrite", "--timings",
                   *extra]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stderr, file=sys.stderr)
                return 1
            t = json.loads(r.stderr.strip().splitlines()[-1])
            size = Image.open(out).size
            runs.append((f"{mp:g} MP {label}", (w, h), size, t))

    keys = ["decode_ms", "preprocess_ms", "model_load_ms", "inference_ms", "alpha_ms", "foreground_ms",
            "compose_encode_ms", "total_ms", "peak_rss_mb"]
    print("| run | size | " + " | ".join(k.replace("_ms", " ms").replace("_mb", " MB") for k in keys) + " |")
    print("|---" * (len(keys) + 2) + "|")
    ok = True
    for name, size, out_size, t in runs:
        ok &= size == out_size and t["peak_rss_mb"] < PEAK_RSS_LIMIT_MB
        print(f"| {name} | {size[0]}x{size[1]} | " + " | ".join(f"{t[k]:.0f}" for k in keys) + " |")
    print("PASS" if ok else "FAIL: an output size is wrong or peak RSS reached 8 GB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
