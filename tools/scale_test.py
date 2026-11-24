#!/usr/bin/env python3
"""Time the CLI on 1, 12 and 50 MP images and check output size and peak memory.

The test images are make_synthetic scenes rendered small and upscaled, so
writing them doesn't take gigabytes of NumPy temporaries. Each run uses
--timings; the table shows the stage times, peak RSS and peak VRAM, and the
script fails if an output's size doesn't match its input, peak RSS reaches 8 GB
or peak VRAM reaches 6 GB.

    scale_test.py --exe build/bgremove --model work/models/birefnet_general_1024.onnx [--device cuda]

With --batch N it instead makes N different 12 MP images, runs them as one
batch (one session, the next image decoded during inference) and then one at
a time, and reports both. The per-image time is everything but session
creation, on the batch's warm session; the spec wants its median under 3 s on
the GPU and 30 s on the CPU.

    scale_test.py --exe build/bgremove --model ... --batch 10
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import common
from make_synthetic import scene

PEAK_RSS_LIMIT_MB = 8 * 1024
PEAK_VRAM_LIMIT_MB = 6 * 1024


def test_image(path: Path, megapixels: float, seed: int = 31) -> tuple[int, int]:
    w = int(round(math.sqrt(megapixels * 1e6 * 3 / 2)))
    h = int(round(w * 2 / 3))
    if not path.exists():
        small = scene(max(64, w // 4), max(64, h // 4), seed=seed)
        im = Image.fromarray(np.floor(small * 255 + 0.5).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        im.save(path, quality=92)
    return w, h


def timings(stderr: str) -> list[dict]:
    return [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]


def batch_test(args, common_args: list[str]) -> int:
    src_dir, out_dir = args.out / "batch_in", args.out / "batch_out"
    src_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.batch):
        test_image(src_dir / f"scene12_{i:02d}.jpg", 12, seed=100 + i)

    t0 = time.perf_counter()
    r = subprocess.run([str(args.exe), str(src_dir), "-o", str(out_dir), *common_args], capture_output=True, text=True)
    batch_wall = time.perf_counter() - t0
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return 1
    runs = timings(r.stderr)
    load_ms = runs[0]["model_load_ms"]
    per_image = [t["total_ms"] - t["model_load_ms"] for t in runs]

    single_wall, single_per_image = 0.0, []
    for p in sorted(src_dir.iterdir()):
        t0 = time.perf_counter()
        r = subprocess.run([str(args.exe), str(p), "-o", str(out_dir / f"single_{p.stem}.png"), *common_args],
                           capture_output=True, text=True)
        single_wall += time.perf_counter() - t0
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            return 1
        t = timings(r.stderr)[-1]
        single_per_image.append(t["total_ms"] - t["model_load_ms"])

    limit = 30000 if runs[0]["device"] == "cpu" else 3000
    median = statistics.median(per_image)
    n = args.batch
    print(f"device {runs[0]['device']}, {args.precision}, {n} images of 12 MP")
    print("| run | wall s | per image s | session creation s | median per image, warm, ms |")
    print("|---|---|---|---|---|")
    print(f"| batch | {batch_wall:.1f} | {batch_wall / n:.2f} | {load_ms / 1e3:.1f} | {median:.0f} |")
    print(f"| one at a time | {single_wall:.1f} | {single_wall / n:.2f} | - | {statistics.median(single_per_image):.0f} |")
    print(f"batch per image without session creation: {(batch_wall - load_ms / 1e3) / n:.2f} s; "
          f"peak RSS {max(t['peak_rss_mb'] for t in runs):.0f} MB, peak VRAM {max(t['peak_vram_mb'] for t in runs):.0f} MB")
    ok = median < limit
    print("PASS" if ok else f"FAIL: the median is over {limit / 1e3:g} s")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "tensorrt"])
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--sizes", type=float, nargs="+", default=[1, 12, 50], metavar="MP")
    ap.add_argument("--out", type=Path, default=common.WORK_DIR / "scale")
    ap.add_argument("--batch", type=int, default=0, metavar="N", help="time a batch of N 12 MP images instead")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    common_args = ["--model", str(args.model), "--overwrite", "--timings", "--device", args.device,
                   "--precision", args.precision]
    if args.batch:
        return batch_test(args, common_args)

    runs = []
    for mp in args.sizes:
        src = args.out / f"scene_{mp:g}mp.jpg"
        w, h = test_image(src, mp)
        variants = [("png", []), ("tiff 16-bit", ["--depth", "16"])] if mp >= 50 else [("png", [])]
        for label, extra in variants:
            ext = ".tif" if "tiff" in label else ".png"
            out = args.out / f"scene_{mp:g}mp_nobg{ext}"
            cmd = [str(args.exe), str(src), "-o", str(out), *common_args, *extra]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stderr, file=sys.stderr)
                return 1
            t = json.loads(r.stderr.strip().splitlines()[-1])
            size = Image.open(out).size
            runs.append((f"{mp:g} MP {label}", (w, h), size, t))

    keys = ["decode_ms", "preprocess_ms", "model_load_ms", "inference_ms", "alpha_ms", "foreground_ms",
            "compose_encode_ms", "total_ms", "peak_rss_mb", "peak_vram_mb"]
    print(f"device {runs[0][3]['device']}, {args.precision}")
    print("| run | size | " + " | ".join(k.replace("_ms", " ms").replace("_mb", " MB") for k in keys) + " |")
    print("|---" * (len(keys) + 2) + "|")
    ok = True
    for name, size, out_size, t in runs:
        ok &= size == out_size and t["peak_rss_mb"] < PEAK_RSS_LIMIT_MB and t["peak_vram_mb"] < PEAK_VRAM_LIMIT_MB
        print(f"| {name} | {size[0]}x{size[1]} | " + " | ".join(f"{t[k]:.0f}" for k in keys) + " |")
    print("PASS" if ok else "FAIL: an output size is wrong, peak RSS reached 8 GB or peak VRAM 6 GB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
