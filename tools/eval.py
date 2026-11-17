#!/usr/bin/env python3
"""Score refined alpha (and optionally the --no-refine baseline) on a manifest.

Metrics are taken at full resolution on the alpha that would be written.
fgMSE is only reported when the manifest has foregrounds; it scores the
estimated foreground colors, not the composite. Only cached A0 is used.

With --predictions DIR it scores files that were already written instead
(<stem>_nobg.png, .webp or .tif for each image, from refine_ref.py or the C++
bgremove). fgMSE then uses the written colors, with the source color standing
in wherever alpha is 0, which is what the in-memory path scores too.

    eval.py MANIFEST [--with-baseline] [--no-refine] [--csv OUT] [--jobs N]
    eval.py MANIFEST --predictions DIR
"""
from __future__ import annotations

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np

import common
import datasets
import metrics
import refine_ref

METRICS = ["mad", "mse", "grad", "conn", "fg_mse"]


def evaluate(sample: datasets.Sample, params: dict, no_refine: bool, method: str | None,
             with_conn: bool, fake_a0: bool) -> dict:
    src, gt, a0 = datasets.load_sample(sample, fake_a0)
    _, F, aq = refine_ref.refine(src, a0, params, no_refine, method)
    F_gt = datasets.load_fg_gt(sample.fg) if sample.fg else None
    pred = aq.astype(np.float64) / src.maxval
    return {"image": str(sample.image), **metrics.all_metrics(pred, gt, F, F_gt, with_conn)}


def prediction_file(pred_dir: Path, image: Path) -> Path:
    for ext in (".png", ".webp", ".tif"):
        p = pred_dir / f"{image.stem}_nobg{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no output for {image} in {pred_dir}")


def evaluate_prediction(sample: datasets.Sample, pred_dir: Path, with_conn: bool) -> dict:
    src = common.decode(sample.image)
    gt = datasets.load_alpha_gt(sample.alpha)
    out = common.decode(prediction_file(pred_dir, sample.image))
    if out.alpha is None or out.pixels.shape[:2] != gt.shape:
        raise ValueError(f"{sample.image}: the output has no alpha or the wrong size")
    pred = out.alpha.astype(np.float64) / out.maxval
    color = out.pixels.astype(np.float32) / np.float32(out.maxval)
    if color.shape[2] == 1:
        color = np.repeat(color, 3, axis=2)
    F = np.where((out.alpha == 0)[..., None], refine_ref.guide_image(src), color)
    F_gt = datasets.load_fg_gt(sample.fg) if sample.fg else None
    return {"image": str(sample.image), **metrics.all_metrics(pred, gt, F, F_gt, with_conn)}


def mean_metrics(rows: list[dict]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS if k in rows[0]}


def markdown_table(results: dict[str, dict[str, float]]) -> str:
    keys = [k for k in METRICS if any(k in m for m in results.values())]
    lines = ["| setting | " + " | ".join(metrics.REPORT_LABEL[k] for k in keys) + " |",
             "|---" * (len(keys) + 1) + "|"]
    for name, m in results.items():
        r = metrics.report_row(m)
        lines.append(f"| {name} | " + " | ".join(f"{r[k]:.3f}" if k in r else "-" for k in keys) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--params", type=Path)
    ap.add_argument("--no-refine", action="store_true", help="score only the baseline")
    ap.add_argument("--with-baseline", action="store_true", help="score refined and baseline")
    ap.add_argument("--foreground", choices=["blur_fusion", "multilevel"])
    ap.add_argument("--no-conn", action="store_true", help="skip Conn, which is the slow one")
    ap.add_argument("--csv", type=Path, help="write per-image metrics (raw values)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fake-a0", action="store_true", help="use a fake A0 where none is cached")
    ap.add_argument("--predictions", type=Path, help="score the outputs in this directory")
    args = ap.parse_args()

    samples = datasets.read_manifest(args.manifest)
    params = common.load_params(args.params)
    if args.predictions:
        runs = {str(args.predictions): partial(evaluate_prediction, pred_dir=args.predictions,
                                               with_conn=not args.no_conn)}
    else:
        settings = {"refined": False, "no-refine": True}
        if args.no_refine:
            del settings["refined"]
        elif not args.with_baseline:
            del settings["no-refine"]
        runs = {name: partial(evaluate, params=params, no_refine=no_refine, method=args.foreground,
                              with_conn=not args.no_conn, fake_a0=args.fake_a0)
                for name, no_refine in settings.items()}

    results, rows = {}, []
    for name, fn in runs.items():
        per_image = datasets.parallel_map(fn, samples, args.jobs)
        results[name] = mean_metrics(per_image)
        rows += [{"setting": name, **r} for r in per_image]

    print(f"{args.manifest}: {len(samples)} images")
    print(markdown_table(results))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["setting", "image", *METRICS])
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
