#!/usr/bin/env python3
"""Grid search for the refinement settings (spec section 7), using cached A0.

The grid has 160 runs:

    radius_1024       2, 4, 8, 16
    eps               1e-6 ... 1e-2 in steps of x10
    tau0 = tau1       0, 1/255, 4/255, 0.02
    subsample_factor  auto, 1

The fallback to the plain upsampled alpha and the soft pass for hair
(fallback*, soft_*, contrast_*, band_radius, softness_*) aren't searched;
every run uses what params.json says.

Each run is scored by mean(MAD / MAD_base, Grad / Grad_base), where the base
is --no-refine and the metrics are averaged over the images. Lowest score
wins. Scores that agree to 4 decimals count as a tie; the cheaper setting
(auto subsampling) takes it, then grid order.

With the alpha settings fixed, the foreground method is picked on the
images that have a ground-truth foreground. Blur fusion with the fixed
90/6 boxes is compared with boxes scaled by long side / 1024, and the lower
fgMSE wins. Multi-level then has to beat that by more than 10% to replace
it.

The winners go to params/params.json, and every run goes to
OUT_DIR/runs.csv. --dry-run fakes A0 for images that have no cached one and
writes its params.json to OUT_DIR instead of params/.

    tune.py MANIFEST [--jobs N] [--out-dir DIR] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

import common
import datasets
import metrics
import refine_ref as rr

GRID = list(itertools.product(
    [0, 1],                        # subsample_factor, 0 = auto
    [2, 4, 8, 16],                 # radius_1024
    [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],  # eps
    [0.0, 1 / 255, 4 / 255, 0.02],  # tau0 = tau1
))
ALPHA_METRICS = ("mad", "mse", "grad")
MULTILEVEL_MIN_GAIN = 0.10


def score_alpha(alpha, src, gt) -> dict[str, float]:
    pred = rr.quantize_alpha(alpha, src.maxval).astype(np.float64) / src.maxval
    return {"mad": metrics.mad(pred, gt), "mse": metrics.mse(pred, gt), "grad": metrics.grad(pred, gt)}


def grid_for_image(sample: datasets.Sample, params: dict, fake_a0: bool) -> dict:
    src, gt, a0 = datasets.load_sample(sample, fake_a0)
    I = rr.guide_image(src)
    long_side = max(src.height, src.width)
    base = score_alpha(rr.refine_alpha(src, a0, dict(params, tau0=0, tau1=0), plain_alpha=True), src, gt)

    # The filter only depends on (s, r, eps), and on small images auto and
    # s=1 come out the same, so cache it and apply each tau to the result.
    filtered = {}
    runs = []
    for sub, r1024, eps, tau in GRID:
        p = dict(params, subsample_factor=sub, radius_1024=r1024)
        s = rr.subsample_factor(p, long_side)
        r = rr.radius_at_scale(p, long_side, s)
        if (s, r, eps) not in filtered:
            filtered[s, r, eps] = rr.guided_alpha(I, a0, dict(p, eps=eps), long_side)
        alpha = rr.apply_source_alpha_and_snap(filtered[s, r, eps], src.alpha, src.maxval, tau, tau)
        runs.append(score_alpha(alpha, src, gt))
    return {"base": base, "runs": runs}


def foreground_for_image(sample: datasets.Sample, params: dict, fake_a0: bool) -> dict:
    src, gt, a0 = datasets.load_sample(sample, fake_a0)
    F_gt = datasets.load_fg_gt(sample.fg)
    I = rr.guide_image(src)
    alpha = rr.refine_alpha(src, a0, params, I=I)
    aq = rr.quantize_alpha(alpha, src.maxval)
    band = (aq > 0) & (aq < src.maxval)
    long_side = max(src.height, src.width)
    out = {}
    for name, method, scaled in [("blur_fixed", "blur_fusion", False),
                                 ("blur_scaled", "blur_fusion", True),
                                 ("multilevel", "multilevel", False)]:
        sizes = rr.blur_sizes(dict(params, blur_sizes_scaled=scaled), long_side)
        t0 = time.perf_counter()
        out[name] = metrics.fg_mse(rr.foreground(I, alpha, band, method, sizes), F_gt, gt)
        out[name + "_seconds"] = time.perf_counter() - t0
    return out


def ratio(value: float, base: float) -> float:
    if base > 0:
        return value / base
    return 1.0 if value == 0 else float("inf")


def pick_best(rows: list[dict]) -> dict:
    return min(rows, key=lambda r: (round(r["score"], 4), r["subsample_factor"] != 0, r["index"]))


def pick_foreground(fg: dict[str, float]) -> tuple[str, bool]:
    scaled = fg["blur_scaled"] < fg["blur_fixed"]
    blur = fg["blur_scaled"] if scaled else fg["blur_fixed"]
    method = "multilevel" if fg["multilevel"] < (1 - MULTILEVEL_MIN_GAIN) * blur else "blur_fusion"
    return method, scaled


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--params", type=Path, default=common.PARAMS_JSON,
                    help="starting values, overwritten with the result unless --dry-run")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir or common.WORK_DIR / ("tune_dryrun" if args.dry_run else "tune")
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = datasets.read_manifest(args.manifest)
    params = common.load_params(args.params)
    t0 = time.perf_counter()
    per_image = datasets.parallel_map(
        partial(grid_for_image, params=params, fake_a0=args.dry_run), samples, args.jobs)

    base = {k: float(np.mean([p["base"][k] for p in per_image])) for k in ALPHA_METRICS}
    rows = []
    for i, (sub, r1024, eps, tau) in enumerate(GRID):
        m = {k: float(np.mean([p["runs"][i][k] for p in per_image])) for k in ALPHA_METRICS}
        score = (ratio(m["mad"], base["mad"]) + ratio(m["grad"], base["grad"])) / 2
        rows.append({"index": i, "subsample_factor": sub, "radius_1024": r1024, "eps": eps,
                     "tau0": tau, "tau1": tau, **m, "score": score})
    write_csv(out_dir / "runs.csv", rows)
    best = pick_best(rows)
    print(f"{len(samples)} images, {len(GRID)} runs, {time.perf_counter() - t0:.1f}s")
    print(f"no-refine: MAD x1e3 {base['mad'] * 1e3:.3f}, Grad /1e3 {base['grad'] / 1e3:.3f}")
    print(f"best: s={best['subsample_factor'] or 'auto'} r1024={best['radius_1024']} "
          f"eps={best['eps']:g} tau={best['tau0']:.4f} score={best['score']:.4f} "
          f"MAD x1e3 {best['mad'] * 1e3:.3f}, Grad /1e3 {best['grad'] / 1e3:.3f}")
    params.update({k: best[k] for k in ("subsample_factor", "radius_1024", "eps", "tau0", "tau1")})

    with_fg = [s for s in samples if s.fg]
    if with_fg:
        fg_rows = datasets.parallel_map(
            partial(foreground_for_image, params=params, fake_a0=args.dry_run), with_fg, args.jobs)
        write_csv(out_dir / "foreground.csv", [{"image": str(s.image), **r} for s, r in zip(with_fg, fg_rows)])
        fg = {k: float(np.mean([r[k] for r in fg_rows])) for k in fg_rows[0]}
        params["foreground"], params["blur_sizes_scaled"] = pick_foreground(fg)
        print("fgMSE x1e3: " + ", ".join(f"{k} {fg[k] * 1e3:.4f}"
                                         for k in ("blur_fixed", "blur_scaled", "multilevel"))
              + f" -> {params['foreground']}")
    else:
        print("no foregrounds in the manifest, leaving the foreground method alone")

    dst = out_dir / "params.json" if args.dry_run else args.params
    dst.write_text(json.dumps(params, indent=2) + "\n")
    print(f"wrote {dst} and {out_dir / 'runs.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
