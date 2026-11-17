#!/usr/bin/env python3
"""Check the C++ bgremove against the Python reference on a manifest.

Runs refine_ref (on the cached A0) and the bgremove binary on every image,
scores both sets of outputs with eval.py's metrics, and fails if any mean
metric differs by more than 1% (the Phase 3 exit criterion).

    parity_cpp.py MANIFEST --exe build/bgremove --model work/models/birefnet_general_1024.onnx
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import common
import datasets
import eval as evaluation
import metrics
import refine_ref

TOLERANCE = 0.01


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=common.WORK_DIR / "parity")
    args = ap.parse_args()

    samples = datasets.read_manifest(args.manifest)
    missing = [s.image for s in samples if not common.a0_cache_path(s.image).exists()]
    if missing:
        subprocess.run([sys.executable, str(common.TOOLS_DIR / "infer_ref.py"), *map(str, missing)], check=True)

    py_dir, cpp_dir = args.out / "python", args.out / "cpp"
    py_dir.mkdir(parents=True, exist_ok=True)
    cpp_dir.mkdir(parents=True, exist_ok=True)
    params = common.load_params()
    for s in samples:
        src = common.decode(s.image)
        _, F, aq = refine_ref.refine(src, common.load_cached_a0(s.image), params)
        common.write_png(py_dir / f"{s.image.stem}_nobg.png", refine_ref.compose(src, F, aq),
                         icc=src.icc, level=params["png_level"])
        subprocess.run([str(args.exe), str(s.image), "-o", str(cpp_dir / f"{s.image.stem}_nobg.png"),
                        "--model", str(args.model), "--overwrite"], check=True)

    results = {}
    for name, d in (("python", py_dir), ("c++", cpp_dir)):
        rows = [evaluation.evaluate_prediction(s, d, True) for s in samples]
        results[name] = evaluation.mean_metrics(rows)
    print(f"{args.manifest}: {len(samples)} images")
    print(evaluation.markdown_table(results))

    ok = True
    for k, py in results["python"].items():
        cpp = results["c++"][k]
        rel = abs(cpp - py) / abs(py) if py else (0.0 if cpp == py else float("inf"))
        ok &= rel <= TOLERANCE
        print(f"  {metrics.REPORT_LABEL[k]:<11} {py:.6e} vs {cpp:.6e}, off by {rel:.2e}"
              + ("" if rel <= TOLERANCE else "  <- over 1%"))
    print("PASS" if ok else "FAIL: some metric differs by more than 1%")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
