#!/usr/bin/env python3
"""Check FP16 against FP32 on the GPU providers, by MAD against ground truth.

For each provider, runs bgremove over the manifest in FP32 and FP16, scores
both with eval.py's metrics and fails if the FP16 mean MAD is more than 2% off
FP32's, the spec's limit. CUDA runs the FP16 copy from tools/convert_fp16.py;
TensorRT uses its FP16 flag on the FP32 model.

    fp16_parity.py MANIFEST --exe build/bgremove --model work/models/birefnet_general_1024.onnx \\
        [--model-fp16 work/models/birefnet_general_1024_fp16.onnx] [--devices tensorrt cuda]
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

TOLERANCE = 0.02


def run(exe: Path, samples, out: Path, model: Path, device: str, precision: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for s in samples:
        subprocess.run([str(exe), str(s.image), "-o", str(out / f"{s.image.stem}_nobg.png"), "--model", str(model),
                        "--device", device, "--precision", precision, "--overwrite"],
                       check=True, stderr=subprocess.DEVNULL)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="the FP32 model")
    ap.add_argument("--model-fp16", type=Path, help="the FP16 copy (default: MODEL_fp16.onnx)")
    ap.add_argument("--devices", nargs="+", default=["tensorrt", "cuda"], choices=["tensorrt", "cuda"])
    ap.add_argument("--out", type=Path, default=common.WORK_DIR / "fp16_parity")
    args = ap.parse_args()
    fp16_model = args.model_fp16 or args.model.with_name(args.model.stem + "_fp16.onnx")

    samples = datasets.read_manifest(args.manifest)
    results, ok = {}, True
    for device in args.devices:
        for precision in ("fp32", "fp16"):
            model = fp16_model if device == "cuda" and precision == "fp16" else args.model
            d = args.out / f"{device}_{precision}"
            run(args.exe, samples, d, model, device, precision)
            rows = [evaluation.evaluate_prediction(s, d, True) for s in samples]
            results[f"{device} {precision}"] = evaluation.mean_metrics(rows)
    print(f"{args.manifest}: {len(samples)} images")
    print(evaluation.markdown_table(results))
    for device in args.devices:
        mad32, mad16 = results[f"{device} fp32"]["mad"], results[f"{device} fp16"]["mad"]
        rel = abs(mad16 - mad32) / mad32
        ok &= rel <= TOLERANCE
        print(f"  {device}: {metrics.REPORT_LABEL['mad']} FP32 {mad32 * 1e3:.6f}, FP16 {mad16 * 1e3:.6f}, "
              f"off by {rel:.2%}" + ("" if rel <= TOLERANCE else "  <- over 2%"))
    print("PASS" if ok else "FAIL: FP16 MAD is more than 2% from FP32")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
