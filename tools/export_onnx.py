#!/usr/bin/env python3
"""Export the pinned weights to ONNX and check it against PyTorch.

Input is a fixed 1x3x1024x1024 float32 tensor. The output is the last
decoder output as logits, and the caller applies the sigmoid.

BiRefNet's decoder uses torchvision's deform_conv2d, which the exporter
can't write out of the box. Two routes are tried, in this order:

    native  ONNX DeformConv (opset 19), via a custom symbolic
    dcx     deform_conv2d_onnx_exporter, which rebuilds it from Gather ops

A route only counts if ONNX Runtime's CPU provider can run the result. The
parity check runs both on CPU in FP32 and requires max |dA| < 1e-3 and
mean |dA| < 1e-4 over all images. If it passes, the SHA-256 goes into
tools/MODEL.lock. Tensor names are read back from the session. --variant lite
does the same for BiRefNet_lite, with the lite_ keys in MODEL.lock.

    export_onnx.py [--variant general|lite] [--route auto|native|dcx] [--parity IMAGES...] [--limit N]
                   [--parity-only]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common
from infer_ref import collect_inputs

MAX_DIFF = 1e-3
MEAN_DIFF = 1e-4


class LastOutput(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model  # the name shows up in the graph, keep it short

    def forward(self, x):
        return self.m(x)[-1]


def register_deform_conv_symbolic(opset: int) -> None:
    from torch.onnx import register_custom_op_symbolic
    from torch.onnx.symbolic_helper import parse_args

    @parse_args("v", "v", "v", "v", "v", "i", "i", "i", "i", "i", "i", "i", "i", "b")
    def deform_conv(g, x, weight, offset, mask, bias, stride_h, stride_w, pad_h, pad_w,
                    dil_h, dil_w, groups, offset_groups, use_mask):
        inputs = [x, weight, offset, bias] + ([mask] if use_mask else [])
        return g.op("DeformConv", *inputs, strides_i=[stride_h, stride_w],
                    pads_i=[pad_h, pad_w, pad_h, pad_w], dilations_i=[dil_h, dil_w],
                    group_i=groups, offset_group_i=offset_groups)

    register_custom_op_symbolic("torchvision::deform_conv2d", deform_conv, opset)


def export(model, out: Path, route: str) -> int:
    if route == "native":
        opset = 19
        register_deform_conv_symbolic(opset)
    else:
        import deform_conv2d_onnx_exporter

        opset = 17
        deform_conv2d_onnx_exporter.register_deform_conv2d_onnx_op()
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(1, 3, common.MODEL_SIZE, common.MODEL_SIZE)
    with torch.inference_mode():
        torch.onnx.export(LastOutput(model).eval(), (x,), str(out), dynamo=False, opset_version=opset,
                          input_names=["input"], output_names=["logits"], do_constant_folding=True)
    return opset


def ort_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.add_session_config_entry("session.use_deterministic_compute", "1")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def ort_alpha(sess, x: np.ndarray) -> np.ndarray:
    logits = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    return (1 / (1 + np.exp(-logits[0, 0].astype(np.float64)))).astype(np.float32)


def try_route(model, out: Path, route: str):
    t0 = time.perf_counter()
    opset = export(model, out, route)
    print(f"[{route}] exported opset {opset} in {time.perf_counter() - t0:.1f}s, "
          f"{out.stat().st_size / 1e6:.1f} MB")
    sess = ort_session(out)
    t0 = time.perf_counter()
    ort_alpha(sess, np.zeros((1, 3, common.MODEL_SIZE, common.MODEL_SIZE), np.float32))
    print(f"[{route}] ONNX Runtime CPU ran it in {time.perf_counter() - t0:.1f}s")
    return sess, opset


def check_parity(sess, model, images: list[Path]) -> bool:
    print(f"parity on {len(images)} images, torch CPU vs ORT CPU, both FP32:")
    worst, total, count = 0.0, 0.0, 0
    for p in images:
        x = common.model_input(common.decode(p))
        d = np.abs(ort_alpha(sess, x.numpy()).astype(np.float64) - common.run_model(model, x, "cpu"))
        worst, total, count = max(worst, d.max()), total + d.sum(), count + d.size
        print(f"  {p.name}: max {d.max():.3e}, mean {d.mean():.3e}")
    mean = total / count
    ok = worst < MAX_DIFF and mean < MEAN_DIFF
    print(f"overall: max {worst:.3e} (limit {MAX_DIFF:g}), mean {mean:.3e} (limit {MEAN_DIFF:g}): "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=common.VARIANTS, default="general")
    ap.add_argument("--out", type=Path, help="default: work/models/birefnet_VARIANT_1024.onnx")
    ap.add_argument("--route", choices=["auto", "native", "dcx"], default="auto")
    ap.add_argument("--parity", nargs="+", default=[str(common.WORK_DIR / "synthetic")],
                    help="images, directories or manifests")
    ap.add_argument("--min-images", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="only use the first N parity images")
    ap.add_argument("--parity-only", action="store_true", help="check an existing export")
    args = ap.parse_args()
    args.out = args.out or common.WORK_DIR / "models" / f"birefnet_{args.variant}_1024.onnx"
    key = lambda k: common.lock_key(k, args.variant)

    images = collect_inputs(args.parity)
    if args.limit:
        images = images[:args.limit]
    if len(images) < args.min_images:
        print(f"error: need at least {args.min_images} parity images, found {len(images)}", file=sys.stderr)
        return 2

    model = common.load_model("cpu", args.variant)
    if args.parity_only:
        sess = ort_session(args.out)
    else:
        sess = None
        for route in (["native", "dcx"] if args.route == "auto" else [args.route]):
            try:
                sess, opset = try_route(model, args.out, route)
                break
            except Exception as e:
                print(f"[{route}] failed: {type(e).__name__}: {str(e)[:500]}")
        if sess is None:
            print("error: no route gave a model that ONNX Runtime can run", file=sys.stderr)
            return 4

    print(args.out)
    for t in sess.get_inputs():
        print(f"  input  {t.name!r} {t.shape} {t.type}")
    for t in sess.get_outputs():
        print(f"  output {t.name!r} {t.shape} {t.type}")
    if not check_parity(sess, model, images):
        return 1

    digest = common.file_sha256(args.out)
    print(f"sha256 {digest}")
    if args.parity_only:
        locked = common.read_lock().get(key("onnx_sha256"))
        if digest != locked:
            print(f"error: MODEL.lock has sha256 {locked}", file=sys.stderr)
            return 1
        return 0
    for k, value in [("onnx_file", args.out.name), ("onnx_route", route),
                     ("onnx_opset", str(opset)), ("onnx_sha256", digest)]:
        common.write_lock_value(key(k), value)
    print(f"updated {common.MODEL_LOCK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
