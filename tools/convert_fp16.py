#!/usr/bin/env python3
"""Make the FP16 copy of the exported model, for the CUDA provider.

Weights and activations become float16; the input and output stay float32, so
bgremove feeds it exactly like the FP32 model. TensorRT doesn't use this file:
its FP16 flag converts the FP32 model itself.

The FP32 file has to match onnx_sha256 in tools/MODEL.lock. The conversion is
onnxruntime.transformers.float16 from the pinned onnxruntime wheel, with its
default list of ops kept in FP32. The copy's name and SHA-256 go into
MODEL.lock as onnx_fp16_file and onnx_fp16_sha256. Whether FP16 is good enough
is a separate check, tools/fp16_parity.py. --variant lite uses the lite_ keys.

    convert_fp16.py [--variant general|lite] [--model FP32_FILE] [--check-only]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

import common


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=common.VARIANTS, default="general")
    ap.add_argument("--model", type=Path, help="default: work/models/birefnet_VARIANT_1024.onnx")
    ap.add_argument("--out", type=Path, help="default: MODEL_fp16.onnx next to the FP32 file")
    ap.add_argument("--check-only", action="store_true", help="hash an existing copy against MODEL.lock")
    args = ap.parse_args()
    key = lambda k: common.lock_key(k, args.variant)
    args.model = args.model or common.WORK_DIR / "models" / f"birefnet_{args.variant}_1024.onnx"
    out = args.out or args.model.with_name(args.model.stem + "_fp16.onnx")
    lock = common.read_lock()

    if args.check_only:
        digest = common.file_sha256(out)
        print(f"{out}: sha256 {digest}")
        if digest != lock.get(key("onnx_fp16_sha256")):
            print(f"error: MODEL.lock has {key('onnx_fp16_sha256')} {lock.get(key('onnx_fp16_sha256'))}",
                  file=sys.stderr)
            return 1
        return 0

    digest = common.file_sha256(args.model)
    if digest != lock.get(key("onnx_sha256")):
        print(f"error: {args.model} has sha256 {digest}, MODEL.lock says {lock.get(key('onnx_sha256'))}",
              file=sys.stderr)
        return 1
    model = convert_float_to_float16(onnx.load(str(args.model)), keep_io_types=True)
    onnx.save(model, str(out))
    digest = common.file_sha256(out)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, sha256 {digest}")
    common.write_lock_value(key("onnx_fp16_file"), out.name)
    common.write_lock_value(key("onnx_fp16_sha256"), digest)
    print(f"updated {common.MODEL_LOCK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
