#!/usr/bin/env python3
"""Fetch the pinned BiRefNet from Hugging Face and export it to ONNX.

    export_onnx.py OUT.onnx

CMake runs this once per build tree to make the model the app bundles. It
downloads hf_repo at hf_revision from tools/MODEL.lock into the Hugging Face
cache, checks model.safetensors against hf_weights_sha256, loads the weights
in FP32 on the CPU and exports a fixed 1x3x1024x1024 float32 input to the last
decoder output as logits (the caller applies the sigmoid).

BiRefNet's decoder uses torchvision's deform_conv2d, which the exporter can't
write out of the box, so a custom symbolic maps it to ONNX DeformConv at
opset 19, which ONNX Runtime runs natively. It uses the TorchScript exporter
(dynamo=False), which is why torch is pinned.

The result is written to OUT.onnx.partial and renamed when the export is done,
so an interrupted build doesn't leave a half-written model behind. If its
SHA-256 isn't onnx_sha256 from the lock file, that's printed as a warning: the
reference export was made on macOS, and other platforms may not give the same
bytes.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import common

OPSET = 19


def register_deform_conv_symbolic() -> None:
    from torch.onnx import register_custom_op_symbolic
    from torch.onnx.symbolic_helper import parse_args

    @parse_args("v", "v", "v", "v", "v", "i", "i", "i", "i", "i", "i", "i", "i", "b")
    def deform_conv(g, x, weight, offset, mask, bias, stride_h, stride_w, pad_h, pad_w,
                    dil_h, dil_w, groups, offset_groups, use_mask):
        inputs = [x, weight, offset, bias] + ([mask] if use_mask else [])
        return g.op("DeformConv", *inputs, strides_i=[stride_h, stride_w],
                    pads_i=[pad_h, pad_w, pad_h, pad_w], dilations_i=[dil_h, dil_w],
                    group_i=groups, offset_group_i=offset_groups)

    register_custom_op_symbolic("torchvision::deform_conv2d", deform_conv, OPSET)


def check_weights(lock: dict[str, str]) -> None:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(lock["hf_repo"], "model.safetensors", revision=lock["hf_revision"])
    digest = common.file_sha256(path)
    if digest != lock["hf_weights_sha256"]:
        sys.exit(f"export_onnx.py: {path} has SHA-256 {digest}, expected {lock['hf_weights_sha256']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    lock = common.read_lock()

    import torch

    class LastOutput(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.m = model  # the name shows up in the graph, keep it short

        def forward(self, x):
            return self.m(x)[-1]

    # Tracing BiRefNet warns about every Python-side shape check; the input
    # size is fixed, so none of them matter.
    warnings.simplefilter("ignore")
    print(f"fetching {lock['hf_repo']} at {lock['hf_revision'][:12]} from Hugging Face", flush=True)
    check_weights(lock)
    model = common.load_model("cpu")

    print(f"exporting to {args.out}", flush=True)
    t0 = time.perf_counter()
    register_deform_conv_symbolic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    x = torch.zeros(1, 3, common.MODEL_SIZE, common.MODEL_SIZE)
    with torch.inference_mode():
        torch.onnx.export(LastOutput(model).eval(), (x,), str(partial), dynamo=False, opset_version=OPSET,
                          input_names=["input"], output_names=["logits"], do_constant_folding=True)
    partial.replace(args.out)
    digest = common.file_sha256(args.out)
    print(f"exported in {time.perf_counter() - t0:.0f} s, {args.out.stat().st_size / 1e6:.0f} MB, "
          f"SHA-256 {digest}")
    if digest != lock["onnx_sha256"]:
        print(f"export_onnx.py: warning: that isn't the reference export's SHA-256, {lock['onnx_sha256']}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
