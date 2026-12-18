#!/usr/bin/env python3
"""Download the pinned BiRefNet from Hugging Face and convert it to ONNX.

    export_onnx.py OUT.onnx

CMake runs this the first time a build tree is configured. BiRefNet is only
published as PyTorch weights, and the app runs models with ONNX Runtime, so
the conversion happens here rather than shipping a 929 MB file in the repo.

The download is pinned to the revision in tools/MODEL.lock and checked
against the hash there. The ONNX file takes a 1x3x1024x1024 image and returns
the last decoder stage's logits; the app applies the sigmoid itself.

The output is written to OUT.onnx.partial first and renamed at the end, so an
interrupted build can't leave a half-written model that looks finished. If
the result's hash differs from the one in MODEL.lock, it's a warning, not an
error: the reference export was made on macOS, and another platform's
PyTorch may not produce the exact same bytes.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pinned_model

OPSET = 19  # the first ONNX version with DeformConv


def register_deform_conv_symbolic() -> None:
    """Teach the exporter about BiRefNet's deformable convolutions.

    PyTorch's exporter doesn't know torchvision's deform_conv2d. ONNX has an
    equivalent DeformConv op that ONNX Runtime runs natively, so this maps one
    to the other.
    """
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
    digest = pinned_model.file_sha256(path)
    if digest != lock["hf_weights_sha256"]:
        sys.exit(f"export_onnx.py: {path} has SHA-256 {digest}, expected {lock['hf_weights_sha256']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    lock = pinned_model.read_lock()

    import torch

    # BiRefNet returns one output per decoder stage; only the last, finest one
    # is used, so the exported graph returns just that.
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
    model = pinned_model.load_model()

    print(f"exporting to {args.out}", flush=True)
    t0 = time.perf_counter()
    register_deform_conv_symbolic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    x = torch.zeros(1, 3, pinned_model.MODEL_SIZE, pinned_model.MODEL_SIZE)
    with torch.inference_mode():
        # dynamo=False: the older TorchScript exporter, the one the mapping
        # above works with. It's deprecated, which is one reason torch is
        # pinned in requirements.txt.
        torch.onnx.export(LastOutput(model).eval(), (x,), str(partial), dynamo=False, opset_version=OPSET,
                          input_names=["input"], output_names=["logits"], do_constant_folding=True)
    partial.replace(args.out)
    digest = pinned_model.file_sha256(args.out)
    print(f"exported in {time.perf_counter() - t0:.0f} s, {args.out.stat().st_size / 1e6:.0f} MB, "
          f"SHA-256 {digest}")
    if digest != lock["onnx_sha256"]:
        print(f"export_onnx.py: warning: that isn't the reference export's SHA-256, {lock['onnx_sha256']}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
