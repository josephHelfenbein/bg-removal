#!/usr/bin/env python3
"""Load the pinned weights and push one random 1x3x1024x1024 tensor through them."""
from __future__ import annotations

import argparse
import sys
import time

import torch

import common


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "mps"])
    device = common.pick_device(ap.parse_args().device)

    lock = common.read_lock()
    model = common.load_model(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{lock['hf_repo']}@{lock['hf_revision']} on {device}: {n_params / 1e6:.1f}M parameters")

    x = torch.randn(1, 3, common.MODEL_SIZE, common.MODEL_SIZE, generator=torch.Generator().manual_seed(0))
    t0 = time.perf_counter()
    a = common.run_model(model, x, device)
    print(f"forward pass {time.perf_counter() - t0:.1f}s, output {a.shape} {a.dtype}")
    if a.shape != (common.MODEL_SIZE, common.MODEL_SIZE):
        print("error: expected a 1024x1024 output", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
