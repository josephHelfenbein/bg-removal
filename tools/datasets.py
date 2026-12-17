"""Manifests and ground-truth alpha, for make_manifest.py and make_golden.py.

A manifest is a CSV with the columns image,alpha,fg (fg may be empty).
Relative paths are relative to the manifest file.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter

import common


@dataclass
class Sample:
    image: Path
    alpha: Path
    fg: Optional[Path]


def write_manifest(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base = path.parent.resolve()

    def rel(p: Optional[Path]) -> str:
        if p is None:
            return ""
        p = p.resolve()
        return str(p.relative_to(base)) if p.is_relative_to(base) else str(p)

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "alpha", "fg"])
        w.writerows([rel(s.image), rel(s.alpha), rel(s.fg)] for s in samples)


def load_alpha_gt(path: Path) -> np.ndarray:
    """Ground-truth alpha as float64 in [0, 1]. Color mattes use the first channel."""
    s = common.decode(path)
    return s.pixels[..., 0].astype(np.float64) / s.maxval


def fake_a0(alpha_gt: np.ndarray, seed: int = 0) -> np.ndarray:
    """Something A0-shaped for dry runs: the GT squashed to 1024x1024, blurred and noisy."""
    im = Image.fromarray(np.floor(alpha_gt * 255 + 0.5).astype(np.uint8))
    im = im.resize((common.MODEL_SIZE, common.MODEL_SIZE), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    a = np.asarray(im, np.float32) / 255
    a += np.random.default_rng(seed).normal(0, 0.02, a.shape).astype(np.float32)
    return np.clip(a, 0, 1)
