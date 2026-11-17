"""Manifest-based dataset loading.

A manifest is a CSV with the columns image,alpha,fg (fg may be empty).
Relative paths are relative to the manifest file. A manifest argument can
also be given relative to $BGREMOVE_DATA.
"""
from __future__ import annotations

import csv
import os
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


def resolve_manifest(name: str) -> Path:
    p = Path(name)
    root = os.environ.get("BGREMOVE_DATA")
    if not p.exists() and root and (Path(root) / p).exists():
        return Path(root) / p
    if not p.exists():
        raise FileNotFoundError(f"manifest not found: {name} (BGREMOVE_DATA={root})")
    return p


def read_manifest(path: str | os.PathLike) -> list[Sample]:
    path = resolve_manifest(str(path))
    base = path.parent
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = {"image", "alpha"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        samples = []
        for row in reader:
            fg = (row.get("fg") or "").strip()
            samples.append(Sample(base / row["image"], base / row["alpha"], base / fg if fg else None))
    return samples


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


def load_fg_gt(path: Path) -> np.ndarray:
    s = common.decode(path)
    F = s.pixels.astype(np.float32) / np.float32(s.maxval)
    return np.repeat(F, 3, axis=2) if F.shape[2] == 1 else F


def fake_a0(alpha_gt: np.ndarray, seed: int = 0) -> np.ndarray:
    """Something A0-shaped for dry runs: the GT squashed to 1024x1024, blurred and noisy."""
    im = Image.fromarray(np.floor(alpha_gt * 255 + 0.5).astype(np.uint8))
    im = im.resize((common.MODEL_SIZE, common.MODEL_SIZE), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
    a = np.asarray(im, np.float32) / 255
    a += np.random.default_rng(seed).normal(0, 0.02, a.shape).astype(np.float32)
    return np.clip(a, 0, 1)


def get_a0(sample: Sample, fake_if_missing: bool = False) -> np.ndarray:
    p = common.a0_cache_path(sample.image)
    if p.exists():
        return np.load(p)
    if fake_if_missing:
        return fake_a0(load_alpha_gt(sample.alpha))
    return common.load_cached_a0(sample.image)


def load_sample(sample: Sample, fake_a0_if_missing: bool = False):
    """Decoded image, GT alpha and A0 for one manifest row."""
    src = common.decode(sample.image)
    gt = load_alpha_gt(sample.alpha)
    if gt.shape != (src.height, src.width):
        raise ValueError(f"{sample.alpha} is {gt.shape[1]}x{gt.shape[0]}, "
                         f"but {sample.image} is {src.width}x{src.height}")
    return src, gt, get_a0(sample, fake_a0_if_missing)


def parallel_map(fn, items, jobs: int) -> list:
    if jobs <= 1:
        return [fn(x) for x in items]
    from multiprocessing import Pool

    with Pool(jobs) as pool:
        return pool.map(fn, items)
