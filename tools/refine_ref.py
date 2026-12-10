#!/usr/bin/env python3
"""Reference refine (spec section 5), run on A0 cached by infer_ref.py.

Fast guided filter on the full-res image (with the fallback to the plain
upsampled alpha and the soft pass for hair if params ask for them), source
alpha and snapping, foreground colors in the edge band, then compose and
write a PNG.

    refine_ref.py IMAGE... -o OUT_DIR [--refine full|colors|none] [--no-refine]
                  [--foreground multilevel] [--depth 16]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

import common

STRIP_ROWS = 256


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def _lerp_rows(a: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Linearly interpolate rows of `a` at (clamped) positions ys."""
    ys = np.clip(ys, 0.0, a.shape[0] - 1)
    y0 = np.floor(ys).astype(np.int64)
    y1 = np.minimum(y0 + 1, a.shape[0] - 1)
    wy = (ys - y0).astype(np.float32).reshape((-1,) + (1,) * (a.ndim - 1))
    return a[y0] * (1 - wy) + a[y1] * wy


def bilinear_sample(a: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    rows = _lerp_rows(a, ys)
    return np.swapaxes(_lerp_rows(np.swapaxes(rows, 0, 1), xs), 0, 1)


def bilinear_resize(a: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Plain bilinear resize (no antialiasing), pixel centers at +0.5."""
    ys = (np.arange(out_h) + 0.5) * (a.shape[0] / out_h) - 0.5
    xs = (np.arange(out_w) + 0.5) * (a.shape[1] / out_w) - 0.5
    return bilinear_sample(a, ys, xs).astype(np.float32)


def box_downsample(a: np.ndarray, s: int) -> np.ndarray:
    """Average s x s blocks. Blocks cut off by the edge average what they have."""
    if s == 1:
        return a.astype(np.float32)
    h, w = a.shape[:2]
    hh, ww = -(-h // s), -(-w // s)
    pad = [(0, hh * s - h), (0, ww * s - w)] + [(0, 0)] * (a.ndim - 2)
    sums = np.pad(a.astype(np.float64), pad).reshape(hh, s, ww, s, *a.shape[2:]).sum(axis=(1, 3))
    counts = np.pad(np.ones((h, w)), pad[:2]).reshape(hh, s, ww, s).sum(axis=(1, 3))
    if a.ndim == 3:
        counts = counts[..., None]
    return (sums / counts).astype(np.float32)


def _box_sum(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Sum over [i - r, i + r] along `axis`, clipped at the ends, via a cumulative sum."""
    n = a.shape[axis]
    c = np.cumsum(a, axis=axis, dtype=np.float64)
    c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
    i = np.arange(n)
    return np.take(c, np.minimum(i + r + 1, n), axis=axis) - np.take(c, np.maximum(i - r, 0), axis=axis)


def box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window, clipped at the borders. Returns float64."""
    h, w = a.shape[:2]
    sums = _box_sum(_box_sum(a, r, 0), r, 1)
    rows = np.minimum(np.arange(h) + r, h - 1) - np.maximum(np.arange(h) - r, 0) + 1
    cols = np.minimum(np.arange(w) + r, w - 1) - np.maximum(np.arange(w) - r, 0) + 1
    counts = np.outer(rows, cols).astype(np.float64)
    return sums / (counts[..., None] if a.ndim == 3 else counts)


def solve_ab(mean_I, mean_p, corr_II, corr_Ip, eps: float):
    """a = (Sigma + eps*I)^-1 cov(I, p) and b = mean_p - a . mean_I, per pixel.

    corr_II holds the six unique products in the order rr, rg, rb, gg, gb, bb.
    The 3x3 system is symmetric, so it's solved with cofactors.
    """
    mr, mg, mb = mean_I[..., 0], mean_I[..., 1], mean_I[..., 2]
    s11 = corr_II[..., 0] - mr * mr + eps
    s12 = corr_II[..., 1] - mr * mg
    s13 = corr_II[..., 2] - mr * mb
    s22 = corr_II[..., 3] - mg * mg + eps
    s23 = corr_II[..., 4] - mg * mb
    s33 = corr_II[..., 5] - mb * mb + eps
    c11 = s22 * s33 - s23 * s23
    c12 = s13 * s23 - s12 * s33
    c13 = s12 * s23 - s13 * s22
    c22 = s11 * s33 - s13 * s13
    c23 = s12 * s13 - s11 * s23
    c33 = s11 * s22 - s12 * s12
    # det >= eps^3 in exact arithmetic; the floor is only there for rounding.
    inv_det = 1.0 / np.maximum(s11 * c11 + s12 * c12 + s13 * c13, 1e-300)
    cov = corr_Ip - mean_I * mean_p[..., None]
    pr, pg, pb = cov[..., 0], cov[..., 1], cov[..., 2]
    a = np.stack([c11 * pr + c12 * pg + c13 * pb,
                  c12 * pr + c22 * pg + c23 * pb,
                  c13 * pr + c23 * pg + c33 * pb], axis=-1) * inv_det[..., None]
    return a, mean_p - (a * mean_I).sum(axis=-1)


# The flat-alpha term in the fallback's R^2: a window whose alpha doesn't vary
# counts as fully explained, without a threshold.
FLAT_VARIANCE = 1e-6


def guided_filter_coeffs(I: np.ndarray, p: np.ndarray, r: int, eps: float, with_r2: bool = False,
                         with_contrast: bool = False):
    """Box-filtered a and b on the subsampled guide; with with_r2 the
    box-filtered R^2 of each window's linear fit,
    (a . cov(I, p) + FLAT_VARIANCE) / (var(p) + FLAT_VARIANCE) clamped to [0, 1];
    and with with_contrast the box-filtered contrast of the guide, tr(Sigma)."""
    I = I.astype(np.float64)
    p = p.astype(np.float64)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    corr_II = box_mean(np.stack([I[..., i] * I[..., j] for i, j in pairs], axis=-1), r)
    mean_I, mean_p, corr_Ip = box_mean(I, r), box_mean(p, r), box_mean(I * p[..., None], r)
    a, b = solve_ab(mean_I, mean_p, corr_II, corr_Ip, eps)
    coeffs = [box_mean(a, r).astype(np.float32), box_mean(b, r).astype(np.float32)]
    if with_r2:
        cov = corr_Ip - mean_I * mean_p[..., None]
        explained = a[..., 0] * cov[..., 0] + a[..., 1] * cov[..., 1] + a[..., 2] * cov[..., 2]
        var_p = box_mean(p * p, r) - mean_p * mean_p
        r2 = np.clip((explained + FLAT_VARIANCE) / (var_p + FLAT_VARIANCE), 0, 1)
        coeffs.append(box_mean(r2, r).astype(np.float32))
    if with_contrast:
        mr, mg, mb = mean_I[..., 0], mean_I[..., 1], mean_I[..., 2]
        trace = (corr_II[..., 0] - mr * mr) + (corr_II[..., 3] - mg * mg) + (corr_II[..., 5] - mb * mb)
        trace = np.maximum(0.0, trace)
        coeffs.append(box_mean(trace, r).astype(np.float32))
    return tuple(coeffs)


def subsample_factor(params: dict, long_side: int) -> int:
    """params' subsample_factor, where 0 means max(1, round(long side / 2048))."""
    s = int(params.get("subsample_factor", 0))
    if s > 0:
        return s
    return max(1, round_half_up(long_side / params.get("subsample_long_side", 2048)))


def radius_at_scale(params: dict, long_side: int, s: int) -> int:
    return max(1, round_half_up(params["radius_1024"] * long_side / 1024 / s))


def fast_guided_filter(I: np.ndarray, a0: np.ndarray, r: int, eps: float, s: int,
                       strip_rows: int = STRIP_ROWS,
                       fallback: Optional[tuple[float, float]] = None,
                       contrast: Optional[tuple[float, float]] = None,
                       band: Optional[np.ndarray] = None) -> np.ndarray:
    """He & Sun 2015, Algorithm 2, with a color guide.

    I is the full-res guide (H x W x 3, float32 in [0, 1]), a0 the model's
    alpha and r the radius at the subsampled scale. The output can blend
    toward the plain upsampled a0, alpha = w * filtered + (1 - w) * plain, with
    w the product of the gates given: fallback = (low, high) maps the fit's
    R^2 to [0, 1]; contrast = (low, high) does the same for the guide's
    contrast, tr(Sigma); band is a weight on a0's grid (band_weight),
    upsampled like a0. The main pass uses fallback, the soft pass the other two.
    """
    h, w = I.shape[:2]
    I_sub = box_downsample(I, s)
    p_sub = bilinear_resize(a0, I_sub.shape[0], I_sub.shape[1])
    coeffs = guided_filter_coeffs(I_sub, p_sub, r, eps, with_r2=fallback is not None,
                                  with_contrast=contrast is not None)
    mean_a, mean_b = coeffs[:2]
    gated = fallback is not None or contrast is not None or band is not None
    if gated:
        plain = bilinear_resize(a0, h, w)
    if fallback is not None:
        low, span = np.float32(fallback[0]), np.float32(fallback[1] - fallback[0])
    if contrast is not None:
        c_low, c_span = np.float32(contrast[0]), np.float32(contrast[1] - contrast[0])
    band_full = bilinear_resize(band, h, w) if band is not None else None

    # Subsampled pixel j covers full-res pixels [j*s, (j+1)*s).
    xs = (np.arange(w) + 0.5) / s - 0.5
    alpha = np.empty((h, w), np.float32)
    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        ys = (np.arange(y0, y1) + 0.5) / s - 0.5
        q = (bilinear_sample(mean_a, ys, xs) * I[y0:y1]).sum(axis=-1) + bilinear_sample(mean_b, ys, xs)
        q = np.clip(q, 0, 1)
        if gated:
            # Each gate multiplies in; C++ starts from w = 1, and 1 * x == x.
            wgt = None
            if fallback is not None:
                wgt = np.clip((bilinear_sample(coeffs[2], ys, xs) - low) / span, 0, 1)
            if contrast is not None:
                c = np.clip((bilinear_sample(coeffs[-1], ys, xs) - c_low) / c_span, 0, 1)
                wgt = c if wgt is None else wgt * c
            if band_full is not None:
                wgt = band_full[y0:y1] if wgt is None else wgt * band_full[y0:y1]
            q = wgt * q + (1 - wgt) * plain[y0:y1]
        alpha[y0:y1] = q
    return alpha


def fallback_of(params: dict) -> Optional[tuple[float, float]]:
    """(fallback_low, fallback_high) if params turn the fallback on, else None."""
    return (params["fallback_low"], params["fallback_high"]) if params.get("fallback") else None


def band_weight(a0: np.ndarray, k: int) -> np.ndarray:
    """1 within k pixels of where 0.02 < a0 < 0.98, easing to 0 over another k,
    on a0's grid."""
    u = ((a0 > np.float32(0.02)) & (a0 < np.float32(0.98))).astype(np.float64)
    near = (box_mean(u, k) > 0).astype(np.float64)  # sums of 0s and 1s are exact
    return np.clip(box_mean(near, k) * 2, 0, 1).astype(np.float32)


def softness_weight(a0: np.ndarray, k: int, low: float, high: float) -> np.ndarray:
    """The fraction of pixels with 0.05 < a0 < 0.95 within k, mapped from
    [low, high] to [0, 1], on a0's grid: 0 on a crisp transition, 1 where the
    model left a wide area in between (hair)."""
    u = ((a0 > np.float32(0.05)) & (a0 < np.float32(0.95))).astype(np.float64)
    return np.clip((box_mean(u, k) - low) / (high - low), 0, 1).astype(np.float32)


def guided_alpha(I: np.ndarray, a0: np.ndarray, params: dict, long_side: int) -> np.ndarray:
    """The filtered alpha before source alpha and snapping: the main pass, then
    where the model's alpha is soft, the soft pass blended in by softness."""
    s = subsample_factor(params, long_side)
    alpha = fast_guided_filter(I, a0, radius_at_scale(params, long_side, s), params["eps"], s,
                               fallback=fallback_of(params))
    if not params.get("soft_pass"):
        return alpha
    softness = softness_weight(a0, params["softness_radius"], params["softness_low"], params["softness_high"])
    if not (softness > 0).any():
        return alpha
    soft_params = dict(params, radius_1024=params["soft_radius_1024"])
    soft = fast_guided_filter(I, a0, radius_at_scale(soft_params, long_side, s), params["soft_eps"], s,
                              contrast=(params["contrast_low"], params["contrast_high"]),
                              band=band_weight(a0, params["band_radius"]))
    w = bilinear_resize(softness, *alpha.shape)
    return w * soft + (1 - w) * alpha


def apply_source_alpha_and_snap(alpha, src_alpha, maxval: int, tau0: float, tau1: float) -> np.ndarray:
    out = alpha.astype(np.float32)
    if src_alpha is not None:
        out *= src_alpha.astype(np.float32) / np.float32(maxval)
    out[out < tau0] = 0
    out[out > 1 - tau1] = 1
    return out


def _blur_fusion_pass(image, F, B, alpha, k):
    import cv2

    a = alpha[..., None]
    blurred_alpha = cv2.blur(alpha, (k, k))[..., None]
    blurred_F = cv2.blur(F * a, (k, k)) / (blurred_alpha + 1e-5)
    blurred_B = cv2.blur(B * (1 - a), (k, k)) / ((1 - blurred_alpha) + 1e-5)
    F = blurred_F + a * (image - a * blurred_F - (1 - a) * blurred_B)
    return np.clip(F, 0, 1), blurred_B


def blur_fusion(image: np.ndarray, alpha: np.ndarray, sizes=(90, 6)) -> np.ndarray:
    """Blur-fusion foreground estimation (Forte 2021), two passes.

    Same math as FB_blur_fusion_foreground_estimator_2 in BiRefNet's
    image_proc.py, in float32.
    """
    F, B = _blur_fusion_pass(image, image, image, alpha, sizes[0])
    return _blur_fusion_pass(image, F, B, alpha, sizes[1])[0]


def multilevel(image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Multi-level foreground estimation (Germer et al. 2020), PyMatting defaults."""
    from pymatting import estimate_foreground_ml

    F = estimate_foreground_ml(image.astype(np.float64), alpha.astype(np.float64))
    return np.clip(F, 0, 1).astype(np.float32)


def blur_sizes(params: dict, long_side: int) -> tuple[int, int]:
    k1, k2 = params["blur_size_1"], params["blur_size_2"]
    if params.get("blur_sizes_scaled"):
        f = long_side / 1024
        k1, k2 = max(1, round_half_up(k1 * f)), max(1, round_half_up(k2 * f))
    return int(k1), int(k2)


def foreground(image, alpha, band, method: str, sizes=(90, 6), strip_rows: int = STRIP_ROWS):
    """Foreground colors for band pixels; every other pixel keeps the source color.

    Blur fusion only touches strips that contain band pixels. The halo of
    max(sizes) rows covers both passes (sizes[0]//2 + sizes[1]//2), so the
    strips match a whole-image run. Multi-level is a global solve and always
    runs on the whole image.
    """
    F = image.copy()
    if not band.any():
        return F
    if method == "multilevel":
        F[band] = multilevel(image, alpha)[band]
        return F
    if method != "blur_fusion":
        raise ValueError(f"unknown foreground method {method!r}")
    h = image.shape[0]
    halo = max(sizes)
    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        m = band[y0:y1]
        if m.any():
            h0, h1 = max(0, y0 - halo), min(h, y1 + halo)
            F[y0:y1][m] = blur_fusion(image[h0:h1], alpha[h0:h1], sizes)[y0 - h0:y1 - h0][m]
    return F


def guide_image(src: common.Source) -> np.ndarray:
    """The source as float32 RGB in [0, 1]; gray is copied into all three channels."""
    I = src.pixels.astype(np.float32) / np.float32(src.maxval)
    return np.repeat(I, 3, axis=2) if I.shape[2] == 1 else I


def refine_alpha(src: common.Source, a0: np.ndarray, params: dict, plain_alpha: bool = False,
                 I: Optional[np.ndarray] = None) -> np.ndarray:
    """The refined alpha, or with plain_alpha (--refine colors and none) the
    plain upsampled one, then source alpha and snapping."""
    if plain_alpha:
        alpha = np.clip(bilinear_resize(a0, src.height, src.width), 0, 1)
    else:
        I = guide_image(src) if I is None else I
        alpha = guided_alpha(I, a0, params, max(src.height, src.width))
    return apply_source_alpha_and_snap(alpha, src.alpha, src.maxval, params["tau0"], params["tau1"])


def quantize_alpha(alpha: np.ndarray, maxval: int) -> np.ndarray:
    dtype = np.uint16 if maxval == 65535 else np.uint8
    return np.floor(alpha.astype(np.float64) * maxval + 0.5).astype(dtype)


def refine(src: common.Source, a0: np.ndarray, params: dict, no_refine: bool = False,
           method: Optional[str] = None, out_bits: Optional[int] = None, plain_alpha: bool = False):
    """Returns (alpha, F, alpha_q) for one image. no_refine is --refine none;
    plain_alpha alone is --refine colors (plain alpha, estimated colors)."""
    I = guide_image(src)
    alpha = refine_alpha(src, a0, params, plain_alpha=no_refine or plain_alpha, I=I)
    M = 65535 if (out_bits or src.bits) == 16 else 255
    aq = quantize_alpha(alpha, M)
    if no_refine:
        return alpha, I, aq
    band = (aq > 0) & (aq < M)
    sizes = blur_sizes(params, max(src.height, src.width))
    return alpha, foreground(I, alpha, band, method or params["foreground"], sizes), aq


def convert_depth(px: np.ndarray, out_bits: int) -> np.ndarray:
    if out_bits == 16 and px.dtype == np.uint8:
        return px.astype(np.uint16) * 257
    if out_bits == 8 and px.dtype == np.uint16:
        return common.to_8bit(px)
    return px


def compose(src: common.Source, F: np.ndarray, aq: np.ndarray, out_bits: Optional[int] = None) -> np.ndarray:
    """Opaque pixels copy the source exactly, transparent ones are 0, the rest
    get F. Alpha is straight. Gray sources stay gray."""
    out_bits = out_bits or src.bits
    M = 65535 if out_bits == 16 else 255
    dtype = np.uint16 if out_bits == 16 else np.uint8
    Fq = np.floor(np.clip(F[..., :src.channels], 0, 1).astype(np.float64) * M + 0.5).astype(dtype)
    color = np.where((aq == M)[..., None], convert_depth(src.pixels, out_bits), Fq)
    color[aq == 0] = 0
    return np.concatenate([color, aq.astype(dtype)[..., None]], axis=-1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True, help="output directory")
    ap.add_argument("--params", type=Path)
    ap.add_argument("--refine", choices=["full", "colors", "none"], default="full")
    ap.add_argument("--no-refine", action="store_true", help="the same as --refine none")
    ap.add_argument("--foreground", choices=["blur_fusion", "multilevel"])
    ap.add_argument("--depth", type=int, choices=[8, 16])
    args = ap.parse_args()

    params = common.load_params(args.params)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        t0 = time.perf_counter()
        src = common.decode(path)
        _, F, aq = refine(src, common.load_cached_a0(path), params, args.no_refine or args.refine == "none",
                          args.foreground, args.depth, plain_alpha=args.refine == "colors")
        out = compose(src, F, aq, args.depth)
        dst = args.output / f"{path.stem}_nobg.png"
        common.write_png(dst, out, icc=src.icc, exif=common.exif_with_orientation_1(src.exif),
                         level=params.get("png_level", 2))
        M = np.iinfo(out.dtype).max
        band = np.count_nonzero((aq > 0) & (aq < M))
        print(f"{path} -> {dst}: {src.width}x{src.height}, {out.dtype}, "
              f"{band} edge pixels, {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
