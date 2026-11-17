"""Matting metrics: MAD, MSE, Grad, Conn and fgMSE, over the whole image.

Grad and Conn (Rhemann et al., "A Perceptually Motivated Online Benchmark for
Image Matting", CVPR 2009) are ported from GCA-Matting's utils/evaluate.py:
https://github.com/Yaoyi-Li/GCA-Matting/blob/9214fb4de6635f8b160bf59480a4f1a36c2a333b/utils/evaluate.py
That file is itself a port of the Deep Image Matting MATLAB evaluation code.

Changes from the GCA version:
  - _largest_cc ignores the background label. MATLAB's bwconncomp only
    returns foreground components; GCA can pick label 0, which is likely why
    its Conn comes out about 5% lower than MATLAB's.
  - Inputs are float alpha in [0, 1] rather than uint8.
  - No trimap: every pixel counts.

Everything returns raw values. report_row converts to the units in the spec.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage
from skimage.measure import label


def mad(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.abs(pred.astype(np.float64) - gt).mean())


def mse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(((pred.astype(np.float64) - gt) ** 2).mean())


def _gauss(x, sigma):
    return np.exp(-x ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))


def _dgauss(x, sigma):
    return -x * _gauss(x, sigma) / sigma ** 2


def _gauss_kernel(sigma: float) -> np.ndarray:
    halfsize = int(np.ceil(sigma * np.sqrt(-2 * np.log(np.sqrt(2 * np.pi) * sigma * 1e-2))))
    u = np.arange(-halfsize, halfsize + 1)
    hx = np.outer(_gauss(u, sigma), _dgauss(u, sigma))
    return hx / np.sqrt(np.sum(hx * hx))


def gaussgradient(im: np.ndarray, sigma: float):
    hx = _gauss_kernel(sigma)
    return (scipy.ndimage.convolve(im, hx, mode="nearest"),
            scipy.ndimage.convolve(im, hx.T, mode="nearest"))


def grad(pred: np.ndarray, gt: np.ndarray) -> float:
    px, py = gaussgradient(pred.astype(np.float64), 1.4)
    tx, ty = gaussgradient(gt.astype(np.float64), 1.4)
    return float(((np.hypot(px, py) - np.hypot(tx, ty)) ** 2).sum())


def _largest_cc(segmentation: np.ndarray) -> np.ndarray:
    labels = label(segmentation, connectivity=1)
    if labels.max() == 0:
        return np.zeros(segmentation.shape, bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == np.argmax(counts)


def conn(pred: np.ndarray, gt: np.ndarray, step: float = 0.1) -> float:
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    thresholds = np.arange(0, 1 + step, step)
    l_map = np.full(pred.shape, -1.0)
    for i in range(1, len(thresholds)):
        omega = _largest_cc((pred >= thresholds[i]) & (gt >= thresholds[i]))
        l_map[(l_map == -1) & ~omega] = thresholds[i - 1]
    l_map[l_map == -1] = 1
    pred_d = pred - l_map
    gt_d = gt - l_map
    pred_phi = 1 - pred_d * (pred_d >= 0.15)
    gt_phi = 1 - gt_d * (gt_d >= 0.15)
    return float(np.abs(pred_phi - gt_phi).sum())


def fg_mse(F: np.ndarray, F_gt: np.ndarray, alpha_gt: np.ndarray) -> float:
    """Mean squared foreground error over pixels where alpha_gt > 0, all channels."""
    m = alpha_gt > 0
    if not m.any():
        return 0.0
    return float(((F[m].astype(np.float64) - F_gt[m]) ** 2).mean())


def all_metrics(pred, gt, F=None, F_gt=None, with_conn: bool = True) -> dict[str, float]:
    out = {"mad": mad(pred, gt), "mse": mse(pred, gt), "grad": grad(pred, gt)}
    if with_conn:
        out["conn"] = conn(pred, gt)
    if F is not None and F_gt is not None:
        out["fg_mse"] = fg_mse(F, F_gt, gt)
    return out


REPORT_SCALE = {"mad": 1e3, "mse": 1e3, "grad": 1e-3, "conn": 1e-3, "fg_mse": 1e3}
REPORT_LABEL = {"mad": "MAD x1e3", "mse": "MSE x1e3", "grad": "Grad /1e3",
                "conn": "Conn /1e3", "fg_mse": "fgMSE x1e3"}


def report_row(m: dict[str, float]) -> dict[str, float]:
    return {k: v * REPORT_SCALE[k] for k, v in m.items() if k in REPORT_SCALE}
