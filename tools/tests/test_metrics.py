"""Tests for the metrics, plus a tune.py dry run."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import metrics

TOOLS = Path(__file__).resolve().parents[1]


@pytest.fixture
def matte():
    rng = np.random.default_rng(0)
    a = np.zeros((40, 50))
    a[10:30, 12:40] = 1.0
    a[8:32, 10:42] = np.maximum(a[8:32, 10:42], rng.random((24, 32)) * 0.8)
    return a


def test_identical_mattes_score_zero(matte):
    F = np.random.default_rng(1).random((*matte.shape, 3))
    m = metrics.all_metrics(matte, matte, F, F)
    assert m == {"mad": 0.0, "mse": 0.0, "grad": 0.0, "conn": 0.0, "fg_mse": 0.0}


def test_known_perturbation_mad_mse():
    gt = np.zeros((10, 10))
    gt[2:6, 3:8] = 1.0
    pred = gt.copy()
    pred[8, 0:5] += 0.2      # 5 pixels, +0.2
    pred[3, 4] -= 0.5        # 2 pixels, -0.5
    pred[4, 6] -= 0.5
    # MAD = (5 * 0.2 + 2 * 0.5) / 100 = 0.02; MSE = (5 * 0.04 + 2 * 0.25) / 100 = 0.007
    assert metrics.mad(pred, gt) == pytest.approx(0.02, abs=1e-12)
    assert metrics.mse(pred, gt) == pytest.approx(0.007, abs=1e-12)
    assert metrics.report_row({"mad": 0.02, "mse": 0.007}) == pytest.approx({"mad": 20.0, "mse": 7.0})
    assert metrics.grad(pred, gt) > 0
    assert metrics.conn(pred, gt) > 0


def test_fg_mse_hand_computed():
    alpha = np.array([[0.0, 0.5], [1.0, 0.0]])
    F_gt = np.zeros((2, 2, 3))
    F = np.zeros((2, 2, 3))
    F[0, 1] = [0.1, 0.2, 0.3]   # counted (alpha 0.5)
    F[1, 0] = [0.0, 0.0, 0.6]   # counted (alpha 1)
    F[0, 0] = [1.0, 1.0, 1.0]   # ignored (alpha 0)
    # mean over 2 pixels x 3 channels of (0.01, 0.04, 0.09, 0, 0, 0.36) = 0.5 / 6
    assert metrics.fg_mse(F, F_gt, alpha) == pytest.approx(0.5 / 6, abs=1e-12)


def test_gradient_kernel():
    hx = metrics._gauss_kernel(1.4)
    assert hx.shape == (9, 9)
    assert np.sum(hx * hx) == pytest.approx(1.0)
    assert np.allclose(hx, -hx[:, ::-1])  # odd in x


def test_largest_cc_is_foreground():
    seg = np.zeros((20, 20), bool)
    seg[2:5, 2:5] = True      # 9 px
    seg[10:12, 10:12] = True  # 4 px
    cc = metrics._largest_cc(seg)
    assert cc.sum() == 9 and cc[3, 3]
    assert not metrics._largest_cc(np.zeros((5, 5), bool)).any()


def test_conn_counts_a_disconnected_pixel():
    gt = np.zeros((12, 12))
    gt[2:8, 2:8] = 1.0
    pred = gt.copy()
    pred[10, 10] = 1.0  # outside the largest component, so it costs exactly 1
    assert metrics.conn(pred, gt) == pytest.approx(1.0)


def test_tune_dry_run(tmp_path):
    subprocess.run([sys.executable, str(TOOLS / "make_manifest.py"), "fake", str(tmp_path / "fake"),
                    "--count", "3"], check=True, capture_output=True)
    params_before = (TOOLS.parent / "params" / "params.json").read_bytes()
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(TOOLS / "tune.py"), str(tmp_path / "fake" / "manifest.csv"),
                        "--dry-run", "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (TOOLS.parent / "params" / "params.json").read_bytes() == params_before
    rows = (out / "runs.csv").read_text().splitlines()
    assert len(rows) == 1 + 160
    p = json.loads((out / "params.json").read_text())
    assert p["radius_1024"] in (2, 4, 8, 16) and p["foreground"] in ("blur_fusion", "multilevel")
