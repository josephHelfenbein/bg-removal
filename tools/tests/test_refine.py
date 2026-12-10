"""Tests for the reference refine."""
import numpy as np
import pytest

import common
import refine_ref as rr


def naive_box_mean(a, r):
    h, w = a.shape[:2]
    out = np.empty(a.shape, np.float64)
    for y in range(h):
        for x in range(w):
            win = a[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            out[y, x] = win.reshape(-1, *a.shape[2:]).mean(axis=0)
    return out


def naive_guided_filter(I, p, r, eps):
    """The guided filter written out directly, one window at a time."""
    I = I.astype(np.float64)
    p = p.astype(np.float64)
    h, w = p.shape
    a = np.empty((h, w, 3))
    b = np.empty((h, w))
    for y in range(h):
        for x in range(w):
            wi = I[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3)
            wp = p[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1)
            mu = wi.mean(axis=0)
            sigma = (wi.T @ wi) / len(wi) - np.outer(mu, mu)
            cov = (wi * wp[:, None]).mean(axis=0) - mu * wp.mean()
            a[y, x] = np.linalg.solve(sigma + eps * np.eye(3), cov)
            b[y, x] = wp.mean() - a[y, x] @ mu
    ma, mb = naive_box_mean(a, r), naive_box_mean(b, r)
    return np.clip((ma * I).sum(axis=-1) + mb, 0, 1)


def test_box_mean_matches_naive():
    rng = np.random.default_rng(0)
    a = rng.random((37, 29, 3))
    for r in (1, 3, 8, 40):
        np.testing.assert_allclose(rr.box_mean(a, r), naive_box_mean(a, r), rtol=0, atol=1e-12)


@pytest.mark.parametrize("r,eps", [(2, 1e-4), (4, 1e-2), (8, 1e-6)])
def test_guided_filter_matches_naive(r, eps):
    rng = np.random.default_rng(1)
    I = rng.random((64, 64, 3)).astype(np.float32)
    p = rng.random((64, 64)).astype(np.float32)
    fast = rr.fast_guided_filter(I, p, r, eps, s=1)
    ref = naive_guided_filter(I, p, r, eps)
    assert np.abs(fast - ref).max() < 1e-5


def make_source(bits, channels=3):
    dtype = np.uint16 if bits == 16 else np.uint8
    px = np.random.default_rng(2).integers(0, np.iinfo(dtype).max + 1, (48, 40, channels)).astype(dtype)
    return common.Source(px, None, bits, None, None, None)


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("no_refine", [False, True])
def test_opaque_identity(bits, channels, no_refine, tmp_path):
    src = make_source(bits, channels)
    params = common.load_params()
    a0 = np.ones((1024, 1024), np.float32)
    alpha, F, aq = rr.refine(src, a0, params, no_refine=no_refine)
    M = src.maxval
    assert (alpha == 1).all() and (aq == M).all()
    out = rr.compose(src, F, aq)
    assert out.dtype == src.pixels.dtype
    assert np.array_equal(out[..., :channels], src.pixels)
    assert (out[..., channels] == M).all()
    # Same again after a PNG round trip.
    path = tmp_path / "out.png"
    common.write_png(path, out)
    back = common.decode(path)
    assert back.bits == bits
    assert np.array_equal(back.pixels, src.pixels)
    assert (back.alpha == M).all()


def test_opaque_identity_8_to_16():
    src = make_source(8)
    alpha = np.ones(src.pixels.shape[:2], np.float32)
    aq = rr.quantize_alpha(alpha, 65535)
    out = rr.compose(src, src.pixels / 255.0, aq, out_bits=16)
    assert np.array_equal(out[..., :3], src.pixels.astype(np.uint16) * 257)


def test_transparent_is_zero():
    src = make_source(16)
    aq = np.zeros(src.pixels.shape[:2], np.uint16)
    out = rr.compose(src, src.pixels / 65535.0, aq)
    assert not out.any()


@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
@pytest.mark.parametrize("s", [1, 2])
def test_flat_color_no_nans(eps, s):
    rng = np.random.default_rng(3)
    p = rng.random((128, 128)).astype(np.float32)
    flat = np.broadcast_to(np.array([0.3, 0.6, 0.9], np.float32), (96, 80, 3)).copy()
    gray = np.repeat(rng.random((96, 80, 1)).astype(np.float32), 3, axis=2)  # rank-1 covariance
    for I in (flat, gray, np.zeros_like(flat), np.ones_like(flat)):
        q = rr.fast_guided_filter(I, p, 4, eps, s)
        assert np.isfinite(q).all()
        assert q.min() >= 0 and q.max() <= 1


def test_flat_guide_just_blurs_p():
    # With Sigma = 0, a = 0 and b = mean_p, so the result is p box-filtered twice.
    p = np.random.default_rng(4).random((64, 64)).astype(np.float32)
    I = np.full((64, 64, 3), 0.5, np.float32)
    q = rr.fast_guided_filter(I, p, 3, 1e-6, 1)
    expected = rr.box_mean(rr.box_mean(p.astype(np.float64), 3), 3)
    assert np.abs(q - expected).max() < 1e-5


def edge_a0():
    """A vertical edge in the model's alpha, 0 on the left and 1 on the right."""
    x = np.arange(1024)
    return np.ascontiguousarray(np.broadcast_to(np.clip((x - 510) / 4, 0, 1), (1024, 1024))).astype(np.float32)


def test_fallback_keeps_edges_the_guide_cant_see():
    # A flat guide can't explain the edge, so the filter alone blurs it and
    # the fallback brings back the plain upsampled alpha.
    a0 = edge_a0()
    I = np.full((256, 256, 3), 0.5, np.float32)
    plain = rr.bilinear_resize(a0, 256, 256)
    for r in (2, 8):
        off = rr.fast_guided_filter(I, a0, r, 1e-5, 1)
        on = rr.fast_guided_filter(I, a0, r, 1e-5, 1, fallback=(0.3, 0.8))
        assert np.abs(off - plain).max() > 0.3
        assert np.abs(on - plain).max() < 0.1


def test_fallback_leaves_explained_alpha_alone():
    # The guide is the alpha itself, so every window's fit explains it.
    a0 = edge_a0()
    plain = rr.bilinear_resize(a0, 256, 256)
    I = np.repeat((plain * 0.8 + 0.1)[..., None], 3, axis=2)
    off = rr.fast_guided_filter(I, a0, 4, 1e-5, 1)
    on = rr.fast_guided_filter(I, a0, 4, 1e-5, 1, fallback=(0.3, 0.8))
    assert np.array_equal(on, off)


def soft_a0():
    """A wide soft ramp, as the model leaves around hair."""
    return np.tile(np.clip((np.arange(1024) - 412) / 200, 0, 1).astype(np.float32), (1024, 1))


def test_band_weight_hugs_the_uncertain_band():
    band = rr.band_weight(edge_a0(), 3)[500]  # the band is x = 511..513
    assert band[512] == 1 and band[508] == 1
    assert 0 < band[506] < 1
    assert band[504] == 0 and band[530] == 0


def test_softness_weight_tells_crisp_from_soft():
    assert (rr.softness_weight(edge_a0(), 6, 0.3, 0.5) == 0).all()
    soft = rr.softness_weight(soft_a0(), 6, 0.3, 0.5)
    assert soft[500, 512] == 1 and soft[500, 100] == 0


def test_contrast_gate_falls_back_on_a_flat_guide():
    a0 = soft_a0()
    I = np.full((256, 256, 3), 0.5, np.float32)
    out = rr.fast_guided_filter(I, a0, 8, 1e-4, 1, contrast=(0.003, 0.03))
    assert np.array_equal(out, rr.bilinear_resize(a0, 256, 256))


def test_soft_pass_leaves_crisp_edges_alone():
    I = rr.guide_image(make_source(8, 3))
    params = common.load_params()
    a0 = edge_a0()
    on = rr.guided_alpha(I, a0, params, 48)
    off = rr.guided_alpha(I, a0, dict(params, soft_pass=False), 48)
    assert np.array_equal(on, off)


def test_soft_pass_takes_over_where_the_model_is_soft():
    I = rr.guide_image(make_source(8, 3))
    params = common.load_params()
    a0 = soft_a0()
    alpha = rr.guided_alpha(I, a0, params, 48)
    r = rr.radius_at_scale(dict(params, radius_1024=params["soft_radius_1024"]), 48, 1)
    soft = rr.fast_guided_filter(I, a0, r, params["soft_eps"], 1,
                                 contrast=(params["contrast_low"], params["contrast_high"]),
                                 band=rr.band_weight(a0, params["band_radius"]))
    w = rr.bilinear_resize(rr.softness_weight(a0, params["softness_radius"], params["softness_low"],
                                              params["softness_high"]), 48, 40)
    assert (w == 1).sum() > 100
    assert np.array_equal(alpha[w == 1], soft[w == 1])


def test_refine_colors_has_plain_alpha_and_estimated_colors():
    src = make_source(8, 3)
    params = common.load_params()
    a0 = soft_a0()  # wide enough to leave edge pixels in a 40-pixel-wide image
    alpha, F, aq = rr.refine(src, a0, params, plain_alpha=True)
    plain, _, _ = rr.refine(src, a0, params, no_refine=True)
    assert np.array_equal(alpha, plain)
    band = (aq > 0) & (aq < 255)
    assert band.any()
    assert not np.array_equal(F[band], rr.guide_image(src)[band])


def test_solve_near_singular_matches_linalg():
    rng = np.random.default_rng(5)
    n = 500
    v = rng.random((n, 3))
    mean_I = rng.random((n, 1, 3)) * 0.5
    # Covariances that are nearly rank 1.
    sig = np.einsum("ni,nj->nij", v, v) * 1e-6 + 1e-12 * rng.random((n, 3, 3))
    sig = (sig + sig.transpose(0, 2, 1)) / 2
    corr = sig + np.einsum("ni,nj->nij", mean_I[:, 0], mean_I[:, 0])
    idx = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    corr_II = np.stack([corr[:, i, j] for i, j in idx], axis=-1)[:, None]
    mean_p = rng.random((n, 1))
    cov = rng.random((n, 3)) * 1e-4
    corr_Ip = (cov + mean_I[:, 0] * mean_p)[:, None]
    eps = 1e-6
    a, _ = rr.solve_ab(mean_I, mean_p, corr_II, corr_Ip, eps)
    ref = np.linalg.solve(sig + eps * np.eye(3), cov[..., None])[..., 0]
    np.testing.assert_allclose(a[:, 0], ref, rtol=1e-6, atol=1e-9)


def test_blur_fusion_strips_match_whole_image():
    rng = np.random.default_rng(6)
    h, w = 700, 90
    image = rng.random((h, w, 3)).astype(np.float32)
    alpha = np.clip(rng.random((h, w)) * 1.4 - 0.2, 0, 1).astype(np.float32)
    band = (alpha > 0) & (alpha < 1)
    whole = rr.blur_fusion(image, alpha, (90, 6))
    strips = rr.foreground(image, alpha, band, "blur_fusion", (90, 6), strip_rows=64)
    np.testing.assert_allclose(strips[band], whole[band], atol=1e-6)
    assert np.array_equal(strips[~band], image[~band])


def test_source_alpha_and_snap():
    alpha = np.array([[0.001, 0.5, 0.999]], np.float32)
    src_a = np.array([[255, 255, 128]], np.uint8)
    out = rr.apply_source_alpha_and_snap(alpha, src_a, 255, 4 / 255, 4 / 255)
    np.testing.assert_allclose(out, [[0.0, 0.5, 0.999 * 128 / 255]], rtol=1e-6)
    out = rr.apply_source_alpha_and_snap(alpha, None, 255, 4 / 255, 4 / 255)
    np.testing.assert_allclose(out, [[0.0, 0.5, 1.0]])
