#include "refine/fast_guided_filter.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <type_traits>

#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "parallel.hpp"

namespace bgremove {
namespace {

// Guide value of color channel c, with gray copied into all three.
template <class T>
float guide(const T* pixel, int c, int channels, float maxval) {
  return float(pixel[channels == 1 ? 0 : c]) / maxval;
}

// The guide averaged over s x s blocks. Blocks cut off by the right or bottom
// edge average only the pixels they contain.
template <class T>
void box_downsample(const Image& src, int s, int sw, int sh, std::vector<float> (&out)[3], int threads) {
  const int samples = src.samples();
  const float maxval = float(src.maxval());
  for (auto& plane : out) plane.assign(size_t(sw) * sh, 0.0f);
  parallel_for(0, sh, threads, [&](int lo, int hi) {
    std::vector<double> sums(size_t(sw) * 3);
    for (int by = lo; by < hi; ++by) {
      std::fill(sums.begin(), sums.end(), 0.0);
      const int y0 = by * s, y1 = std::min(src.height, y0 + s);
      for (int y = y0; y < y1; ++y) {
        const T* p = src.row<T>(y);
        for (int x = 0; x < src.width; ++x, p += samples) {
          double* acc = &sums[size_t(x / s) * 3];
          for (int c = 0; c < 3; ++c) acc[c] += guide(p, c, src.channels, maxval);
        }
      }
      for (int bx = 0; bx < sw; ++bx) {
        const double count = double(y1 - y0) * double(std::min(src.width, (bx + 1) * s) - bx * s);
        for (int c = 0; c < 3; ++c) out[c][size_t(by) * sw + bx] = float(sums[size_t(bx) * 3 + c] / count);
      }
    }
  });
}

// Box means with clipped windows: the mean over the part of the (2r+1)^2
// window inside the image, as in He's reference code. load and emit work as in
// box_sums in foreground.cpp, and so does the threading.
constexpr int kColumnBlock = 64;

template <int C, class Load, class Emit>
void box_means(int w, int h, int r, int threads, Load load, Emit emit) {
  const int blocks = (w + kColumnBlock - 1) / kColumnBlock;
  parallel_for(0, blocks, threads, [&](int b0, int b1) {
    const int lo = b0 * kColumnBlock, hi = std::min(w, b1 * kColumnBlock);
    const int c0 = std::max(0, lo - r), c1 = std::min(w, hi + r);  // columns [c0, c1) are needed
    std::vector<double> V(size_t(c1 - c0) * C, 0.0);
    auto update = [&](int y, double sign) {
      double v[C];
      for (int x = c0; x < c1; ++x) {
        load(y, x, v);
        for (int c = 0; c < C; ++c) V[size_t(x - c0) * C + c] += sign * v[c];
      }
    };
    for (int y = 0; y <= std::min(r, h - 1); ++y) update(y, 1.0);
    for (int y = 0; y < h; ++y) {
      if (y > 0) {
        if (y + r < h) update(y + r, 1.0);
        if (y - r - 1 >= 0) update(y - r - 1, -1.0);
      }
      const double rows = std::min(y + r, h - 1) - std::max(y - r, 0) + 1;
      double acc[C] = {}, mean[C];
      for (int x = lo; x < hi; ++x) {
        if (x % kColumnBlock == 0) {
          for (int c = 0; c < C; ++c) acc[c] = 0.0;
          for (int i = std::max(0, x - r); i <= std::min(w - 1, x + r); ++i) {
            for (int c = 0; c < C; ++c) acc[c] += V[size_t(i - c0) * C + c];
          }
        } else {
          if (x + r < w) for (int c = 0; c < C; ++c) acc[c] += V[size_t(x + r - c0) * C + c];
          if (x - r - 1 >= 0) for (int c = 0; c < C; ++c) acc[c] -= V[size_t(x - r - 1 - c0) * C + c];
        }
        const double cols = std::min(x + r, w - 1) - std::max(x - r, 0) + 1;
        for (int c = 0; c < C; ++c) mean[c] = acc[c] / (rows * cols);
        emit(y, x, mean);
      }
    }
  });
}

struct Tap {
  int i0, i1;
  float w;
};

// Subsampled pixel j covers full-res pixels [j*s, (j+1)*s), so full-res x
// sits at (x + 0.5) / s - 0.5 on the subsampled grid.
std::vector<Tap> taps(int full, int sub, int s) {
  std::vector<Tap> t(full);
  for (int x = 0; x < full; ++x) {
    const double pos = std::clamp((x + 0.5) / s - 0.5, 0.0, double(sub - 1));
    const int i0 = int(std::floor(pos));
    t[x] = {i0, std::min(i0 + 1, sub - 1), float(pos - i0)};
  }
  return t;
}

// The flat-alpha term in the fallback's R^2 (see Fallback).
constexpr double kFlatVariance = 1e-6;

// How many coefficient planes the filter keeps: a0, a1, a2, b, then R^2 for
// its gate, then tr(Sigma) for the contrast gate.
int plane_count(const Fallback& fallback) { return 4 + (fallback.fit ? 1 : 0) + (fallback.contrast ? 1 : 0); }

// planes holds the box-filtered coefficients at the subsampled size.
template <class T>
void apply(const Image& src, const std::vector<float>* planes, int sw, int sh, int s, const float* a0,
           const Fallback& fallback, int threads, float* alpha) {
  const std::vector<Tap> xs = taps(src.width, sw, s), ys = taps(src.height, sh, s);
  const int samples = src.samples();
  const float maxval = float(src.maxval());
  const int k = plane_count(fallback);
  const bool gated = fallback.gated();
  const float low = float(fallback.low), span = float(fallback.high - fallback.low);
  const float contrast_low = float(fallback.contrast_low);
  const float contrast_span = float(fallback.contrast_high - fallback.contrast_low);
  const AlphaUpsampler upsample(a0, kModelSize, kModelSize, src.width, src.height);
  std::optional<AlphaUpsampler> upsample_band;
  if (fallback.band) upsample_band.emplace(fallback.band, kModelSize, kModelSize, src.width, src.height);
  parallel_for(0, src.height, threads, [&](int lo, int hi) {
    std::vector<float> row(size_t(sw) * k);  // the planes interleaved, lerped to this row
    std::vector<float> plain, band, scratch;
    if (gated) plain.resize(src.width), scratch.resize(kModelSize);
    if (fallback.band) band.resize(src.width);
    for (int y = lo; y < hi; ++y) {
      const Tap ty = ys[y];
      const float wa = 1.0f - ty.w;
      for (int x = 0; x < sw; ++x) {
        const size_t i0 = size_t(ty.i0) * sw + x, i1 = size_t(ty.i1) * sw + x;
        for (int c = 0; c < k; ++c) row[size_t(x) * k + c] = planes[c][i0] * wa + planes[c][i1] * ty.w;
      }
      if (gated) upsample.rows(y, y + 1, plain.data(), scratch.data());
      if (upsample_band) upsample_band->rows(y, y + 1, band.data(), scratch.data());
      const T* p = src.row<T>(y);
      float* out = alpha + size_t(y) * src.width;
      for (int x = 0; x < src.width; ++x, p += samples) {
        const Tap tx = xs[x];
        const float* l = &row[size_t(tx.i0) * k];
        const float* r = &row[size_t(tx.i1) * k];
        const float wl = 1.0f - tx.w;
        float m[6];
        for (int c = 0; c < k; ++c) m[c] = l[c] * wl + r[c] * tx.w;
        // Same order as NumPy's (mean_a * I).sum(axis=-1) + mean_b.
        float q = m[0] * guide(p, 0, src.channels, maxval);
        q = q + m[1] * guide(p, 1, src.channels, maxval);
        q = q + m[2] * guide(p, 2, src.channels, maxval);
        q = std::clamp(q + m[3], 0.0f, 1.0f);
        if (gated) {
          float w = 1.0f;
          if (fallback.fit) w = std::clamp((m[4] - low) / span, 0.0f, 1.0f);
          if (fallback.contrast) w = w * std::clamp((m[k - 1] - contrast_low) / contrast_span, 0.0f, 1.0f);
          if (upsample_band) w = w * band[x];
          q = w * q + (1.0f - w) * plain[x];
        }
        out[x] = q;
      }
    }
  });
}

}  // namespace

int round_half_up(double x) { return int(std::floor(x + 0.5)); }

int subsample_factor(const Params& params, int long_side) {
  if (params.subsample_factor > 0) return params.subsample_factor;
  return std::max(1, round_half_up(double(long_side) / params.subsample_long_side));
}

int radius_at_scale(const Params& params, int long_side, int s) {
  return std::max(1, round_half_up(params.radius_1024 * long_side / 1024.0 / s));
}

std::vector<float> band_weight(const float* a0, int k, int threads) {
  const size_t n = size_t(kModelSize) * kModelSize;
  std::vector<double> u(n), mean(n);
  for (size_t i = 0; i < n; ++i) u[i] = a0[i] > 0.02f && a0[i] < 0.98f ? 1.0 : 0.0;
  // Sums of zeros and ones are exact, so "> 0" means some pixel in reach.
  box_mean(u.data(), mean.data(), kModelSize, kModelSize, k, threads);
  for (size_t i = 0; i < n; ++i) u[i] = mean[i] > 0 ? 1.0 : 0.0;
  box_mean(u.data(), mean.data(), kModelSize, kModelSize, k, threads);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = float(std::clamp(mean[i] * 2, 0.0, 1.0));
  return out;
}

std::vector<float> softness_weight(const float* a0, int k, double low, double high, int threads) {
  const size_t n = size_t(kModelSize) * kModelSize;
  std::vector<double> u(n), mean(n);
  for (size_t i = 0; i < n; ++i) u[i] = a0[i] > 0.05f && a0[i] < 0.95f ? 1.0 : 0.0;
  box_mean(u.data(), mean.data(), kModelSize, kModelSize, k, threads);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = float(std::clamp((mean[i] - low) / (high - low), 0.0, 1.0));
  return out;
}

void box_mean(const double* in, double* out, int w, int h, int r, int threads) {
  box_means<1>(
      w, h, r, threads, [&](int y, int x, double* v) { v[0] = in[size_t(y) * w + x]; },
      [&](int y, int x, const double* mean) { out[size_t(y) * w + x] = mean[0]; });
}

void fast_guided_filter(const Image& src, const float* a0, int r, double eps, int s, int threads, float* alpha,
                        const Fallback& fallback) {
  const int sw = (src.width + s - 1) / s, sh = (src.height + s - 1) / s;
  const size_t n = size_t(sw) * sh;
  std::vector<float> I[3];
  if (src.bits == 16) box_downsample<uint16_t>(src, s, sw, sh, I, threads);
  else box_downsample<uint8_t>(src, s, sw, sh, I, threads);

  std::vector<float> p(n);
  {
    const AlphaUpsampler resize(a0, kModelSize, kModelSize, sw, sh);
    parallel_for(0, sh, threads, [&](int lo, int hi) {
      std::vector<float> scratch(kModelSize);
      resize.rows(lo, hi, &p[size_t(lo) * sw], scratch.data());
    });
  }

  // Box means of I, p, the six products I_i * I_j, the three I_i * p and p^2,
  // in float64, then per pixel a = (Sigma + eps I)^-1 cov(I, p) and
  // b = mean_p - a . mean_I, with the symmetric 3x3 system solved by
  // cofactors, and for the fallback the fit's R^2 and the guide's contrast.
  // They're worked out as each pixel's means come out, so the fourteen mean
  // planes are never stored.
  const int k = plane_count(fallback);
  std::vector<double> ab(n * k);  // a0, a1, a2, b (then R^2, tr(Sigma)) per pixel
  box_means<14>(
      sw, sh, r, threads,
      [&](int y, int x, double* v) {
        const size_t i = size_t(y) * sw + x;
        const double r_ = I[0][i], g = I[1][i], b = I[2][i], q = p[i];
        v[0] = r_, v[1] = g, v[2] = b, v[3] = q;
        v[4] = r_ * r_, v[5] = r_ * g, v[6] = r_ * b, v[7] = g * g, v[8] = g * b, v[9] = b * b;
        v[10] = r_ * q, v[11] = g * q, v[12] = b * q, v[13] = q * q;
      },
      [&](int y, int x, const double* m) {
        const double mr = m[0], mg = m[1], mb = m[2], mp = m[3];
        const double s11 = m[4] - mr * mr + eps;
        const double s12 = m[5] - mr * mg;
        const double s13 = m[6] - mr * mb;
        const double s22 = m[7] - mg * mg + eps;
        const double s23 = m[8] - mg * mb;
        const double s33 = m[9] - mb * mb + eps;
        const double c11 = s22 * s33 - s23 * s23;
        const double c12 = s13 * s23 - s12 * s33;
        const double c13 = s12 * s23 - s13 * s22;
        const double c22 = s11 * s33 - s13 * s13;
        const double c23 = s12 * s13 - s11 * s23;
        const double c33 = s11 * s22 - s12 * s12;
        // det >= eps^3 in exact arithmetic; the floor is only there for rounding.
        const double inv_det = 1.0 / std::max(s11 * c11 + s12 * c12 + s13 * c13, 1e-300);
        const double pr = m[10] - mr * mp, pg = m[11] - mg * mp, pb = m[12] - mb * mp;
        double* out = &ab[(size_t(y) * sw + x) * k];
        out[0] = (c11 * pr + c12 * pg + c13 * pb) * inv_det;
        out[1] = (c12 * pr + c22 * pg + c23 * pb) * inv_det;
        out[2] = (c13 * pr + c23 * pg + c33 * pb) * inv_det;
        out[3] = mp - (out[0] * mr + out[1] * mg + out[2] * mb);
        if (fallback.fit) {
          const double explained = out[0] * pr + out[1] * pg + out[2] * pb;
          const double var_p = m[13] - mp * mp;
          out[4] = std::clamp((explained + kFlatVariance) / (var_p + kFlatVariance), 0.0, 1.0);
        }
        if (fallback.contrast) out[k - 1] = std::max(0.0, (m[4] - mr * mr) + (m[7] - mg * mg) + (m[9] - mb * mb));
      });
  for (auto& plane : I) std::vector<float>().swap(plane);
  std::vector<float>().swap(p);

  std::vector<float> planes[6];
  for (int c = 0; c < k; ++c) planes[c].resize(n);
  auto box_coeffs = [&](auto count) {
    constexpr int K = decltype(count)::value;
    box_means<K>(
        sw, sh, r, threads,
        [&](int y, int x, double* v) {
          const double* in = &ab[(size_t(y) * sw + x) * K];
          for (int c = 0; c < K; ++c) v[c] = in[c];
        },
        [&](int y, int x, const double* m) {
          const size_t i = size_t(y) * sw + x;
          for (int c = 0; c < K; ++c) planes[c][i] = float(m[c]);
        });
  };
  if (k == 6) box_coeffs(std::integral_constant<int, 6>());
  else if (k == 5) box_coeffs(std::integral_constant<int, 5>());
  else box_coeffs(std::integral_constant<int, 4>());
  std::vector<double>().swap(ab);

  if (src.bits == 16) apply<uint16_t>(src, planes, sw, sh, s, a0, fallback, threads, alpha);
  else apply<uint8_t>(src, planes, sw, sh, s, a0, fallback, threads, alpha);
}

}  // namespace bgremove
