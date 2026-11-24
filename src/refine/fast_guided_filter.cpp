#include "refine/fast_guided_filter.hpp"

#include <algorithm>
#include <cmath>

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

template <class T>
void apply(const Image& src, const std::vector<float> (&mean_a)[3], const std::vector<float>& mean_b, int sw, int sh,
           int s, int threads, float* alpha) {
  const std::vector<Tap> xs = taps(src.width, sw, s), ys = taps(src.height, sh, s);
  const int samples = src.samples();
  const float maxval = float(src.maxval());
  parallel_for(0, src.height, threads, [&](int lo, int hi) {
    std::vector<float> row(size_t(sw) * 4);  // a0, a1, a2, b interleaved, lerped to this row
    for (int y = lo; y < hi; ++y) {
      const Tap ty = ys[y];
      const float wa = 1.0f - ty.w;
      for (int x = 0; x < sw; ++x) {
        const size_t i0 = size_t(ty.i0) * sw + x, i1 = size_t(ty.i1) * sw + x;
        for (int c = 0; c < 3; ++c) row[size_t(x) * 4 + c] = mean_a[c][i0] * wa + mean_a[c][i1] * ty.w;
        row[size_t(x) * 4 + 3] = mean_b[i0] * wa + mean_b[i1] * ty.w;
      }
      const T* p = src.row<T>(y);
      float* out = alpha + size_t(y) * src.width;
      for (int x = 0; x < src.width; ++x, p += samples) {
        const Tap tx = xs[x];
        const float* l = &row[size_t(tx.i0) * 4];
        const float* r = &row[size_t(tx.i1) * 4];
        const float wl = 1.0f - tx.w;
        float m[4];
        for (int c = 0; c < 4; ++c) m[c] = l[c] * wl + r[c] * tx.w;
        // Same order as NumPy's (mean_a * I).sum(axis=-1) + mean_b.
        float q = m[0] * guide(p, 0, src.channels, maxval);
        q = q + m[1] * guide(p, 1, src.channels, maxval);
        q = q + m[2] * guide(p, 2, src.channels, maxval);
        out[x] = std::clamp(q + m[3], 0.0f, 1.0f);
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

void box_mean(const double* in, double* out, int w, int h, int r, int threads) {
  box_means<1>(
      w, h, r, threads, [&](int y, int x, double* v) { v[0] = in[size_t(y) * w + x]; },
      [&](int y, int x, const double* mean) { out[size_t(y) * w + x] = mean[0]; });
}

void fast_guided_filter(const Image& src, const float* a0, int r, double eps, int s, int threads, float* alpha) {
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

  // Box means of I, p, the six products I_i * I_j and the three I_i * p, in
  // float64, then per pixel a = (Sigma + eps I)^-1 cov(I, p) and
  // b = mean_p - a . mean_I, with the symmetric 3x3 system solved by
  // cofactors. a and b are worked out as each pixel's means come out, so the
  // thirteen mean planes are never stored.
  std::vector<double> ab(n * 4);  // a0, a1, a2, b per pixel
  box_means<13>(
      sw, sh, r, threads,
      [&](int y, int x, double* v) {
        const size_t i = size_t(y) * sw + x;
        const double r_ = I[0][i], g = I[1][i], b = I[2][i], q = p[i];
        v[0] = r_, v[1] = g, v[2] = b, v[3] = q;
        v[4] = r_ * r_, v[5] = r_ * g, v[6] = r_ * b, v[7] = g * g, v[8] = g * b, v[9] = b * b;
        v[10] = r_ * q, v[11] = g * q, v[12] = b * q;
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
        double* out = &ab[(size_t(y) * sw + x) * 4];
        out[0] = (c11 * pr + c12 * pg + c13 * pb) * inv_det;
        out[1] = (c12 * pr + c22 * pg + c23 * pb) * inv_det;
        out[2] = (c13 * pr + c23 * pg + c33 * pb) * inv_det;
        out[3] = mp - (out[0] * mr + out[1] * mg + out[2] * mb);
      });
  for (auto& plane : I) std::vector<float>().swap(plane);
  std::vector<float>().swap(p);

  std::vector<float> mean_a[3] = {std::vector<float>(n), std::vector<float>(n), std::vector<float>(n)}, mean_b(n);
  box_means<4>(
      sw, sh, r, threads,
      [&](int y, int x, double* v) {
        const double* in = &ab[(size_t(y) * sw + x) * 4];
        for (int c = 0; c < 4; ++c) v[c] = in[c];
      },
      [&](int y, int x, const double* m) {
        const size_t i = size_t(y) * sw + x;
        for (int c = 0; c < 3; ++c) mean_a[c][i] = float(m[c]);
        mean_b[i] = float(m[3]);
      });
  std::vector<double>().swap(ab);

  if (src.bits == 16) apply<uint16_t>(src, mean_a, mean_b, sw, sh, s, threads, alpha);
  else apply<uint8_t>(src, mean_a, mean_b, sw, sh, s, threads, alpha);
}

}  // namespace bgremove
