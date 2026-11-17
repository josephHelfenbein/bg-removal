#include "refine/fast_guided_filter.hpp"

#include <algorithm>
#include <cmath>

#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "parallel.hpp"

namespace bgremove {
namespace {

using Plane = std::vector<double>;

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

// Per pixel a = (Sigma + eps I)^-1 cov(I, p) and b = mean_p - a . mean_I,
// with the symmetric 3x3 system solved by cofactors.
void solve(const Plane (&mean_I)[3], const Plane& mean_p, const Plane (&corr_II)[6], const Plane (&corr_Ip)[3],
           double eps, int w, int h, int threads, Plane (&a)[3], Plane& b) {
  parallel_for(0, h, threads, [&](int lo, int hi) {
    for (size_t i = size_t(lo) * w; i < size_t(hi) * w; ++i) {
      const double mr = mean_I[0][i], mg = mean_I[1][i], mb = mean_I[2][i], mp = mean_p[i];
      const double s11 = corr_II[0][i] - mr * mr + eps;
      const double s12 = corr_II[1][i] - mr * mg;
      const double s13 = corr_II[2][i] - mr * mb;
      const double s22 = corr_II[3][i] - mg * mg + eps;
      const double s23 = corr_II[4][i] - mg * mb;
      const double s33 = corr_II[5][i] - mb * mb + eps;
      const double c11 = s22 * s33 - s23 * s23;
      const double c12 = s13 * s23 - s12 * s33;
      const double c13 = s12 * s23 - s13 * s22;
      const double c22 = s11 * s33 - s13 * s13;
      const double c23 = s12 * s13 - s11 * s23;
      const double c33 = s11 * s22 - s12 * s12;
      // det >= eps^3 in exact arithmetic; the floor is only there for rounding.
      const double inv_det = 1.0 / std::max(s11 * c11 + s12 * c12 + s13 * c13, 1e-300);
      const double pr = corr_Ip[0][i] - mr * mp, pg = corr_Ip[1][i] - mg * mp, pb = corr_Ip[2][i] - mb * mp;
      const double a0 = (c11 * pr + c12 * pg + c13 * pb) * inv_det;
      const double a1 = (c12 * pr + c22 * pg + c23 * pb) * inv_det;
      const double a2 = (c13 * pr + c23 * pg + c33 * pb) * inv_det;
      a[0][i] = a0;
      a[1][i] = a1;
      a[2][i] = a2;
      b[i] = mp - (a0 * mr + a1 * mg + a2 * mb);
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
  // Vertical running sums into `out`, then horizontal ones in place.
  parallel_for(0, w, threads, [&](int lo, int hi) {
    const int n = hi - lo;
    std::vector<double> sum(n, 0.0);
    for (int y = 0; y <= std::min(r, h - 1); ++y) {
      for (int x = 0; x < n; ++x) sum[x] += in[size_t(y) * w + lo + x];
    }
    for (int y = 0; y < h; ++y) {
      if (y > 0) {
        if (y + r < h) for (int x = 0; x < n; ++x) sum[x] += in[size_t(y + r) * w + lo + x];
        if (y - r - 1 >= 0) for (int x = 0; x < n; ++x) sum[x] -= in[size_t(y - r - 1) * w + lo + x];
      }
      std::copy(sum.begin(), sum.end(), out + size_t(y) * w + lo);
    }
  });
  parallel_for(0, h, threads, [&](int lo, int hi) {
    std::vector<double> line(w);
    for (int y = lo; y < hi; ++y) {
      double* row = out + size_t(y) * w;
      std::copy(row, row + w, line.begin());
      const double rows = std::min(y + r, h - 1) - std::max(y - r, 0) + 1;
      double sum = 0.0;
      for (int x = 0; x <= std::min(r, w - 1); ++x) sum += line[x];
      for (int x = 0; x < w; ++x) {
        if (x > 0) {
          if (x + r < w) sum += line[x + r];
          if (x - r - 1 >= 0) sum -= line[x - r - 1];
        }
        const double cols = std::min(x + r, w - 1) - std::max(x - r, 0) + 1;
        row[x] = sum / (rows * cols);
      }
    }
  });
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
    std::vector<float> scratch(kModelSize);
    resize.rows(0, sh, p.data(), scratch.data());
  }

  // Box means of I, p, the six products I_i * I_j and I_i * p, in float64.
  // Each input plane is built just before it's filtered.
  Plane mean_I[3], mean_p, corr_II[6], corr_Ip[3], tmp(n);
  auto filtered = [&](auto value) {
    for (size_t i = 0; i < n; ++i) tmp[i] = value(i);
    Plane out(n);
    box_mean(tmp.data(), out.data(), sw, sh, r, threads);
    return out;
  };
  for (int c = 0; c < 3; ++c) mean_I[c] = filtered([&](size_t i) { return double(I[c][i]); });
  mean_p = filtered([&](size_t i) { return double(p[i]); });
  const int pairs[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  for (int k = 0; k < 6; ++k) {
    const auto& u = I[pairs[k][0]];
    const auto& v = I[pairs[k][1]];
    corr_II[k] = filtered([&](size_t i) { return double(u[i]) * double(v[i]); });
  }
  for (int c = 0; c < 3; ++c) corr_Ip[c] = filtered([&](size_t i) { return double(I[c][i]) * double(p[i]); });

  Plane a[3] = {Plane(n), Plane(n), Plane(n)}, b(n);
  solve(mean_I, mean_p, corr_II, corr_Ip, eps, sw, sh, threads, a, b);
  for (auto& plane : corr_II) Plane().swap(plane);
  for (auto& plane : corr_Ip) Plane().swap(plane);

  std::vector<float> mean_a[3], mean_b(n);
  for (int c = 0; c < 3; ++c) {
    box_mean(a[c].data(), tmp.data(), sw, sh, r, threads);
    mean_a[c].assign(tmp.begin(), tmp.end());
  }
  box_mean(b.data(), tmp.data(), sw, sh, r, threads);
  mean_b.assign(tmp.begin(), tmp.end());

  if (src.bits == 16) apply<uint16_t>(src, mean_a, mean_b, sw, sh, s, threads, alpha);
  else apply<uint8_t>(src, mean_a, mean_b, sw, sh, s, threads, alpha);
}

}  // namespace bgremove
