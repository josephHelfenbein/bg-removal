#include "refine/foreground.hpp"

#include <algorithm>
#include <vector>

#include "parallel.hpp"

namespace bgremove {
namespace {

// OpenCV's borderInterpolate for BORDER_REFLECT_101 (gfedcb|abcdefgh|gfedcba),
// including the repeated reflection it does when the box is wider than the image.
int reflect101(int p, int len) {
  if (len == 1) return 0;
  while (p < 0 || p >= len) p = p < 0 ? -p : 2 * (len - 1) - p;
  return p;
}

// Source index of every position the box touches, from -anchor to len - 1 + k - 1 - anchor.
std::vector<int> border_table(int len, int k) {
  const int anchor = k / 2;
  std::vector<int> t(size_t(len) + k - 1);
  for (int i = 0; i < int(t.size()); ++i) t[i] = reflect101(i - anchor, len);
  return t;
}

}  // namespace

void box_blur(const float* in, int w, int h, int channels, int k, float* out, int threads) {
  const std::vector<int> xs = border_table(w, k), ys = border_table(h, k);
  const size_t row = size_t(w) * channels;
  std::vector<double> sums(size_t(h) * row);

  // Horizontal sums.
  parallel_for(0, h, threads, [&](int lo, int hi) {
    std::vector<double> acc(channels);
    for (int y = lo; y < hi; ++y) {
      const float* src = in + size_t(y) * row;
      double* dst = &sums[size_t(y) * row];
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int i = 0; i < k; ++i) {
        for (int c = 0; c < channels; ++c) acc[c] += src[size_t(xs[i]) * channels + c];
      }
      for (int x = 0; x < w; ++x) {
        if (x > 0) {
          for (int c = 0; c < channels; ++c) {
            acc[c] += src[size_t(xs[x + k - 1]) * channels + c] - src[size_t(xs[x - 1]) * channels + c];
          }
        }
        for (int c = 0; c < channels; ++c) dst[size_t(x) * channels + c] = acc[c];
      }
    }
  });

  // Vertical sums of those, scaled.
  const double scale = 1.0 / (double(k) * k);
  parallel_for(0, int(row), threads, [&](int lo, int hi) {
    const int n = hi - lo;
    std::vector<double> acc(n, 0.0);
    for (int i = 0; i < k; ++i) {
      const double* s = &sums[size_t(ys[i]) * row + lo];
      for (int j = 0; j < n; ++j) acc[j] += s[j];
    }
    for (int y = 0; y < h; ++y) {
      if (y > 0) {
        const double* add = &sums[size_t(ys[y + k - 1]) * row + lo];
        const double* sub = &sums[size_t(ys[y - 1]) * row + lo];
        for (int j = 0; j < n; ++j) acc[j] += add[j] - sub[j];
      }
      float* dst = out + size_t(y) * row + lo;
      for (int j = 0; j < n; ++j) dst[j] = float(acc[j] * scale);
    }
  });
}

void blur_fusion(const float* image, const float* alpha, int w, int h, int k1, int k2, float* F, int threads) {
  const size_t px = size_t(w) * h, n = px * 3;
  std::vector<float> blurred_alpha(px), FA(n), BA(n), blurred_F(n), blurred_B(n), B(n);

  // One pass, in float32 in the same order as the NumPy code:
  //   blurred_F = blur(F * a) / (blur(a) + 1e-5)
  //   blurred_B = blur(B * (1 - a)) / ((1 - blur(a)) + 1e-5)
  //   F = clip(blurred_F + a * (image - a * blurred_F - (1 - a) * blurred_B), 0, 1)
  auto pass = [&](const float* f_in, const float* b_in, int k, float* f_out) {
    box_blur(alpha, w, h, 1, k, blurred_alpha.data(), threads);
    for (size_t p = 0; p < px; ++p) {
      for (size_t i = p * 3; i < p * 3 + 3; ++i) {
        FA[i] = f_in[i] * alpha[p];
        BA[i] = b_in[i] * (1.0f - alpha[p]);
      }
    }
    box_blur(FA.data(), w, h, 3, k, blurred_F.data(), threads);
    box_blur(BA.data(), w, h, 3, k, blurred_B.data(), threads);
    parallel_for(0, int(px), threads, [&](int lo, int hi) {
      for (size_t p = size_t(lo); p < size_t(hi); ++p) {
        const float a = alpha[p], ba = blurred_alpha[p];
        for (size_t i = p * 3; i < p * 3 + 3; ++i) {
          const float bf = blurred_F[i] / (ba + 1e-5f);
          const float bb = blurred_B[i] / ((1.0f - ba) + 1e-5f);
          blurred_B[i] = bb;  // the second pass starts from this
          const float v = bf + a * ((image[i] - a * bf) - (1.0f - a) * bb);
          f_out[i] = std::clamp(v, 0.0f, 1.0f);
        }
      }
    });
  };
  pass(image, image, k1, F);
  B.swap(blurred_B);
  pass(F, B.data(), k2, F);
}

}  // namespace bgremove
