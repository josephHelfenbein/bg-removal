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

// The k x k box sums of a w x h grid of C-channel values, with cv2.blur's
// anchor and border rule, in float64. load(y, x, v) puts the C values of
// pixel (x, y) in v; emit(y, x, sum) gets the C sums of the box at (x, y).
//
// Each thread takes a range of columns, slides a sum down k rows for every
// column it touches and sums across those, so the float64 sums stay in cache.
// Down then across matches cv2.blur slightly more often than the other way
// round. The sum across restarts every kColumnBlock columns and threads get
// whole blocks, so the rounding doesn't depend on the thread count.
constexpr int kColumnBlock = 256;

template <int C, class Load, class Emit>
void box_sums(int w, int h, int k, int threads, Load load, Emit emit) {
  const std::vector<int> xs = border_table(w, k), ys = border_table(h, k);
  const int blocks = (w + kColumnBlock - 1) / kColumnBlock;
  parallel_for(0, blocks, threads, [&](int b0, int b1) {
    const int lo = b0 * kColumnBlock, hi = std::min(w, b1 * kColumnBlock);
    const int n = hi - lo + k - 1;  // table positions lo .. hi + k - 2
    std::vector<double> V(size_t(n) * C, 0.0);
    auto update = [&](int y, double sign) {
      float v[C];
      for (int j = 0; j < n; ++j) {
        load(y, xs[lo + j], v);
        for (int c = 0; c < C; ++c) V[size_t(j) * C + c] += sign * v[c];
      }
    };
    for (int i = 0; i < k; ++i) update(ys[i], 1.0);
    for (int y = 0; y < h; ++y) {
      if (y > 0) {
        update(ys[y + k - 1], 1.0);
        update(ys[y - 1], -1.0);
      }
      double acc[C] = {};
      for (int x = lo; x < hi; ++x) {
        if (x % kColumnBlock == 0) {
          for (int c = 0; c < C; ++c) acc[c] = 0.0;
          for (int j = 0; j < k; ++j) {
            for (int c = 0; c < C; ++c) acc[c] += V[size_t(x - lo + j) * C + c];
          }
        } else {
          const double* add = &V[size_t(x - lo + k - 1) * C];
          const double* sub = &V[size_t(x - lo - 1) * C];
          for (int c = 0; c < C; ++c) acc[c] += add[c] - sub[c];
        }
        emit(y, x, acc);
      }
    }
  });
}

template <int C>
void box_blur_c(const float* in, int w, int h, int k, float* out, int threads) {
  const double scale = 1.0 / (double(k) * k);
  const size_t row = size_t(w) * C;
  box_sums<C>(
      w, h, k, threads,
      [&](int y, int x, float* v) {
        for (int c = 0; c < C; ++c) v[c] = in[size_t(y) * row + size_t(x) * C + c];
      },
      [&](int y, int x, const double* sum) {
        for (int c = 0; c < C; ++c) out[size_t(y) * row + size_t(x) * C + c] = float(sum[c] * scale);
      });
}

}  // namespace

void box_blur(const float* in, int w, int h, int channels, int k, float* out, int threads) {
  if (channels == 1) box_blur_c<1>(in, w, h, k, out, threads);
  else box_blur_c<3>(in, w, h, k, out, threads);
}

void blur_fusion(const float* image, const float* alpha, int w, int h, int k1, int k2, float* F, int threads,
                 BlurFusionScratch* scratch) {
  const size_t n = size_t(w) * h * 3;
  BlurFusionScratch local;
  BlurFusionScratch& s = scratch ? *scratch : local;
  s.F1.resize(n);
  s.B1.resize(n);

  // One pass, in float32 in the same order as the NumPy code:
  //   blurred_F = blur(F * a) / (blur(a) + 1e-5)
  //   blurred_B = blur(B * (1 - a)) / ((1 - blur(a)) + 1e-5)
  //   F = clip(blurred_F + a * (image - a * blurred_F - (1 - a) * blurred_B), 0, 1)
  // The three blurs are one box sum over seven channels (a, F * a, B * (1 - a)),
  // and F is worked out as each box comes out, so none of the blurred images
  // is stored. blurred_B is kept when the next pass needs it as its B.
  auto pass = [&](const float* f_in, const float* b_in, int k, float* f_out, float* b_out) {
    const double scale = 1.0 / (double(k) * k);
    box_sums<7>(
        w, h, k, threads,
        [&](int y, int x, float* v) {
          const size_t p = size_t(y) * w + x;
          const float a = alpha[p];
          v[0] = a;
          for (int c = 0; c < 3; ++c) {
            v[1 + c] = f_in[p * 3 + c] * a;
            v[4 + c] = b_in[p * 3 + c] * (1.0f - a);
          }
        },
        [&](int y, int x, const double* sum) {
          const size_t p = size_t(y) * w + x;
          const float a = alpha[p], ba = float(sum[0] * scale);
          for (int c = 0; c < 3; ++c) {
            const float bf = float(sum[1 + c] * scale) / (ba + 1e-5f);
            const float bb = float(sum[4 + c] * scale) / ((1.0f - ba) + 1e-5f);
            if (b_out) b_out[p * 3 + c] = bb;
            const float v = bf + a * ((image[p * 3 + c] - a * bf) - (1.0f - a) * bb);
            f_out[p * 3 + c] = std::clamp(v, 0.0f, 1.0f);
          }
        });
  };
  pass(image, image, k1, s.F1.data(), s.B1.data());
  pass(s.F1.data(), s.B1.data(), k2, F, nullptr);
}

}  // namespace bgremove
