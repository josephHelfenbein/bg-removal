#include "infer/postprocess.hpp"

#include <algorithm>
#include <cmath>

namespace bgremove {

void sigmoid_in_place(std::vector<float>& v) {
  for (float& x : v) x = 1.0f / (1.0f + std::exp(-x));
}

std::vector<AlphaUpsampler::Tap> AlphaUpsampler::taps(int in_size, int out_size) {
  std::vector<Tap> t(out_size);
  const double ratio = double(in_size) / out_size;
  for (int i = 0; i < out_size; ++i) {
    const double pos = std::clamp((i + 0.5) * ratio - 0.5, 0.0, double(in_size - 1));
    const int i0 = int(std::floor(pos));
    t[i] = {i0, std::min(i0 + 1, in_size - 1), float(pos - i0)};
  }
  return t;
}

AlphaUpsampler::AlphaUpsampler(const float* alpha, int in_w, int in_h, int out_w, int out_h)
    : alpha_(alpha), in_w_(in_w), out_w_(out_w), xs_(taps(in_w, out_w)), ys_(taps(in_h, out_h)) {}

void AlphaUpsampler::rows(int y0, int y1, float* out, float* scratch) const {
  // Same order of operations as the Python reference, so the float results
  // match exactly.
  for (int y = y0; y < y1; ++y) {
    const Tap ty = ys_[y];
    const float* a = alpha_ + size_t(ty.i0) * in_w_;
    const float* b = alpha_ + size_t(ty.i1) * in_w_;
    const float wa = 1.0f - ty.w;
    for (int x = 0; x < in_w_; ++x) scratch[x] = a[x] * wa + b[x] * ty.w;
    float* dst = out + size_t(y - y0) * out_w_;
    for (int x = 0; x < out_w_; ++x) {
      const Tap tx = xs_[x];
      dst[x] = scratch[tx.i0] * (1.0f - tx.w) + scratch[tx.i1] * tx.w;
    }
  }
}

}  // namespace bgremove
