#include "refine/compose.hpp"

#include <algorithm>
#include <cmath>

namespace bgremove {
namespace {

template <class T>
void compose(const Image& src, const float* alpha, int y0, int y1, const Snap& snap, T* out) {
  const int c = src.channels, s = src.samples();
  const double maxval = src.maxval();
  const float fmax = float(maxval);
  // NumPy compares the float32 alpha against float32 copies of the thresholds.
  const float lo = float(snap.tau0), hi = float(1.0 - snap.tau1);
  for (int y = y0; y < y1; ++y) {
    const T* p = src.row<T>(y);
    for (int x = 0; x < src.width; ++x, p += s, out += c + 1, ++alpha) {
      float a = std::clamp(*alpha, 0.0f, 1.0f);
      if (src.has_alpha) a *= float(p[c]) / fmax;
      if (a < lo) a = 0.0f;
      if (a > hi) a = 1.0f;
      const T q = T(std::floor(double(a) * maxval + 0.5));
      for (int i = 0; i < c; ++i) out[i] = q == 0 ? T(0) : p[i];
      out[c] = q;
    }
  }
}

}  // namespace

void compose_rows(const Image& src, const float* alpha, int y0, int y1, const Snap& snap, uint8_t* out) {
  if (src.bits == 16) compose(src, alpha, y0, y1, snap, reinterpret_cast<uint16_t*>(out));
  else compose(src, alpha, y0, y1, snap, out);
}

}  // namespace bgremove
