#include "refine/compose.hpp"

#include <algorithm>
#include <cmath>

namespace bgremove {
namespace {

template <class In, class Out>
Out convert(In v) {
  if constexpr (sizeof(In) == sizeof(Out)) return Out(v);
  else if constexpr (sizeof(Out) == 2) return Out(v * 257u);
  else return Out((uint32_t(v) * 2 + 257) / 514);
}

template <class In>
void finalize(const Image& src, float* alpha, int y0, int y1, const Snap& snap) {
  const int c = src.channels, s = src.samples();
  const float maxval = float(src.maxval());
  // NumPy compares the float32 alpha against float32 copies of the thresholds.
  const float lo = float(snap.tau0), hi = float(1.0 - snap.tau1);
  for (int y = y0; y < y1; ++y) {
    const In* p = src.row<In>(y);
    for (int x = 0; x < src.width; ++x, p += s, ++alpha) {
      float a = std::clamp(*alpha, 0.0f, 1.0f);
      if (src.has_alpha) a *= float(p[c]) / maxval;
      if (a < lo) a = 0.0f;
      if (a > hi) a = 1.0f;
      *alpha = a;
    }
  }
}

template <class In, class Out>
void compose(const Image& src, const float* alpha, const float* F, int y0, int y1, bool mask_only, Out* out) {
  const int c = src.channels, s = src.samples();
  const uint32_t maxval = sizeof(Out) == 2 ? 65535 : 255;
  for (int y = y0; y < y1; ++y) {
    const In* p = src.row<In>(y);
    for (int x = 0; x < src.width; ++x, p += s, ++alpha) {
      const uint32_t q = quantize(*alpha, maxval);
      if (mask_only) {
        *out++ = Out(q);
        continue;
      }
      for (int i = 0; i < c; ++i) {
        if (q == 0) out[i] = 0;
        else if (q == maxval || !F) out[i] = convert<In, Out>(p[i]);
        else out[i] = Out(std::floor(double(std::clamp(F[i], 0.0f, 1.0f)) * maxval + 0.5));
      }
      out[c] = Out(q);
      out += c + 1;
      if (F) F += 3;
    }
  }
}

template <class In>
void compose_from(const Image& src, const float* alpha, const float* F, int y0, int y1, const ComposeOptions& o,
                  uint8_t* out) {
  if (o.bits == 16) compose<In>(src, alpha, F, y0, y1, o.mask_only, reinterpret_cast<uint16_t*>(out));
  else compose<In>(src, alpha, F, y0, y1, o.mask_only, out);
}

}  // namespace

void finalize_alpha(const Image& src, float* alpha, int y0, int y1, const Snap& snap) {
  if (src.bits == 16) finalize<uint16_t>(src, alpha, y0, y1, snap);
  else finalize<uint8_t>(src, alpha, y0, y1, snap);
}

void compose_rows(const Image& src, const float* alpha, const float* F, int y0, int y1,
                  const ComposeOptions& options, uint8_t* out) {
  if (src.bits == 16) compose_from<uint16_t>(src, alpha, F, y0, y1, options, out);
  else compose_from<uint8_t>(src, alpha, F, y0, y1, options, out);
}

}  // namespace bgremove
