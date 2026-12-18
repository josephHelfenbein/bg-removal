#pragma once

#include <cstdint>

#include "bgremove/image.hpp"

namespace bgremove {

// Clamps rows [y0, y1) of the full-size alpha and multiplies in the source's
// own alpha, so pixels transparent in the original stay transparent. `alpha`
// points at row y0.
void finalize_alpha(const Image& src, float* alpha, int y0, int y1);

// Alpha in [0, 1] to an integer 0..maxval, rounding half up.
inline uint32_t quantize(float alpha, uint32_t maxval) { return uint32_t(double(alpha) * maxval + 0.5); }

struct ComposeOptions {
  int bits = 8;            // output bit depth
  bool mask_only = false;  // write just the quantized alpha, one sample per pixel
};

// Builds output rows [y0, y1). Fully opaque pixels keep the original color
// exactly, fully transparent ones are set to 0 (there's no point keeping the
// hidden background, and zeros compress well), and edge pixels get the
// estimated foreground color F. With F null the original colors are kept at
// the edge too. `alpha` and `F` point at row y0.
void compose_rows(const Image& src, const float* alpha, const float* F, int y0, int y1,
                  const ComposeOptions& options, uint8_t* out);

}  // namespace bgremove
