#pragma once

#include <cstdint>

#include "bgremove/image.hpp"

namespace bgremove {

struct Snap {
  double tau0 = 0;  // alpha below this becomes 0
  double tau1 = 0;  // alpha above 1 - tau1 becomes 1
};

// Clamps rows [y0, y1) of the full-size alpha, multiplies in the source's own
// alpha if it has one, and snaps. `alpha` points at row y0.
void finalize_alpha(const Image& src, float* alpha, int y0, int y1, const Snap& snap);

// Alpha quantized to `bits`: floor(alpha * M + 0.5).
inline uint32_t quantize(float alpha, uint32_t maxval) { return uint32_t(double(alpha) * maxval + 0.5); }

struct ComposeOptions {
  int bits = 8;            // output bit depth
  bool mask_only = false;  // write just the quantized alpha, one sample per pixel
};

// Output rows [y0, y1). Where the quantized alpha is the maximum the color is
// the source pixel (converted to the output depth: 8 to 16 bits multiplies by
// 257, 16 to 8 rounds v / 257), where it is 0 the color is 0, and in between
// it's round(clamp(F) * M). With F null the source color is used there too,
// which is the --no-refine rule. `alpha` and `F` point at row y0; F has three
// floats per pixel and gray images use the first. Alpha is straight.
void compose_rows(const Image& src, const float* alpha, const float* F, int y0, int y1,
                  const ComposeOptions& options, uint8_t* out);

}  // namespace bgremove
