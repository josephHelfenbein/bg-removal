#pragma once

#include <cstdint>

#include "bgremove/image.hpp"

namespace bgremove {

struct Snap {
  double tau0 = 0;  // alpha below this becomes 0
  double tau1 = 0;  // alpha above 1 - tau1 becomes 1
};

// Builds output rows [y0, y1) from the source and the full-size alpha for
// those rows. Alpha is clamped, multiplied by any source alpha, snapped and
// quantized to the source's bit depth. Color is 0 where the quantized alpha
// is 0 and the source pixel everywhere else; until refinement exists there's
// no foreground estimate to use. Alpha is straight. `out` gets
// src.channels + 1 samples per pixel.
void compose_rows(const Image& src, const float* alpha, int y0, int y1, const Snap& snap, uint8_t* out);

}  // namespace bgremove
