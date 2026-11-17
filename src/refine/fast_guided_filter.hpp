#pragma once

#include <vector>

#include "bgremove/image.hpp"
#include "bgremove/params.hpp"

namespace bgremove {

int round_half_up(double x);

// The subsample factor s and the radius at the subsampled scale, from params
// and the image's long side, the same way refine_ref computes them.
int subsample_factor(const Params& params, int long_side);
int radius_at_scale(const Params& params, int long_side, int s);

// Mean over the (2r+1)^2 window around each pixel, clipped at the borders and
// divided by the number of pixels inside. Running sums, so the cost doesn't
// depend on r.
void box_mean(const double* in, double* out, int w, int h, int r, int threads);

// Fast guided filter (He & Sun 2015, Algorithm 2) with the source RGB as the
// guide and the model's 1024x1024 alpha as the input. Writes the full-size
// alpha, clamped to [0, 1], into `alpha` (width * height floats). Full-size
// guide values are read straight from the source, so there's never a whole
// float copy of the image.
void fast_guided_filter(const Image& src, const float* a0, int r, double eps, int s, int threads, float* alpha);

}  // namespace bgremove
