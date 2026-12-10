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

// Where the guide can't explain the model's alpha, the filter can only blur
// it: a dark sleeve on a dark background comes out as a wide ramp. The output
// can be blended toward the plain upsampled alpha, w * filtered + (1 - w) *
// plain, with w the product of up to three gates:
//
// - fit: the R^2 of each window's linear fit,
//   (a . cov(I, p) + 1e-6) / (var(p) + 1e-6) clamped to [0, 1], box-filtered
//   and upsampled like a and b, mapped from [low, high] to [0, 1]. The 1e-6
//   makes a window with flat alpha count as fully explained, without a
//   threshold.
// - contrast: the guide's contrast, tr(Sigma), filtered the same way and
//   mapped from [contrast_low, contrast_high].
// - band: a weight on the model's 1024x1024 grid (band_weight), upsampled
//   like the plain alpha.
//
// The main pass uses R^2 alone; the soft pass for hair uses contrast and band.
struct Fallback {
  bool fit = false;
  double low = 0.3, high = 0.8;
  bool contrast = false;
  double contrast_low = 0.003, contrast_high = 0.03;
  const float* band = nullptr;

  bool gated() const { return fit || contrast || band; }
};

// Weights on the model's 1024x1024 grid. band_weight is 1 within k pixels of
// where 0.02 < a0 < 0.98, easing to 0 over another k. softness_weight maps the
// fraction of pixels with 0.05 < a0 < 0.95 within k from [low, high] to
// [0, 1]: 0 on a crisp transition, 1 where the model left a wide area in
// between, as it does in hair.
std::vector<float> band_weight(const float* a0, int k, int threads);
std::vector<float> softness_weight(const float* a0, int k, double low, double high, int threads);

// Fast guided filter (He & Sun 2015, Algorithm 2) with the source RGB as the
// guide and the model's 1024x1024 alpha as the input. Writes the full-size
// alpha, clamped to [0, 1], into `alpha` (width * height floats). Full-size
// guide values are read straight from the source, so there's never a whole
// float copy of the image.
void fast_guided_filter(const Image& src, const float* a0, int r, double eps, int s, int threads, float* alpha,
                        const Fallback& fallback = Fallback());

}  // namespace bgremove
