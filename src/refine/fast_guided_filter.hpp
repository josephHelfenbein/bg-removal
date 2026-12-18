#pragma once

#include <vector>

#include "bgremove/image.hpp"
#include "bgremove/params.hpp"

namespace bgremove {

// How much to downscale the image for the filter, and the filter radius at
// that scale, for an image whose long side is `long_side`.
int subsample_factor(const Params& params, int long_side);
int radius_at_scale(const Params& params, int long_side, int s);

// Mean over the (2r+1)^2 window around each pixel. Near the border, only the
// pixels inside the image count. Uses running sums, so a big radius costs no
// more than a small one.
void box_mean(const double* in, double* out, int w, int h, int r, int threads);

// The filter sharpens an edge using the colors in the photo. Where the photo
// has no visible edge (a dark sleeve on a dark background), it can only blur
// the model's edge into a wide ramp, which looks worse than doing nothing.
// So the result can be blended back toward the model's own (upscaled) alpha,
// using up to three weights multiplied together:
//
// - fit: how well each window's linear model explains the alpha (R^2),
//   ramped from 0 at `low` to 1 at `high`. A window with flat alpha counts as
//   a perfect fit, since there's no edge there to get wrong.
// - contrast: how much the photo's colors vary in the window.
// - band: only near the model's uncertain edge (see band_weight).
//
// The main pass uses fit alone. The second pass for hair uses contrast and
// band, because fit turned out to let the model's blur back into dark hair.
struct Fallback {
  bool fit = false;
  double low = 0.3, high = 0.8;
  bool contrast = false;
  double contrast_low = 0.003, contrast_high = 0.03;
  const float* band = nullptr;

  bool gated() const { return fit || contrast || band; }
};

// Weights on the model's 1024x1024 grid. band_weight is 1 within k pixels of
// where the model is unsure (alpha neither near 0 nor near 1) and fades out
// over another k. softness_weight is 0 where the model's edge is crisp and 1
// where it's a wide soft area, which is what hair looks like to the model.
std::vector<float> band_weight(const float* a0, int k, int threads);
std::vector<float> softness_weight(const float* a0, int k, double low, double high, int threads);

// The model only sees a 1024x1024 copy of the photo, so its edges are soft
// once scaled back up to 12 or 50 megapixels. The fast guided filter (He & Sun
// 2015) sharpens them using the full-size photo: in each small window it
// models alpha as a linear function of the RGB values, so the alpha edge
// snaps to where the colors change. `s` is the downscale factor the filter
// works at; the result is written at full size into `alpha`. The photo is
// read directly, never copied as floats, to keep memory down on big images.
void fast_guided_filter(const Image& src, const float* a0, int r, double eps, int s, int threads, float* alpha,
                        const Fallback& fallback = Fallback());

}  // namespace bgremove
