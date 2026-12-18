#pragma once

#include <string>

namespace bgremove {

// Edge refinement settings. The values in params/params.json were chosen by
// comparing results on real photos, and are compiled into the build as the
// defaults.
struct Params {
  // The guided filter runs on a downscaled copy of big images, because at full
  // size it's slow and the result looks the same. 0 means pick the factor so
  // the long side is about subsample_long_side.
  int subsample_factor = 0;
  int subsample_long_side = 2048;
  // Filter window radius, in pixels of a 1024-pixel-wide image (scaled with
  // the image so the result doesn't depend on resolution), and regularization.
  double radius_1024 = 2;
  double eps = 1e-5;
  // The filter can only sharpen an edge where the photo shows one. Where it
  // fits the model's alpha badly (R^2 below fallback_high, e.g. a dark sleeve
  // on a dark background), blend back toward the model's own alpha.
  bool fallback = true;
  double fallback_low = 0.3;
  double fallback_high = 0.8;
  // Hair: where the model's alpha is a wide soft blur instead of a crisp
  // edge, a second pass with a bigger window pulls out the strands. It's kept
  // near the model's uncertain band (band_radius) and away from low-contrast
  // areas (contrast_*), where it would copy background texture instead.
  // softness_* decide how soft an area has to be for this pass to take over.
  bool soft_pass = true;
  double soft_radius_1024 = 8;
  double soft_eps = 1e-4;
  double contrast_low = 0.003;
  double contrast_high = 0.03;
  int band_radius = 3;
  int softness_radius = 6;
  double softness_low = 0.3;
  double softness_high = 0.5;
  // Blur fusion's two box sizes, for the edge colors.
  int blur_size_1 = 90;
  int blur_size_2 = 6;
  int png_level = 2;
};

// Parses `json` on top of `base`. Keys that are missing keep their value from
// `base`; unknown keys and bad values throw Error(BadArgs).
Params parse_params(const std::string& json, const Params& base = Params());

// The settings embedded at build time. Every key must be present.
const Params& default_params();

}  // namespace bgremove
