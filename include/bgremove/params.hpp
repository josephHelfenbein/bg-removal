#pragma once

#include <string>

namespace bgremove {

// Refinement settings from params/params.json. The file is a flat JSON
// object; the copy in the repo is embedded at build time as the defaults.
struct Params {
  int subsample_factor = 0;  // 0 means max(1, round(long side / subsample_long_side))
  int subsample_long_side = 2048;
  double radius_1024 = 2;
  double eps = 1e-5;
  // Where the guide explains little of the model's alpha (R^2 of the filter's
  // local linear fit below fallback_high), blend toward the plain upsampled
  // alpha, all the way below fallback_low.
  bool fallback = true;
  double fallback_low = 0.3;
  double fallback_high = 0.8;
  // Where the model's alpha is soft rather than a crisp transition (hair), a
  // second filter pass with the larger soft_radius_1024 and soft_eps takes
  // over: for each pixel, the fraction of the model's alpha strictly in
  // between within softness_radius (model pixels) is mapped from
  // [softness_low, softness_high] to a weight from 0 to 1. The soft pass falls
  // back to the plain alpha where the guide has little contrast (tr Sigma
  // ramping over [contrast_low, contrast_high]) and beyond band_radius model
  // pixels of the model's uncertain band.
  bool soft_pass = true;
  double soft_radius_1024 = 8;
  double soft_eps = 1e-4;
  double contrast_low = 0.003;
  double contrast_high = 0.03;
  int band_radius = 3;
  int softness_radius = 6;
  double softness_low = 0.3;
  double softness_high = 0.5;
  double tau0 = 0;
  double tau1 = 0;
  std::string foreground = "blur_fusion";
  int blur_size_1 = 90;
  int blur_size_2 = 6;
  bool blur_sizes_scaled = false;
  int png_level = 2;
};

// Parses `json` on top of `base`. Keys that are missing keep their value from
// `base`; unknown keys and bad values throw Error(BadArgs).
Params parse_params(const std::string& json, const Params& base = Params());

// The settings embedded at build time. Every key must be present.
const Params& default_params();

}  // namespace bgremove
