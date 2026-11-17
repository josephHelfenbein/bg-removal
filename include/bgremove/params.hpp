#pragma once

#include <string>

namespace bgremove {

// Refinement settings from params/params.json. The file is a flat JSON
// object; the copy in the repo is embedded at build time as the defaults.
struct Params {
  int subsample_factor = 0;  // 0 means max(1, round(long side / subsample_long_side))
  int subsample_long_side = 2048;
  double radius_1024 = 8;
  double eps = 1e-4;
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
