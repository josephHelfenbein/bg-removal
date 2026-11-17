#pragma once

#include <string>

#include "bgremove/params.hpp"

namespace bgremove {

enum class OutputFormat { Png, Webp, Tiff };

struct Options {
  std::string input;
  std::string output;  // empty means <stem>_nobg.<ext> next to the input
  OutputFormat format = OutputFormat::Png;
  int depth = 0;  // 8 or 16; 0 means the input's depth (8 for WebP)
  std::string model = "general";  // or a path to an .onnx file
  int threads = 0;  // 0 means all cores
  double max_megapixels = 64;
  bool no_refine = false;
  bool mask_only = false;
  bool overwrite = false;
};

struct Timings {
  double decode_ms = 0;
  double preprocess_ms = 0;
  double model_load_ms = 0;
  double inference_ms = 0;
  double alpha_ms = 0;
  double foreground_ms = 0;
  double compose_encode_ms = 0;
  double total_ms = 0;
  double peak_rss_mb = 0;

  std::string to_json() const;
};

const char* extension(OutputFormat format);  // ".png", ".webp", ".tif"
std::string default_output_path(const std::string& input, OutputFormat format = OutputFormat::Png);

// Runs one image through decode, model, refinement and compose, and writes
// the output. Returns false if the output already existed and was left alone.
// Throws Error on failure.
bool process_file(const Options& options, const Params& params, Timings* timings);

}  // namespace bgremove
