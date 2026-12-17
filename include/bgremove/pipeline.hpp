#pragma once

#include <string>

#include "bgremove/params.hpp"

namespace bgremove {

enum class OutputFormat { Png, Webp, Tiff };
enum class Device { Auto, Cpu, Cuda, TensorRT };

// What refinement does after the model:
//   Full    guided-filter alpha and estimated edge colors
//   Colors  plain upsampled alpha, with estimated edge colors
//   None    plain upsampled alpha and the source's colors (--no-refine)
enum class Refine { Full, Colors, None };

struct Options {
  std::string input;
  std::string output;  // empty means <stem>_nobg.<ext> next to the input
  OutputFormat format = OutputFormat::Png;
  int depth = 0;  // 8 or 16; 0 means the input's depth (8 for WebP)
  std::string model = "general";  // or a path to an .onnx file
  Device device = Device::Auto;
  int threads = 0;  // 0 means all cores
  double max_megapixels = 64;
  Refine refine = Refine::Full;
  bool mask_only = false;
  bool overwrite = false;
};

const char* extension(OutputFormat format);  // ".png", ".webp", ".tif"
std::string default_output_path(const std::string& input, OutputFormat format = OutputFormat::Png);

// Runs one image through decode, model, refinement and compose, and writes
// the output. Returns false if the output already existed and was left alone.
// Throws Error on failure.
bool process_file(const Options& options, const Params& params);

}  // namespace bgremove
