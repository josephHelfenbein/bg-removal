#pragma once

#include <functional>
#include <string>
#include <vector>

#include "bgremove/params.hpp"

namespace bgremove {

enum class OutputFormat { Png, Webp, Tiff };
enum class Device { Auto, Cpu, Cuda, TensorRT, DirectML };
enum class Precision { Fp32, Fp16 };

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
  Precision precision = Precision::Fp32;
  int threads = 0;  // 0 means all cores
  double max_megapixels = 64;
  Refine refine = Refine::Full;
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
  double peak_vram_mb = 0;  // this process on GPU 0, from NVML; 0 on the CPU
  std::string device;       // the provider that ran the model

  std::string to_json() const;
};

const char* extension(OutputFormat format);  // ".png", ".webp", ".tif"
std::string default_output_path(const std::string& input, OutputFormat format = OutputFormat::Png);

// Runs one image through decode, model, refinement and compose, and writes
// the output. Returns false if the output already existed and was left alone.
// Throws Error on failure.
bool process_file(const Options& options, const Params& params, Timings* timings);

struct BatchItem {
  std::string input, output;
};

struct BatchResult {
  enum Status { Done, Skipped, Failed };
  size_t index = 0;
  Status status = Done;
  int exit_code = 0;  // for Failed: the code the error would exit with on its own
  std::string error;
  Timings timings;  // for Done; model_load_ms is only set on the first image
};

// Runs every item through one model session; options.input and
// options.output are ignored. The next image is decoded on another thread
// while the current one is on the model. done() gets each result in order.
// Existing outputs are skipped unless options.overwrite. A model error before
// the first image has run is thrown, since nothing else could run either.
void process_batch(const std::vector<BatchItem>& items, const Options& options, const Params& params,
                   const std::function<void(const BatchResult&)>& done);

}  // namespace bgremove
