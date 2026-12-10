#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bgremove/image.hpp"
#include "bgremove/params.hpp"
#include "bgremove/pipeline.hpp"

namespace bgremove {

// Background removal in memory, for programs that show the result before
// saving it, like the desktop app. The CLI writes files through the same
// steps, so saving a cutout gives the bytes the CLI would have written.
// Warnings, such as an ICC profile that couldn't be read, go to stderr.

class Session;

// One image as the model saw it: everything refinement needs, so refining
// again (another mode or bit depth) doesn't need the model.
struct Matte {
  Image source;              // decoded, EXIF orientation applied
  std::vector<float> alpha;  // the model's 1024 x 1024 alpha, after the sigmoid
  Timings timings;           // decode, preprocess and inference
};

enum class Stage {
  Decoding,   // decoding the image and preparing the model's input
  Inference,  // running the model
};

struct RemoverConfig {
  std::string model = "general";  // a cached model's name or an .onnx path, as --model
  Device device = Device::Cpu;
  Precision precision = Precision::Fp32;
  int threads = 0;             // 0 means all cores
  double max_megapixels = 64;  // larger images are refused before decoding
  // Gets one line naming the provider that was picked. Null means say nothing.
  void (*log)(const std::string&) = nullptr;
};

// Holds one model session, loaded once and kept for every image. Use it from
// one thread at a time; the cancel flag may be set from any thread.
class Remover {
 public:
  // Loads the model. Throws Error(Model).
  explicit Remover(const RemoverConfig& config);
  ~Remover();
  Remover(const Remover&) = delete;
  Remover& operator=(const Remover&) = delete;

  Device device() const;  // the provider that was picked

  // Decodes `path` and runs the model on it. `progress` gets each stage as it
  // starts. Throws Error(BadInput) for unsupported, corrupt or oversized
  // images, Error(Model) if inference fails, and Cancelled if `cancel` goes
  // up before it's done.
  Matte analyze(const std::string& path, const std::function<void(Stage)>& progress = {},
                const std::atomic<bool>* cancel = nullptr);

 private:
  RemoverConfig config_;
  std::unique_ptr<Session> session_;
};

struct CutoutOptions {
  Refine refine = Refine::Full;
  bool mask_only = false;  // just the alpha, as a one-channel image
  int bits = 0;            // 8 or 16; 0 means the source's
  int threads = 0;         // 0 means all cores
};

// Refines the matte and composes the cutout: the source's size, its color
// channels plus straight alpha (just the alpha with mask_only), and its ICC
// profile and EXIF. Doesn't need the model. Throws Error(BadArgs) for bad
// options or params, and Cancelled if `cancel` goes up before it's done.
Image cutout(const Matte& matte, const Params& params, const CutoutOptions& options = {},
             const std::atomic<bool>* cancel = nullptr);

// Writes a cutout as `format`, with its ICC profile and its EXIF's orientation
// set to 1. `level` is the zlib level for PNG and TIFF, the lossless preset
// for WebP. Throws Error(Output) if the file can't be written or the format
// can't hold the image (WebP is 8-bit only).
void save_cutout(const Image& cutout, const std::string& path, OutputFormat format, int level = 2,
                 int threads = 0);

}  // namespace bgremove
