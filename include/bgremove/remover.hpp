#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bgremove/edits.hpp"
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
  const Edits* edits = nullptr;  // brush strokes on the alpha, the source's size; null for none
};

// Refines the matte and composes the cutout: the source's size, its color
// channels plus straight alpha (just the alpha with mask_only), and its ICC
// profile and EXIF. Doesn't need the model. Throws Error(BadArgs) for bad
// options or params (edits of another size, say), and Cancelled if `cancel`
// goes up before it's done.
Image cutout(const Matte& matte, const Params& params, const CutoutOptions& options = {},
             const std::atomic<bool>* cancel = nullptr);

class Renderer;

struct Rows {
  int first = 0, last = 0;  // [first, last)
  bool empty() const { return first >= last; }
};

// A cutout being edited with brush strokes. It refines the matte once and
// keeps the refined alpha (4 bytes a pixel), so a change to the edits only
// renders again the strips of rows it reaches, which for a stroke is a few
// strips rather than the whole image. Whatever the edits went through on the
// way, image() is what cutout() gives with the latest ones.
class EditableCutout {
 public:
  // Refines and renders the cutout with options.edits, if any (and doesn't
  // keep the pointer). `matte` must outlive it. Throws as cutout() does.
  EditableCutout(const Matte& matte, const Params& params, const CutoutOptions& options = {},
                 const std::atomic<bool>* cancel = nullptr);
  ~EditableCutout();
  EditableCutout(const EditableCutout&) = delete;
  EditableCutout& operator=(const EditableCutout&) = delete;

  const Image& image() const { return image_; }
  const Edits& edits() const { return edits_; }  // the ones image() has

  // Renders the cutout with `edits` in place of the ones it has, only where
  // they differ, and returns the rows of image() that were rendered again
  // (empty if the edits were the same). Throws Error(BadArgs) for edits of
  // another size, and Cancelled if `cancel` goes up before it's done, which
  // leaves image() partly updated until the next update.
  Rows update(Edits edits, const std::atomic<bool>* cancel = nullptr);

 private:
  std::unique_ptr<Renderer> renderer_;
  Image image_;
  Edits edits_;
  std::pair<int, int> unfinished_{0, 0};  // strips a cancelled update may have left with other edits
};

// Writes a cutout as `format`, with its ICC profile and its EXIF's orientation
// set to 1. `level` is the zlib level for PNG and TIFF, the lossless preset
// for WebP. Throws Error(Output) if the file can't be written or the format
// can't hold the image (WebP is 8-bit only).
void save_cutout(const Image& cutout, const std::string& path, OutputFormat format, int level = 2,
                 int threads = 0);

}  // namespace bgremove
