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

// The library API the app uses. Running the model and refining the edges are
// separate steps, because the model takes seconds and the app wants to
// re-render edits without running it again. The command-line tool goes through
// the same code, so both write identical files for the same image.

class Session;

// An image and the model's alpha for it: everything refinement needs.
struct Matte {
  Image source;              // decoded, EXIF orientation applied
  std::vector<float> alpha;  // the model's 1024x1024 alpha, 0 to 1
};

enum class Stage {
  Decoding,   // decoding the image and preparing the model's input
  Inference,  // running the model
};

struct RemoverConfig {
  std::string model = "general";  // "general" (the build's model) or an .onnx path
  Device device = Device::Cpu;
  int threads = 0;             // 0 means all cores
  double max_megapixels = 64;  // larger images are refused before decoding
  // Told which device the model ended up on. May be null.
  void (*log)(const std::string&) = nullptr;
};

// Loads the model once and keeps it, since loading takes a few seconds. Not
// thread-safe, except that `cancel` may be set from any thread.
class Remover {
 public:
  // Loads the model. Throws Error(Model).
  explicit Remover(const RemoverConfig& config);
  ~Remover();
  Remover(const Remover&) = delete;
  Remover& operator=(const Remover&) = delete;

  Device device() const;  // where the model is running

  // Decodes the image and runs the model on it. `progress` is called as each
  // stage starts, for the app's status line. Throws Error(BadInput) for
  // images it can't read, Error(Model) if the model fails, and Cancelled.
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
  const Edits* edits = nullptr;  // brush strokes, or null
};

// The finished cutout: the source at full size with a straight (not
// premultiplied) alpha channel, keeping its color profile and EXIF. Throws
// Error(BadArgs) for bad options and Cancelled.
Image cutout(const Matte& matte, const Params& params, const CutoutOptions& options = {},
             const std::atomic<bool>* cancel = nullptr);

class Renderer;

struct Rows {
  int first = 0, last = 0;  // [first, last)
  bool empty() const { return first >= last; }
};

// A cutout being edited with the brushes. Refining a large photo takes a
// second or more, too slow to redo per stroke, so this refines once, keeps
// the result, and on each change re-renders only the rows the change touches.
// image() always equals what cutout() would give with the current edits.
class EditableCutout {
 public:
  // `matte` must outlive this. options.edits is copied. Throws as cutout()
  // does.
  EditableCutout(const Matte& matte, const Params& params, const CutoutOptions& options = {},
                 const std::atomic<bool>* cancel = nullptr);
  ~EditableCutout();
  EditableCutout(const EditableCutout&) = delete;
  EditableCutout& operator=(const EditableCutout&) = delete;

  const Image& image() const { return image_; }
  const Edits& edits() const { return edits_; }  // the ones image() shows

  // Switches to `edits` and returns the rows of image() that changed, so the
  // app only has to redraw those. If cancelled, image() is left half-updated
  // and the next update() finishes the job.
  Rows update(Edits edits, const std::atomic<bool>* cancel = nullptr);

 private:
  std::unique_ptr<Renderer> renderer_;
  Image image_;
  Edits edits_;
  std::pair<int, int> unfinished_{0, 0};  // strips a cancelled update didn't finish
};

// Saves a cutout. `level` is the compression level (zlib for PNG and TIFF,
// the lossless preset for WebP). Throws Error(Output) if the file can't be
// written, or if the format can't hold the image (WebP is 8-bit only).
void save_cutout(const Image& cutout, const std::string& path, OutputFormat format, int level = 2,
                 int threads = 0);

}  // namespace bgremove
