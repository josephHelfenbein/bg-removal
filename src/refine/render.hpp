#pragma once

#include <atomic>
#include <utility>
#include <cstdint>
#include <functional>
#include <vector>

#include "bgremove/edits.hpp"
#include "bgremove/image.hpp"
#include "bgremove/params.hpp"
#include "bgremove/pipeline.hpp"
#include "refine/foreground.hpp"

namespace bgremove {

// The full-size alpha: the fast guided filter on the model's 1024x1024
// output, with the fallback and the soft pass if params ask for them (or
// plain bilinear upsampling with plain_alpha), then the source's own alpha and
// snapping. width * height floats in [0, 1].
std::vector<float> refined_alpha(const Image& src, const float* a0, const Params& params, bool plain_alpha,
                                 int threads);

// refined_alpha before the source's alpha and snapping: what edits go on.
std::vector<float> filtered_alpha(const Image& src, const float* a0, const Params& params, bool plain_alpha,
                                  int threads);

// Throws Error(BadArgs) if params ask for a foreground method this build
// doesn't have. Only blur fusion was ported.
void check_foreground_method(const Params& params);

// The two blur fusion box sizes, scaled by long side / 1024 if params ask for it.
void blur_sizes(const Params& params, int long_side, int* k1, int* k2);

struct RenderOptions {
  int bits = 8;
  bool mask_only = false;
  Refine refine = Refine::Full;
  int threads = 0;
  // If set, from any thread, refining (and the whole-image render()) throws
  // Cancelled if it's up; Renderer::render takes a flag of its own.
  const std::atomic<bool>* cancel = nullptr;
};

struct RenderTimings {
  double alpha_ms = 0;
  double foreground_ms = 0;
};

// Renders the output in strips of kStripRows rows. It refines once, as
// options.refine says, and keeps the alpha, so strips can be rendered again
// with other edits; each strip estimates foreground colors (unless it's
// Refine::None or mask_only) only if it has pixels strictly between
// transparent and opaque. `src` must outlive it.
class Renderer {
 public:
  static constexpr int kStripRows = 256;

  // Refines, timed in timings->alpha_ms. Throws Cancelled if options.cancel
  // is already up; render() takes its own.
  Renderer(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
           RenderTimings* timings = nullptr);

  int strips() const { return (src_.height + kStripRows - 1) / kStripRows; }

  // The strips whose output depends on the alpha in rows [y0, y1): their own
  // rows and the rows blur fusion reads around them. [first, last).
  std::pair<int, int> strips_reading(int y0, int y1) const;

  // Renders strips [first, last) with `edits` (null for none) on the alpha,
  // calling emit(y, row) with each row, top to bottom. Foreground time adds to
  // timings->foreground_ms. Throws Error(BadArgs) for edits of another size,
  // and Cancelled before a strip if `cancel` is up.
  void render(int first, int last, const Edits* edits, const std::atomic<bool>* cancel,
              const std::function<void(int y, const uint8_t* row)>& emit, RenderTimings* timings = nullptr);

 private:
  void alpha_rows(int y0, int y1, int crop_y0, const Edits* edits);

  const Image& src_;
  Params params_;
  RenderOptions options_;
  bool foreground_;
  int threads_, k1_ = 0, k2_ = 0;
  int halo_;  // rows read above and below a strip
  size_t out_row_;
  std::vector<float> filtered_;  // filtered_alpha, the whole image
  // One strip at a time: its finished alpha with the halo, the guide image
  // and foreground for blur fusion, and the output rows.
  std::vector<float> alpha_, guide_, F_;
  BlurFusionScratch scratch_;
  std::vector<uint8_t> rows_;
};

// Renders the whole output with no edits, calling emit() with each row from
// top to bottom: what the CLI writes.
void render(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
            const std::function<void(const uint8_t* row)>& emit, RenderTimings* timings = nullptr);

}  // namespace bgremove
