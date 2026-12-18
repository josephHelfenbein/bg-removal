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

// The full-size refined alpha (or with plain_alpha, just the model's alpha
// scaled up), with the source's own alpha applied. width * height floats.
std::vector<float> refined_alpha(const Image& src, const float* a0, const Params& params, bool plain_alpha,
                                 int threads);

struct RenderOptions {
  int bits = 8;
  bool mask_only = false;
  Refine refine = Refine::Full;
  int threads = 0;
  // Checked while refining, so the app can abandon an image. May be null.
  const std::atomic<bool>* cancel = nullptr;
};

// Turns the model's alpha into the finished cutout, in strips of rows.
// Working in strips keeps memory low for big images, and lets the app redo
// only the strips a brush stroke touched. Edge colors are only estimated in
// strips that have an edge in them, which on a typical photo skips most of
// the image. `src` must outlive it.
class Renderer {
 public:
  static constexpr int kStripRows = 256;

  // Does the slow part, refining the alpha, once. Throws Cancelled.
  Renderer(const Image& src, const float* a0, const Params& params, const RenderOptions& options);

  int strips() const { return (src_.height + kStripRows - 1) / kStripRows; }

  // The strips [first, last) whose output depends on alpha rows [y0, y1),
  // counting the rows around each strip that blur fusion reads.
  std::pair<int, int> strips_reading(int y0, int y1) const;

  // Renders strips [first, last) with `edits` (or null) and passes each
  // finished row to emit, top to bottom. Throws Error(BadArgs) and Cancelled.
  void render(int first, int last, const Edits* edits, const std::atomic<bool>* cancel,
              const std::function<void(int y, const uint8_t* row)>& emit);

 private:
  void alpha_rows(int y0, int y1, int crop_y0, const Edits* edits);

  const Image& src_;
  Params params_;
  RenderOptions options_;
  bool foreground_;
  int threads_;
  int halo_;  // rows read above and below a strip
  size_t out_row_;
  std::vector<float> filtered_;  // the refined alpha, before edits
  // Per-strip buffers, reused.
  std::vector<float> alpha_, guide_, F_;
  BlurFusionScratch scratch_;
  std::vector<uint8_t> rows_;
};

// The whole cutout with no edits, a row at a time, for the command-line tool.
void render(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
            const std::function<void(const uint8_t* row)>& emit);

}  // namespace bgremove
