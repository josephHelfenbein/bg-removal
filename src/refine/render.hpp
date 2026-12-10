#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

#include "bgremove/image.hpp"
#include "bgremove/params.hpp"
#include "bgremove/pipeline.hpp"

namespace bgremove {

// The full-size alpha: the fast guided filter on the model's 1024x1024
// output, with the fallback and the soft pass if params ask for them (or
// plain bilinear upsampling with plain_alpha), then the source's own alpha and
// snapping. width * height floats in [0, 1].
std::vector<float> refined_alpha(const Image& src, const float* a0, const Params& params, bool plain_alpha,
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
  // If set, from any thread, render() throws Cancelled before refining or
  // before the next strip.
  const std::atomic<bool>* cancel = nullptr;
};

struct RenderTimings {
  double alpha_ms = 0;
  double foreground_ms = 0;
};

// Refines as options.refine says, estimates foreground colors unless it's
// Refine::None, and composes the output, calling emit() with each finished
// row from top to bottom. Work happens in 256-row strips; foreground colors
// are only computed for strips that have pixels strictly between transparent
// and opaque.
void render(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
            const std::function<void(const uint8_t* row)>& emit, RenderTimings* timings = nullptr);

}  // namespace bgremove
