#include "refine/render.hpp"

#include <algorithm>
#include <string>

#include "bgremove/error.hpp"
#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "parallel.hpp"
#include "refine/compose.hpp"
#include "refine/fast_guided_filter.hpp"
#include "refine/foreground.hpp"

namespace bgremove {
namespace {

// Rows [y0, y1) of the source as float RGB in [0, 1], gray copied into all
// three channels, for blur fusion.
template <class T>
void guide_rows(const Image& src, int y0, int y1, float* out) {
  const int c = src.channels, s = src.samples();
  const float maxval = float(src.maxval());
  for (int y = y0; y < y1; ++y) {
    const T* p = src.row<T>(y);
    for (int x = 0; x < src.width; ++x, p += s, out += 3) {
      for (int i = 0; i < 3; ++i) out[i] = float(p[c == 1 ? 0 : i]) / maxval;
    }
  }
}

// The main filter pass uses a small window to keep crisp edges crisp, but a
// small window can't pull individual strands of hair out of the model's
// blur. So where the model's edge is soft, a second pass with a bigger window
// is blended in.
void soft_pass(const Image& src, const float* a0, const Params& params, int long_side, int s, int threads,
               float* alpha) {
  const std::vector<float> softness =
      softness_weight(a0, params.softness_radius, params.softness_low, params.softness_high, threads);
  if (std::none_of(softness.begin(), softness.end(), [](float v) { return v > 0; })) return;
  const std::vector<float> band = band_weight(a0, params.band_radius, threads);
  Params soft_params = params;
  soft_params.radius_1024 = params.soft_radius_1024;
  // No fit (R^2) gate here: in dark hair against a black background it let
  // the model's blur back in where the fit was only middling.
  Fallback gate;
  gate.contrast = true;
  gate.contrast_low = params.contrast_low;
  gate.contrast_high = params.contrast_high;
  gate.band = band.data();
  std::vector<float> soft(size_t(src.width) * src.height);
  fast_guided_filter(src, a0, radius_at_scale(soft_params, long_side, s), params.soft_eps, s, threads,
                     soft.data(), gate);
  const AlphaUpsampler upsample(softness.data(), kModelSize, kModelSize, src.width, src.height);
  parallel_for(0, src.height, threads, [&](int lo, int hi) {
    std::vector<float> w(src.width), scratch(kModelSize);
    for (int y = lo; y < hi; ++y) {
      upsample.rows(y, y + 1, w.data(), scratch.data());
      float* out = alpha + size_t(y) * src.width;
      const float* in = &soft[size_t(y) * src.width];
      for (int x = 0; x < src.width; ++x) out[x] = w[x] * in[x] + (1.0f - w[x]) * out[x];
    }
  });
}

// The refined alpha before the source's own alpha is applied: what the
// brush edits go on top of.
std::vector<float> filtered_alpha(const Image& src, const float* a0, const Params& params, bool plain_alpha,
                                  int threads) {
  std::vector<float> alpha(size_t(src.width) * src.height);
  if (plain_alpha) {
    const AlphaUpsampler upsample(a0, kModelSize, kModelSize, src.width, src.height);
    parallel_for(0, src.height, threads, [&](int lo, int hi) {
      std::vector<float> scratch(kModelSize);
      upsample.rows(lo, hi, &alpha[size_t(lo) * src.width], scratch.data());
    });
  } else {
    const int long_side = std::max(src.width, src.height);
    const int s = subsample_factor(params, long_side);
    const Fallback fallback{params.fallback, params.fallback_low, params.fallback_high};
    fast_guided_filter(src, a0, radius_at_scale(params, long_side, s), params.eps, s, threads, alpha.data(),
                       fallback);
    if (params.soft_pass) soft_pass(src, a0, params, long_side, s, threads, alpha.data());
  }
  return alpha;
}

}  // namespace

std::vector<float> refined_alpha(const Image& src, const float* a0, const Params& params, bool plain_alpha,
                                 int threads) {
  std::vector<float> alpha = filtered_alpha(src, a0, params, plain_alpha, threads);
  parallel_for(0, src.height, threads, [&](int lo, int hi) {
    finalize_alpha(src, &alpha[size_t(lo) * src.width], lo, hi);
  });
  return alpha;
}

Renderer::Renderer(const Image& src, const float* a0, const Params& params, const RenderOptions& options)
    : src_(src),
      params_(params),
      options_(options),
      foreground_(options.refine != Refine::None && !options.mask_only),
      threads_(resolve_threads(options.threads)) {
  if (options.cancel && options.cancel->load()) throw Cancelled();
  filtered_ = filtered_alpha(src, a0, params, options.refine != Refine::Full, threads_);
  halo_ = foreground_ ? std::max(params.blur_size_1, params.blur_size_2) : 0;
  out_row_ = size_t(src.width) * (options.mask_only ? 1 : src.channels + 1) * (options.bits / 8);
}

std::pair<int, int> Renderer::strips_reading(int y0, int y1) const {
  if (y0 >= y1) return {0, 0};
  // Strip i reads rows [i * kStripRows - halo, (i + 1) * kStripRows + halo).
  const int first = std::max(0, (y0 - halo_) / kStripRows);
  const int last = std::min(strips(), (y1 + halo_ + kStripRows - 1) / kStripRows);
  return {first, last};
}

// Finishes rows [y0, y1) of the alpha (edits, then the source's own alpha)
// into alpha_, which starts at row crop_y0.
void Renderer::alpha_rows(int y0, int y1, int crop_y0, const Edits* edits) {
  const int w = src_.width;
  parallel_for(y0, y1, threads_, [&](int lo, int hi) {
    float* out = &alpha_[size_t(lo - crop_y0) * w];
    std::copy(&filtered_[size_t(lo) * w], &filtered_[size_t(hi) * w], out);
    if (edits) edits->apply(out, lo, hi);
    finalize_alpha(src_, out, lo, hi);
  });
}

void Renderer::render(int first, int last, const Edits* edits, const std::atomic<bool>* cancel,
                      const std::function<void(int y, const uint8_t* row)>& emit) {
  const int w = src_.width, h = src_.height;
  if (edits && (edits->width() != w || edits->height() != h)) {
    throw Error(ErrorKind::BadArgs, "the edits are " + std::to_string(edits->width()) + "x" +
                                        std::to_string(edits->height()) + ", the image " + std::to_string(w) + "x" +
                                        std::to_string(h));
  }
  if (edits && edits->empty()) edits = nullptr;
  const uint32_t maxval = options_.bits == 16 ? 65535 : 255;
  const ComposeOptions compose{options_.bits, options_.mask_only};
  rows_.resize(size_t(kStripRows) * out_row_);

  for (int strip = first; strip < last; ++strip) {
    if (cancel && cancel->load()) throw Cancelled();
    const int y0 = strip * kStripRows, y1 = std::min(h, y0 + kStripRows);
    // Leave room for the halo above; it's only filled in if the strip needs
    // blur fusion.
    const int h0 = std::max(0, y0 - halo_), h1 = std::min(h, y1 + halo_);
    alpha_.resize(size_t(h1 - h0) * w);
    alpha_rows(y0, y1, h0, edits);
    const float* strip_alpha = &alpha_[size_t(y0 - h0) * w];
    const float* strip_F = nullptr;
    const bool band = foreground_ && std::any_of(strip_alpha, strip_alpha + size_t(y1 - y0) * w, [&](float a) {
      const uint32_t q = quantize(a, maxval);
      return q > 0 && q < maxval;
    });
    if (band) {
      // Blur fusion needs rows above and below the strip (the halo), or the
      // colors would change at strip boundaries.
      alpha_rows(h0, y0, h0, edits);
      alpha_rows(y1, h1, h0, edits);
      guide_.resize(size_t(h1 - h0) * w * 3);
      F_.resize(guide_.size());
      parallel_for(h0, h1, threads_, [&](int lo, int hi) {
        float* out = &guide_[size_t(lo - h0) * w * 3];
        if (src_.bits == 16) guide_rows<uint16_t>(src_, lo, hi, out);
        else guide_rows<uint8_t>(src_, lo, hi, out);
      });
      blur_fusion(guide_.data(), alpha_.data(), w, h1 - h0, params_.blur_size_1, params_.blur_size_2, F_.data(), threads_, &scratch_);
      strip_F = &F_[size_t(y0 - h0) * w * 3];
    }
    parallel_for(y0, y1, threads_, [&](int lo, int hi) {
      const size_t offset = size_t(lo - y0) * w;
      compose_rows(src_, strip_alpha + offset, strip_F ? strip_F + offset * 3 : nullptr, lo, hi, compose,
                   &rows_[size_t(lo - y0) * out_row_]);
    });
    for (int y = y0; y < y1; ++y) emit(y, &rows_[size_t(y - y0) * out_row_]);
  }
}

void render(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
            const std::function<void(const uint8_t* row)>& emit) {
  Renderer renderer(src, a0, params, options);
  renderer.render(0, renderer.strips(), nullptr, options.cancel, [&](int, const uint8_t* row) { emit(row); });
}

}  // namespace bgremove
