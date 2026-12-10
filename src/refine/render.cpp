#include "refine/render.hpp"

#include <algorithm>
#include <chrono>

#include "bgremove/error.hpp"
#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "parallel.hpp"
#include "refine/compose.hpp"
#include "refine/fast_guided_filter.hpp"
#include "refine/foreground.hpp"

namespace bgremove {
namespace {

constexpr int kStripRows = 256;

double ms_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Rows [y0, y1) of the source as float RGB in [0, 1], gray copied into all
// three channels. This is the guide image the Python reference builds.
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

// Where the model's alpha is soft (hair), blends a second, gated filter pass
// with soft_radius_1024 and soft_eps into `alpha`: alpha = w * soft + (1 - w)
// * alpha, w the upsampled softness weight. Skipped when nothing is soft.
void soft_pass(const Image& src, const float* a0, const Params& params, int long_side, int s, int threads,
               float* alpha) {
  const std::vector<float> softness =
      softness_weight(a0, params.softness_radius, params.softness_low, params.softness_high, threads);
  if (std::none_of(softness.begin(), softness.end(), [](float v) { return v > 0; })) return;
  const std::vector<float> band = band_weight(a0, params.band_radius, threads);
  Params soft_params = params;
  soft_params.radius_1024 = params.soft_radius_1024;
  Fallback gate;  // contrast and band, no R^2 gate (DECISIONS.md, the soft pass)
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

}  // namespace

std::vector<float> refined_alpha(const Image& src, const float* a0, const Params& params, bool plain_alpha,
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
  const Snap snap{params.tau0, params.tau1};
  parallel_for(0, src.height, threads, [&](int lo, int hi) {
    finalize_alpha(src, &alpha[size_t(lo) * src.width], lo, hi, snap);
  });
  return alpha;
}

void check_foreground_method(const Params& params) {
  if (params.foreground != "blur_fusion") {
    throw Error(ErrorKind::BadArgs, "foreground method '" + params.foreground +
                                        "' isn't in the C++ build; only blur_fusion was ported");
  }
}

void blur_sizes(const Params& params, int long_side, int* k1, int* k2) {
  *k1 = params.blur_size_1;
  *k2 = params.blur_size_2;
  if (params.blur_sizes_scaled) {
    const double f = long_side / 1024.0;
    *k1 = std::max(1, round_half_up(*k1 * f));
    *k2 = std::max(1, round_half_up(*k2 * f));
  }
}

void render(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
            const std::function<void(const uint8_t* row)>& emit, RenderTimings* timings) {
  const bool foreground = options.refine != Refine::None && !options.mask_only;
  if (foreground) check_foreground_method(params);
  const int threads = resolve_threads(options.threads);
  const int w = src.width, h = src.height;
  auto start = std::chrono::steady_clock::now();
  const auto check_cancel = [&] {
    if (options.cancel && options.cancel->load()) throw Cancelled();
  };
  check_cancel();
  const std::vector<float> alpha = refined_alpha(src, a0, params, options.refine != Refine::Full, threads);
  if (timings) timings->alpha_ms = ms_since(start);

  int k1 = 0, k2 = 0;
  blur_sizes(params, std::max(w, h), &k1, &k2);
  const int halo = std::max(k1, k2);
  const uint32_t maxval = options.bits == 16 ? 65535 : 255;
  const ComposeOptions compose{options.bits, options.mask_only};
  const size_t out_row = size_t(w) * (options.mask_only ? 1 : src.channels + 1) * (options.bits / 8);
  std::vector<uint8_t> rows(size_t(kStripRows) * out_row);
  std::vector<float> guide, F;
  BlurFusionScratch scratch;

  for (int y0 = 0; y0 < h; y0 += kStripRows) {
    check_cancel();
    const int y1 = std::min(h, y0 + kStripRows);
    const float* strip_alpha = &alpha[size_t(y0) * w];
    const float* strip_F = nullptr;
    const bool band = foreground && std::any_of(strip_alpha, strip_alpha + size_t(y1 - y0) * w, [&](float a) {
      const uint32_t q = quantize(a, maxval);
      return q > 0 && q < maxval;
    });
    if (band) {
      // Blur fusion on the strip plus a halo of rows above and below, the
      // same crop the Python reference uses.
      start = std::chrono::steady_clock::now();
      const int h0 = std::max(0, y0 - halo), h1 = std::min(h, y1 + halo);
      guide.resize(size_t(h1 - h0) * w * 3);
      F.resize(guide.size());
      parallel_for(h0, h1, threads, [&](int lo, int hi) {
        float* out = &guide[size_t(lo - h0) * w * 3];
        if (src.bits == 16) guide_rows<uint16_t>(src, lo, hi, out);
        else guide_rows<uint8_t>(src, lo, hi, out);
      });
      blur_fusion(guide.data(), &alpha[size_t(h0) * w], w, h1 - h0, k1, k2, F.data(), threads, &scratch);
      strip_F = &F[size_t(y0 - h0) * w * 3];
      if (timings) timings->foreground_ms += ms_since(start);
    }
    parallel_for(y0, y1, threads, [&](int lo, int hi) {
      const size_t offset = size_t(lo - y0) * w;
      compose_rows(src, strip_alpha + offset, strip_F ? strip_F + offset * 3 : nullptr, lo, hi, compose,
                   &rows[size_t(lo - y0) * out_row]);
    });
    for (int y = y0; y < y1; ++y) emit(&rows[size_t(y - y0) * out_row]);
  }
}

}  // namespace bgremove
