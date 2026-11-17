#include "bgremove/pipeline.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>

#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "infer/session.hpp"
#include "io/decode.hpp"
#include "io/encode.hpp"
#include "io/metadata.hpp"
#include "parallel.hpp"
#include "refine/compose.hpp"

namespace bgremove {
namespace fs = std::filesystem;

namespace {

constexpr int kStripRows = 256;

void print_warning(const std::string& message) { std::fprintf(stderr, "bgremove: warning: %s\n", message.c_str()); }

double peak_rss_mb() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
  return double(usage.ru_maxrss) / (1024.0 * 1024.0);  // bytes
#else
  return double(usage.ru_maxrss) / 1024.0;  // kilobytes
#endif
}

class Stopwatch {
 public:
  double lap() {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last_).count();
    last_ = now;
    return ms;
  }

 private:
  std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

}  // namespace

std::string Timings::to_json() const {
  char buf[400];
  std::snprintf(buf, sizeof buf,
                "{\"decode_ms\": %.1f, \"preprocess_ms\": %.1f, \"model_load_ms\": %.1f, "
                "\"inference_ms\": %.1f, \"compose_encode_ms\": %.1f, \"total_ms\": %.1f, "
                "\"peak_rss_mb\": %.1f}",
                decode_ms, preprocess_ms, model_load_ms, inference_ms, compose_encode_ms, total_ms, peak_rss_mb);
  return buf;
}

std::string default_output_path(const std::string& input) {
  const fs::path in(input);
  return (in.parent_path() / (in.stem().string() + "_nobg.png")).string();
}

bool process_file(const Options& options, const Params& params, Timings* timings) {
  Timings t;
  Stopwatch clock, total;
  const std::string output = options.output.empty() ? default_output_path(options.input) : options.output;
  if (!options.overwrite && fs::exists(output)) return false;
  const int threads = resolve_threads(options.threads);
  if (!options.no_refine) print_warning("refinement isn't implemented yet, writing the --no-refine result");

  DecodeOptions decode_options;
  decode_options.max_megapixels = options.max_megapixels;
  decode_options.warn = print_warning;
  const Image src = decode_file(options.input, decode_options);
  t.decode_ms = clock.lap();

  // Open the output before the slow part, so a bad path fails right away.
  const int out_samples = src.channels + 1;
  PngWriter png(output, src.width, src.height, out_samples, src.bits, src.icc,
                exif_with_orientation(src.exif, 1), params.png_level, print_warning);

  std::vector<float> input = model_tensor(model_image(src, threads, print_warning));
  t.preprocess_ms = clock.lap();

  Session session(resolve_model(options.model), threads);
  t.model_load_ms = clock.lap();

  std::vector<float> alpha0 = session.run(input);
  sigmoid_in_place(alpha0);
  t.inference_ms = clock.lap();

  const size_t out_row = size_t(src.width) * out_samples * src.bytes_per_sample();
  const AlphaUpsampler upsample(alpha0.data(), kModelSize, kModelSize, src.width, src.height);
  const Snap snap{params.tau0, params.tau1};
  std::vector<float> alpha(size_t(kStripRows) * src.width);
  std::vector<uint8_t> rows(size_t(kStripRows) * out_row);
  for (int y0 = 0; y0 < src.height; y0 += kStripRows) {
    const int y1 = std::min(src.height, y0 + kStripRows);
    parallel_for(y0, y1, threads, [&](int lo, int hi) {
      std::vector<float> scratch(upsample.in_width());
      float* a = &alpha[size_t(lo - y0) * src.width];
      upsample.rows(lo, hi, a, scratch.data());
      compose_rows(src, a, lo, hi, snap, &rows[size_t(lo - y0) * out_row]);
    });
    for (int y = y0; y < y1; ++y) png.write_row(&rows[size_t(y - y0) * out_row]);
  }
  png.finish();
  t.compose_encode_ms = clock.lap();

  t.total_ms = total.lap();
  t.peak_rss_mb = peak_rss_mb();
  if (timings) *timings = t;
  return true;
}

}  // namespace bgremove
