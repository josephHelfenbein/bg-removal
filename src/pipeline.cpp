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
#include "refine/render.hpp"

namespace bgremove {
namespace fs = std::filesystem;

namespace {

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
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "{\"decode_ms\": %.1f, \"preprocess_ms\": %.1f, \"model_load_ms\": %.1f, "
                "\"inference_ms\": %.1f, \"alpha_ms\": %.1f, \"foreground_ms\": %.1f, "
                "\"compose_encode_ms\": %.1f, \"total_ms\": %.1f, \"peak_rss_mb\": %.1f}",
                decode_ms, preprocess_ms, model_load_ms, inference_ms, alpha_ms, foreground_ms, compose_encode_ms,
                total_ms, peak_rss_mb);
  return buf;
}

const char* extension(OutputFormat format) {
  switch (format) {
    case OutputFormat::Webp: return ".webp";
    case OutputFormat::Tiff: return ".tif";
    case OutputFormat::Png: break;
  }
  return ".png";
}

std::string default_output_path(const std::string& input, OutputFormat format) {
  const fs::path in(input);
  return (in.parent_path() / (in.stem().string() + "_nobg" + extension(format))).string();
}

bool process_file(const Options& options, const Params& params, Timings* timings) {
  Timings t;
  Stopwatch clock, total;
  const std::string output =
      options.output.empty() ? default_output_path(options.input, options.format) : options.output;
  if (!options.overwrite && fs::exists(output)) return false;
  if (!options.no_refine && !options.mask_only) check_foreground_method(params);
  const int threads = resolve_threads(options.threads);

  DecodeOptions decode_options;
  decode_options.max_megapixels = options.max_megapixels;
  decode_options.warn = print_warning;
  const Image src = decode_file(options.input, decode_options);
  t.decode_ms = clock.lap();

  // Open the output before the slow part, so a bad path fails right away.
  OutputSpec spec;
  spec.path = output;
  spec.format = options.format;
  spec.width = src.width;
  spec.height = src.height;
  spec.samples = options.mask_only ? 1 : src.channels + 1;
  spec.bits = options.depth ? options.depth : options.format == OutputFormat::Webp ? 8 : src.bits;
  spec.icc = src.icc;
  spec.exif = exif_with_orientation(src.exif, 1);
  spec.level = params.png_level;
  const std::unique_ptr<ImageWriter> writer = open_writer(spec, print_warning);

  std::vector<float> input = model_tensor(model_image(src, threads, print_warning));
  t.preprocess_ms = clock.lap();

  std::vector<float> alpha0;
  {
    // Scoped so ONNX Runtime's memory is gone before refinement starts.
    Session session(resolve_model(options.model), threads);
    t.model_load_ms = clock.lap();
    alpha0 = session.run(input);
  }
  sigmoid_in_place(alpha0);
  std::vector<float>().swap(input);
  t.inference_ms = clock.lap();

  RenderOptions render_options;
  render_options.bits = spec.bits;
  render_options.mask_only = options.mask_only;
  render_options.no_refine = options.no_refine;
  render_options.threads = threads;
  RenderTimings render_timings;
  render(src, alpha0.data(), params, render_options, [&](const uint8_t* row) { writer->write_row(row); },
         &render_timings);
  writer->finish();
  t.alpha_ms = render_timings.alpha_ms;
  t.foreground_ms = render_timings.foreground_ms;
  t.compose_encode_ms = clock.lap() - t.alpha_ms - t.foreground_ms;

  t.total_ms = total.lap();
  t.peak_rss_mb = peak_rss_mb();
  if (timings) *timings = t;
  return true;
}

}  // namespace bgremove
