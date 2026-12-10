#include "bgremove/remover.hpp"

#include <chrono>
#include <cstring>

#include "bgremove/error.hpp"
#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "infer/session.hpp"
#include "parallel.hpp"
#include "steps.hpp"

namespace bgremove {
namespace {

// Milliseconds since `last`, which moves on to now.
double lap(std::chrono::steady_clock::time_point& last) {
  const auto now = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(now - last).count();
  last = now;
  return ms;
}

void check_cancel(const std::atomic<bool>* cancel) {
  if (cancel && cancel->load()) throw Cancelled();
}

}  // namespace

Remover::Remover(const RemoverConfig& config) : config_(config) {
  SessionConfig session_config;
  session_config.device = config.device;
  session_config.precision = config.precision;
  session_config.threads = resolve_threads(config.threads);
  session_config.log = config.log;
  session_ = std::make_unique<Session>(config.model, session_config);
}

Remover::~Remover() = default;

Device Remover::device() const { return session_->device(); }

Matte Remover::analyze(const std::string& path, const std::function<void(Stage)>& progress,
                       const std::atomic<bool>* cancel) {
  Matte matte;
  Timings& t = matte.timings;
  auto clock = std::chrono::steady_clock::now();
  check_cancel(cancel);
  if (progress) progress(Stage::Decoding);
  matte.source = decode_input(path, config_.max_megapixels);
  t.decode_ms = lap(clock);
  check_cancel(cancel);
  std::vector<float> input = model_input(matte.source, resolve_threads(config_.threads));
  t.preprocess_ms = lap(clock);
  check_cancel(cancel);
  if (progress) progress(Stage::Inference);
  matte.alpha = session_->run(input, cancel);
  sigmoid_in_place(matte.alpha);
  t.inference_ms = lap(clock);
  t.device = device_name(session_->device());
  t.total_ms = t.decode_ms + t.preprocess_ms + t.inference_ms;
  return matte;
}

Image cutout(const Matte& matte, const Params& params, const CutoutOptions& options,
             const std::atomic<bool>* cancel) {
  if (options.bits != 0 && options.bits != 8 && options.bits != 16) {
    throw Error(ErrorKind::BadArgs, "cutout bit depth must be 8 or 16, got " + std::to_string(options.bits));
  }
  if (matte.alpha.size() != size_t(kModelSize) * kModelSize) {
    throw Error(ErrorKind::BadArgs, "the matte's alpha must be the model's 1024x1024 output");
  }
  Image out = cutout_layout(matte.source, options.mask_only, options.bits);
  out.allocate();
  RenderOptions render_options;
  render_options.bits = out.bits;
  render_options.mask_only = options.mask_only;
  render_options.refine = options.refine;
  render_options.threads = options.threads;
  render_options.cancel = cancel;
  const size_t row_bytes = out.row_bytes();
  size_t y = 0;
  render(matte.source, matte.alpha.data(), params, render_options,
         [&](const uint8_t* row) { std::memcpy(&out.pixels[y++ * row_bytes], row, row_bytes); });
  return out;
}

void save_cutout(const Image& cutout, const std::string& path, OutputFormat format, int level, int threads) {
  const size_t row_bytes = cutout.row_bytes();
  if (cutout.pixels.size() != row_bytes * size_t(cutout.height)) {
    throw Error(ErrorKind::BadArgs, "the cutout's pixels don't match its size");
  }
  const auto writer =
      open_writer(output_spec(cutout, path, format, level, resolve_threads(threads)), print_warning);
  for (int y = 0; y < cutout.height; ++y) writer->write_row(&cutout.pixels[size_t(y) * row_bytes]);
  writer->finish();
}

}  // namespace bgremove
