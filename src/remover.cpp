#include "bgremove/remover.hpp"

#include <chrono>
#include <cstring>

#include "bgremove/error.hpp"
#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "infer/session.hpp"
#include "parallel.hpp"
#include "refine/render.hpp"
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

namespace {

// The cutout's layout, allocated, and a renderer for it, after checking the
// options.
std::unique_ptr<Renderer> start_cutout(const Matte& matte, const Params& params, const CutoutOptions& options,
                                       const std::atomic<bool>* cancel, Image* out) {
  if (options.bits != 0 && options.bits != 8 && options.bits != 16) {
    throw Error(ErrorKind::BadArgs, "cutout bit depth must be 8 or 16, got " + std::to_string(options.bits));
  }
  if (matte.alpha.size() != size_t(kModelSize) * kModelSize) {
    throw Error(ErrorKind::BadArgs, "the matte's alpha must be the model's 1024x1024 output");
  }
  *out = cutout_layout(matte.source, options.mask_only, options.bits);
  out->allocate();
  RenderOptions render_options;
  render_options.bits = out->bits;
  render_options.mask_only = options.mask_only;
  render_options.refine = options.refine;
  render_options.threads = options.threads;
  render_options.cancel = cancel;
  return std::make_unique<Renderer>(matte.source, matte.alpha.data(), params, render_options);
}

// Renders strips [first, last) of `out` with `edits`.
void render_into(Renderer& renderer, int first, int last, const Edits* edits, const std::atomic<bool>* cancel,
                 Image& out) {
  const size_t row_bytes = out.row_bytes();
  renderer.render(first, last, edits, cancel, [&](int y, const uint8_t* row) {
    std::memcpy(&out.pixels[size_t(y) * row_bytes], row, row_bytes);
  });
}

}  // namespace

Image cutout(const Matte& matte, const Params& params, const CutoutOptions& options,
             const std::atomic<bool>* cancel) {
  Image out;
  const std::unique_ptr<Renderer> renderer = start_cutout(matte, params, options, cancel, &out);
  render_into(*renderer, 0, renderer->strips(), options.edits, cancel, out);
  return out;
}

EditableCutout::EditableCutout(const Matte& matte, const Params& params, const CutoutOptions& options,
                               const std::atomic<bool>* cancel) {
  renderer_ = start_cutout(matte, params, options, cancel, &image_);
  edits_ = options.edits ? *options.edits : Edits(image_.width, image_.height);
  render_into(*renderer_, 0, renderer_->strips(), &edits_, cancel, image_);
}

EditableCutout::~EditableCutout() = default;

Rows EditableCutout::update(Edits edits, const std::atomic<bool>* cancel) {
  if (edits.width() != image_.width || edits.height() != image_.height) {
    throw Error(ErrorKind::BadArgs, "the edits are " + std::to_string(edits.width()) + "x" +
                                        std::to_string(edits.height()) + ", the cutout " +
                                        std::to_string(image_.width) + "x" + std::to_string(image_.height));
  }
  // The rows whose alpha the new edits change, and the strips that read them.
  int y0 = image_.height, y1 = 0;
  for (int y = 0; y < image_.height; ++y) {
    if (edits.same_row(edits_, y)) continue;
    y0 = std::min(y0, y);
    y1 = y + 1;
  }
  auto [first, last] = renderer_->strips_reading(y0, y1);
  if (unfinished_.first < unfinished_.second) {
    first = first < last ? std::min(first, unfinished_.first) : unfinished_.first;
    last = std::max(last, unfinished_.second);
  }
  if (first >= last) return {};
  unfinished_ = {first, last};
  render_into(*renderer_, first, last, &edits, cancel, image_);
  unfinished_ = {0, 0};
  edits_ = std::move(edits);
  const int strip = Renderer::kStripRows;
  return {first * strip, std::min(image_.height, last * strip)};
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
