#include "bgremove/pipeline.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <future>

#include "bgremove/error.hpp"
#include "infer/gpu.hpp"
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
void print_info(const std::string& message) { std::fprintf(stderr, "bgremove: %s\n", message.c_str()); }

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
  char buf[640];
  std::snprintf(buf, sizeof buf,
                "{\"device\": \"%s\", \"decode_ms\": %.1f, \"preprocess_ms\": %.1f, \"model_load_ms\": %.1f, "
                "\"inference_ms\": %.1f, \"alpha_ms\": %.1f, \"foreground_ms\": %.1f, "
                "\"compose_encode_ms\": %.1f, \"total_ms\": %.1f, \"peak_rss_mb\": %.1f, \"peak_vram_mb\": %.1f}",
                device.c_str(), decode_ms, preprocess_ms, model_load_ms, inference_ms, alpha_ms, foreground_ms,
                compose_encode_ms, total_ms, peak_rss_mb, peak_vram_mb);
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

namespace {

// One image between decoding and output.
struct Job {
  Image src;
  int bits = 8;  // output depth
  std::unique_ptr<ImageWriter> writer;
  std::vector<float> input;  // the model tensor
  Timings t;
};

// Decodes `input`, opens `output` and builds the model tensor.
std::unique_ptr<Job> prepare(const std::string& input, const std::string& output, const Options& options,
                             const Params& params, int threads) {
  auto job = std::make_unique<Job>();
  Stopwatch clock;
  DecodeOptions decode_options;
  decode_options.max_megapixels = options.max_megapixels;
  decode_options.warn = print_warning;
  job->src = decode_file(input, decode_options);
  const Image& src = job->src;
  job->t.decode_ms = clock.lap();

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
  spec.threads = threads;
  job->bits = spec.bits;
  job->writer = open_writer(spec, print_warning);

  job->input = model_tensor(model_image(src, threads, print_warning));
  job->t.preprocess_ms = clock.lap();
  return job;
}

// Refines, composes and writes the job's output from the model's logits.
void finish(Job& job, std::vector<float>& logits, const Options& options, const Params& params, int threads) {
  Stopwatch clock;
  sigmoid_in_place(logits);
  RenderOptions render_options;
  render_options.bits = job.bits;
  render_options.mask_only = options.mask_only;
  render_options.refine = options.refine;
  render_options.threads = threads;
  RenderTimings render_timings;
  render(job.src, logits.data(), params, render_options, [&](const uint8_t* row) { job.writer->write_row(row); },
         &render_timings);
  job.writer->finish();
  job.t.alpha_ms = render_timings.alpha_ms;
  job.t.foreground_ms = render_timings.foreground_ms;
  job.t.compose_encode_ms = clock.lap() - job.t.alpha_ms - job.t.foreground_ms;
}

double sum_of_stages(const Timings& t) {
  return t.decode_ms + t.preprocess_ms + t.model_load_ms + t.inference_ms + t.alpha_ms + t.foreground_ms +
         t.compose_encode_ms;
}

SessionConfig session_config(const Options& options, int threads) {
  SessionConfig config;
  config.device = options.device;
  config.precision = options.precision;
  config.threads = threads;
  config.log = print_info;
  return config;
}

}  // namespace

bool process_file(const Options& options, const Params& params, Timings* timings) {
  Stopwatch clock;
  const std::string output =
      options.output.empty() ? default_output_path(options.input, options.format) : options.output;
  if (!options.overwrite && fs::exists(output)) return false;
  if (options.refine != Refine::None && !options.mask_only) check_foreground_method(params);
  const int threads = resolve_threads(options.threads);

  const std::unique_ptr<Job> job = prepare(options.input, output, options, params, threads);
  Timings& t = job->t;
  clock.lap();
  std::vector<float> logits;
  {
    // Scoped so ONNX Runtime's memory is gone before refinement starts.
    VramMonitor vram;
    Session session(options.model, session_config(options, threads));
    t.model_load_ms = clock.lap();
    logits = session.run(job->input);
    t.device = device_name(session.device());
    t.peak_vram_mb = vram.peak_mb();
  }
  std::vector<float>().swap(job->input);
  t.inference_ms = clock.lap();
  finish(*job, logits, options, params, threads);
  t.total_ms = sum_of_stages(t);
  t.peak_rss_mb = peak_rss_mb();
  if (timings) *timings = t;
  return true;
}

void process_batch(const std::vector<BatchItem>& items, const Options& options, const Params& params,
                   const std::function<void(const BatchResult&)>& done) {
  if (options.refine != Refine::None && !options.mask_only) check_foreground_method(params);
  const int threads = resolve_threads(options.threads);
  std::vector<bool> work(items.size());
  for (size_t i = 0; i < items.size(); ++i) work[i] = options.overwrite || !fs::exists(items[i].output);

  // The first image decodes while the session is created; after that each
  // image decodes while the one before it is on the model.
  std::future<std::unique_ptr<Job>> ahead;
  auto prefetch = [&](size_t from) {
    while (from < items.size() && !work[from]) ++from;
    if (from == items.size()) return;
    ahead = std::async(std::launch::async,
                       [&, from] { return prepare(items[from].input, items[from].output, options, params, threads); });
  };
  prefetch(0);
  std::unique_ptr<Session> session;
  std::unique_ptr<VramMonitor> vram;

  for (size_t i = 0; i < items.size(); ++i) {
    BatchResult result;
    result.index = i;
    if (!work[i]) {
      result.status = BatchResult::Skipped;
      done(result);
      continue;
    }
    std::unique_ptr<Job> job;
    std::exception_ptr decode_error;
    try {
      job = ahead.get();
    } catch (...) {
      decode_error = std::current_exception();
    }
    prefetch(i + 1);

    try {
      if (decode_error) std::rethrow_exception(decode_error);
      Timings& t = job->t;
      Stopwatch clock;
      if (!session) {
        vram = std::make_unique<VramMonitor>();
        session = std::make_unique<Session>(options.model, session_config(options, threads));
        t.model_load_ms = clock.lap();
      }
      std::vector<float> logits = session->run(job->input);
      std::vector<float>().swap(job->input);
      t.inference_ms = clock.lap();
      t.device = device_name(session->device());
      t.peak_vram_mb = vram->peak_mb();
      finish(*job, logits, options, params, threads);
      t.total_ms = sum_of_stages(t);
      t.peak_rss_mb = peak_rss_mb();
      result.status = BatchResult::Done;
      result.timings = t;
    } catch (const Error& e) {
      // Without a session nothing else can run either.
      if (!session && e.kind() == ErrorKind::Model) throw;
      result.status = BatchResult::Failed;
      result.exit_code = e.exit_code();
      result.error = e.what();
    } catch (const std::bad_alloc&) {
      result.status = BatchResult::Failed;
      result.exit_code = static_cast<int>(ErrorKind::BadInput);
      result.error = "out of memory";
    } catch (const std::exception& e) {
      result.status = BatchResult::Failed;
      result.exit_code = 1;
      result.error = std::string("unexpected error: ") + e.what();
    }
    done(result);
  }
}

}  // namespace bgremove
