#include "bgremove/pipeline.hpp"

#include <cstdio>
#include <filesystem>

#include "infer/postprocess.hpp"
#include "infer/session.hpp"
#include "io/encode.hpp"
#include "parallel.hpp"
#include "refine/render.hpp"
#include "steps.hpp"

namespace bgremove {
namespace fs = std::filesystem;

namespace {

void print_info(const std::string& message) { std::fprintf(stderr, "bgremove: %s\n", message.c_str()); }

}  // namespace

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

bool process_file(const Options& options, const Params& params) {
  const std::string output =
      options.output.empty() ? default_output_path(options.input, options.format) : options.output;
  if (!options.overwrite && fs::exists(output)) return false;
  const int threads = resolve_threads(options.threads);

  const Image src = decode_input(options.input, options.max_megapixels);
  // Open the output before the slow part, so a bad path fails right away.
  const int bits = options.depth ? options.depth : options.format == OutputFormat::Webp ? 8 : src.bits;
  const Image layout = cutout_layout(src, options.mask_only, bits);
  const auto writer =
      open_writer(output_spec(layout, output, options.format, params.png_level, threads), print_warning);

  std::vector<float> input = model_input(src, threads);
  std::vector<float> alpha;
  {
    // The session holds several GB; free it before refinement needs its own.
    SessionConfig config;
    config.device = options.device;
    config.threads = threads;
    config.log = print_info;
    Session session(options.model, config);
    alpha = session.run(input);
  }
  std::vector<float>().swap(input);
  sigmoid_in_place(alpha);

  RenderOptions render_options;
  render_options.bits = layout.bits;
  render_options.mask_only = options.mask_only;
  render_options.refine = options.refine;
  render_options.threads = threads;
  stream_cutout(src, alpha.data(), params, render_options, *writer);
  return true;
}

}  // namespace bgremove
