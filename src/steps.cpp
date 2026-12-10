#include "steps.hpp"

#include <cstdio>

#include "infer/preprocess.hpp"
#include "io/decode.hpp"
#include "io/metadata.hpp"

namespace bgremove {

void print_warning(const std::string& message) { std::fprintf(stderr, "bgremove: warning: %s\n", message.c_str()); }

Image decode_input(const std::string& path, double max_megapixels) {
  DecodeOptions options;
  options.max_megapixels = max_megapixels;
  options.warn = print_warning;
  return decode_file(path, options);
}

std::vector<float> model_input(const Image& src, int threads) {
  return model_tensor(model_image(src, threads, print_warning));
}

Image cutout_layout(const Image& src, bool mask_only, int bits) {
  Image layout;
  layout.width = src.width;
  layout.height = src.height;
  layout.channels = mask_only ? 1 : src.channels;
  layout.has_alpha = !mask_only;
  layout.bits = bits ? bits : src.bits;
  layout.icc = src.icc;
  layout.exif = src.exif;
  return layout;
}

OutputSpec output_spec(const Image& layout, const std::string& path, OutputFormat format, int level, int threads) {
  OutputSpec spec;
  spec.path = path;
  spec.format = format;
  spec.width = layout.width;
  spec.height = layout.height;
  spec.samples = layout.samples();
  spec.bits = layout.bits;
  spec.icc = layout.icc;
  spec.exif = exif_with_orientation(layout.exif, 1);
  spec.level = level;
  spec.threads = threads;
  return spec;
}

void stream_cutout(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
                   ImageWriter& writer, RenderTimings* timings) {
  render(src, a0, params, options, [&](const uint8_t* row) { writer.write_row(row); }, timings);
  writer.finish();
}

}  // namespace bgremove
