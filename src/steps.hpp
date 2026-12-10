#pragma once

#include <string>
#include <vector>

#include "bgremove/image.hpp"
#include "bgremove/params.hpp"
#include "bgremove/pipeline.hpp"
#include "io/encode.hpp"
#include "refine/render.hpp"

namespace bgremove {

// The steps the CLI's file-to-file pipeline and the in-memory API in
// bgremove/remover.hpp share, so both write the same bytes for an image.

void print_warning(const std::string& message);  // "bgremove: warning: ..." on stderr

// Decodes `path` with EXIF orientation applied, refusing images over
// max_megapixels before decoding their pixels.
Image decode_input(const std::string& path, double max_megapixels);

// The model's 1x3x1024x1024 input for `src`.
std::vector<float> model_input(const Image& src, int threads);

// The cutout's layout, without pixels: `src`'s size, color channels plus
// alpha (just the alpha with mask_only), `bits` (0 means the source's), and
// the source's ICC profile and EXIF.
Image cutout_layout(const Image& src, bool mask_only, int bits);

// The output file for an image laid out like `layout`, with its ICC profile
// and its EXIF's orientation set to 1.
OutputSpec output_spec(const Image& layout, const std::string& path, OutputFormat format, int level, int threads);

// Refines a0 (the model's 1024x1024 alpha, after the sigmoid) and writes the
// composed rows to `writer`, then finishes the file.
void stream_cutout(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
                   ImageWriter& writer, RenderTimings* timings = nullptr);

}  // namespace bgremove
