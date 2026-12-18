#pragma once

#include <string>
#include <vector>

#include "bgremove/image.hpp"
#include "bgremove/params.hpp"
#include "bgremove/pipeline.hpp"
#include "io/encode.hpp"
#include "refine/render.hpp"

namespace bgremove {

// Steps shared by the command-line tool and the app's API (remover.hpp).
// Sharing them is what makes both write the same file for the same image,
// which the tests rely on.

void print_warning(const std::string& message);  // "bgremove: warning: ..." on stderr

// Decodes `path` and applies its EXIF rotation. Images over max_megapixels
// are refused from the header, before their pixels use up memory.
Image decode_input(const std::string& path, double max_megapixels);

// The model's 1x3x1024x1024 input tensor for `src`.
std::vector<float> model_input(const Image& src, int threads);

// The cutout's size, channels, bit depth (0 means the source's), color
// profile and EXIF, with no pixels yet.
Image cutout_layout(const Image& src, bool mask_only, int bits);

// Encoder settings for saving an image shaped like `layout`. The EXIF
// rotation tag is reset because the pixels are already rotated.
OutputSpec output_spec(const Image& layout, const std::string& path, OutputFormat format, int level, int threads);

// Refines the model's alpha `a0` and streams the cutout to `writer` row by
// row, so the command-line tool never holds the whole output in memory.
void stream_cutout(const Image& src, const float* a0, const Params& params, const RenderOptions& options,
                   ImageWriter& writer);

}  // namespace bgremove
