#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bgremove/image.hpp"

namespace bgremove {

constexpr int kModelSize = 1024;

// A copy of Pillow's Image.resize(size, BILINEAR), bit for bit. BiRefNet's
// own preprocessing uses Pillow, so matching it exactly means the model sees
// the same input from the app as from the Python code, and the tests can
// compare the two outputs closely. 16-bit images are reduced to 8 bits first.
// Returns out_w * out_h * src.channels bytes.
std::vector<uint8_t> resize_like_pil(const Image& src, int out_w, int out_h, int threads);

// The 1024x1024 8-bit sRGB copy of the image that the model sees. The image
// is stretched, not padded, as BiRefNet was trained.
std::vector<uint8_t> model_image(const Image& src, int threads, void (*warn)(const std::string&));

// The model's input tensor, 1x3x1024x1024 float32, normalized with the
// ImageNet mean and standard deviation as BiRefNet expects.
std::vector<float> model_tensor(const std::vector<uint8_t>& rgb);

}  // namespace bgremove
