#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bgremove/image.hpp"

namespace bgremove {

constexpr int kModelSize = 1024;

// PIL's Image.resize(size, BILINEAR) on the color channels of `src`:
// antialiased triangle filter, two separable passes with 8-bit rounding in
// between, in the order Pillow picks. 16-bit sources are reduced to 8 bits
// first as round(v / 257). Returns out_w * out_h * src.channels bytes.
std::vector<uint8_t> resize_like_pil(const Image& src, int out_w, int out_h, int threads);

// The 1024x1024 8-bit sRGB RGB copy the model sees: resized, converted from
// the embedded ICC profile if it isn't sRGB, gray copied into three channels.
std::vector<uint8_t> model_image(const Image& src, int threads, void (*warn)(const std::string&));

// 1x3x1024x1024 float32 (NCHW) from model_image's output, normalized with the
// ImageNet mean and standard deviation.
std::vector<float> model_tensor(const std::vector<uint8_t>& rgb);

}  // namespace bgremove
