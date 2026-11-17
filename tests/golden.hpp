// Helpers for reading the data tools/make_golden.py writes.
#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "bgremove/image.hpp"

namespace golden {

inline std::string path(const std::string& rel) { return std::string(BGREMOVE_GOLDEN_DIR) + "/" + rel; }

inline std::vector<uint8_t> read_bytes(const std::string& file) {
  std::ifstream in(file, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

inline bool exists(const std::string& file) { return std::ifstream(file).good(); }

inline std::vector<std::string> lines(const std::string& file) {
  std::ifstream in(file);
  std::vector<std::string> out;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty()) out.push_back(line);
  }
  return out;
}

// A binary PGM or PPM as an Image (no alpha). 16-bit samples become host-endian.
inline bgremove::Image read_pnm(const std::string& file) {
  std::ifstream in(file, std::ios::binary);
  std::string magic;
  int w = 0, h = 0, maxval = 0;
  in >> magic >> w >> h >> maxval;
  in.get();
  bgremove::Image img;
  img.width = w;
  img.height = h;
  img.channels = magic == "P5" ? 1 : 3;
  img.bits = maxval > 255 ? 16 : 8;
  img.allocate();
  in.read(reinterpret_cast<char*>(img.pixels.data()), std::streamsize(img.pixels.size()));
  if (img.bits == 16) {
    for (size_t i = 0; i + 1 < img.pixels.size(); i += 2) std::swap(img.pixels[i], img.pixels[i + 1]);
  }
  return img;
}

inline std::vector<float> read_f32(const std::string& file) {
  const std::vector<uint8_t> bytes = read_bytes(file);
  std::vector<float> out(bytes.size() / 4);
  std::memcpy(out.data(), bytes.data(), out.size() * 4);
  return out;
}

// Sample value i of an image as an integer, whatever the bit depth.
inline int sample(const bgremove::Image& img, size_t i) {
  return img.bits == 16 ? reinterpret_cast<const uint16_t*>(img.pixels.data())[i] : img.pixels[i];
}

// Pulls channel range [first, first + count) out of an interleaved image.
inline bgremove::Image channels(const bgremove::Image& img, int first, int count) {
  bgremove::Image out;
  out.width = img.width;
  out.height = img.height;
  out.channels = count;
  out.bits = img.bits;
  out.allocate();
  const size_t n = size_t(img.width) * img.height;
  const int s = img.samples(), b = img.bytes_per_sample();
  for (size_t p = 0; p < n; ++p) {
    std::memcpy(&out.pixels[p * count * b], &img.pixels[(p * s + first) * b], size_t(count) * b);
  }
  return out;
}

}  // namespace golden
