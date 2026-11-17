#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct spng_ctx;

namespace bgremove {

// Writes a PNG one row at a time, so the full output never has to sit in
// memory. Rows are interleaved samples (gray+alpha or RGBA), 16-bit ones
// host-endian. The file goes to `path`.partial and is renamed into place by
// finish(); if finish() is never reached the partial file is removed.
class PngWriter {
 public:
  PngWriter(const std::string& path, int width, int height, int samples, int bits,
            const std::vector<uint8_t>& icc, const std::vector<uint8_t>& exif, int zlib_level,
            void (*warn)(const std::string&));
  ~PngWriter();
  PngWriter(const PngWriter&) = delete;
  PngWriter& operator=(const PngWriter&) = delete;

  void write_row(const void* row);
  void finish();

 private:
  void open(int width, int height, int samples, int bits, const std::vector<uint8_t>& icc,
            const std::vector<uint8_t>& exif, int zlib_level, void (*warn)(const std::string&));
  void cleanup();
  [[noreturn]] void fail(const std::string& what, int spng_error = 0);

  std::string path_, partial_;
  size_t row_bytes_;
  int rows_left_;
  FILE* file_ = nullptr;
  spng_ctx* ctx_ = nullptr;
  bool done_ = false;
};

}  // namespace bgremove
