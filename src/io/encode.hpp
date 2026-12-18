#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bgremove/pipeline.hpp"

namespace bgremove {

struct OutputSpec {
  std::string path;
  OutputFormat format = OutputFormat::Png;
  int width = 0;
  int height = 0;
  int samples = 4;  // 1 (gray), 2 (gray + alpha), 3 (RGB) or 4 (RGBA)
  int bits = 8;     // 16 for PNG and TIFF only
  std::vector<uint8_t> icc;
  std::vector<uint8_t> exif;  // written as is; TIFF output leaves it out
  int level = 2;    // zlib level for PNG and TIFF, lossless preset (0-9) for WebP
  int threads = 0;  // for compressing PNG and TIFF; 0 means all cores
};

// Writes an image a row at a time, so a big output never has to be in memory
// all at once. It writes to `path`.partial and renames it in finish(), so a
// failure or a cancel never leaves a half-written file under the real name.
// WebP is the exception: libwebp can't stream, so it keeps the whole image
// until finish(). WebP is also 8-bit only and has no gray, so gray is saved
// as RGB.
class ImageWriter {
 public:
  virtual ~ImageWriter() = default;
  virtual void write_row(const void* row) = 0;
  virtual void finish() = 0;
};

// Throws Error(Output) if the file can't be created or the format can't hold
// the image.
std::unique_ptr<ImageWriter> open_writer(const OutputSpec& spec, void (*warn)(const std::string&));

}  // namespace bgremove
