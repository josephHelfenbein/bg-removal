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

// Takes the output a row at a time: interleaved samples, 16-bit ones
// host-endian. The file is written to `path`.partial and only renamed into
// place by finish(); a writer destroyed before that removes the partial file.
// PNG and TIFF stream to disk, compressing a batch of rows at a time on
// several threads. WebP has no streaming encoder, so it keeps the
// image until finish(); it's 8-bit only, and gray input is written as RGB.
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
