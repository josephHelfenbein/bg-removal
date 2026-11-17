#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "bgremove/image.hpp"

namespace bgremove {

enum class InputFormat { Jpeg, Png, Webp, Tiff };

struct DecodeOptions {
  double max_megapixels = 64;
  // Called for things worth telling the user that don't stop decoding.
  void (*warn)(const std::string& message) = nullptr;
};

// Identifies the container from its first bytes. Throws Error(BadInput)
// naming the format when it's one we recognize but don't support.
InputFormat sniff_format(const uint8_t* data, size_t size);

// Decodes at full resolution and applies the EXIF orientation. Throws
// Error(BadInput) for unsupported, corrupt or oversized images; the size
// limit is checked from the header before any pixels are decoded.
Image decode_memory(const uint8_t* data, size_t size, const DecodeOptions& options);
Image decode_file(const std::string& path, const DecodeOptions& options);

// Per-format entry points, used by the fuzz targets. These don't apply the
// orientation.
Image decode_jpeg(const uint8_t* data, size_t size, const DecodeOptions& options, int* orientation);
Image decode_png(const uint8_t* data, size_t size, const DecodeOptions& options, int* orientation);
Image decode_webp(const uint8_t* data, size_t size, const DecodeOptions& options, int* orientation);
Image decode_tiff(const uint8_t* data, size_t size, const DecodeOptions& options, int* orientation);

}  // namespace bgremove
