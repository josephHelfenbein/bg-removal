#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bgremove/image.hpp"

namespace bgremove {

// Drops a leading "Exif\0\0" if there is one, so the block starts at the TIFF header.
void strip_exif_prefix(std::vector<uint8_t>& exif);

// Orientation (1-8) from IFD0 of a TIFF-structured EXIF block. Returns 1 if
// the tag is missing, out of range or the block is malformed.
int exif_orientation(const uint8_t* data, size_t size);
inline int exif_orientation(const std::vector<uint8_t>& exif) {
  return exif_orientation(exif.data(), exif.size());
}

// A copy of the block with the orientation tag set to `value`. Blocks
// without the tag come back unchanged.
std::vector<uint8_t> exif_with_orientation(const std::vector<uint8_t>& exif, int value);

struct JpegMetadata {
  std::vector<uint8_t> exif;  // from the first APP1 "Exif" segment, prefix removed
  std::vector<uint8_t> icc;   // APP2 "ICC_PROFILE" segments joined in sequence order
  bool icc_damaged = false;   // segments were present but inconsistent; icc is empty
};

// Reads the APP segments before the first SOS marker.
JpegMetadata scan_jpeg_metadata(const uint8_t* data, size_t size);

// Rotates/flips pixels as EXIF orientation `orientation` says, the same way
// PIL's ImageOps.exif_transpose does. Orientation 1 returns `image` as is.
Image apply_orientation(Image image, int orientation);

}  // namespace bgremove
