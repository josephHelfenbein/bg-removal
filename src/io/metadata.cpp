#include "io/metadata.hpp"

#include <cstring>
#include <map>
#include <utility>

namespace bgremove {
namespace {

constexpr uint16_t kOrientationTag = 0x0112;
constexpr uint16_t kTypeShort = 3;

uint16_t get16(const uint8_t* p, bool big_endian) {
  return big_endian ? uint16_t(p[0] << 8 | p[1]) : uint16_t(p[1] << 8 | p[0]);
}

uint32_t get32(const uint8_t* p, bool big_endian) {
  return big_endian ? uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]
                    : uint32_t(p[3]) << 24 | uint32_t(p[2]) << 16 | uint32_t(p[1]) << 8 | p[0];
}

// Offset of the orientation value inside the block, or 0 if there isn't one.
size_t find_orientation(const uint8_t* d, size_t n, bool* big_endian) {
  if (n < 8) return 0;
  if (d[0] == 'M' && d[1] == 'M') *big_endian = true;
  else if (d[0] == 'I' && d[1] == 'I') *big_endian = false;
  else return 0;
  if (get16(d + 2, *big_endian) != 42) return 0;
  const uint32_t ifd = get32(d + 4, *big_endian);
  if (ifd < 8 || size_t(ifd) + 2 > n) return 0;
  const uint16_t count = get16(d + ifd, *big_endian);
  for (uint32_t i = 0; i < count; ++i) {
    const size_t entry = size_t(ifd) + 2 + size_t(i) * 12;
    if (entry + 12 > n) break;
    if (get16(d + entry, *big_endian) != kOrientationTag) continue;
    if (get16(d + entry + 2, *big_endian) != kTypeShort || get32(d + entry + 4, *big_endian) < 1) return 0;
    return entry + 8;
  }
  return 0;
}

template <int BytesPerPixel>
void transform(const Image& src, Image& dst, int orientation) {
  const int w = src.width, h = src.height;
  for (int y = 0; y < dst.height; ++y) {
    uint8_t* out = dst.row<uint8_t>(y);
    for (int x = 0; x < dst.width; ++x, out += BytesPerPixel) {
      int sx = x, sy = y;
      switch (orientation) {
        case 2: sx = w - 1 - x; break;
        case 3: sx = w - 1 - x; sy = h - 1 - y; break;
        case 4: sy = h - 1 - y; break;
        case 5: sx = y; sy = x; break;
        case 6: sx = y; sy = h - 1 - x; break;
        case 7: sx = w - 1 - y; sy = h - 1 - x; break;
        case 8: sx = w - 1 - y; sy = x; break;
      }
      std::memcpy(out, src.row<uint8_t>(sy) + size_t(sx) * BytesPerPixel, BytesPerPixel);
    }
  }
}

}  // namespace

void strip_exif_prefix(std::vector<uint8_t>& exif) {
  if (exif.size() >= 6 && std::memcmp(exif.data(), "Exif\0\0", 6) == 0) exif.erase(exif.begin(), exif.begin() + 6);
}

int exif_orientation(const uint8_t* data, size_t size) {
  bool big_endian = false;
  const size_t at = find_orientation(data, size, &big_endian);
  if (at == 0) return 1;
  const int v = get16(data + at, big_endian);
  return v >= 1 && v <= 8 ? v : 1;
}

std::vector<uint8_t> exif_with_orientation(const std::vector<uint8_t>& exif, int value) {
  std::vector<uint8_t> out = exif;
  bool big_endian = false;
  const size_t at = find_orientation(out.data(), out.size(), &big_endian);
  if (at != 0) {
    out[at + (big_endian ? 0 : 1)] = uint8_t(value >> 8);
    out[at + (big_endian ? 1 : 0)] = uint8_t(value & 0xFF);
  }
  return out;
}

JpegMetadata scan_jpeg_metadata(const uint8_t* d, size_t n) {
  JpegMetadata meta;
  std::map<int, std::pair<const uint8_t*, size_t>> icc_chunks;
  int icc_count = -1;
  bool icc_bad = false;
  size_t pos = 2;  // after SOI
  while (pos + 4 <= n) {
    if (d[pos] != 0xFF) break;
    const uint8_t marker = d[pos + 1];
    if (marker == 0xFF) {  // fill byte
      ++pos;
      continue;
    }
    if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
      pos += 2;
      continue;
    }
    if (marker == 0xDA || marker == 0xD9) break;  // start of scan, end of image
    const size_t len = size_t(d[pos + 2]) << 8 | d[pos + 3];
    if (len < 2 || pos + 2 + len > n) break;
    const uint8_t* seg = d + pos + 4;
    const size_t seg_len = len - 2;
    if (marker == 0xE1 && meta.exif.empty() && seg_len > 6 && std::memcmp(seg, "Exif\0\0", 6) == 0) {
      meta.exif.assign(seg + 6, seg + seg_len);
    } else if (marker == 0xE2 && seg_len > 14 && std::memcmp(seg, "ICC_PROFILE\0", 12) == 0) {
      const int seq = seg[12], count = seg[13];
      if (icc_count < 0) icc_count = count;
      if (seq < 1 || seq > count || count != icc_count || icc_chunks.count(seq)) icc_bad = true;
      else icc_chunks[seq] = {seg + 14, seg_len - 14};
    }
    pos += 2 + len;
  }
  if (icc_count > 0) {
    if (icc_bad || int(icc_chunks.size()) != icc_count) {
      meta.icc_damaged = true;
    } else {
      for (const auto& [seq, chunk] : icc_chunks) meta.icc.insert(meta.icc.end(), chunk.first, chunk.first + chunk.second);
    }
  }
  return meta;
}

Image apply_orientation(Image image, int orientation) {
  if (orientation < 2 || orientation > 8) return image;
  Image out;
  out.width = orientation >= 5 ? image.height : image.width;
  out.height = orientation >= 5 ? image.width : image.height;
  out.channels = image.channels;
  out.has_alpha = image.has_alpha;
  out.bits = image.bits;
  out.icc = std::move(image.icc);
  out.exif = std::move(image.exif);
  out.allocate();
  switch (image.samples() * image.bytes_per_sample()) {
    case 1: transform<1>(image, out, orientation); break;
    case 2: transform<2>(image, out, orientation); break;
    case 3: transform<3>(image, out, orientation); break;
    case 4: transform<4>(image, out, orientation); break;
    case 6: transform<6>(image, out, orientation); break;
    case 8: transform<8>(image, out, orientation); break;
  }
  return out;
}

}  // namespace bgremove
