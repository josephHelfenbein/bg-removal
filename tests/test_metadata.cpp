#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "io/metadata.hpp"

using namespace bgremove;

namespace {

// A minimal EXIF block: TIFF header, IFD0 with an ImageWidth entry and an
// Orientation entry.
std::vector<uint8_t> exif_block(bool big_endian, int orientation) {
  std::vector<uint8_t> b;
  auto put16 = [&](int v) {
    if (big_endian) b.insert(b.end(), {uint8_t(v >> 8), uint8_t(v)});
    else b.insert(b.end(), {uint8_t(v), uint8_t(v >> 8)});
  };
  auto put32 = [&](uint32_t v) {
    put16(int(big_endian ? v >> 16 : v & 0xFFFF));
    put16(int(big_endian ? v & 0xFFFF : v >> 16));
  };
  b.insert(b.end(), big_endian ? std::initializer_list<uint8_t>{'M', 'M'} : std::initializer_list<uint8_t>{'I', 'I'});
  put16(42);
  put32(8);
  put16(2);
  put16(0x0100), put16(3), put32(1), put16(640), put16(0);          // ImageWidth
  put16(0x0112), put16(3), put32(1), put16(orientation), put16(0);  // Orientation
  put32(0);
  return b;
}

Image tiny(int w, int h) {
  Image img;
  img.width = w;
  img.height = h;
  img.channels = 1;
  img.allocate();
  for (int i = 0; i < w * h; ++i) img.pixels[i] = uint8_t(i + 1);
  return img;
}

}  // namespace

TEST(Exif, ReadsOrientationInBothByteOrders) {
  for (bool be : {false, true}) {
    for (int o = 1; o <= 8; ++o) EXPECT_EQ(exif_orientation(exif_block(be, o)), o);
  }
}

TEST(Exif, FallsBackToOneOnJunk) {
  EXPECT_EQ(exif_orientation(std::vector<uint8_t>{}), 1);
  EXPECT_EQ(exif_orientation(exif_block(false, 9)), 1);
  auto b = exif_block(true, 6);
  b.resize(20);  // cut inside IFD0
  EXPECT_EQ(exif_orientation(b), 1);
  b = exif_block(false, 6);
  b[4] = 0xFF;  // IFD0 offset past the end
  EXPECT_EQ(exif_orientation(b), 1);
}

TEST(Exif, PatchingOnlyTouchesTheOrientationValue) {
  for (bool be : {false, true}) {
    const auto before = exif_block(be, 6);
    const auto after = exif_with_orientation(before, 1);
    EXPECT_EQ(exif_orientation(after), 1);
    EXPECT_EQ(after, exif_block(be, 1));
  }
  const std::vector<uint8_t> junk{1, 2, 3};
  EXPECT_EQ(exif_with_orientation(junk, 1), junk);
}

TEST(Exif, StripsThePrefix) {
  std::vector<uint8_t> b{'E', 'x', 'i', 'f', 0, 0, 'I', 'I'};
  strip_exif_prefix(b);
  EXPECT_EQ(b, (std::vector<uint8_t>{'I', 'I'}));
}

TEST(JpegMetadata, JoinsIccSegmentsInSequenceOrder) {
  auto segment = [](uint8_t marker, const std::vector<uint8_t>& body) {
    std::vector<uint8_t> s{0xFF, marker, uint8_t((body.size() + 2) >> 8), uint8_t(body.size() + 2)};
    s.insert(s.end(), body.begin(), body.end());
    return s;
  };
  auto icc = [&](int seq, int count, std::vector<uint8_t> data) {
    std::vector<uint8_t> body{'I', 'C', 'C', '_', 'P', 'R', 'O', 'F', 'I', 'L', 'E', 0, uint8_t(seq), uint8_t(count)};
    body.insert(body.end(), data.begin(), data.end());
    return segment(0xE2, body);
  };
  std::vector<uint8_t> jpeg{0xFF, 0xD8};
  for (const auto& s : {icc(2, 2, {4, 5}), segment(0xE1, {'E', 'x', 'i', 'f', 0, 0, 'M', 'M'}), icc(1, 2, {1, 2, 3}),
                        segment(0xDA, {0, 0})}) {
    jpeg.insert(jpeg.end(), s.begin(), s.end());
  }
  const auto meta = scan_jpeg_metadata(jpeg.data(), jpeg.size());
  EXPECT_EQ(meta.icc, (std::vector<uint8_t>{1, 2, 3, 4, 5}));
  EXPECT_EQ(meta.exif, (std::vector<uint8_t>{'M', 'M'}));
  EXPECT_FALSE(meta.icc_damaged);

  // Drop the second ICC segment: the profile is incomplete and gets ignored.
  std::vector<uint8_t> broken{0xFF, 0xD8};
  const auto first = icc(1, 2, {1, 2, 3});
  broken.insert(broken.end(), first.begin(), first.end());
  const auto m2 = scan_jpeg_metadata(broken.data(), broken.size());
  EXPECT_TRUE(m2.icc.empty());
  EXPECT_TRUE(m2.icc_damaged);
}

TEST(Orientation, KnownCases) {
  // 3x2 image:  1 2 3
  //             4 5 6
  const std::vector<std::vector<uint8_t>> expected = {
      {},
      {1, 2, 3, 4, 5, 6},
      {3, 2, 1, 6, 5, 4},  // mirrored left-right
      {6, 5, 4, 3, 2, 1},  // rotated 180
      {4, 5, 6, 1, 2, 3},  // mirrored top-bottom
      {1, 4, 2, 5, 3, 6},  // transposed
      {4, 1, 5, 2, 6, 3},  // rotated 90 clockwise
      {6, 3, 5, 2, 4, 1},  // transverse
      {3, 6, 2, 5, 1, 4},  // rotated 90 counter-clockwise
  };
  for (int o = 1; o <= 8; ++o) {
    const Image out = apply_orientation(tiny(3, 2), o);
    EXPECT_EQ(out.width, o >= 5 ? 2 : 3) << o;
    EXPECT_EQ(out.pixels, expected[o]) << "orientation " << o;
  }
}

TEST(Orientation, WorksForEveryPixelSize) {
  for (int samples : {1, 2, 3, 4}) {
    for (int bits : {8, 16}) {
      Image img;
      img.width = 5;
      img.height = 3;
      img.channels = samples >= 3 ? 3 : 1;
      img.has_alpha = samples == 2 || samples == 4;
      img.bits = bits;
      img.allocate();
      for (size_t i = 0; i < img.pixels.size(); ++i) img.pixels[i] = uint8_t(i * 37);
      // Rotating clockwise four times gets back to the start.
      Image r = img;
      for (int k = 0; k < 4; ++k) r = apply_orientation(std::move(r), 6);
      EXPECT_EQ(r.pixels, img.pixels) << samples << " samples, " << bits << " bits";
    }
  }
}
