// Output rules: opaque pixels copy the source exactly, transparent ones are
// zero, and the PNG keeps the ICC profile and gets EXIF orientation 1.
#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>

#include "bgremove/error.hpp"
#include "golden.hpp"
#include "io/decode.hpp"
#include "io/encode.hpp"
#include "io/metadata.hpp"
#include "refine/compose.hpp"

using namespace bgremove;

namespace {

Image random_image(int w, int h, int channels, bool alpha, int bits, uint32_t seed) {
  Image img;
  img.width = w;
  img.height = h;
  img.channels = channels;
  img.has_alpha = alpha;
  img.bits = bits;
  img.allocate();
  for (auto& b : img.pixels) {
    seed = seed * 1664525u + 1013904223u;
    b = uint8_t(seed >> 24);
  }
  return img;
}

// Composes every row with a constant alpha.
Image compose_all(const Image& src, float alpha) {
  Image out;
  out.width = src.width;
  out.height = src.height;
  out.channels = src.channels;
  out.has_alpha = true;
  out.bits = src.bits;
  out.allocate();
  const std::vector<float> a(size_t(src.width) * src.height, alpha);
  compose_rows(src, a.data(), 0, src.height, Snap(), out.pixels.data());
  return out;
}

std::string write(const Image& img, const std::string& name, const std::vector<uint8_t>& icc = {},
                  const std::vector<uint8_t>& exif = {}) {
  const std::string path = (std::filesystem::temp_directory_path() / name).string();
  PngWriter png(path, img.width, img.height, img.samples(), img.bits, icc, exif, 2, nullptr);
  for (int y = 0; y < img.height; ++y) png.write_row(img.row<uint8_t>(y));
  png.finish();
  return path;
}

}  // namespace

TEST(Compose, OpaquePixelsAreTheSourceAt8And16Bits) {
  for (int bits : {8, 16}) {
    for (int channels : {1, 3}) {
      SCOPED_TRACE(std::to_string(bits) + " bits, " + std::to_string(channels) + " channels");
      const Image src = random_image(41, 17, channels, false, bits, uint32_t(bits * 10 + channels));
      const Image out = compose_all(src, 1.0f);
      EXPECT_EQ(golden::channels(out, 0, channels).pixels, src.pixels);
      for (size_t p = 0; p < size_t(out.width) * out.height; ++p) {
        ASSERT_EQ(golden::sample(out, p * out.samples() + channels), src.maxval());
      }
      // And after a trip through the PNG encoder and decoder.
      const std::string path = write(out, "bgremove_opaque.png");
      const Image back = decode_file(path, DecodeOptions());
      EXPECT_EQ(back.bits, bits);
      EXPECT_EQ(back.pixels, out.pixels);
      std::remove(path.c_str());
    }
  }
}

TEST(Compose, TransparentPixelsAreZero) {
  for (int bits : {8, 16}) {
    const Image src = random_image(13, 7, 3, true, bits, 5);
    const Image out = compose_all(src, 0.0f);
    for (uint8_t b : out.pixels) ASSERT_EQ(b, 0);
  }
}

TEST(Compose, SourceAlphaIsMultipliedIn) {
  Image src = random_image(2, 1, 3, true, 8, 1);
  src.pixels[3] = 255;  // first pixel opaque
  src.pixels[7] = 51;   // second pixel at 20%
  const Image out = compose_all(src, 1.0f);
  EXPECT_EQ(out.pixels[3], 255);
  EXPECT_EQ(out.pixels[7], 51);
  EXPECT_EQ(out.pixels[4], src.pixels[4]);  // partially transparent pixels keep source color
}

TEST(Compose, SnapThresholds) {
  Image src = random_image(3, 1, 1, false, 8, 2);
  const float a[3] = {0.01f, 0.5f, 0.99f};
  std::vector<uint8_t> out(6);
  Snap snap;
  snap.tau0 = snap.tau1 = 0.02;
  compose_rows(src, a, 0, 1, snap, out.data());
  EXPECT_EQ(out[1], 0);
  EXPECT_EQ(out[3], 128);
  EXPECT_EQ(out[5], 255);
}

TEST(Encode, KeepsTheDisplayP3Profile) {
  const Image src = decode_file(golden::path("synthetic/02_png16_p3.png"), DecodeOptions());
  ASSERT_FALSE(src.icc.empty());
  const Image out = compose_all(src, 0.7f);
  const std::string path = write(out, "bgremove_p3.png", src.icc);
  const Image back = decode_file(path, DecodeOptions());
  EXPECT_EQ(back.icc, src.icc);
  EXPECT_EQ(back.bits, 16);
  EXPECT_TRUE(back.has_alpha);
  std::remove(path.c_str());
}

TEST(Encode, WritesExifWithOrientationOne) {
  const Image src = decode_file(golden::path("decode/jpeg_orient6.jpg"), DecodeOptions());
  ASSERT_EQ(exif_orientation(src.exif), 6);
  const Image out = compose_all(src, 1.0f);
  const std::string path = write(out, "bgremove_exif.png", {}, exif_with_orientation(src.exif, 1));
  const Image back = decode_file(path, DecodeOptions());
  EXPECT_EQ(exif_orientation(back.exif), 1);
  EXPECT_EQ(back.exif.size(), src.exif.size());
  // Decoding again must not rotate a second time.
  EXPECT_EQ(back.width, src.width);
  EXPECT_EQ(back.pixels, out.pixels);
  std::remove(path.c_str());
}

TEST(Encode, LeavesNothingBehindOnFailure) {
  const std::string dir = (std::filesystem::temp_directory_path() / "bgremove_no_such_dir").string();
  EXPECT_THROW(PngWriter(dir + "/x.png", 4, 4, 2, 8, {}, {}, 2, nullptr), Error);
  const std::string path = (std::filesystem::temp_directory_path() / "bgremove_partial.png").string();
  {
    PngWriter png(path, 4, 4, 2, 8, {}, {}, 2, nullptr);
    const uint8_t row[8] = {};
    png.write_row(row);
  }  // destroyed before finish()
  EXPECT_FALSE(std::filesystem::exists(path));
  EXPECT_FALSE(std::filesystem::exists(path + ".partial"));
}
