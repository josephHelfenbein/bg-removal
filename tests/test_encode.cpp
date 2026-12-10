// Each output format, written and read back: pixels, bit depth, ICC profile
// and EXIF orientation.
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "bgremove/error.hpp"
#include "golden.hpp"
#include "io/decode.hpp"
#include "io/encode.hpp"
#include "io/metadata.hpp"

using namespace bgremove;
namespace fs = std::filesystem;

namespace {

Image random_image(int w, int h, int samples, int bits, uint32_t seed) {
  Image img;
  img.width = w;
  img.height = h;
  img.channels = samples >= 3 ? 3 : 1;
  img.has_alpha = samples == 2 || samples == 4;
  img.bits = bits;
  img.allocate();
  for (auto& b : img.pixels) {
    seed = seed * 1664525u + 1013904223u;
    b = uint8_t(seed >> 24);
  }
  return img;
}

// A temporary file of this test process's own: ctest runs each test as a
// process, and several at once.
std::string temp(const std::string& name) {
  return (fs::temp_directory_path() / (std::to_string(::getpid()) + "_" + name)).string();
}

// Writes img and returns the file's bytes.
std::vector<uint8_t> write_bytes(const Image& img, OutputFormat format, int level, int threads) {
  OutputSpec spec;
  spec.path = temp(std::string("bgremove_bytes") + extension(format));
  spec.format = format;
  spec.width = img.width;
  spec.height = img.height;
  spec.samples = img.samples();
  spec.bits = img.bits;
  spec.level = level;
  spec.threads = threads;
  auto writer = open_writer(spec, nullptr);
  for (int y = 0; y < img.height; ++y) writer->write_row(img.row<uint8_t>(y));
  writer->finish();
  std::vector<uint8_t> bytes = golden::read_bytes(spec.path);
  fs::remove(spec.path);
  return bytes;
}

Image write_and_read(const Image& img, OutputFormat format, const std::vector<uint8_t>& icc = {},
                     const std::vector<uint8_t>& exif = {}) {
  OutputSpec spec;
  spec.path = temp(std::string("bgremove_encode") + extension(format));
  spec.format = format;
  spec.width = img.width;
  spec.height = img.height;
  spec.samples = img.samples();
  spec.bits = img.bits;
  spec.icc = icc;
  spec.exif = exif;
  auto writer = open_writer(spec, nullptr);
  for (int y = 0; y < img.height; ++y) writer->write_row(img.row<uint8_t>(y));
  writer->finish();
  Image back = decode_file(spec.path, DecodeOptions());
  fs::remove(spec.path);
  return back;
}

}  // namespace

TEST(Encode, PngAndTiffRoundTripAt8And16Bits) {
  for (OutputFormat f : {OutputFormat::Png, OutputFormat::Tiff}) {
    for (int samples : {1, 2, 4}) {
      for (int bits : {8, 16}) {
        SCOPED_TRACE(std::string(extension(f)) + " " + std::to_string(samples) + " samples " + std::to_string(bits));
        const Image img = random_image(37, 19, samples, bits, uint32_t(samples * bits));
        const Image back = write_and_read(img, f);
        EXPECT_EQ(back.bits, bits);
        EXPECT_EQ(back.samples(), samples);
        EXPECT_EQ(back.pixels, img.pixels);
      }
    }
  }
}

// PNG and TIFF compress batches of rows on several threads. The bytes must not
// depend on how many, and an image several batches tall must still decode
// exactly (each compressed block continues from the one before).
TEST(Encode, CompressedBytesDontDependOnThreads) {
  for (OutputFormat f : {OutputFormat::Png, OutputFormat::Tiff}) {
    for (int bits : {8, 16}) {
      SCOPED_TRACE(std::string(extension(f)) + " " + std::to_string(bits) + "-bit");
      Image img = random_image(301, 700, 4, bits, 7);
      // Smooth rows compress, so the dictionary carried between blocks matters.
      for (int y = 100; y < 600; ++y) std::memcpy(img.row<uint8_t>(y), img.row<uint8_t>(y % 7), img.row_bytes());
      const std::vector<uint8_t> one = write_bytes(img, f, 2, 1);
      EXPECT_EQ(write_bytes(img, f, 2, 3), one);
      EXPECT_EQ(write_bytes(img, f, 2, 12), one);
      EXPECT_EQ(write_and_read(img, f).pixels, img.pixels);
    }
  }
}

TEST(Encode, WebpIsLosslessAndTurnsGrayIntoRgb) {
  const Image rgba = random_image(37, 19, 4, 8, 1);
  EXPECT_EQ(write_and_read(rgba, OutputFormat::Webp).pixels, rgba.pixels);
  const Image ga = random_image(37, 19, 2, 8, 2);
  const Image back = write_and_read(ga, OutputFormat::Webp);
  ASSERT_EQ(back.channels, 3);
  ASSERT_TRUE(back.has_alpha);
  for (size_t p = 0; p < size_t(37 * 19); ++p) {
    for (int c = 0; c < 3; ++c) ASSERT_EQ(back.pixels[p * 4 + c], ga.pixels[p * 2]);
    ASSERT_EQ(back.pixels[p * 4 + 3], ga.pixels[p * 2 + 1]);
  }
}

TEST(Encode, KeepsTheIccProfileInEveryFormat) {
  const Image src = decode_file(golden::path("synthetic/02_png16_p3.png"), DecodeOptions());
  ASSERT_FALSE(src.icc.empty());
  for (OutputFormat f : {OutputFormat::Png, OutputFormat::Tiff, OutputFormat::Webp}) {
    const Image img = random_image(20, 10, 4, f == OutputFormat::Webp ? 8 : 16, 3);
    EXPECT_EQ(write_and_read(img, f, src.icc).icc, src.icc) << extension(f);
  }
}

TEST(Encode, WritesExifWithOrientationOne) {
  const Image src = decode_file(golden::path("decode/jpeg_orient6.jpg"), DecodeOptions());
  ASSERT_EQ(exif_orientation(src.exif), 6);
  const auto exif = exif_with_orientation(src.exif, 1);
  for (OutputFormat f : {OutputFormat::Png, OutputFormat::Webp}) {
    const Image img = random_image(src.width, src.height, 4, 8, 4);
    const Image back = write_and_read(img, f, {}, exif);
    EXPECT_EQ(exif_orientation(back.exif), 1) << extension(f);
    EXPECT_EQ(back.exif, exif) << extension(f);
    EXPECT_EQ(back.pixels, img.pixels) << "decoding must not rotate a second time";
  }
}

TEST(Encode, LeavesNothingBehindOnFailure) {
  for (OutputFormat f : {OutputFormat::Png, OutputFormat::Tiff, OutputFormat::Webp}) {
    OutputSpec spec;
    spec.format = f;
    spec.width = spec.height = 4;
    spec.samples = 2;
    spec.path = temp("bgremove_no_such_dir/x") + extension(f);
    EXPECT_THROW(open_writer(spec, nullptr), Error) << extension(f);

    spec.path = temp("bgremove_partial") + extension(f);
    {
      auto writer = open_writer(spec, nullptr);
      const uint8_t row[8] = {};
      writer->write_row(row);
    }  // destroyed before finish()
    EXPECT_FALSE(fs::exists(spec.path)) << extension(f);
    EXPECT_FALSE(fs::exists(spec.path + ".partial")) << extension(f);
  }
}

TEST(Encode, WebpRefusesWhatItCantHold) {
  OutputSpec spec;
  spec.format = OutputFormat::Webp;
  spec.path = temp("bgremove_big.webp");
  spec.width = 20000;
  spec.height = 10;
  EXPECT_THROW(open_writer(spec, nullptr), Error);
  spec.width = 10;
  spec.bits = 16;
  EXPECT_THROW(open_writer(spec, nullptr), Error);
}
