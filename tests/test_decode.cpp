// Compares the C++ decoders with the Python reference (tools/common.py
// decode) on the fixtures from tools/make_golden.py.
#include <gtest/gtest.h>

#include <sstream>

#include "bgremove/error.hpp"
#include "golden.hpp"
#include "io/decode.hpp"

using namespace bgremove;

namespace {

struct Case {
  std::string file;
  bool ok;
};

std::vector<Case> cases() {
  std::vector<Case> out;
  for (const auto& line : golden::lines(golden::path("decode/cases.txt"))) {
    std::istringstream in(line);
    Case c;
    std::string status;
    in >> c.file >> status;
    c.ok = status == "ok";
    out.push_back(c);
  }
  return out;
}

std::string stem(const std::string& file) { return file.substr(0, file.rfind('.')); }

int max_diff(const Image& a, const Image& b) {
  int worst = 0;
  for (size_t i = 0; i < size_t(a.width) * a.height * a.samples(); ++i) {
    worst = std::max(worst, std::abs(golden::sample(a, i) - golden::sample(b, i)));
  }
  return worst;
}

}  // namespace

TEST(Decode, MatchesPythonReference) {
  const auto all = cases();
  ASSERT_GT(all.size(), 40u) << "no golden data; run ctest so the golden_data fixture runs first";
  for (const Case& c : all) {
    SCOPED_TRACE(c.file);
    const auto bytes = golden::read_bytes(golden::path("decode/" + c.file));
    if (!c.ok) {
      try {
        decode_memory(bytes.data(), bytes.size(), DecodeOptions());
        ADD_FAILURE() << "decoded something that should have been rejected";
      } catch (const Error& e) {
        EXPECT_EQ(e.kind(), ErrorKind::BadInput) << e.what();
      }
      continue;
    }
    Image img;
    try {
      img = decode_memory(bytes.data(), bytes.size(), DecodeOptions());
    } catch (const Error& e) {
      ADD_FAILURE() << e.what();
      continue;
    }
    const Image color = golden::read_pnm(golden::path("decode/" + stem(c.file) + ".pnm"));
    ASSERT_EQ(img.width, color.width);
    ASSERT_EQ(img.height, color.height);
    ASSERT_EQ(img.channels, color.channels);
    ASSERT_EQ(img.bits, color.bits);
    EXPECT_EQ(max_diff(golden::channels(img, 0, img.channels), color), 0);

    const std::string alpha_file = golden::path("decode/" + stem(c.file) + ".alpha.pgm");
    ASSERT_EQ(img.has_alpha, golden::exists(alpha_file));
    if (img.has_alpha) EXPECT_EQ(max_diff(golden::channels(img, img.channels, 1), golden::read_pnm(alpha_file)), 0);

    const std::string icc_file = golden::path("decode/" + stem(c.file) + ".icc");
    EXPECT_EQ(img.icc, golden::exists(icc_file) ? golden::read_bytes(icc_file) : std::vector<uint8_t>());
  }
}

TEST(Decode, RefusesOversizedImagesFromTheHeader) {
  const auto bytes = golden::read_bytes(golden::path("decode/png_rgb8.png"));  // 37x23
  DecodeOptions small;
  small.max_megapixels = 0.0008;
  EXPECT_THROW(decode_memory(bytes.data(), bytes.size(), small), Error);
  small.max_megapixels = 0.001;
  EXPECT_NO_THROW(decode_memory(bytes.data(), bytes.size(), small));
}

TEST(Decode, SniffsByContentNotName) {
  const auto png = golden::read_bytes(golden::path("decode/png_rgb8.png"));
  EXPECT_EQ(sniff_format(png.data(), png.size()), InputFormat::Png);
  const auto jpeg = golden::read_bytes(golden::path("decode/jpeg_444.jpg"));
  EXPECT_EQ(sniff_format(jpeg.data(), jpeg.size()), InputFormat::Jpeg);
}
