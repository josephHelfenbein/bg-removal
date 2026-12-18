// The model's input against what the Python reference (and so BiRefNet's own
// code) gives it, and the alpha upscaling against the reference's.
#include <gtest/gtest.h>

#include <cmath>
#include <sstream>

#include "golden.hpp"
#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "io/decode.hpp"

using namespace bgremove;

namespace {

struct Diff {
  double mean = 0;
  int max = 0;
  size_t differing = 0;
};

Diff diff(const std::vector<uint8_t>& a, const Image& b) {
  Diff d;
  EXPECT_EQ(a.size(), b.pixels.size());
  double sum = 0;
  for (size_t i = 0; i < std::min(a.size(), b.pixels.size()); ++i) {
    const int e = std::abs(int(a[i]) - int(b.pixels[i]));
    sum += e;
    d.max = std::max(d.max, e);
    d.differing += e != 0;
  }
  d.mean = sum / double(a.size());
  return d;
}

}  // namespace

// At most off by one level, and by half a level on average.
TEST(Resample, MatchesPilBilinear) {
  const auto cases = golden::lines(golden::path("resize/cases.txt"));
  ASSERT_FALSE(cases.empty());
  for (const auto& line : cases) {
    std::istringstream in(line);
    std::string id;
    int w = 0, h = 0;
    in >> id >> w >> h;
    SCOPED_TRACE("case " + id);
    const Image src = golden::read_pnm(golden::path("resize/" + id + "_src.pnm"));
    const Image want = golden::read_pnm(golden::path("resize/" + id + "_dst.pnm"));
    const Diff d = diff(resize_like_pil(src, w, h, 4), want);
    EXPECT_LE(d.mean, 0.5);
    EXPECT_LE(d.max, 1);
    EXPECT_EQ(d.differing, 0u) << "within tolerance, but not identical to PIL";
  }
}

TEST(Resample, SixteenBitSourcesAreRoundedTo8BitsFirst) {
  Image src;
  src.width = 3;
  src.height = 1;
  src.channels = 1;
  src.bits = 16;
  src.allocate();
  const uint16_t v[3] = {128, 129, 65535};  // round(v/257) = 0, 1, 255
  std::memcpy(src.pixels.data(), v, sizeof v);
  EXPECT_EQ(resize_like_pil(src, 3, 1, 1), (std::vector<uint8_t>{0, 1, 255}));
}

// Decoding, resizing and color conversion together, against the reference's
// model_image. Same tolerance as the resampler.
TEST(ModelImage, MatchesPythonReference) {
  for (const char* name : {"01_jpeg_exif6.jpg", "02_png16_p3.png", "03_png_rgba.png", "04_gray.png", "05_tiff16.tif"}) {
    SCOPED_TRACE(name);
    const Image src = decode_file(golden::path(std::string("synthetic/") + name), DecodeOptions());
    const std::string stem = std::string(name).substr(0, std::string(name).rfind('.'));
    const Image want = golden::read_pnm(golden::path("model_image/" + stem + ".ppm"));
    const Diff d = diff(model_image(src, 4, nullptr), want);
    EXPECT_LE(d.mean, 0.5);
    EXPECT_LE(d.max, 1);
    std::printf("  %s: mean %.4f, max %d, %zu values differ\n", name, d.mean, d.max, d.differing);
  }
}

TEST(ModelTensor, NormalizesLikeTorchvision) {
  std::vector<uint8_t> rgb(size_t(kModelSize) * kModelSize * 3, 0);
  rgb[0] = 255, rgb[1] = 128, rgb[2] = 0;
  const auto t = model_tensor(rgb);
  const size_t plane = size_t(kModelSize) * kModelSize;
  EXPECT_FLOAT_EQ(t[0], (1.0f - 0.485f) / 0.229f);
  EXPECT_FLOAT_EQ(t[plane], (128.0f / 255.0f - 0.456f) / 0.224f);
  EXPECT_FLOAT_EQ(t[2 * plane], (0.0f - 0.406f) / 0.225f);
}

TEST(AlphaUpsampler, MatchesNumpyExactly) {
  const auto a0 = golden::read_f32(golden::path("upsample/a0.f32"));
  ASSERT_EQ(a0.size(), size_t(kModelSize) * kModelSize);
  for (const auto& line : golden::lines(golden::path("upsample/cases.txt"))) {
    std::istringstream in(line);
    int w = 0, h = 0;
    in >> w >> h;
    SCOPED_TRACE(line);
    const auto want = golden::read_f32(golden::path("upsample/" + std::to_string(w) + "x" + std::to_string(h) + ".f32"));
    const AlphaUpsampler up(a0.data(), kModelSize, kModelSize, w, h);
    std::vector<float> got(size_t(w) * h), scratch(kModelSize);
    up.rows(0, h, got.data(), scratch.data());
    size_t mismatches = 0;
    for (size_t i = 0; i < got.size(); ++i) mismatches += got[i] != want[i];
    EXPECT_EQ(mismatches, 0u);
  }
}
