// Output rules: opaque pixels copy the source exactly (converted to the output
// depth), transparent ones are zero, the band gets the foreground estimate.
#include <gtest/gtest.h>

#include "golden.hpp"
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

// Composes the whole image with a constant alpha and optional constant F.
Image compose_all(const Image& src, float alpha, int bits, const float* F = nullptr, bool mask_only = false) {
  Image out;
  out.width = src.width;
  out.height = src.height;
  out.channels = mask_only ? 1 : src.channels;
  out.has_alpha = !mask_only;
  out.bits = bits;
  out.allocate();
  const size_t n = size_t(src.width) * src.height;
  const std::vector<float> a(n, alpha);
  std::vector<float> f;
  if (F) {
    for (size_t i = 0; i < n; ++i) f.insert(f.end(), F, F + 3);
  }
  compose_rows(src, a.data(), F ? f.data() : nullptr, 0, src.height, ComposeOptions{bits, mask_only},
               out.pixels.data());
  return out;
}

}  // namespace

TEST(Compose, OpaquePixelsAreTheSource) {
  for (int bits : {8, 16}) {
    for (int channels : {1, 3}) {
      const Image src = random_image(41, 17, channels, false, bits, uint32_t(bits * 10 + channels));
      const float F[3] = {0.5f, 0.5f, 0.5f};
      const Image out = compose_all(src, 1.0f, bits, F);
      EXPECT_EQ(golden::channels(out, 0, channels).pixels, src.pixels) << bits << " bits, " << channels << " ch";
      for (size_t p = 0; p < size_t(out.width) * out.height; ++p) {
        ASSERT_EQ(golden::sample(out, p * out.samples() + channels), src.maxval());
      }
    }
  }
}

TEST(Compose, DepthConversionOfOpaquePixels) {
  const Image src8 = random_image(9, 5, 3, false, 8, 1);
  const Image up = compose_all(src8, 1.0f, 16);
  for (size_t p = 0; p < 45; ++p) {
    for (int c = 0; c < 3; ++c) ASSERT_EQ(golden::sample(up, p * 4 + c), src8.pixels[p * 3 + c] * 257);
  }
  const Image src16 = random_image(9, 5, 3, false, 16, 2);
  const Image down = compose_all(src16, 1.0f, 8);
  for (size_t p = 0; p < 45; ++p) {
    for (int c = 0; c < 3; ++c) {
      const int v = golden::sample(src16, p * 3 + c);
      ASSERT_EQ(down.pixels[p * 4 + c], (v * 2 + 257) / 514);  // round(v / 257)
    }
  }
}

TEST(Compose, TransparentPixelsAreZero) {
  for (int bits : {8, 16}) {
    const Image src = random_image(13, 7, 3, true, bits, 5);
    const float F[3] = {0.2f, 0.4f, 0.6f};
    const Image out = compose_all(src, 0.0f, bits, F);
    for (uint8_t b : out.pixels) ASSERT_EQ(b, 0);
  }
}

TEST(Compose, BandPixelsUseTheForeground) {
  const Image src = random_image(4, 2, 3, false, 8, 3);
  const float F[3] = {0.2f, 1.5f, -0.1f};  // clamped to [0, 1]
  const Image out = compose_all(src, 0.5f, 8, F);
  EXPECT_EQ(out.pixels[0], 51);
  EXPECT_EQ(out.pixels[1], 255);
  EXPECT_EQ(out.pixels[2], 0);
  EXPECT_EQ(out.pixels[3], 128);
  // Without F (--no-refine) the band keeps the source color.
  const Image plain = compose_all(src, 0.5f, 8);
  EXPECT_EQ(plain.pixels[0], src.pixels[0]);
}

TEST(Compose, MaskOnlyWritesJustAlpha) {
  const Image src = random_image(6, 3, 3, false, 16, 4);
  const Image out = compose_all(src, 0.25f, 16, nullptr, true);
  ASSERT_EQ(out.pixels.size(), size_t(6 * 3 * 2));
  for (size_t p = 0; p < 18; ++p) ASSERT_EQ(golden::sample(out, p), 16384);  // floor(0.25 * 65535 + 0.5)
}

TEST(FinalizeAlpha, MultipliesSourceAlphaAndSnaps) {
  Image src = random_image(3, 1, 3, true, 8, 6);
  src.pixels[3] = 255, src.pixels[7] = 255, src.pixels[11] = 128;
  float a[3] = {0.001f, 0.5f, 0.999f};
  finalize_alpha(src, a, 0, 1, Snap{4 / 255.0, 4 / 255.0});
  EXPECT_EQ(a[0], 0.0f);
  EXPECT_FLOAT_EQ(a[1], 0.5f);
  EXPECT_FLOAT_EQ(a[2], 0.999f * (128.0f / 255.0f));
  float b[3] = {-0.5f, 0.5f, 1.5f};
  const Image plain = random_image(3, 1, 3, false, 8, 7);
  finalize_alpha(plain, b, 0, 1, Snap{});
  EXPECT_EQ(b[0], 0.0f);
  EXPECT_EQ(b[2], 1.0f);
}
