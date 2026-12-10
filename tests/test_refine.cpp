// The guided filter and blur fusion: against naive versions, and against
// refine_ref on the fixtures from tools/make_golden.py.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>

#include "bgremove/params.hpp"
#include "golden.hpp"
#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "io/decode.hpp"
#include "refine/fast_guided_filter.hpp"
#include "refine/foreground.hpp"
#include "refine/render.hpp"

using namespace bgremove;

namespace {

std::vector<double> random_plane(int w, int h, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0, 1);
  std::vector<double> v(size_t(w) * h);
  for (auto& x : v) x = u(rng);
  return v;
}

double naive_window_mean(const std::vector<double>& a, int w, int h, int x, int y, int r) {
  double sum = 0;
  int n = 0;
  for (int yy = std::max(0, y - r); yy <= std::min(h - 1, y + r); ++yy) {
    for (int xx = std::max(0, x - r); xx <= std::min(w - 1, x + r); ++xx, ++n) sum += a[size_t(yy) * w + xx];
  }
  return sum / n;
}

Image random_image(int w, int h, int channels, int bits, uint32_t seed) {
  Image img;
  img.width = w;
  img.height = h;
  img.channels = channels;
  img.bits = bits;
  img.allocate();
  std::mt19937 rng(seed);
  for (auto& b : img.pixels) b = uint8_t(rng());
  return img;
}

// Solves the 3x3 system with Gaussian elimination, independent of the cofactor code.
void solve3(double m[3][3], double v[3], double out[3]) {
  for (int c = 0; c < 3; ++c) {
    int pivot = c;
    for (int r = c + 1; r < 3; ++r) {
      if (std::fabs(m[r][c]) > std::fabs(m[pivot][c])) pivot = r;
    }
    std::swap(m[c], m[pivot]);
    std::swap(v[c], v[pivot]);
    for (int r = c + 1; r < 3; ++r) {
      const double f = m[r][c] / m[c][c];
      for (int k = c; k < 3; ++k) m[r][k] -= f * m[c][k];
      v[r] -= f * v[c];
    }
  }
  for (int c = 2; c >= 0; --c) {
    double s = v[c];
    for (int k = c + 1; k < 3; ++k) s -= m[c][k] * out[k];
    out[c] = s / m[c][c];
  }
}

// The guided filter written out directly, one window at a time (s = 1).
std::vector<double> naive_guided_filter(const std::vector<double> (&I)[3], const std::vector<double>& p, int w, int h,
                                        int r, double eps) {
  std::vector<double> a[3], b(p.size());
  for (auto& plane : a) plane.resize(p.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      double mu[3] = {}, mp = 0, corr[3][3] = {}, cov[3] = {};
      int n = 0;
      for (int yy = std::max(0, y - r); yy <= std::min(h - 1, y + r); ++yy) {
        for (int xx = std::max(0, x - r); xx <= std::min(w - 1, x + r); ++xx, ++n) {
          const size_t i = size_t(yy) * w + xx;
          for (int c = 0; c < 3; ++c) {
            mu[c] += I[c][i];
            cov[c] += I[c][i] * p[i];
            for (int d = 0; d < 3; ++d) corr[c][d] += I[c][i] * I[d][i];
          }
          mp += p[i];
        }
      }
      for (int c = 0; c < 3; ++c) mu[c] /= n;
      mp /= n;
      double sigma[3][3], rhs[3], coef[3];
      for (int c = 0; c < 3; ++c) {
        rhs[c] = cov[c] / n - mu[c] * mp;
        for (int d = 0; d < 3; ++d) sigma[c][d] = corr[c][d] / n - mu[c] * mu[d] + (c == d ? eps : 0);
      }
      solve3(sigma, rhs, coef);
      const size_t i = size_t(y) * w + x;
      for (int c = 0; c < 3; ++c) a[c][i] = coef[c];
      b[i] = mp - (coef[0] * mu[0] + coef[1] * mu[1] + coef[2] * mu[2]);
    }
  }
  std::vector<double> q(p.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      double v = naive_window_mean(b, w, h, x, y, r);
      for (int c = 0; c < 3; ++c) v += naive_window_mean(a[c], w, h, x, y, r) * I[c][i];
      q[i] = std::clamp(v, 0.0, 1.0);
    }
  }
  return q;
}

// cv2.blur written out directly: each output is the mean of a k x k box
// anchored at k / 2, with reflect-101 indexing past the edges.
float naive_blur(const std::vector<float>& in, int w, int h, int x, int y, int k) {
  auto reflect = [](int p, int len) {
    if (len == 1) return 0;
    while (p < 0 || p >= len) p = p < 0 ? -p : 2 * (len - 1) - p;
    return p;
  };
  double sum = 0;
  for (int dy = 0; dy < k; ++dy) {
    for (int dx = 0; dx < k; ++dx) {
      sum += in[size_t(reflect(y - k / 2 + dy, h)) * w + reflect(x - k / 2 + dx, w)];
    }
  }
  return float(sum / (double(k) * k));
}

Params params_from(const std::string& file) {
  const auto bytes = golden::read_bytes(file);
  return parse_params(std::string(bytes.begin(), bytes.end()), default_params());
}

}  // namespace

TEST(BoxMean, MatchesNaive) {
  const int w = 37, h = 29;
  const auto a = random_plane(w, h, 1);
  std::vector<double> out(a.size());
  for (int r : {1, 3, 8, 40}) {
    box_mean(a.data(), out.data(), w, h, r, 3);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        ASSERT_NEAR(out[size_t(y) * w + x], naive_window_mean(a, w, h, x, y, r), 1e-12) << "r=" << r;
      }
    }
  }
}

// Spec check: within 1e-5 of an O(N r^2) version on a 64x64 random image.
TEST(GuidedFilter, MatchesNaive) {
  const int w = 64, h = 64;
  const Image src = random_image(w, h, 3, 8, 7);
  std::vector<float> a0(size_t(kModelSize) * kModelSize);
  std::mt19937 rng(3);
  for (auto& v : a0) v = float(rng() % 1000) / 1000.0f;

  std::vector<double> I[3], p(size_t(w) * h);
  for (int c = 0; c < 3; ++c) {
    I[c].resize(p.size());
    for (size_t i = 0; i < p.size(); ++i) I[c][i] = double(float(src.pixels[i * 3 + c]) / 255.0f);
  }
  std::vector<float> p_float(p.size()), scratch(kModelSize);
  AlphaUpsampler(a0.data(), kModelSize, kModelSize, w, h).rows(0, h, p_float.data(), scratch.data());
  for (size_t i = 0; i < p.size(); ++i) p[i] = p_float[i];

  for (auto [r, eps] : {std::pair{2, 1e-4}, {4, 1e-2}, {8, 1e-6}}) {
    std::vector<float> fast(p.size());
    fast_guided_filter(src, a0.data(), r, eps, 1, 4, fast.data());
    const auto slow = naive_guided_filter(I, p, w, h, r, eps);
    double worst = 0;
    for (size_t i = 0; i < p.size(); ++i) worst = std::max(worst, std::fabs(double(fast[i]) - slow[i]));
    EXPECT_LT(worst, 1e-5) << "r=" << r << " eps=" << eps;
  }
}

TEST(GuidedFilter, FlatAndGrayGuidesStayFinite) {
  std::vector<float> a0(size_t(kModelSize) * kModelSize);
  std::mt19937 rng(4);
  for (auto& v : a0) v = float(rng() % 1000) / 1000.0f;
  Image flat = random_image(80, 96, 3, 8, 1);
  for (size_t i = 0; i < flat.pixels.size(); ++i) flat.pixels[i] = uint8_t(80 + 60 * (i % 3));
  const Image gray = random_image(80, 96, 1, 16, 2);  // rank-1 covariance
  const Image* guides[] = {&flat, &gray};
  for (const Image* img : guides) {
    for (double eps : {1e-6, 1e-5, 1e-4, 1e-3, 1e-2}) {
      for (int s : {1, 2}) {
        std::vector<float> q(size_t(img->width) * img->height);
        fast_guided_filter(*img, a0.data(), 4, eps, s, 2, q.data());
        for (float v : q) ASSERT_TRUE(std::isfinite(v) && v >= 0 && v <= 1);
      }
    }
  }
}

// A vertical edge in the model's alpha, 0 on the left and 1 on the right.
std::vector<float> edge_a0() {
  std::vector<float> a0(size_t(kModelSize) * kModelSize);
  for (size_t i = 0; i < a0.size(); ++i) a0[i] = std::clamp((float(i % kModelSize) - 510.0f) / 4.0f, 0.0f, 1.0f);
  return a0;
}

std::vector<float> upsampled(const std::vector<float>& a0, int w, int h) {
  std::vector<float> out(size_t(w) * h), scratch(kModelSize);
  AlphaUpsampler(a0.data(), kModelSize, kModelSize, w, h).rows(0, h, out.data(), scratch.data());
  return out;
}

double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double worst = 0;
  for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(double(a[i]) - b[i]));
  return worst;
}

// A flat guide can't explain the edge, so the filter alone blurs it and the
// fallback brings back the plain upsampled alpha.
TEST(GuidedFilter, FallbackKeepsEdgesTheGuideCantSee) {
  const int w = 256, h = 256;
  Image flat = random_image(w, h, 3, 8, 1);
  std::fill(flat.pixels.begin(), flat.pixels.end(), uint8_t(128));
  const auto a0 = edge_a0();
  const auto plain = upsampled(a0, w, h);
  for (int r : {2, 8}) {
    std::vector<float> off(plain.size()), on(plain.size());
    fast_guided_filter(flat, a0.data(), r, 1e-5, 1, 4, off.data());
    fast_guided_filter(flat, a0.data(), r, 1e-5, 1, 4, on.data(), Fallback{true, 0.3, 0.8});
    EXPECT_GT(max_diff(off, plain), 0.3) << "r=" << r;
    EXPECT_LT(max_diff(on, plain), 0.1) << "r=" << r;
  }
}

// The guide is the alpha itself, so every window's fit explains it and the
// fallback changes nothing.
TEST(GuidedFilter, FallbackLeavesExplainedAlphaAlone) {
  const int w = 256, h = 256;
  const auto a0 = edge_a0();
  const auto plain = upsampled(a0, w, h);
  Image guide = random_image(w, h, 3, 16, 1);
  for (int y = 0; y < h; ++y) {
    uint16_t* row = guide.row<uint16_t>(y);
    for (int x = 0; x < w; ++x) {
      const auto v = uint16_t(std::lround((plain[size_t(y) * w + x] * 0.8 + 0.1) * 65535));
      for (int c = 0; c < 3; ++c) row[x * 3 + c] = v;
    }
  }
  std::vector<float> off(plain.size()), on(plain.size());
  fast_guided_filter(guide, a0.data(), 4, 1e-5, 1, 4, off.data());
  fast_guided_filter(guide, a0.data(), 4, 1e-5, 1, 4, on.data(), Fallback{true, 0.3, 0.8});
  EXPECT_EQ(on, off);
}

// A wide soft ramp in the model's alpha, as it leaves around hair: 0 left of
// x = 412, 1 right of x = 612.
std::vector<float> soft_a0() {
  std::vector<float> a0(size_t(kModelSize) * kModelSize);
  for (size_t i = 0; i < a0.size(); ++i) a0[i] = std::clamp((float(i % kModelSize) - 412.0f) / 200.0f, 0.0f, 1.0f);
  return a0;
}

TEST(SoftPass, BandWeightHugsTheUncertainBand) {
  const auto band = band_weight(edge_a0().data(), 3, 4);
  const auto at = [&](int x) { return band[size_t(500) * kModelSize + x]; };
  // The band is x = 511..513 (0.25, 0.5, 0.75).
  EXPECT_EQ(at(512), 1.0f);  // in it
  EXPECT_EQ(at(508), 1.0f);  // within 3 pixels of it
  EXPECT_GT(at(506), 0.0f);  // easing off over the next 3
  EXPECT_LT(at(506), 1.0f);
  EXPECT_EQ(at(504), 0.0f);  // clear of it
  EXPECT_EQ(at(530), 0.0f);
}

TEST(SoftPass, SoftnessWeightTellsCrispFromSoft) {
  const auto crisp = softness_weight(edge_a0().data(), 6, 0.3, 0.5, 4);
  EXPECT_TRUE(std::all_of(crisp.begin(), crisp.end(), [](float v) { return v == 0; }));
  const auto soft = softness_weight(soft_a0().data(), 6, 0.3, 0.5, 4);
  EXPECT_EQ(soft[size_t(500) * kModelSize + 512], 1.0f);
  EXPECT_EQ(soft[size_t(500) * kModelSize + 100], 0.0f);
}

// A flat guide has no contrast, so the contrast gate gives the plain alpha.
TEST(SoftPass, ContrastGateFallsBackOnAFlatGuide) {
  const int w = 256, h = 256;
  Image flat = random_image(w, h, 3, 8, 1);
  std::fill(flat.pixels.begin(), flat.pixels.end(), uint8_t(128));
  const auto a0 = soft_a0();
  std::vector<float> out(size_t(w) * h);
  Fallback gate;
  gate.contrast = true;
  fast_guided_filter(flat, a0.data(), 8, 1e-4, 1, 4, out.data(), gate);
  EXPECT_EQ(out, upsampled(a0, w, h));
}

// A crisp edge has no soft area, so the soft pass changes nothing.
TEST(SoftPass, LeavesCrispEdgesAlone) {
  const Image src = random_image(300, 200, 3, 8, 5);
  const auto a0 = edge_a0();
  Params off = default_params();
  off.soft_pass = false;
  EXPECT_EQ(refined_alpha(src, a0.data(), default_params(), false, 4), refined_alpha(src, a0.data(), off, false, 4));
}

// Deep inside a soft area the output is the soft pass alone.
TEST(SoftPass, TakesOverWhereTheModelIsSoft) {
  const int w = 300, h = 200;
  const Image src = random_image(w, h, 3, 8, 5);
  const auto a0 = soft_a0();
  const Params& p = default_params();
  const auto alpha = refined_alpha(src, a0.data(), p, false, 4);

  Params soft_params = p;
  soft_params.radius_1024 = p.soft_radius_1024;
  const int long_side = std::max(w, h), s = subsample_factor(p, long_side);
  const auto band = band_weight(a0.data(), p.band_radius, 4);
  Fallback gate;
  gate.contrast = true;
  gate.contrast_low = p.contrast_low;
  gate.contrast_high = p.contrast_high;
  gate.band = band.data();
  std::vector<float> soft(size_t(w) * h);
  fast_guided_filter(src, a0.data(), radius_at_scale(soft_params, long_side, s), p.soft_eps, s, 4, soft.data(),
                     gate);
  const auto softness =
      upsampled(softness_weight(a0.data(), p.softness_radius, p.softness_low, p.softness_high, 4), w, h);
  int checked = 0;
  for (size_t i = 0; i < alpha.size(); ++i) {
    if (softness[i] != 1.0f) continue;
    ASSERT_EQ(alpha[i], std::clamp(soft[i], 0.0f, 1.0f)) << i;
    ++checked;
  }
  EXPECT_GT(checked, w * h / 10);
}

TEST(BoxBlur, MatchesCv2Semantics) {
  for (auto [w, h] : {std::pair{23, 17}, {5, 4}, {1, 9}}) {
    std::vector<float> in(size_t(w) * h);
    std::mt19937 rng(w * h);
    for (auto& v : in) v = float(rng() % 997) / 997.0f;
    for (int k : {1, 2, 3, 6, 90}) {
      std::vector<float> out(in.size());
      box_blur(in.data(), w, h, 1, k, out.data(), 3);
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          ASSERT_NEAR(out[size_t(y) * w + x], naive_blur(in, w, h, x, y, k), 1e-6) << w << "x" << h << " k=" << k;
        }
      }
    }
  }
}

// Spec (Phase 3 exit): alpha within 1/255 mean of the Python refine. The
// composed output is held to the same bound, in output levels.
TEST(Refine, MatchesPythonReference) {
  const auto cases = golden::lines(golden::path("refine/cases.txt"));
  ASSERT_FALSE(cases.empty());
  for (const auto& line : cases) {
    std::istringstream in(line);
    std::string name, file, pset, mode;
    int bits = 0;
    in >> name >> file >> pset >> bits >> mode;
    SCOPED_TRACE(line);
    ASSERT_TRUE(mode == "full" || mode == "colors");
    const Refine refine = mode == "full" ? Refine::Full : Refine::Colors;
    const Image src = decode_file(golden::path("refine/" + file), DecodeOptions());
    const auto a0 = golden::read_f32(golden::path("refine/" + name + ".a0.f32"));
    const Params params = params_from(golden::path("refine/" + pset + ".json"));
    const std::string tag =
        name + "_" + pset + (bits ? "_d" + std::to_string(bits) : "") + (mode == "full" ? "" : "_" + mode);

    const auto alpha = refined_alpha(src, a0.data(), params, refine != Refine::Full, 4);
    const auto want_alpha = golden::read_f32(golden::path("refine/" + tag + ".alpha.f32"));
    ASSERT_EQ(alpha.size(), want_alpha.size());
    double sum = 0, worst = 0;
    for (size_t i = 0; i < alpha.size(); ++i) {
      const double d = std::fabs(double(alpha[i]) - want_alpha[i]);
      sum += d;
      worst = std::max(worst, d);
    }
    EXPECT_LE(sum / double(alpha.size()), 1 / 255.0);

    RenderOptions options;
    options.bits = bits ? bits : src.bits;
    options.refine = refine;
    options.threads = 4;
    const Image want = decode_file(golden::path("refine/" + tag + ".png"), DecodeOptions());
    std::vector<uint8_t> got;
    render(src, a0.data(), params, options, [&](const uint8_t* row) {
      got.insert(got.end(), row, row + want.row_bytes());
    });
    ASSERT_EQ(got.size(), want.pixels.size());
    Image got_img = want;
    got_img.pixels = got;
    const double M = want.maxval();
    double color_sum = 0, alpha_sum = 0;
    int color_worst = 0, alpha_worst = 0;
    const size_t n = size_t(want.width) * want.height;
    for (size_t p = 0; p < n; ++p) {
      for (int c = 0; c < want.samples(); ++c) {
        const int d = std::abs(golden::sample(got_img, p * want.samples() + c) - golden::sample(want, p * want.samples() + c));
        if (c == want.channels) alpha_sum += d, alpha_worst = std::max(alpha_worst, d);
        else color_sum += d, color_worst = std::max(color_worst, d);
      }
    }
    EXPECT_LE(alpha_sum / n / M, 1 / 255.0);
    EXPECT_LE(color_sum / (n * want.channels) / M, 1 / 255.0);
    std::printf("  %-28s alpha mean %.2e max %.2e | output alpha max %d, color mean %.4f max %d (of %d)\n",
                tag.c_str(), sum / double(alpha.size()), worst, alpha_worst, color_sum / (n * want.channels),
                color_worst, int(M));
  }
}

TEST(Refine, OpaqueStaysOpaqueWithTheSourceColors) {
  const std::vector<float> ones(size_t(kModelSize) * kModelSize, 1.0f);
  for (int bits : {8, 16}) {
    for (int channels : {1, 3}) {
      const Image src = random_image(300, 280, channels, bits, uint32_t(bits + channels));
      RenderOptions options;
      options.bits = bits;
      std::vector<uint8_t> got;
      render(src, ones.data(), default_params(), options, [&](const uint8_t* row) {
        got.insert(got.end(), row, row + size_t(src.width) * (channels + 1) * (bits / 8));
      });
      Image out = src;
      out.has_alpha = true;
      out.pixels = got;
      EXPECT_EQ(golden::channels(out, 0, channels).pixels, src.pixels) << bits << " bits, " << channels << " ch";
      for (size_t p = 0; p < size_t(src.width) * src.height; ++p) {
        ASSERT_EQ(golden::sample(out, p * (channels + 1) + channels), src.maxval());
      }
    }
  }
}

// The box sums restart at fixed column blocks and the strips don't depend on
// the thread count, so neither do the output bytes. The image is wide enough
// for several blocks and has an edge band for the foreground step.
TEST(Refine, OutputDoesNotDependOnThreadCount) {
  std::vector<float> a0(size_t(kModelSize) * kModelSize);
  for (int y = 0; y < kModelSize; ++y) {
    for (int x = 0; x < kModelSize; ++x) {
      const float d = std::hypot(x - 512.0f, y - 480.0f);
      a0[size_t(y) * kModelSize + x] = std::clamp((300.0f - d) / 40.0f + 0.5f, 0.0f, 1.0f);
    }
  }
  const Image src = random_image(700, 530, 3, 8, 11);
  std::vector<uint8_t> first;
  for (int threads : {1, 3, 12}) {
    RenderOptions options;
    options.threads = threads;
    std::vector<uint8_t> got;
    render(src, a0.data(), default_params(), options, [&](const uint8_t* row) {
      got.insert(got.end(), row, row + size_t(src.width) * 4);
    });
    if (first.empty()) first = got;
    EXPECT_EQ(got, first) << threads << " threads";
  }
}
