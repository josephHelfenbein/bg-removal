// Needs the exported ONNX model. Checks the C++ inference path against the
// Python reference A0 and runs the CLI end to end.
#include <gtest/gtest.h>
#include <sys/wait.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>

#include "golden.hpp"
#include "infer/postprocess.hpp"
#include "infer/preprocess.hpp"
#include "infer/session.hpp"
#include "io/decode.hpp"
#include "io/metadata.hpp"

using namespace bgremove;
namespace fs = std::filesystem;

namespace {

const char* const kImages[] = {"01_jpeg_exif6.jpg", "02_png16_p3.png", "03_png_rgba.png", "04_gray.png",
                               "05_tiff16.tif"};

std::string stem(const std::string& name) { return name.substr(0, name.rfind('.')); }

int run_cli(const std::string& args) {
  const int status = std::system(("'" + std::string(BGREMOVE_EXE) + "' " + args + " 2>/dev/null").c_str());
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace

// Spec: C++ A0 within 1/255 mean and 4/255 max of the Python reference.
TEST(Model, AlphaMatchesPythonReference) {
  Session session(BGREMOVE_TEST_MODEL, 0);
  for (const char* name : kImages) {
    SCOPED_TRACE(name);
    const Image src = decode_file(golden::path(std::string("synthetic/") + name), DecodeOptions());
    std::vector<float> input = model_tensor(model_image(src, 0, nullptr));
    std::vector<float> a0 = session.run(input);
    sigmoid_in_place(a0);
    const auto want = golden::read_f32(golden::path("a0/" + stem(name) + ".f32"));
    ASSERT_EQ(a0.size(), want.size());
    double sum = 0, worst = 0;
    for (size_t i = 0; i < a0.size(); ++i) {
      const double d = std::fabs(double(a0[i]) - want[i]);
      sum += d;
      worst = std::max(worst, d);
    }
    const double mean = sum / double(a0.size());
    std::printf("  %s: mean |dA| %.3e (limit %.3e), max %.3e (limit %.3e)\n", name, mean, 1 / 255.0, worst,
                4 / 255.0);
    EXPECT_LE(mean, 1 / 255.0);
    EXPECT_LE(worst, 4 / 255.0);
  }
}

TEST(Model, CliOutputMatchesPythonNoRefine) {
  const fs::path dir = fs::temp_directory_path() / ("bgremove_model_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  for (const char* name : kImages) {
    SCOPED_TRACE(name);
    const std::string in = golden::path(std::string("synthetic/") + name);
    const std::string out = (dir / (stem(name) + ".png")).string();
    ASSERT_EQ(run_cli("'" + in + "' -o '" + out + "' --no-refine --model '" + BGREMOVE_TEST_MODEL + "'"), 0);
    const Image src = decode_file(in, DecodeOptions());
    const Image got = decode_file(out, DecodeOptions());
    ASSERT_EQ(got.width, src.width);
    ASSERT_EQ(got.height, src.height);
    EXPECT_EQ(got.bits, src.bits);
    EXPECT_EQ(got.channels, src.channels);
    ASSERT_TRUE(got.has_alpha);
    EXPECT_EQ(got.icc, src.icc);
    if (!src.exif.empty()) EXPECT_EQ(exif_orientation(got.exif), 1);

    // Alpha against refine_ref --no-refine on the Python A0. The tolerance is
    // the A0 one plus a quantization step.
    const Image want = golden::read_pnm(golden::path("nobg/" + stem(name) + ".alpha.pgm"));
    const Image alpha = golden::channels(got, got.channels, 1);
    const double M = src.maxval();
    double sum = 0;
    int worst = 0;
    size_t n = size_t(src.width) * src.height;
    for (size_t i = 0; i < n; ++i) {
      const int d = std::abs(golden::sample(alpha, i) - golden::sample(want, i));
      sum += d;
      worst = std::max(worst, d);
    }
    std::printf("  %s: alpha mean diff %.4f, max %d (of %d)\n", name, sum / double(n), worst, int(M));
    EXPECT_LE(sum / double(n) / M, 1 / 255.0);
    EXPECT_LE(worst, 4 / 255.0 * M + 1);

    // Opaque pixels are the source, transparent ones are zero.
    for (size_t p = 0; p < n; ++p) {
      const int a = golden::sample(alpha, p);
      for (int c = 0; c < src.channels; ++c) {
        const int v = golden::sample(got, p * got.samples() + c);
        const int s = golden::sample(src, p * src.samples() + c);
        if (a == 0) ASSERT_EQ(v, 0);
        else ASSERT_EQ(v, s);
      }
    }
  }
  fs::remove_all(dir);
}

// The refined CLI output against refine_ref on the Python A0, held to the
// Phase 3 bound: alpha within 1/255 mean. Colors get the same bound.
TEST(Model, CliRefinedOutputMatchesPython) {
  const fs::path dir = fs::temp_directory_path() / ("bgremove_refined_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  for (const char* name : kImages) {
    SCOPED_TRACE(name);
    const std::string in = golden::path(std::string("synthetic/") + name);
    const std::string out = (dir / (stem(name) + ".png")).string();
    ASSERT_EQ(run_cli("'" + in + "' -o '" + out + "' --model '" + BGREMOVE_TEST_MODEL + "'"), 0);
    const Image got = decode_file(out, DecodeOptions());
    const Image want = decode_file(golden::path("refined/" + stem(name) + ".png"), DecodeOptions());
    ASSERT_EQ(got.pixels.size(), want.pixels.size());
    const size_t n = size_t(want.width) * want.height;
    const double M = want.maxval();
    double alpha_sum = 0, color_sum = 0;
    int alpha_worst = 0;
    for (size_t p = 0; p < n; ++p) {
      for (int c = 0; c <= want.channels; ++c) {
        const size_t i = p * want.samples() + c;
        const int d = std::abs(golden::sample(got, i) - golden::sample(want, i));
        if (c == want.channels) alpha_sum += d, alpha_worst = std::max(alpha_worst, d);
        else color_sum += d;
      }
    }
    std::printf("  %s: alpha mean diff %.4f, max %d; color mean diff %.4f (of %d)\n", name, alpha_sum / n,
                alpha_worst, color_sum / (n * want.channels), int(M));
    EXPECT_LE(alpha_sum / n / M, 1 / 255.0);
    EXPECT_LE(color_sum / (n * want.channels) / M, 1 / 255.0);
  }
  fs::remove_all(dir);
}

TEST(Model, SameInputGivesTheSameBytes) {
  const fs::path dir = fs::temp_directory_path() / ("bgremove_det_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string in = golden::path("synthetic/03_png_rgba.png");
  const std::string model = std::string(" --model '") + BGREMOVE_TEST_MODEL + "'";
  ASSERT_EQ(run_cli("'" + in + "' -o '" + (dir / "a.png").string() + "'" + model), 0);
  ASSERT_EQ(run_cli("'" + in + "' -o '" + (dir / "b.png").string() + "'" + model), 0);
  EXPECT_EQ(golden::read_bytes((dir / "a.png").string()), golden::read_bytes((dir / "b.png").string()));
  fs::remove_all(dir);
}
