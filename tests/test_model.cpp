// Needs the exported ONNX model. Checks the C++ inference path against the
// Python reference A0 and runs the CLI end to end.
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>

#include "bgremove/error.hpp"
#include "bgremove/params.hpp"
#include "bgremove/remover.hpp"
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

int run_cli(const std::string& args, const std::string& redirect = "2>/dev/null") {
  const int status = std::system(("'" + std::string(BGREMOVE_EXE) + "' " + args + " " + redirect).c_str());
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

std::string read_text(const fs::path& file) {
  std::ifstream f(file);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Every provider this build has. The A0 and determinism tests run on each.
std::vector<Device> devices() {
  std::vector<Device> out{Device::Cpu};
#if defined(BGREMOVE_HAVE_CUDA)
  out.push_back(Device::Cuda);
#endif
#if defined(BGREMOVE_HAVE_TENSORRT)
  out.push_back(Device::TensorRT);
#endif
  return out;
}

class ModelOn : public ::testing::TestWithParam<Device> {};

}  // namespace

// Spec: C++ A0 within 1/255 mean and 4/255 max of the Python reference, in
// FP32 on every provider.
TEST_P(ModelOn, AlphaMatchesPythonReference) {
  SessionConfig config;
  config.device = GetParam();
  Session session(BGREMOVE_TEST_MODEL, config);
  ASSERT_EQ(session.device(), GetParam());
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
    std::printf("  %s %s: mean |dA| %.3e (limit %.3e), max %.3e (limit %.3e)\n", device_name(GetParam()), name, mean,
                1 / 255.0, worst, 4 / 255.0);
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
    if (!src.exif.empty()) {
      EXPECT_EQ(exif_orientation(got.exif), 1);
    }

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

// Spec: the same input, settings and provider give byte-identical output. On
// TensorRT the first run may build the engine and the second loads it.
TEST_P(ModelOn, SameInputGivesTheSameBytes) {
  const fs::path dir = fs::temp_directory_path() / ("bgremove_det_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string in = golden::path("synthetic/03_png_rgba.png");
  const std::string args = std::string(" --model '") + BGREMOVE_TEST_MODEL + "' --device " + device_name(GetParam());
  ASSERT_EQ(run_cli("'" + in + "' -o '" + (dir / "a.png").string() + "'" + args), 0);
  ASSERT_EQ(run_cli("'" + in + "' -o '" + (dir / "b.png").string() + "'" + args), 0);
  EXPECT_EQ(golden::read_bytes((dir / "a.png").string()), golden::read_bytes((dir / "b.png").string()));
  fs::remove_all(dir);
}

INSTANTIATE_TEST_SUITE_P(Devices, ModelOn, ::testing::ValuesIn(devices()),
                         [](const ::testing::TestParamInfo<Device>& info) { return device_name(info.param); });

// --device auto takes the first provider that loads, best first, and says so.
TEST(Model, AutoPicksTheBestDeviceAndSaysSo) {
  const fs::path dir = fs::temp_directory_path() / ("bgremove_auto_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string in = golden::path("synthetic/04_gray.png");
  const std::string log = (dir / "stderr.txt").string();
  ASSERT_EQ(run_cli("'" + in + "' -o '" + (dir / "a.png").string() + "' --model '" + BGREMOVE_TEST_MODEL + "'",
                    "2>'" + log + "'"),
            0);
  const std::string text = read_text(log);
  EXPECT_NE(text.find(std::string("device ") + device_name(devices().back()) + " (auto)"), std::string::npos) << text;
  fs::remove_all(dir);
}

// The in-memory API writes the bytes the CLI writes for the same image.
TEST(RemoverModel, MatchesTheCli) {
  const fs::path dir = fs::temp_directory_path() / ("bgremove_remover_cli_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  RemoverConfig config;
  config.model = BGREMOVE_TEST_MODEL;
  Remover remover(config);
  const Params& params = default_params();
  for (const char* name : {"01_jpeg_exif6.jpg", "02_png16_p3.png"}) {
    SCOPED_TRACE(name);
    const std::string in = golden::path(std::string("synthetic/") + name);
    const fs::path cli = dir / "cli.png", api = dir / "api.png";
    ASSERT_EQ(run_cli("'" + in + "' -o '" + cli.string() + "' --overwrite --device cpu --model '" +
                      BGREMOVE_TEST_MODEL + "'"),
              0);
    save_cutout(cutout(remover.analyze(in), params), api.string(), OutputFormat::Png, params.png_level);
    EXPECT_EQ(golden::read_bytes(api.string()), golden::read_bytes(cli.string()));
  }
  fs::remove_all(dir);
}

// Cancelling stops inference early, and the session works normally after it.
TEST(RemoverModel, CancelStopsInferenceAndTheSessionCarriesOn) {
  RemoverConfig config;
  config.model = BGREMOVE_TEST_MODEL;
  Remover remover(config);
  const std::string in = golden::path("synthetic/04_gray.png");
  auto clock = std::chrono::steady_clock::now();
  const Matte first = remover.analyze(in);
  const double full_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - clock).count();

  std::atomic<bool> cancel{false};
  std::thread trigger([&] {
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(full_ms / 4));
    cancel.store(true);
  });
  const auto start = std::chrono::steady_clock::now();
  EXPECT_THROW(remover.analyze(in, {}, &cancel), Cancelled);
  const double cancelled_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  trigger.join();
  EXPECT_LT(cancelled_ms, full_ms * 0.75) << "full run " << full_ms << " ms";

  EXPECT_EQ(remover.analyze(in).alpha, first.alpha);
}
