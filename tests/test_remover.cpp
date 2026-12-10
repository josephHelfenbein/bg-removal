// The in-memory API (bgremove/remover.hpp) against the CLI's streaming path:
// the same matte and settings must give the same file bytes. No model is
// needed; the mattes are the golden refine cases' stand-in alphas.
#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <set>
#include <sstream>

#include "bgremove/error.hpp"
#include "bgremove/remover.hpp"
#include "golden.hpp"
#include "io/decode.hpp"
#include "steps.hpp"

using namespace bgremove;
namespace fs = std::filesystem;

namespace {

const char* name_of(Refine r) { return r == Refine::Full ? "full" : r == Refine::Colors ? "colors" : "none"; }
const char* name_of(OutputFormat f) {
  return f == OutputFormat::Png ? "png" : f == OutputFormat::Tiff ? "tiff" : "webp";
}

// The large golden refine images (8-bit, 16-bit, gray and RGBA sources),
// with their stand-in alphas.
std::vector<std::pair<std::string, Matte>> golden_mattes() {
  std::vector<std::pair<std::string, Matte>> out;
  std::set<std::string> seen;
  for (const auto& line : golden::lines(golden::path("refine/cases.txt"))) {
    std::istringstream in(line);
    std::string name, file;
    in >> name >> file;
    if (name.rfind("big_", 0) != 0 || !seen.insert(name).second) continue;
    Matte matte;
    matte.source = decode_file(golden::path("refine/" + file), DecodeOptions());
    matte.alpha = golden::read_f32(golden::path("refine/" + name + ".a0.f32"));
    out.emplace_back(name, std::move(matte));
  }
  return out;
}

class RemoverApi : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() / ("bgremove_remover_" + std::to_string(::getpid()));
    fs::create_directories(dir_);
  }
  void TearDown() override { fs::remove_all(dir_); }

  // What the CLI writes: the rows streamed straight into the file.
  std::vector<uint8_t> streamed(const Matte& matte, const CutoutOptions& o, OutputFormat format) const {
    const std::string path = (dir_ / "streamed").string();
    const Params& params = default_params();
    const Image layout = cutout_layout(matte.source, o.mask_only, o.bits);
    const auto writer = open_writer(output_spec(layout, path, format, params.png_level, o.threads), print_warning);
    RenderOptions render_options;
    render_options.bits = layout.bits;
    render_options.mask_only = o.mask_only;
    render_options.refine = o.refine;
    render_options.threads = o.threads;
    stream_cutout(matte.source, matte.alpha.data(), params, render_options, *writer);
    return golden::read_bytes(path);
  }

  // The cutout made in memory, then saved.
  std::vector<uint8_t> in_memory(const Matte& matte, const CutoutOptions& o, OutputFormat format) const {
    const std::string path = (dir_ / "in_memory").string();
    const Params& params = default_params();
    save_cutout(cutout(matte, params, o), path, format, params.png_level, o.threads);
    return golden::read_bytes(path);
  }

  fs::path dir_;
};

}  // namespace

TEST_F(RemoverApi, SavedCutoutMatchesTheStreamedFile) {
  const auto mattes = golden_mattes();
  ASSERT_FALSE(mattes.empty());
  // Every format, depth and mask setting with full refinement; the other
  // refine modes only change the pixels, so one format covers them.
  for (const auto& [name, matte] : mattes) {
    for (const Refine refine : {Refine::Full, Refine::Colors, Refine::None}) {
      for (const OutputFormat format : {OutputFormat::Png, OutputFormat::Tiff, OutputFormat::Webp}) {
        for (const int bits : {8, 16}) {
          if (format == OutputFormat::Webp && bits == 16) continue;
          if (refine != Refine::Full && (format != OutputFormat::Png || bits != 8)) continue;
          for (const bool mask_only : {false, true}) {
            CutoutOptions o;
            o.refine = refine;
            o.mask_only = mask_only;
            o.bits = bits;
            o.threads = 3;
            SCOPED_TRACE(name + " " + name_of(refine) + " " + name_of(format) + " " + std::to_string(bits) + "-bit" +
                         (mask_only ? " mask" : ""));
            const auto want = streamed(matte, o, format);
            ASSERT_FALSE(want.empty());
            ASSERT_EQ(in_memory(matte, o, format), want);
          }
        }
      }
    }
  }
}

TEST_F(RemoverApi, CutoutIsLaidOutLikeTheOutput) {
  for (const auto& [name, matte] : golden_mattes()) {
    SCOPED_TRACE(name);
    const Image full = cutout(matte, default_params());
    EXPECT_EQ(full.width, matte.source.width);
    EXPECT_EQ(full.height, matte.source.height);
    EXPECT_EQ(full.channels, matte.source.channels);
    EXPECT_TRUE(full.has_alpha);
    EXPECT_EQ(full.bits, matte.source.bits);  // 0 means the source's depth
    EXPECT_EQ(full.icc, matte.source.icc);
    EXPECT_EQ(full.exif, matte.source.exif);
    EXPECT_EQ(full.pixels.size(), full.row_bytes() * size_t(full.height));

    CutoutOptions mask;
    mask.mask_only = true;
    mask.bits = 8;
    const Image alpha = cutout(matte, default_params(), mask);
    EXPECT_EQ(alpha.channels, 1);
    EXPECT_FALSE(alpha.has_alpha);
    EXPECT_EQ(alpha.bits, 8);
  }
}

TEST_F(RemoverApi, RefusesBadOptionsAndFormats) {
  const auto mattes = golden_mattes();
  ASSERT_FALSE(mattes.empty());
  const Matte& matte = mattes.front().second;
  CutoutOptions twelve;
  twelve.bits = 12;
  EXPECT_THROW(cutout(matte, default_params(), twelve), Error);
  Matte small = matte;
  small.alpha.resize(16);
  EXPECT_THROW(cutout(small, default_params()), Error);

  CutoutOptions deep;
  deep.bits = 16;
  const Image cut16 = cutout(matte, default_params(), deep);
  try {
    save_cutout(cut16, (dir_ / "x.webp").string(), OutputFormat::Webp);
    FAIL() << "WebP took a 16-bit cutout";
  } catch (const Error& e) {
    EXPECT_EQ(e.kind(), ErrorKind::Output);
  }
  EXPECT_THROW(save_cutout(cut16, (dir_ / "no" / "such" / "dir.png").string(), OutputFormat::Png), Error);
}

TEST_F(RemoverApi, CancelStopsACutout) {
  const auto mattes = golden_mattes();
  ASSERT_FALSE(mattes.empty());
  const std::atomic<bool> cancel{true};
  EXPECT_THROW(cutout(mattes.front().second, default_params(), {}, &cancel), Cancelled);
}
