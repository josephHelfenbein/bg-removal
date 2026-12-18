// The app's API (bgremove/remover.hpp). Saving a cutout must give the same
// file as the command-line tool, and an EditableCutout must end up the same
// as a fresh cutout() with the same edits, however many strokes, undos and
// cancels it went through. Uses made-up model outputs, so it doesn't need the
// model.
#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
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

  // What the command-line tool writes: rows streamed straight to the file.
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

namespace {

Stroke stroke(Brush brush, std::vector<Point> points, double radius, double hardness = 0.5) {
  Stroke s;
  s.brush = brush;
  s.points = std::move(points);
  s.radius = radius;
  s.hardness = hardness;
  return s;
}

// The alpha sample of pixel (x, y) of a cutout with alpha.
uint32_t alpha_at(const Image& cut, int x, int y) {
  const size_t i = size_t(x) * cut.samples() + cut.samples() - 1;
  return cut.bits == 16 ? cut.row<uint16_t>(y)[i] : cut.row<uint8_t>(y)[i];
}

// Whether rows [y0, y1) of two cutouts of the same layout are the same.
bool same_rows(const Image& a, const Image& b, int y0, int y1) {
  return std::equal(a.pixels.begin() + a.row_bytes() * y0, a.pixels.begin() + a.row_bytes() * y1,
                    b.pixels.begin() + b.row_bytes() * y0);
}

}  // namespace

TEST_F(RemoverApi, EmptyEditsChangeNothing) {
  for (const auto& [name, matte] : golden_mattes()) {
    SCOPED_TRACE(name);
    const Image plain = cutout(matte, default_params());
    const Edits none(matte.source.width, matte.source.height);
    CutoutOptions o;
    o.edits = &none;
    EXPECT_EQ(cutout(matte, default_params(), o).pixels, plain.pixels);
    EXPECT_EQ(EditableCutout(matte, default_params()).image().pixels, plain.pixels);
  }
}

// Each update renders again only the strips the change reaches, and leaves
// image() as cutout() makes it with those edits, through strokes, an undo
// (going back to earlier edits) and a no-op.
TEST_F(RemoverApi, AnEditableCutoutMatchesACutoutWithTheSameEdits) {
  const auto mattes = golden_mattes();
  ASSERT_FALSE(mattes.empty());
  for (const auto& entry : mattes) {
    const std::string& name = entry.first;  // not a structured binding: the lambda captures it
    const Matte& matte = entry.second;
    const int w = matte.source.width, h = matte.source.height;
    CutoutOptions o;
    o.threads = 3;
    EditableCutout editable(matte, default_params(), o);
    const auto check = [&](const Edits& edits, const std::string& what) {
      SCOPED_TRACE(name + ", " + what);
      const Image before = editable.image();
      const Rows rows = editable.update(edits);
      CutoutOptions with = o;
      with.edits = &edits;
      const Image want = cutout(matte, default_params(), with);
      EXPECT_EQ(editable.image().pixels, want.pixels);
      EXPECT_TRUE(same_rows(before, want, 0, rows.first));
      EXPECT_TRUE(same_rows(before, want, rows.last, h));
      return rows;
    };

    Edits edits(w, h);
    // A short erase near the top reaches the first strips, not the bottom.
    edits.paint(stroke(Brush::Erase, {{w * 0.3, 40.0}, {w * 0.6, 60.0}}, 25));
    const Edits one_stroke = edits;
    const Rows first = check(edits, "an erase");
    EXPECT_EQ(first.first, 0);
    EXPECT_LT(first.last, h);
    // A soft restore lower down, across the subject's edge.
    edits.paint(stroke(Brush::Restore, {{w * 0.5, h * 0.7}, {w * 0.9, h * 0.75}}, 60, 0.2));
    const Rows second = check(edits, "a restore");
    EXPECT_GT(second.first, 0);
    EXPECT_TRUE(check(edits, "the same edits again").empty());
    check(one_stroke, "an undo");
    check(Edits(w, h), "undoing everything");
  }
}

TEST_F(RemoverApi, ErasedIsTransparentAndRestoredIsOpaque) {
  for (const auto& [name, matte] : golden_mattes()) {
    SCOPED_TRACE(name);
    const Image& src = matte.source;
    Edits edits(src.width, src.height);
    edits.paint(stroke(Brush::Erase, {{20.5, 20.5}}, 10, 1));
    edits.paint(stroke(Brush::Restore, {{src.width - 20.5, src.height - 20.5}}, 10, 1));
    CutoutOptions o;
    o.edits = &edits;
    const Image cut = cutout(matte, default_params(), o);
    EXPECT_EQ(alpha_at(cut, 20, 20), 0u);
    // Restored as far as the source's own alpha lets it.
    const uint32_t opaque = src.has_alpha ? alpha_at(src, src.width - 21, src.height - 21) : uint32_t(src.maxval());
    EXPECT_EQ(alpha_at(cut, src.width - 21, src.height - 21), opaque);
  }
}

// Without blur fusion (mask only, or no refinement) a strip reads only its own
// rows; the result still matches.
TEST_F(RemoverApi, EditsWorkWithoutForegroundColors) {
  const auto mattes = golden_mattes();
  ASSERT_FALSE(mattes.empty());
  const Matte& matte = mattes.front().second;
  Edits edits(matte.source.width, matte.source.height);
  edits.paint(stroke(Brush::Erase, {{100, 300}, {400, 320}}, 30));
  for (const bool mask_only : {true, false}) {
    CutoutOptions o;
    o.mask_only = mask_only;
    o.refine = mask_only ? Refine::Full : Refine::None;
    EditableCutout editable(matte, default_params(), o);
    const Rows rows = editable.update(edits);
    EXPECT_EQ(rows.first, 256);  // just the strip the stroke is in
    EXPECT_EQ(rows.last, 512);
    o.edits = &edits;
    EXPECT_EQ(editable.image().pixels, cutout(matte, default_params(), o).pixels) << mask_only;
  }
}

// An update cancelled partway leaves some strips with the edits it was
// given; the next update, whatever its edits, renders them again. The cancel
// comes from another thread after a growing delay until one lands partway.
TEST_F(RemoverApi, AnUpdateAfterACancelledOneCatchesUp) {
  const auto mattes = golden_mattes();
  ASSERT_FALSE(mattes.empty());
  const Matte& matte = mattes.front().second;
  const int w = matte.source.width, h = matte.source.height;
  const Image plain = cutout(matte, default_params());
  Edits everywhere(w, h);  // reaches every strip
  everywhere.paint(stroke(Brush::Erase, {{w / 2.0, 0}, {w / 2.0, double(h)}}, 40));
  bool partway = false;
  for (int delay_us = 0; delay_us < 200'000 && !partway; delay_us += 2'000) {
    EditableCutout editable(matte, default_params());
    std::atomic<bool> cancel{false};
    std::thread canceller([&] {
      std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
      cancel = true;
    });
    bool cancelled = false;
    try {
      editable.update(everywhere, &cancel);
    } catch (const Cancelled&) {
      cancelled = true;
    }
    canceller.join();
    if (!cancelled) break;  // done before the cancel: later delays won't land either
    partway = editable.image().pixels != plain.pixels;
    EXPECT_TRUE(editable.edits().empty());
    // Back to no edits, which differ from the ones it has in no row.
    editable.update(Edits(w, h));
    ASSERT_EQ(editable.image().pixels, plain.pixels) << delay_us << "us";
  }
  if (!partway) std::cerr << "note: no cancel landed partway through an update\n";
}

TEST_F(RemoverApi, RefusesEditsOfAnotherSize) {
  const auto mattes = golden_mattes();
  ASSERT_FALSE(mattes.empty());
  const Matte& matte = mattes.front().second;
  const Edits wrong(matte.source.width + 1, matte.source.height);
  CutoutOptions o;
  o.edits = &wrong;
  EXPECT_THROW(cutout(matte, default_params(), o), Error);
  EXPECT_THROW(EditableCutout(matte, default_params(), o), Error);
  EditableCutout editable(matte, default_params());
  EXPECT_THROW(editable.update(wrong), Error);
}

