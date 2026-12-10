// Brush strokes (bgremove/edits.hpp): what Erase and Restore do to an alpha,
// how strokes combine, and what they refuse.
#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "bgremove/edits.hpp"
#include "bgremove/error.hpp"

using namespace bgremove;

namespace {

constexpr int kW = 120, kH = 80;
constexpr float kAlpha = 0.6f;  // the alpha the edits go on

Stroke stroke(Brush brush, std::vector<Point> points, double radius = 10, double hardness = 1) {
  Stroke s;
  s.brush = brush;
  s.points = std::move(points);
  s.radius = radius;
  s.hardness = hardness;
  return s;
}

// An alpha of kAlpha everywhere with the edits on it.
std::vector<float> edited(const Edits& edits) {
  std::vector<float> alpha(size_t(kW) * kH, kAlpha);
  edits.apply(alpha.data(), 0, kH);
  return alpha;
}

float at(const std::vector<float>& alpha, int x, int y) { return alpha[size_t(y) * kW + x]; }

}  // namespace

TEST(Edits, StartEmptyAndChangeNothing) {
  Edits edits(kW, kH);
  EXPECT_TRUE(edits.empty());
  for (const float a : edited(edits)) ASSERT_EQ(a, kAlpha);
  // Entirely outside the image: nothing painted, nothing allocated.
  EXPECT_TRUE(edits.paint(stroke(Brush::Erase, {{-50, -50}, {-30, 500}})).empty());
  EXPECT_TRUE(edits.paint(stroke(Brush::Erase, {})).empty());
  EXPECT_TRUE(edits.empty());
}

TEST(Edits, EraseAndRestoreReplaceTheAlphaUnderTheBrush) {
  Edits erase(kW, kH), restore(kW, kH);
  erase.paint(stroke(Brush::Erase, {{30.5, 40.5}}));
  restore.paint(stroke(Brush::Restore, {{30.5, 40.5}}));
  const auto erased = edited(erase), restored = edited(restore);
  EXPECT_EQ(at(erased, 30, 40), 0.0f);
  EXPECT_EQ(at(restored, 30, 40), 1.0f);
  EXPECT_EQ(at(erased, 30, 32), 0.0f);  // 8 pixels out, inside the radius
  // Outside the radius it's exactly as it was.
  EXPECT_EQ(at(erased, 30, 29), kAlpha);
  EXPECT_EQ(at(restored, 41, 40), kAlpha);
  EXPECT_EQ(at(erased, 100, 70), kAlpha);
}

TEST(Edits, ASoftBrushFadesOut) {
  Edits edits(kW, kH);
  edits.paint(stroke(Brush::Erase, {{60.5, 40.5}}, 20, 0.25));
  const auto alpha = edited(edits);
  EXPECT_EQ(at(alpha, 60, 40), 0.0f);
  EXPECT_EQ(at(alpha, 64, 40), 0.0f);  // within hardness * radius
  float last = 0;
  for (int x = 66; x <= 80; ++x) {
    const float a = at(alpha, x, 40);
    EXPECT_GE(a, last) << x;
    EXPECT_GT(a, 0.0f) << x;
    EXPECT_LE(a, kAlpha) << x;
    last = a;
  }
  EXPECT_EQ(at(alpha, 81, 40), kAlpha);
}

TEST(Edits, AStrokeCoversItsWholePath) {
  Edits edits(kW, kH);
  const PixelRect rect = edits.paint(stroke(Brush::Erase, {{10, 10}, {110, 10}, {110, 70}}, 3));
  const auto alpha = edited(edits);
  for (int x = 10; x < 110; ++x) EXPECT_EQ(at(alpha, x, 9), 0.0f) << x;
  for (int y = 10; y < 70; ++y) EXPECT_EQ(at(alpha, 109, y), 0.0f) << y;
  EXPECT_EQ(at(alpha, 60, 40), kAlpha);  // inside the corner, not on the path
  // Nothing outside the rectangle it returns changed.
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      if (x >= rect.x0 && x < rect.x1 && y >= rect.y0 && y < rect.y1) continue;
      ASSERT_EQ(at(alpha, x, y), kAlpha) << x << "," << y;
    }
  }
}

// A stroke that goes over itself is the same as one that doesn't; separate
// strokes build up.
TEST(Edits, AStrokeDoesntBuildUpOnItself) {
  Edits once(kW, kH), back_and_forth(kW, kH), twice(kW, kH);
  const Stroke soft = stroke(Brush::Erase, {{20, 40}, {100, 40}}, 15, 0);
  once.paint(soft);
  back_and_forth.paint(stroke(Brush::Erase, {{20, 40}, {100, 40}, {20, 40}, {100, 40}}, 15, 0));
  twice.paint(soft);
  twice.paint(soft);
  const auto a = edited(once), b = edited(back_and_forth), c = edited(twice);
  EXPECT_EQ(a, b);
  const int edge = 52;  // in the soft part, below the line
  EXPECT_GT(at(a, 60, edge), 0.0f);
  EXPECT_LT(at(c, 60, edge), at(a, 60, edge));
}

TEST(Edits, TheLastStrokeWins) {
  Edits erase_then_restore(kW, kH), restore_then_erase(kW, kH);
  const Stroke erase = stroke(Brush::Erase, {{60, 40}}), restore = stroke(Brush::Restore, {{60, 40}});
  erase_then_restore.paint(erase);
  erase_then_restore.paint(restore);
  restore_then_erase.paint(restore);
  restore_then_erase.paint(erase);
  EXPECT_EQ(at(edited(erase_then_restore), 60, 40), 1.0f);
  EXPECT_EQ(at(edited(restore_then_erase), 60, 40), 0.0f);
}

TEST(Edits, ComparesRows) {
  Edits a(kW, kH), b(kW, kH), c(kW, kH);
  b.paint(stroke(Brush::Erase, {{60, 10}}, 3));
  c.paint(stroke(Brush::Erase, {{60, 10}}, 3));
  for (int y = 0; y < kH; ++y) {
    const bool painted = y >= 7 && y < 13;
    EXPECT_EQ(a.same_row(b, y), !painted) << y;
    EXPECT_EQ(b.same_row(a, y), !painted) << y;
    EXPECT_TRUE(b.same_row(c, y)) << y;
  }
}

TEST(Edits, RefusesBadStrokes) {
  Edits edits(kW, kH);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const double radius : {0.0, -1.0, nan, std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(edits.paint(stroke(Brush::Erase, {{1, 1}}, radius)), Error) << radius;
  }
  for (const double hardness : {-0.1, 1.5, nan}) {
    EXPECT_THROW(edits.paint(stroke(Brush::Erase, {{1, 1}}, 5, hardness)), Error) << hardness;
  }
  EXPECT_THROW(edits.paint(stroke(Brush::Erase, {{1, 1}, {nan, 2}})), Error);
  EXPECT_TRUE(edits.empty());
}
