#pragma once

#include <vector>

namespace bgremove {

// The first pass's F and blurred B, kept from one strip to the next so a whole
// image doesn't allocate and zero them for every strip.
struct BlurFusionScratch {
  std::vector<float> F1, B1;
};

// cv2.blur(in, (k, k)): the mean over a k x k box with its anchor at k / 2
// (so an even box reaches one pixel further up and left), BORDER_REFLECT_101
// at the edges, sums in float64. `in` and `out` are h rows of w * channels
// floats and may not overlap.
void box_blur(const float* in, int w, int h, int channels, int k, float* out, int threads);

// Blur-fusion foreground estimation (Forte 2021) as BiRefNet's
// FB_blur_fusion_foreground_estimator_2 does it: a pass with box size k1, then
// one with k2 on the result. `image` is h rows of w RGB floats in [0, 1],
// `alpha` h rows of w floats; F gets the estimated foreground, same layout as
// `image`.
void blur_fusion(const float* image, const float* alpha, int w, int h, int k1, int k2, float* F, int threads,
                 BlurFusionScratch* scratch = nullptr);

}  // namespace bgremove
