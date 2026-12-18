#pragma once

#include <vector>

namespace bgremove {

// Buffers reused from one strip to the next, so a big image doesn't allocate
// them again for every strip.
struct BlurFusionScratch {
  std::vector<float> F1, B1;
};

// The same as OpenCV's cv2.blur(in, (k, k)), including where an even-sized
// box is anchored and how edges are reflected, because BiRefNet's reference
// code uses cv2.blur. `in` and `out` are h rows of w * channels floats and
// may not overlap.
void box_blur(const float* in, int w, int h, int channels, int k, float* out, int threads);

// At a soft edge, a pixel's color is a mix of the subject and the old
// background, so a cutout of hair in front of a green wall has green fringes.
// Blur fusion (Forte 2021) estimates the subject's own color there. This
// follows BiRefNet's FB_blur_fusion_foreground_estimator_2: a coarse pass with
// box size k1, then a fine one with k2. `image` and `F` are h rows of w RGB
// floats in [0, 1], `alpha` h rows of w floats.
void blur_fusion(const float* image, const float* alpha, int w, int h, int k1, int k2, float* F, int threads,
                 BlurFusionScratch* scratch = nullptr);

}  // namespace bgremove
