# Decisions

Places where the spec was silent or ambiguous, what we picked, and why. The spec
still wins wherever it says something explicitly.

## 2026-11-16, Phase 1

### Setup and model

**Homebrew names.** libjpeg-turbo is `jpeg-turbo` and pkg-config is `pkgconf`.
`zlib-ng-compat` is keg-only. These are the current formula names; the README lists
them.

**The weights are FP16 on disk.** At the pinned revision, `model.safetensors` is 444 MB
of FP16 (HF commit 6a62b7dc, March 2025). The spec's "about 900 MB" is the FP32 size,
and the FP32 ONNX file comes out at 929 MB. We load the weights and convert them to
FP32, which is exact. The spec wants an FP32 reference and these are the only weights
at that revision.

**MPS is allowed for A0.** With `PYTORCH_ENABLE_MPS_FALLBACK=1`, MPS runs everything
without falling back to CPU. On the five test images it differs from CPU by at most
1.03e-5 (mean under 4e-9), far below the 1e-3 cutoff in the kickoff, and it's about
4x faster. `infer_ref.py` therefore uses MPS by default. The cache doesn't record which
device produced an entry. ONNX parity always compares against PyTorch on CPU, so those
numbers stay strict.

**Synthetic images for the M2 check.** No folder of real photos was given.
`make_synthetic.py` writes five images instead of three: that also covers M5's minimum
of five parity images, and each one exercises a different decode path (EXIF rotation,
16-bit with a P3 profile, source alpha, gray, 16-bit TIFF).

### What the model sees (Phase 2 has to match this)

**Deciding what counts as sRGB.** An image with no profile, or one whose profile
description contains "sRGB", is left alone. Anything else is converted to sRGB with
LittleCMS (through Pillow), using relative colorimetric intent and no black point
compensation. The spec says to convert "non-sRGB" sources but doesn't say how to tell.
The description check is crude but easy to reproduce exactly in C++. Relative
colorimetric is the obvious intent for matrix/TRC profiles.

**Order of operations.** First reduce to 8 bits, then do the PIL bilinear resize to
1024x1024, then the ICC conversion. Gray images with a gray profile are converted
straight to sRGB RGB; other gray images are copied into three channels after the
resize. A profile that doesn't match the image's channel count is ignored with a
warning. The spec says to convert the downscaled copy, so the profile is applied after
the resize.

**16-bit decoding goes through OpenCV.** Pillow quietly truncates 16-bit RGB PNG and
TIFF to 8 bits. OpenCV reads the raw values and `orient_array` applies the EXIF
rotation; it's tested against `ImageOps.exif_transpose` for all eight orientations.
Whether an image is gray comes from the PNG header or the TIFF photometric tag, because
Pillow reports 16-bit gray+alpha as RGBA.

**Rounding is round half up** (`floor(x + 0.5)`) everywhere: alpha quantization,
foreground colors, v/257, subsample factor and radius. Python's `round` rounds half to
even. For the non-negative values we deal with, half up gives the same answer as C++
`std::lround`, so both implementations can agree.

### Guided filter

**Subsampling.** s = max(1, round(long side / 2048)). The subsampled image is
ceil(H/s) by ceil(W/s); blocks cut off by the right or bottom edge average only the
pixels they contain. When upsampling, full-res x maps to (x + 0.5)/s - 0.5, clamped at
the edges. The spec doesn't say what happens at the edges. This way every pixel counts
and the block centers line up.

**Radius at the subsampled scale** is max(1, round(r_1024 * long side / 1024 / s)),
because the box filter needs an integer radius.

**Box filter borders.** Windows are clipped at the image border and divided by the
number of pixels actually inside, as in He's reference code.

**float64 inside the Python reference.** The running sums, covariances and the 3x3
solve use float64. The solve uses the closed-form inverse of a symmetric matrix, with
the determinant floored at 1e-300 just in case. Inputs and outputs are float32.
E[I^2] - E[I]^2 in float32 runs out of precision well before eps = 1e-6, and this is
the reference everything else gets compared to. The C++ version can pick its own
precision in Phase 3, as long as it stays within 1/255.

**Resizing A0.** Resizing A0 to the subsampled size, and to full size for
`--no-refine`, uses plain bilinear with pixel centers at +0.5, edge clamping and no
antialiasing.

**Gray guides** are the gray channel copied three times. The covariance is then rank
1; eps keeps the solve well behaved, and there's a test for it. The output stays
gray+alpha.

### Foreground and output

**Blur fusion** follows BiRefNet's `FB_blur_fusion_foreground_estimator_2`, including
`cv2.blur`'s behavior. With an even box of 90 the window is x-45 to x+44, and edges
use BORDER_REFLECT_101. It runs in float32 on 256-row strips that contain edge pixels,
padded by max(box sizes) rows. A test checks that the strips give the same result as
one pass over the whole image.

**The edge band** is 0 < alpha_q < M at the output bit depth. Pixels at 0 or M never
use the estimated foreground.

**Multi-level runs on the whole image.** It's a global coarse-to-fine solve, so
running it in strips would change the answer. It only matters if it wins the
foreground comparison, and only the winner gets ported to C++.

**16-bit PNGs are written by our own small writer** in `common.write_png`, because
Pillow can't write 16-bit color PNGs. 8-bit output still goes through Pillow, as the
spec asks.

**EXIF is copied with orientation set to 1.** It's only copied from JPEG, PNG and WebP
sources. For TIFF, Pillow's "EXIF" is all of IFD0, strip offsets included, so nothing
is copied in Phase 1, though the TIFF orientation tag is still applied. How C++ handles
the TIFF EXIF sub-IFD is left to Phase 2.

### Metrics and tuning

**Metrics are computed on alpha_q / M**, the alpha that actually gets written, over
the whole image at full resolution.

**Grad and Conn are ported from GCA-Matting**, which ported the Deep Image Matting
MATLAB code, with one fix: Conn takes the largest foreground component, as MATLAB's
`bwconncomp` does. GCA's version can pick the background, which is probably why its
Conn comes out about 5% low. Grad works on float alpha directly instead of MATLAB's
`mat2gray` rescale.

**fgMSE measures the estimated foreground.** It scores F in the band and the source
colors elsewhere, over alpha_gt > 0, rather than the final composite, where alpha_q = 0
pixels are black. The foreground comparison is about the foreground method, so alpha
errors shouldn't leak into it.

**Grid.** tau0 and tau1 move together (4 values) and subsampling is auto or 1, which
gives 4 x 5 x 4 x 2 = 160 runs, matching the spec's "about 160". The baseline is
`--no-refine` with tau = 0. Scores that agree to 4 decimals count as a tie, which goes
to auto subsampling (the cheaper option) and then to grid order. On images under
3072 px, auto and s = 1 are the same, and the filter result is shared between them.

**Picking the foreground method.** This happens after the alpha settings are fixed.
Blur fusion with the fixed 90/6 boxes is compared with boxes scaled by long side /
1024, and the lower fgMSE wins (a tie goes to fixed). Multi-level then has to beat that
winner by more than 10%.

**The D646 split is by foreground.** The 50 foreground names are sorted, shuffled with
seed 0, and the first 10 (200 images) form the tuning slice.

**A0 cache key.** The SHA-256 of the input file, stored in a directory named after the
first 12 characters of the pinned revision so a re-pin can't pick up stale results.
`--dry-run` makes up an A0 only for images with nothing cached.

**params.json is flat.** `subsample_factor` 0 means auto.

### ONNX

**Export route.** We use the old TorchScript exporter (`dynamo=False`) with a custom
symbolic that maps `torchvision::deform_conv2d` to ONNX `DeformConv` at opset 19. ONNX
Runtime 1.32's CPU provider implements DeformConv, and on a small test it matched
torchvision to 2.4e-7, so the offset layouts agree. This is the most direct way to get
native DeformConv. The TorchScript exporter is deprecated, so torch is pinned. The
newer dynamo exporter hasn't been tried.

**The graph outputs logits**, and callers apply the sigmoid, as the model contract
says. Tensor names are set at export (`input`, `logits`), but nothing depends on them;
every consumer reads them from the session.

### Build

**The CLI only handles `--version` for now**, and `bgremove_core` only has
`version()`. Anything else would be Phase 2 work.

**`fuzz/fuzz_smoke.cpp` is an empty libFuzzer target.** It exists so
`-DBGREMOVE_FUZZ=ON` has something to build. The per-decoder targets replace it in
Phase 2.
