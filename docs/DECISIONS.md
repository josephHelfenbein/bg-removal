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

## 2026-11-17, Phase 2

### Libraries

**ONNX Runtime from Homebrew is about half the speed of Microsoft's build.** I timed
the same model and input in a small C++ program linked against each. Homebrew's
1.32.0 took 18–21 s per run on CPU, while the `libonnxruntime` dylib from the PyPI
wheel (also 1.32.0) took about 9.5 s. The machine was under load, but the ratio held
across runs. I stayed on Homebrew because the kickoff asks for it. I haven't checked
whether the two builds give identical outputs.

One 12 MP run took 11.4 s in total, 8.7 s of it inference, at a quiet moment. When
the machine was busy, inference alone took up to 24 s. So the CPU target of 30 s
holds, but without much room. Microsoft's prebuilt release would be the obvious
switch if CPU speed matters before Phase 4.

**zlib-ng isn't used.** Homebrew's libspng links the system zlib, and swapping it
would mean building libspng ourselves. Compression level 2 on a 12 MP image takes
under a second, so it can wait until there's a measurement that says otherwise.

**The fuzz build needs lld on macOS.** Apple's linker can't read objects from
Homebrew's LLVM 22, so the fuzz targets link with `ld64.lld` (`brew install lld`).
UBSan's `function` check is turned off there because, with ASan and lld together, it
breaks C++ exception unwinding: every thrown decode error turned into an abort.

### Matching the Python reference

**The resampler follows Pillow 13's pass order, not always horizontal first.** Pillow
now runs the vertical pass first when the height shrinks by more than twice as much
as the width. The kickoff describes horizontal-then-vertical, which was Pillow's old
behavior, and on portrait images that differed from current PIL by one level in a few
thousand values. Following Pillow's rule makes the C++ resize identical to PIL on
every test case, and the 1024x1024 model copy identical to `common.model_image` for
all five synthetic images, Display P3 conversion included. That mattered: a one-level
difference in the gray image's input moved one A0 pixel by 0.056, more than three
times the 4/255 tolerance.

**`-ffp-contract=off` in the core library.** Clang fuses multiply-adds by default,
which changes the last bit of some float results. With it off, the alpha upsampler
matches `refine_ref.bilinear_resize` exactly, and the compose step does the same
float32 operations in the same order as NumPy, including dividing by maxval rather
than multiplying by its reciprocal.

**tRNS transparency is alpha.** A PNG color key (tRNS on gray or RGB) becomes an alpha
channel in C++, and `common.decode` now does the same for 8-bit images. For 16-bit
images with tRNS only the C++ side does it, since OpenCV ignores tRNS. No test image
depends on that case.

**The sRGB check uses LittleCMS's English description.** That's
`cmsGetProfileInfoASCII(..., "en", "US")`, the same tag Pillow reads.

### Decoding

**JPEG warnings are errors.** TurboJPEG keeps going after a warning such as truncated
data and fills the rest with gray, and Pillow refuses truncated files, so warnings
stop decoding and the exit code is 3. The progressive scan limit is 500, as the
libjpeg-turbo docs recommend for untrusted input.

**ICC split over several JPEG markers** is joined in sequence order. If a segment is
missing, duplicated or the counts disagree, the profile is dropped with a warning
rather than half-used.

**Animated files are refused** (exit 3). For APNG that means an `acTL` chunk before
the first IDAT; libspng would otherwise quietly decode the first frame. For WebP it's
the animation flag in the header.

**TIFF support:**
- Supported: 8- and 16-bit unsigned samples; gray, inverted gray and RGB; strips or
  tiles; contiguous or planar layout. JPEG-compressed YCbCr is decoded as RGB.
- Refused (exit 3): CMYK, palette, bilevel and float.
- An extra sample counts as alpha only when it's marked as alpha. That matches
  Pillow, which treats an unspecified extra sample as padding.
- Associated alpha is un-premultiplied the way Pillow does it, with truncating
  division.
- Multi-page files use page 1 and print a warning.
- No EXIF is copied from TIFF (see the Phase 1 entry), but the orientation tag is
  applied.

**EXIF is kept as found, minus any `Exif\0\0` prefix.** For the output, only the two
bytes of the orientation value are rewritten to 1, so nothing else in the block
changes.

### Model and CLI

**Model lookup.**
- `--model general` (the default) means the cache directory from the spec. The file
  there has to match `onnx_sha256` from `tools/MODEL.lock`, which is baked in at build
  time.
- Hashing the 929 MB file adds about 1.8 s to every run. Phase 5's `download-model`
  could remember that a file has already been checked.
- `--model PATH` skips the check, as the spec says.
- `--model lite` exits with 4 for now, since there's no lite export yet.

**Session settings.** The CPU provider runs with deterministic compute on, the
intra-op threads set from `--threads` (all cores by default), and one inter-op
thread. Input and output names are read from the session, and the input shape is
checked at load.

**Without refinement, the CLI writes the plain result and says so.** Phase 2 has no
guided filter, so running without `--no-refine` prints a warning and writes what
`--no-refine` would. (Gone in Phase 3, which has the guided filter.)

**CLI scope.**
- The flags are the M6 list plus `--overwrite`. The spec's default is to skip an
  existing output, and that needs a way to turn it off.
- `--format`, `--depth`, `--mask-only`, `--params`, `--png-level` and batch mode come
  later.
- OUTPUT has to end in `.png`.
- A missing input file is a usage error (exit 2).
- Running out of memory exits with 3.
- Anything unexpected exits with 1, the only code left.

**The output file is opened before preprocessing and the model**, so an unwritable
path fails at once with exit 5. It's written to `OUTPUT.partial` and renamed when
complete, so a failed run never leaves a half-written PNG.

**PNG output** stores the profile under the name "ICC Profile", as Pillow does. It
uses libspng's default filter choice and the zlib level from params.json, and is
written one 256-row strip at a time.

**Golden data is a ctest fixture.** `tools/make_golden.py` writes it into the build
directory on the first ctest run, and skips the work if its inputs haven't changed.
None of it is committed. The inference tests only exist when the model file is
present, so a checkout without the 929 MB model still builds and runs everything
else.

## 2026-11-17, Phase 3

### Refinement

**Only blur fusion is ported.** The spec ports just the foreground method that wins on
the tuning slice. Tuning hasn't run, so `params.json` still says `blur_fusion`. A
params file that asks for `multilevel` is refused with exit 2 before anything is
decoded. If tuning picks multi-level later, it gets ported then.

**The guided filter follows `refine_ref` operation for operation**, with float64 for
the box sums, covariances and the 3x3 solve, and float32 for everything else, as in
the Python version. The box filters use running sums where NumPy uses cumulative
sums, so the last bits differ. On the golden cases the float alpha differs from
Python's by at most 4.8e-7 (mean around 1e-12), and the written alpha by at most one
level.

**Blur fusion uses the same crops as the Python reference**: each 256-row strip that
has edge pixels, plus `max(box sizes)` rows above and below, blurred as one piece.
The box blur reimplements what `cv2.blur` does: the anchor at k/2, so even boxes reach
one pixel further up and left; BORDER_REFLECT_101, repeated when the box is wider than
the image; float64 sums. A naive version checks it, including for boxes larger than
the image.

**Memory.**
- The guide is never held as a whole float RGB image. The filter reads it straight
  from the source pixels, and blur fusion builds it one strip crop at a time.
- The full-size float alpha is kept, which the spec allows (200 MB at 50 MP), because
  blur fusion needs rows above and below each strip.
- The guided filter's float64 planes are at the subsampled size.
- The ONNX Runtime session is destroyed before refinement starts, so its memory isn't
  added on top.

### Output

**TIFF output** uses Deflate with the horizontal predictor. Alpha is stored as an
unassociated extra sample, and the ICC profile is embedded. EXIF isn't written (it
would need an EXIF sub-IFD) and a warning says so. Files over 3.5 GB of raw pixels
switch to BigTIFF.

**WebP output** is lossless with `exact` on, so transparent pixels keep the RGB of 0
the compose rules give them. libwebp has no streaming encoder, so the whole RGBA image
is held until the end (200 MB at 50 MP). Gray becomes RGB, 16-bit isn't possible, and
over 16383 pixels on a side the run fails with exit 5. ICC and EXIF go in the ICCP and
EXIF chunks.

**One compression setting for all three formats.** `png_level` in params.json (or
`--png-level`) is the zlib level for PNG and TIFF and the lossless preset (0-9) for
WebP. The spec only names the PNG level, and a second and third knob didn't seem
worth it.

**`--mask-only`** writes the quantized alpha as a one-channel image in PNG and TIFF.
WebP has no gray mode, so it gets the mask in all three RGB channels and no alpha. It
skips the foreground step, since no colors are written.

**The output format comes from `--format`, else from OUTPUT's extension, else PNG.**
If both are given and disagree, that's exit 2. `--depth` defaults to the input's
depth, except WebP, which is always 8. `--depth 16` with WebP is exit 2, as the spec
says.

**CLI additions:** `--format`, `--depth`, `--mask-only`, `--params` (merged on top of
the built-in settings) and `--png-level`. `--device` waits for Phase 4 and batch mode
for Phase 5. The `--timings` JSON gained `alpha_ms` and `foreground_ms`.

### Checks

**The metric check runs on the fake manifest**, because no datasets are here yet.
`tools/parity_cpp.py` runs `refine_ref` (on the cached PyTorch A0) and the C++ CLI (on
its own ONNX Runtime A0) over a manifest and compares the mean metrics. On six fake
composites they differ by about 1e-6 relative, far inside 1%. It should be rerun on
the D646 test split once that exists.

**`eval.py --predictions DIR`** scores files that are already written. fgMSE there
uses the written colors, and the source color where alpha is 0, which is what the
in-memory path scores. That way both implementations are measured the same way.

**Peak memory is ONNX Runtime's, not the refinement's.** With the session freed before
refinement, peak RSS was 4.0 GB at 1 MP and 4.0 GB at 50 MP (4.4 GB writing 16-bit
TIFF). That's under the 8 GB target with plenty to spare. Refinement at 50 MP took
0.15 s for alpha and 1.1 to 1.8 s for foreground colors on 10 cores. The 12 MP total
was 10 s on CPU, of which 8 s was inference.

**The scale test renders small and upscales.** `tools/scale_test.py` makes its 1, 12
and 50 MP inputs by rendering the synthetic scene at a quarter of the size and
resizing it, since building a 50 MP float scene in NumPy takes several GB of
temporaries.

**The decoder's `Format` enum is now `InputFormat`**, so it doesn't clash with
`OutputFormat` in the public header.
