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

## 2026-11-17, Phase 4

### Bring-up on Linux

**Where the GPU libraries come from.** Arch's `onnxruntime-cuda` is 1.29 and has no
TensorRT provider, so ONNX Runtime is Microsoft's 1.32.0 CUDA 13 release, the same
version as the Mac build. Its TensorRT provider links `libnvinfer.so.10` and was built
against TensorRT 10.14.1.48 (`tools/ci_build` at v1.32.0). The AUR only has TensorRT 11,
which has a different soname, so TensorRT is NVIDIA's 10.14.1.48 tarball. Python 3.12
is uv's build, because pacman no longer has it and the owner chose not to build the
AUR package.

**`ONNXRUNTIME_ROOT`.** The release ships a `.pc` file and CMake config that point at
`/usr/local`, `lib64/` and `include/onnxruntime/`, none of which match the tarball, so
CMake makes its own imported target from the root. pkg-config is still the default.

**The decode tests are bit-exact here too.** Arch has the same libjpeg-turbo (3.2.0),
LittleCMS (2.19) and libwebp (1.6.0) as Pillow's wheels, and every decode test passed
without changes.

**The "P3" test image is tagged sRGB on Linux.** `make_synthetic.py` wrote
`02_png16_p3.png` with no profile when macOS's Display P3 file wasn't there, so
`Encode.KeepsTheIccProfileInEveryFormat` had nothing to check and failed. It now falls
back to an sRGB profile, as `make_golden.py` already did. The ICC round trip is tested
again, but on Linux the P3-to-sRGB conversion of the model copy isn't exercised.

### Providers

**`--device`.** `auto` tries the providers this build has, in the spec's order, and
keeps the first that loads. A provider that's asked for and isn't there exits with 4,
and so does `dml` anywhere but Windows. The line on stderr naming the provider comes
from ONNX Runtime's own record of where each node went
(`session.record_ep_graph_assignment_info`), not from its logs.

**The TensorRT plugin library is loaded by bgremove.** TensorRT runs DeformConv through
its ModulatedDeformConv2d plugin, which lives in `libnvinfer_plugin.so.10`. ONNX Runtime
opens that library from `libonnxruntime.so`, whose RUNPATH hides the executable's search
path, so it wasn't found: all 20 DeformConv nodes went to CUDA and the graph split into
21 TensorRT subgraphs. bgremove now opens `libnvinfer.so.10` and the plugin library
itself before making the session, and ONNX Runtime's later dlopen finds them by name.
The whole graph, 2738 nodes, is now one TensorRT subgraph. `libnvinfer` itself is found
through an old-style DT_RPATH (`--disable-new-dtags`), which unlike RUNPATH also applies
to libraries the provider pulls in.

**Nothing CUDA is linked.** NVML (GPU name, compute capability, memory use) and
libnvinfer are opened with dlopen, so a GPU build still starts on a machine without the
driver and runs on the CPU.

**FP32 on the GPU means FP32.** TF32 is off: `use_tf32=0` on the CUDA provider and
`NVIDIA_TF32_OVERRIDE=0`, which TensorRT reads when it builds an engine. It's set for
FP16 engines too, because the engine's file name doesn't record it. A0 is then within
5.9e-5 of PyTorch on CUDA and 1.0e-5 on TensorRT.

**CUDA provider settings were measured, not guessed.** On a cold 12 MP run, cuDNN's
fixed default convolution algorithm (`cudnn_conv_algo_search=DEFAULT`) was as fast as
the heuristic and exhaustive searches in FP32 and took a third of the GPU memory in
FP16 (2.7 GB against 7.2 GB for the heuristic search), and it can't pick different
kernels on different runs. The
arena's default growth used less memory than `kSameAsRequested` (4.3 GB against
5.2 GB). `UpdateCUDAProviderOptions` resets every key it isn't given, so all of them go
in one call.

**The memory pattern is off.** With it on, the second run in a session allocates the
planned block on top of what the first run left in the arena. In batch mode that took
CUDA from 4.3 to 8.4 GB of GPU memory and the CPU from 5.4 to 7.8 GB of RAM. Turning it
off changed neither speed nor output.

**Engine cache names.** The TensorRT engine and timing caches live in `tensorrt/` under
the model cache directory. The engine name starts with the first 16 hex digits of the
model's SHA-256, the TensorRT version, the GPU's name and compute capability, and the
precision; ONNX Runtime adds its own graph hash after that. For `--model PATH` the file
is hashed for this, which only happens when TensorRT is tried.

**Determinism holds per engine.** Two runs on the same provider gave identical bytes on
CPU, CUDA and TensorRT. Two engines built separately from the same model did not: their
outputs differed in 2 of 786,432 pixels, by one alpha level, because TensorRT times
tactics while building. The cached engine is what keeps later runs identical. The timing
cache, kept next to it, should make a rebuild pick the same tactics; that wasn't
checked.

**The engine build** took 124 s with no timing cache, at a peak of 9.2 GB of RAM and
4.1 GB of GPU memory. It happens once per model, TensorRT version, GPU and precision.
A TensorRT session itself holds about 6.1 GB of RAM, more than the CPU provider's 4.7,
probably because ONNX Runtime keeps the ONNX weights as well as the engine; that wasn't
looked into, since it's under the 8 GB target.

### FP16

**`--precision fp32|fp16`, FP32 by default.** The spec allows FP16 only after the parity
check and names no flag for it. FP16 is TensorRT's FP16 mode on the FP32 model, or on
CUDA a converted copy. The CPU provider only runs FP32: `--device cpu --precision fp16`
exits with 2, and `auto` falling back to the CPU says it's running FP32.

**Which file CUDA runs in FP16.** For `--model general` it's the cached FP16 copy,
checked against `onnx_fp16_sha256`. For `--model PATH` it's PATH with `_fp16` before the
extension, the name `convert_fp16.py` gives it, unless PATH already ends that way; if
it's missing that's exit 4. At first a PATH was used as given, so `--precision fp16`
with the FP32 file quietly ran FP32 on CUDA, which the first scale test showed.

**The FP16 copy** is made by `tools/convert_fp16.py` with
`onnxruntime.transformers.float16`, which is already in the pinned onnxruntime wheel, so
nothing new is pinned. It keeps the converter's default list of FP32-only ops and FP32
inputs and outputs, gives the same bytes on every run, and its hash is in `MODEL.lock`
as `onnx_fp16_sha256`.

**The parity check ran on the fake manifest only.** There's no `$BGREMOVE_DATA` here. On
the six fake composites FP16's MAD was 0.21% from FP32's on TensorRT and 0.01% on CUDA,
inside the spec's 2%, but the real check on the D646 test split is still to do. The raw
A0 difference on the synthetic images was larger on TensorRT (mean 3.5e-5, max 0.088)
than on CUDA (mean 2e-6, max 6.8e-3). Keeping TensorRT's LayerNorm in FP32
(`trt_layer_norm_fp32_fallback`) barely changed it, so it isn't used.

### Refinement and output

**PNG is written by bgremove, not libspng.** PNG encoding took 2.7 s at 50 MP, as long
as the foreground step, and libspng compresses on one thread. The writer filters rows with
libpng's heuristic and deflates fixed blocks of 16 rows in parallel with zlib-ng's own
API; each block is primed with the 32 KB before it and ends with a sync flush, and a
final empty block and the combined Adler-32 close the stream, as pigz does. Because the
blocks don't depend on the thread count, neither do the bytes. libspng still does all
the decoding. At level 2 the scale test's files came out 16 to 21% smaller than
libspng's, since zlib-ng's level 2 isn't zlib's.

**TIFF strips are compressed by bgremove too**, 64 rows each with the horizontal
predictor, on several threads, and handed to libtiff as raw strips. These files came
out about 7% larger than libtiff's at level 2.

**Box sums run down then across, in cache.** Blur fusion's three blurs per pass are one
sliding box sum over seven channels (alpha, F times alpha, B times one minus alpha),
with F worked out as each box comes out, so none of the blurred images is stored. The
guided filter does its thirteen box means and the 3x3 solve the same way. Each thread
keeps float64 column sums for its columns and slides them down a row at a time. The
horizontal sum starts afresh at fixed column blocks (256 for blur fusion, 64 for the
guided filter), and threads get whole blocks, so the rounding doesn't depend on the
thread count; a test checks that. No golden test went from exact to merely within
tolerance. The refined alpha still differs from Python's by at most 4.8e-7. The colors
moved closer: the largest difference went from 1 level to 0 in 13 of the 16 golden
cases, because summing down first matches cv2.blur's rounding more often.

**`total_ms` is the sum of the stages** rather than a separate clock, so a batch run's
images add up the same way as single ones.

### Batch

**Split between M11 and M13.** The spec puts batch decode overlapped with inference in
Phase 4 and batch mode in Phase 5. The overlap only means something in batch mode, so
Phase 4 has the core: a folder as INPUT, `-o` as the output folder, one session, and
the next image decoded and its model input prepared on another thread while the
current one is on the model. `--recursive`, continuing after a failure, the summary and
exit code 1 are M13's; for now a batch stops at the first failure with that file's exit
code.

**Batch details.** Only files directly in the folder with an image extension (`.jpg`,
`.jpeg`, `.png`, `.webp`, `.tif`, `.tiff`, any case) count; the format still comes from
the magic bytes. Outputs are `NAME_nobg.EXT`, the single-file default, which is also
what `eval.py --predictions` expects. Two inputs that would write the same output are
exit 2, and so is an output folder that's the input folder or inside it, since the next
run would take the outputs for inputs. The first image decodes while the session is
created. At most two images are in memory, and the session isn't freed before
refinement as it is for a single file, so its memory adds to the refinement's; at
50 MP the peak was 6.6 GB on TensorRT. `--timings` prints one line per image, with
`model_load_ms` only on the first.

## 2026-11-17, Phase 5

### download-model

**Where the files come from.** `BGREMOVE_MODEL_URL` (a CMake cache variable) defaults
to this repo's `models-v1` GitHub release, as the owner chose, and each file is fetched
from `URL/FILE`. The same variable in the environment overrides it at run time. That's
how the tests point it at a local server, and it's also useful for a mirror; the hash
still comes from `MODEL.lock`, so it can't be used to slip in a different model.

**The FP16 copies are downloaded only when asked for.** `download-model general` gets
the FP32 file, which is all the CPU, CUDA FP32 and TensorRT need. `--precision fp16`
gets the copy CUDA runs in FP16 instead. The spec's command has no such option; it's
there because the FP16 copy came in Phase 4.

**How a download goes.** It's written to `FILE.partial` in the model cache folder, which
is only created once the first bytes arrive, and renamed when its SHA-256 matches. A
file with the wrong hash is deleted. If a `.partial` is already there the download
resumes from its end with a Range request; if the server can't resume, libcurl refuses
its whole-file answer, and the download starts again from nothing. A cached file with
the wrong hash is fetched again rather than kept. Failures are exit 4, the spec's code
for a missing model; an unwritable cache folder is 5.

**Only the CLI links libcurl.** `bgremove_core` and the test binaries don't, and the only
call is `download-model`. The whole test suite passes in a network namespace with
nothing but loopback (`unshare -rn`), and there `download-model` fails with exit 4.

**The download tests serve the lite model** (181 MB) over 127.0.0.1 from a small server
inside the test, which can cut its first answer short, flip a byte or ignore Range.
The real URL can only be tried once the files are uploaded.

### The lite model

**Pinned the same way as general.** `ZhengPeng7/BiRefNet_lite` at the head of main on
2026-11-17, exported by `export_onnx.py --variant lite` (native DeformConv, opset 19)
and checked against PyTorch on the CPU with the same parity limits, with an FP16 copy
from `convert_fp16.py --variant lite`. The model zoo table lists the same training sets
for the Swin-T general model as for the Swin-L one, so the test-set rules are the same.
Its keys in `MODEL.lock` are the general ones with a `lite_` prefix, rather than a
second lock file. There's no golden A0 for lite, so the C++ side is only checked by the
export's parity test and by running it.

### Batch mode

**Carrying on.** A file that fails is reported as it happens, with its error, and the
batch goes on; the summary at the end counts written, skipped and failed files and
lists the failures, and the exit code is 1 if any failed. A model or provider failure
before the first image has run still ends the batch with exit 4, since nothing could
run. With `--recursive`, symlinked folders aren't followed and unreadable ones are
skipped.

### Packaging

**The tarball ships ONNX Runtime but nothing from NVIDIA**, as the owner chose. Its
`lib/` has `libonnxruntime.so.1.32.0` and the provider libraries, which ONNX Runtime
loads from its own folder, and the binary's search path is `$ORIGIN/../lib`. CUDA,
cuDNN and TensorRT come from the system; the README says which versions and how to put
TensorRT on the library path. The license summary in `THIRD_PARTY_NOTICES.md` records
what NVIDIA's terms would allow if that changes.

**The build tree's search path ends in an empty entry.** CMake adds a trailing `:` to
the build-tree RPATH so it can rewrite it in place at install, and glibc reads the empty
entry as the current directory. The installed binary's path is exactly `$ORIGIN/../lib`.
`CMAKE_NO_BUILTIN_CHRPATH` would avoid it by relinking at install, but the Ninja
generator refuses that, so it stays: don't run a build-tree binary from a folder you
don't trust.

**It's built on Arch and needs an Arch-like system**: the image libraries, zlib-ng and
libcurl are the system's, and glibc is whatever Arch has. Windows and macOS packaging
are left open, as the owner chose.

**The clean-machine check wasn't run in a container.** There's no docker, podman or
NVIDIA container toolkit here, and the owner chose to skip that. Instead the tarball was
unpacked into an empty folder and run with an empty HOME, following the README.

**"The test set" in the README** is the project's own tests (`ctest`, `pytest`), with the
models from `download-model` passed to CMake, since there's no dataset to ship.

**There's no license file for bgremove itself** in the repo, so the tarball has none
either; that's the owner's decision.

### Final checks

**A TIFF could ask for gigabytes from a kilobyte.** A 60-second run of `fuzz_tiff` found a
1.3 KB file claiming 35073 samples per pixel, which made the decoder zero-fill a 2.3 GB
scanline buffer before libtiff refused the read. The megapixel limit doesn't cover
samples per pixel or tile size. The tile or scanline buffer is now refused when it's
over twice the image, with 64 MB always allowed for small images with big tiles; a
real file is well inside that. `Decode.RefusesTiffBuffersFarBiggerThanTheImage` builds
such a header by hand.

**The final run was on an upgraded system**: driver 620.73.04, CUDA 13.5.0, cuDNN
9.28.1.4, lcms2 2.20, libjpeg-turbo 3.2.1, clang 23.1.5 and libcurl 8.23.0 arrived with a
system update and a reboot halfway through Phase 5. Everything was rebuilt from clean
trees and every check was run again on them; the README's version table is the new
one. TensorRT and ONNX Runtime are unchanged.

## 2026-12-06, macOS

**The download tests set HOME as well as XDG_CACHE_HOME.** On macOS the model cache is
`$HOME/Library/Caches/bgremove/models` and ignores `XDG_CACHE_HOME`, so the tests looked
for the file under their temporary folder while `download-model` wrote it into the real
cache. Pointing both at the temporary folder works on either platform, as `test_cli.cpp`
already did.

**The macOS tarball ships the image libraries.** A Mac has no system copies of them, and
asking users for Homebrew would also tie the tarball to Homebrew's versions of the day.
`tools/package_macos.sh` follows what the binary loads with `otool -L`, copies every
library from outside `/usr/lib` and `/System` into `lib/`, and relinks them with
`install_name_tool`: the binary loads `@rpath/NAME` through its one search path,
`@loader_path/../lib`, and the libraries load each other as `@loader_path/NAME` with
no search paths of their own. Static linking was the other option, but Homebrew installs
the `.dylib` next to each `.a`, Apple's linker takes the `.dylib`, and libtiff's
dependencies would have to be listed by hand. The script refuses to pack anything that
still loads from outside the bundle and the system.

**Signing is ad hoc by default.** Editing a Mach-O file voids its signature, and Apple
Silicon won't run unsigned code, so every file is signed again. A Developer ID and
notarization need the owner's Apple account; `CODESIGN_IDENTITY` takes the certificate,
and notarizing is left to the owner.

**The oldest macOS it runs on is Homebrew's.** Homebrew's bottles are built for the
macOS they're installed on (15.0 here), and the newest minimum among the files is the
tarball's; the script prints it. Supporting older versions would mean building the
image libraries with an older `MACOSX_DEPLOYMENT_TARGET`.

**The script was checked with a stand-in for Microsoft's release.** GitHub's
microsoft/onnxruntime wasn't reachable from the session, so `ONNXRUNTIME_ROOT` was put
together from the PyPI wheel's `libonnxruntime.1.32.0.dylib` (install name
`@rpath/libonnxruntime.1.dylib`, with symlinks for that name and `libonnxruntime.dylib`)
and Homebrew's 1.32.0 headers. Unpacked into an empty folder and run with an empty HOME
and no Homebrew on PATH, the tarball loaded only its own and the system's libraries
(`DYLD_PRINT_LIBRARIES`) and cut out a 3000x3000 JPEG with the lite model.

## 2026-12-06, Refinement on real photos

**The guided filter feathered dark edges.** On the owner's seven photos (dark leather
against dark stages and crowds), `--refine full` with the spec's start values
(r_1024 = 8, eps = 1e-4) left 2 to 4 times as many partly transparent pixels as
`--no-refine`, up to 28% of the subject's area. Where subject and background are the
same color the guide has nothing to fit, a goes to 0, and the filter just box-blurs A0
twice; at r_1024 = 8 that's a ramp about 100 px wide on a 3072 px photo. eps = 1e-4 is
also bigger than the guide's variance in dark areas, which pushes a toward 0 there too.
Where the filtered output looked better, in hair, it was mostly blur fusion's colors:
`--no-refine` keeps the source colors, which carry the background's tint.

**r_1024 = 2 and eps = 1e-5 are the new defaults.** The spec's tuning grid hasn't run on
a dataset yet, so `params.json` still held the start values. On the seven photos, r = 2
and eps = 1e-5 brought the partly transparent area down to 4.6 to 9.5% (`--no-refine`:
4.3 to 8.1%) and kept the hair colors clean. r = 8 does separate single stray hairs a
little more crisply in front of a contrasting background, but not by enough to pay for
the dark edges. The tuning grid includes both values and should confirm or replace this
once it runs.

**The fallback to the plain upsampled alpha.** Each window also gets the R^2 of its
linear fit, (a . cov(I, p) + 1e-6) / (var(p) + 1e-6) clamped to [0, 1], box-filtered and
upsampled like a and b, and the output is w * filtered + (1 - w) * plain with
w = clamp((R^2 - 0.3) / 0.5, 0, 1). The 1e-6 makes windows with flat alpha count as
explained without a threshold that C++ and NumPy could land on different sides of.
It costs a fourteenth box mean (p^2) and a fifth coefficient plane. On the photos it
took pic2's band from 7.0% to 5.7% and cleaned up the crowd behind pic3's arm. It's on
by default (`fallback`, `fallback_low`, `fallback_high` in params.json), and the Python
reference does the same, operation for operation; the `alt` golden params turn it off so
both paths are checked. `tune.py` uses whatever params.json says rather than searching
it.
A cascade (r = 2 with fallback as the base, r = 8 only where its own fit is good) was
tried and didn't bring back r = 8's strands, so it was dropped.

**`--refine colors`.** Blur fusion doesn't depend on the guided filter, so `--refine`
now has three modes: `full` (filter and estimated colors), `colors` (plain upsampled
alpha with estimated colors) and `none` (plain alpha and source colors, what
`--no-refine` always did; the flag stays as an alias). In `colors` the alpha is exactly
`none`'s, and opaque pixels still keep the source colors bit for bit.

**The soft pass for hair.** Checking pic2 and pic7 afterwards showed one regression:
over a light background, the top of pic2's gray hair (shot against black) had dark
blotches between the outer strands that the old r_1024 = 8 output didn't. The model
leaves a soft blob there, and a 2-pixel window is too small to pull strands out of it.
At r = 8 the filter does it well (median R^2 0.88 there), but r = 8 everywhere softened
hard lines again. The two cases can be told apart from the model's own alpha: on a
crisp line it goes from 0 to 1 in a pixel or two, in hair it leaves a wide area in
between. Within 6 model pixels, the fraction of model pixels strictly between 0.05 and
0.95 had medians of 0.18 to 0.31 at the photos' hard edges (90th percentile at most
0.38) and 0.51 to 0.62 in hair. So:

- The main pass stays r_1024 = 2 with the R^2 fallback.
- A soft pass runs at `soft_radius_1024` = 8 with its own `soft_eps` = 1e-4. Its gate
  is the guide's contrast (tr Sigma, ramping over [0.003, 0.03], so dark-on-dark
  windows fall back to the plain alpha) times a band weight that keeps it within
  `band_radius` = 3 model pixels of where 0.02 < A0 < 0.98, easing off over 3 more (so
  it can't copy background texture into confident background, as r = 8 did into
  pic3's crowd).
- The two are blended by the softness weight: the fraction above mapped from
  [0.3, 0.5] to [0, 1], on the model's 1024x1024 grid, upsampled like A0. Where nothing
  is soft the soft pass is skipped.

The first version of the soft pass still left black in pic2's hair that the original
r = 8, eps = 1e-4 output didn't: 1476 pixels in the hair crop that were darker than
0.12 yet more than 0.15 opaque, against the original's 850. Three things added to it.
eps = 1e-5 lets the fit use the faint color differences in the black background to
reproduce the model's blob (the soft pass alone, ungated: 1294); eps = 1e-4 keeps the
fit to brightness, where dark means transparent (850). An R^2 gate in the soft pass
added 88 more by mixing in the blob where the fit was merely good, and contrast and
the band already cover what it was there for, so the soft pass has no R^2 gate. And a
second box filter on the softness weight kept it below 1 at the outer strands, which
let about 20% of the main pass back in; without it the dark count is 931. None of
these changed the hard edges: every photo's partly transparent area stayed at or below
the first version's.

On the seven photos this keeps the main pass's hard lines (partly transparent area 4.1
to 9.5% of the subject, against 4.0 to 8.9% for the main pass alone, 3.5 to 8.0% for
`--no-refine` and 5.2 to 14.4% for r = 8 with R^2, contrast and band gates everywhere)
and the soft pass's clean hair. `tune.py` recomputes the soft pass for every (s, r, eps)
in its grid although it only depends on s, which doubles a tuning run's filter time. The
thresholds were picked by looking at these seven photos, so they're the first thing
`tune.py` should check on a dataset. The 0.02/0.98 and 0.05/0.95 cut-offs are fixed;
the radii, soft_eps and the contrast and softness ranges are in params.json. The soft
pass costs a second filter pass and, at full size, a second float alpha buffer
(200 MB at 50 MP).

## 2026-12-10, Desktop app, phase 1: the in-memory API

**The app gets a library API, and the CLI shares its steps.** A program that shows the
result before saving it can't use `process_file`, which streams from file to file. The
new `include/bgremove/remover.hpp` splits the work in two: `Remover::analyze` decodes
an image and runs the model, keeping the session warm between images, and returns a
`Matte` (the decoded source and the model's 1024x1024 alpha); `cutout` refines and
composes it into an in-memory `Image`, and `save_cutout` writes that. Refining again
in another mode or bit depth only needs the matte, not the model. The CLI's
`prepare`/`finish` now go through the same decode, model input, output layout, output
spec and write steps (`src/steps.hpp`), so the two can't drift: saving a cutout gives
the bytes the CLI writes. A test checks this without the model on the golden refine
images for every format, depth, mask and refine mode, and one with the model checks it
against the `bgremove` binary on real images.

**A cutout keeps the source's EXIF as found**, like a decoded `Image`, and saving sets
its orientation to 1, as the CLI does. Saving a 16-bit cutout as WebP is refused
(`Error(Output)`, from the writer) rather than converted; to get 8 bits, cut out again
at 8 bits, which is what the CLI's `--format webp` does too, so the bytes still match.

**Cancelling is a flag any thread can set.** `analyze` checks it between stages and
during inference through a watcher thread that sets ONNX Runtime's terminate flag, so
the run stops at its next node; `cutout` checks it between 256-row strips. Both throw
`Cancelled`, which isn't an `Error` because it has no exit code. A run that's been
terminated leaves the session usable: with the model, cancelling a quarter of the way
in stopped well before a full run's time, and the next run's alpha was identical to an
uncancelled one.

## 2026-12-10, Desktop app, phase 2: the window

**Qt 6 Widgets, behind `BGREMOVE_GUI` (off by default).** The app is one window that
shows one image, which Widgets does with less machinery than QML, and it keeps the app
in C++ like the rest. CLI builds never need Qt; on macOS it's Homebrew's `qtbase`
(6.12.1), which has Widgets and `macdeployqt` without the rest of Qt. The window's code
is a static library, `bgremove_gui`, so the tests can drive it without the app bundle.

**One worker thread owns the model.** `Worker` lives on a `QThread`, holds the
`Remover`, and does everything slow: checking and loading the model, analyzing, cutting
out, building the preview, saving. The window calls it with queued calls and hears back
through signals, so it never blocks. Each image is a numbered job; `Worker::begin(job)`,
called on the window's thread, raises the cancel flag at once, so a newer image stops
the one running and the window ignores results from older jobs.

**The preview is a separate, smaller copy.** The full-size cutout at the source's depth
is what Save writes; the window shows an 8-bit copy at most 4096 pixels on its long
side, scaled premultiplied (so transparent pixels don't darken the edges) and converted
to sRGB from the source's ICC profile when it's an RGB profile Qt can read, so Display
P3 photos look right. Saving a 16-bit cutout as WebP cuts out again at 8 bits, as the
CLI does.

**The model is found, then checked once.** In order: `BGREMOVE_APP_MODEL` (development
and tests, unchecked), the copy bundled with the app, then the user's model cache. A
bundled or cached file's SHA-256 is checked against `tools/MODEL.lock` and remembered in
the app's settings by path, size and modification time, so the 929 MB file is hashed
once, not on every launch.

**No source preview while the model runs.** The window shows the file name and the
stage instead of the image. Showing the source would mean decoding it a second time in
the window (Qt can't read every format and bit depth the decoder does) or splitting
`analyze` further; neither seemed worth it for the few seconds it takes.

**Memory.** With the session kept warm the app sat at about 4.5 GB after a 1920x1280
photo, much of it ONNX Runtime's arena. That's a follow-up: turning the arena off or
shrinking it should help, but it affects the CLI's speed too and needs measuring.

**Checked without a screen.** `tests/test_gui.cpp` (Qt Test, `QT_QPA_PLATFORM=offscreen`,
needs the model) opens images the way a drop does, waits for the cutout, saves it and
compares the file with the `bgremove` command's output for the same image (identical for
a rotated JPEG and a 16-bit Display P3 PNG), and checks that an image opened mid-run
replaces the one before it. `BGREMOVE_GUI_SNAPSHOT_DIR` saves a picture of the window
for each image. The real app was launched on a photo from the build tree and ran, but
the terminal can't capture the screen, so the pictures come from the offscreen test.

## 2026-12-10, Desktop app, phase 3: packaging

**`macdeployqt` bundles, the script checks.** `tools/package_macos_app.sh` lets Qt's
`macdeployqt` copy Qt and every non-system library into the app, which it does for
ours too (ONNX Runtime, the image libraries), then trusts nothing: every reference in
every Mach-O file has to resolve inside the app or to the system, search paths that
lead outside it (the build's ONNX Runtime folder, `/opt/homebrew/lib`) are removed,
and the app is run once. Its `--check IMAGE OUTPUT` mode cuts out an image and saves it
through the same window code as a drop, with problems on stderr instead of dialogs
(`MainWindow::set_dialogs`); the script runs it under an empty `HOME`, so the model
cache isn't there and the bundled model has to be found, and fails if dyld loaded
anything from outside the app. dyld reports real paths, so the staging folder's real
path (`/private/var/...`) is what's compared.

**Microsoft's ONNX Runtime release, not Homebrew's.** It's faster (DECISIONS, phase 2)
and a single library, where Homebrew's pulls in abseil, protobuf, onnx and re2. The app
and the CLI built on it give identical files; against the CLI built on Homebrew's,
alpha differed by at most 1 in 65535 on 0.003% of pixels of a test image. Its `lib/`
has an unversioned full copy, `libonnxruntime.dylib`, that nothing loads, so the CLI's
install rule now only takes the versioned names. `find_library` cached the library
from whichever `ONNXRUNTIME_ROOT` was configured first, so it's now found again on
every configure.

**What Homebrew's Qt brings.** QtCore links OpenSSL and QtGui links QtDBus and D-Bus,
so they're in the app though it never uses the network; avoiding them would mean
building Qt. Qt's image plugins are removed. Each bundled library's license files are
copied from its Homebrew formula into `Contents/Resources/licenses/`, resolving
aliases like `openssl` to `openssl@4` so nothing is copied twice, and packaging fails
if a library has none. Qt's formula has no license file, so the LGPL-3.0 and GPL-3.0
texts are in `tools/licenses/`. `THIRD_PARTY_NOTICES.md` lists what the app adds.

**The minimum macOS comes from the files.** The libraries are Homebrew's bottles for
this Mac's macOS (15.0), so the app can't run on older versions; the script writes the
newest minimum among its files into `LSMinimumSystemVersion`, so an older Mac says so
instead of failing to launch. The template's 13.0 is only a floor.

**Ad hoc signing; Gatekeeper refuses it.** `codesign --verify --deep --strict` passes,
but `spctl` rejects an app that isn't signed with a Developer ID and notarized, so a
downloaded copy needs Open Anyway in System Settings › Privacy & Security, or its
quarantine flag cleared. `CODESIGN_IDENTITY` signs with a certificate and the hardened
runtime instead; notarizing is the next step after that.

**`.dmg` as ULFO (LZFSE)**, which compresses the model to about half: the image is 570
MB for a 986 MB app.

**The shared shell functions** (`tools/macos_lib.sh`) are used by both packaging
scripts. POSIX `sh` functions share their caller's variables, and the first version's
`out=` overwrote the scripts' output folder, so the library's own variables start with
`macos_lib_`.

## 2026-12-10, Desktop app, phase 4: tests and docs

**The GUI test is a ctest test like the model tests.** It's registered as `gui` when
the app is built and the model is configured, needs the `golden` fixture for its
images, and runs offscreen with `BGREMOVE_APP_MODEL` pointing at the test model. The
window's dialogs are off (`set_dialogs(false)`), so failures can be tested: a modal
dialog offscreen would wait for a click that never comes.

**What it covers** beyond opening and saving like the CLI: a 16-bit image saved as
WebP matches the command's 8-bit WebP byte for byte; a name without a format it writes,
or a folder that doesn't exist, is refused and leaves no file; an unsupported, truncated
or missing file fails and puts the window back to waiting with nothing to save; a
folder is refused before anything starts, so the cutout being shown stays; an image
opened while the model is still loading (the Dock-drop-at-launch case) opens when it's
ready; a model file ONNX Runtime can't parse is reported, and opening an image
afterwards doesn't wait for it; and the app's `--check` mode gives the command's exit
codes (0, 2, 3, 4 and 5) and file. Each test sets up the state it needs (a cutout to
save, say) instead of relying on the one before it, so any of them can run alone; rows
for the same image reuse its cutout rather than run the model again. The suite takes
about two minutes on this Mac's CPU.

**Two of the cases guard bugs found in phase 3's review**: `--check` on a folder hung,
because the failure came before the event loop started and `QApplication::exit` does
nothing then, so the open is now queued; and a save to a name without a format failed
silently, so it now says which formats it writes.

## 2026-12-10, Desktop app: zoom and pan

**It zooms like Preview.** The view starts fitted (never past 100%, so small images
aren't blown up) and zooms around the pointer with a pinch or ⌘-scroll, pans with
scrolling or a drag, and toggles between fit and 100% on a double-click or a trackpad's
smart zoom (200% for an image that already fits at 100%). The View menu has Zoom In and
Out (×1.25, ⌘= as well as ⌘+), Actual Size and Zoom to Fit, and the status bar shows the
scale. 100% is one image pixel per point, as in Preview, so on a Retina screen it's two
device pixels per image pixel. Zooming out past the fit snaps back to it, and a fitted
image refits as the window resizes; zoomed in, panning stops at the image's edges, and
an axis on which the image is smaller than the window stays centered. The most is 3200%.
`ImageView` is a plain `QWidget` that paints the visible part itself rather than a
`QGraphicsView` or a `QScrollArea`: the behavior above is a few dozen lines, and those
would bring scroll bars and their own idea of zooming to fight.

**The window keeps a full-size 8-bit copy as well as the small one.** Zooming in is for
checking edges and hair, which the 4096-pixel preview can't show on a larger photo, so
`Preview` now holds `full` (the cutout's size, premultiplied sRGB) and `small` (the
phase 2 preview, or `full` itself when that's no bigger). Painting picks `small` while
it has at least one pixel per device pixel and `full` past that, and draws only the
visible rectangle, so a zoomed-in repaint costs no more than a fitted one. The price is
memory: 4 bytes a pixel, about 50 MB for a 12 MP photo and 256 MB at 64 MP, on top of
the cutout Save writes. Building it on demand when you first zoom in would save that,
but would put a pause in the first zoom on a big photo; the worker already builds it
off the window's thread.

**Sharp pixels from 200%.** Below two device pixels per image pixel the image is drawn
smoothed; from there on it's drawn with nearest-neighbor, so individual pixels show as
squares, which is what you want when judging an edge.

**Tested without a screen.** The GUI tests drive a bare `ImageView` with made-up
previews (no model): the fitted scale, zooming keeps the image point under the pointer
fixed, zooming out past the fit and in past the maximum clamp, panning stops at the
corners, double-click toggles (and goes to 200% for a small image), and zoomed in on an
8000-pixel image of one-pixel black and white stripes, the window shows the stripes,
which the small copy (uniform gray in the test) can't.

## 2026-12-10, Brush edits, phase 1: the library

The app will get Erase and Restore brushes, like remove.bg's: paint over the cutout to
take away what the model kept or bring back what it dropped. Plain brushes first (no
snapping to edges), edits only for the session, app only, not the CLI. This phase is
the library side.

**Edits are a layer on the refined alpha, not a hint to the model.** BiRefNet can't
take hints, so nothing runs the model again. `Edits` (`include/bgremove/edits.hpp`)
holds two 16-bit values a pixel, how much of the alpha the strokes replace and what
they replace it with (premultiplied), so the edited alpha is `alpha * (1 - cover) +
fill`. Painting a stroke with coverage c and target t (0 for Erase, 1 for Restore) is
`cover += c * (1 - cover)`, `fill = fill * (1 - c) + t * c`, so strokes stack in
order and the last one wins where both are at full strength. A stroke's coverage is
the brush profile at each pixel's distance from the whole path (full strength out to
hardness x radius, then a smoothstep to 0 at the radius, over at least a pixel), so a
stroke that crosses itself doesn't build up; separate strokes do. Where nothing's
painted the alpha is untouched, bit for bit. The layer costs 4 bytes a pixel from the
first stroke on, nothing before. Points closer than a quarter of the radius to the last
one kept are dropped, so a slow drag that reports every pixel doesn't cost a segment
each; on a curve no tighter than the brush that moves the path by under a hundredth
of the radius.

**Where they go: after the guided filter, before the source's alpha and snapping.**
Then Restore can't bring back what the source itself has transparent (an RGBA input),
and blur fusion estimates colors from the edited alpha, so a restored strand of hair
gets foreground colors, not the background's. So `refined_alpha` is now
`filtered_alpha` plus that last step, and the render does the last step per strip.

**An `EditableCutout` keeps the filtered alpha and renders strips again.** Rendering
already went in 256-row strips, each blur-fusing its rows plus a halo of
max(blur sizes) rows above and below (90 rows with the defaults), so a change to the
alpha in rows [y0, y1) can only change the strips whose halo reaches those rows.
`render()` became a `Renderer` that refines once and can render any range of strips,
with or without edits; `cutout()` and the CLI use it for the whole image, as before.
`EditableCutout::update(edits)` compares the new edits with the ones it has row by row,
renders the strips those rows reach, and returns the rows it rewrote, for the window to
redraw. It takes the whole new edits rather than a stroke so undo is just going back
to earlier edits, and it finds what changed itself rather than trusting the caller. A
cancelled update remembers the strips it may have left half done and renders them in
the next update, whatever that one's edits. It keeps the filtered alpha, 4 bytes a
pixel, on top of the cutout.

**Fast enough to update when a stroke ends.** On a 3072x2125 photo the first render
took 133 ms and an update 25 to 40 ms for strokes of radius 15 to 250; the same photo
upscaled to 6000x4150 took 431 ms and 48 to 57 ms (a full cutout with the same edits,
412 ms). Painting a stroke into the layer takes a few milliseconds.

**Tested without the model** on the golden refine images (8-bit, 16-bit, gray and
RGBA): no edits, or empty ones, give the same bytes as before; after strokes, a soft
restore across the edge, repeating the same edits, undoing one stroke and undoing all,
an `EditableCutout` is byte for byte `cutout()` with the same edits, and outside the
rows it reports nothing changed; erased pixels come out transparent and restored ones
as opaque as the source allows; mask-only and unrefined cutouts (no halo) work the same;
an update cancelled partway (from another thread, at a growing delay until one lands
partway) is caught up by the next one; and edits of the wrong size are refused. The
brush itself has tests of its own (`tests/test_edits.cpp`): what full strength and the
soft edge do, that a stroke covers its whole path and nothing outside the rectangle it
returns, that it doesn't build up on itself, that the last stroke wins, and that bad
radii, hardness and points are refused. Breaking the halo in `strips_reading`, or the
catching up after a cancel, fails the tests.

## 2026-12-10, Brush edits, phase 2: the window

**Tools in a toolbar and the Edit menu.** Pan (H), Erase (E) and Restore (R), and a
brush-size slider with `[` and `]`. With a brush, dragging paints; scrolling, pinching
and holding Space still pan and zoom, and double-click paints a dab rather than zooming,
so quick dabs don't jump the view. The size is a diameter in screen points (2 to 500, on
a log slider), turned into image pixels when a stroke starts, so zooming in gives a
finer brush, as in other editors. The hardness is fixed at 0.5: soft enough for hair,
and one less control; it's easy to expose later. While restoring, the original shows at
30% behind the cutout, so you can see what there is to bring back, which costs a second
full-size preview (4 bytes a pixel).

**The window owns the strokes; the worker renders them.** The window keeps the list of
strokes and the undone ones for Redo. Every change (a stroke growing, a new one, an
undo) sends the whole list to the worker, numbered; the worker skips any that a newer
one has replaced before it got to them, the way it skips superseded images, but doesn't
stop one it's rendering, since each takes tens of milliseconds and showing them as they
come is what makes painting look live. So a stroke shows as a tinted band at once (the
view draws the path itself) and as rendered edges and colors as the worker catches up,
several times a second on a 25 MP photo. The worker keeps every stroke but the last
painted (by stroke id), so a growing stroke or a new one only paints itself, and an undo
paints the list again from the start, a few milliseconds a stroke. Undo is a list of
strokes, not `QUndoStack`: there's one kind of change, and sending the list is the
command.

**Only the changed rows come back.** `EditableCutout::update` says which rows it
rendered; the worker turns those into a `PreviewPatch` (the full preview's rows, and the
small copy's rows they reach), and the view paints them into its copy. On a 6000x4150
image a 768-row patch takes 9 ms. For the small copy to patch exactly, it's now made by
a box filter of our own rather than `QImage::scaled`: scaling a band on its own with Qt
came out up to 99 levels off at the band's edges on a noisy test image, because Qt
places a band's rows by the band's own scale; with the box filter, rows made from a band
are the same as the whole image's, and the tests require that.

**The worker holds the cutout being edited, the view its preview.** `Result` is now
just the job, the path, the matte and the time; the worker keeps an `EditableCutout` of
the latest result and saves from it, so a save, queued after the edits before it, has
all of them. WebP from a 16-bit image cuts out again at 8 bits with the edits. The
previews go to the window alongside the result rather than in it, so the view, which
patches the cutout's, holds the only copy; kept in the shared `Result` as well, the
first patch would have copied the whole preview and kept both (about 100 MB at 25 MP).

**Unsaved edits are asked about.** The window counts as modified (the dot in the close
button) when its strokes aren't the ones in the last saved file, so undoing back to
what was saved counts as unmodified. Opening another image or closing the window asks
Discard or Cancel then; with dialogs off (`--check`, tests) it doesn't ask. Each save
remembers its job and strokes, so one that finishes after another image has opened
doesn't mark the new image as saved (or, as the first version did, as edited).

**Tested offscreen with the model**: Erase and Restore strokes dragged with mouse
events, saved as PNG from an 8-bit JPEG and a 16-bit PNG and as WebP from the 16-bit
one, give the library's `cutout()` with the window's strokes byte for byte, and differ
from the unedited file; undoing everything gives the command's file again and clears the
modified state, and Redo brings the stroke back; another image drops the edits, and a
save still going when it opens doesn't mark it modified; the checked tool follows the
view's. Without the model: a brush drag gives one stroke of the
right radius in image pixels without panning, Space-drag pans instead, double-click
dabs; and patches give exactly the rows a new preview would, with and without a small
copy. The suite now takes about four minutes.
