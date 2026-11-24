# Kickoff: `bgremove` Phases 4 and 5 (GPU speed, then packaging)

You're picking up a project that is three phases in. `bgremove` is a local
command-line tool that removes image backgrounds: BiRefNet at 1024x1024 through
ONNX Runtime, then a fast guided filter and blur-fusion foreground colors at full
resolution in C++. Phases 1 to 3 were built and tested on a MacBook, CPU only. This
machine has the GPU, so Phase 4 (speed) happens here, then Phase 5 (packaging).

The spec at the bottom of this prompt is the source of truth. The owner keeps this
prompt as a local file. Don't copy it into the repo, move it, edit it or add it to
`.gitignore`.

The owner writes C++ by preference and cares about performance. Prefer simple,
measurable, fast code over abstraction.

## Where you are running

- Arch Linux, x86_64, with an NVIDIA RTX 4070 (12 GB, sm_89). Confirm with
  `uname -m`, `nvidia-smi` and `nvcc --version` before anything else, and note
  the driver, CUDA and (once installed) TensorRT versions in your first report.
- Native dependencies come from pacman (or the AUR where pacman has nothing):
  CMake, Ninja, pkgconf, libjpeg-turbo, libspng, libwebp, libtiff, lcms2,
  googletest, Python 3.12, and CUDA, cuDNN and TensorRT for Phase 4. Record the
  exact package names and versions in the README. Don't vendor large dependencies.
- ONNX Runtime has to come with the CUDA and TensorRT execution providers. Either
  an Arch package, if one exists with both, or Microsoft's prebuilt GPU release
  (`onnxruntime-linux-x64-gpu-<version>`) unpacked outside the repo. CMake
  currently finds ONNX Runtime through pkg-config (`libonnxruntime`), so add a way
  to point it at an unpacked release (for example an `ONNXRUNTIME_ROOT` cache
  variable). Use 1.32.x to match the Mac build if you can; if you can't, say so.
- Python: a venv at `.venv` with python3.12 and `tools/requirements.txt`. On Linux
  the default PyPI `torch==2.15.0` wheel is the CUDA build. Reference outputs must
  stay FP32 on CPU. Don't change the pins without saying why.

## Getting the model onto this machine

`work/` is git-ignored, so the exported model isn't in the repo. The owner will
copy `work/models/birefnet_general_1024.onnx` over from the Mac. Check that its
SHA-256 matches `onnx_sha256` in `tools/MODEL.lock` before you use it.

Don't re-export it here and update the hash yourself. A Linux export may not be
byte-identical to the Mac one. If you have to re-export, stop and ask the owner
first. Weights are pinned in `MODEL.lock` (`hf_revision`), and every Python load
uses that revision.

## What already exists

Read `README.md` and `docs/DECISIONS.md` first. The decisions file explains a lot of
choices that look odd without it. In short:

- **Python reference (`tools/`):**
  - `common.py` handles decoding and the model contract.
  - `infer_ref.py` writes FP32 A0, cached by file SHA-256 under `work/a0_cache/`.
  - `refine_ref.py` is the reference refinement.
  - `metrics.py`, `eval.py`, `tune.py` and `make_manifest.py` handle evaluation and
    tuning.
  - `export_onnx.py` uses native opset-19 DeformConv; its parity check is in there
    too.
  - `make_golden.py` writes the golden data for the C++ tests.
  - `parity_cpp.py` checks that metrics are within 1% of Python.
  - `scale_test.py` runs 1, 12 and 50 MP timings and checks peak RSS.
- **C++ (`include/`, `src/`):**
  - decoders for JPEG, PNG, WebP and TIFF, with EXIF and ICC;
  - a resampler that matches PIL bit for bit, and LittleCMS conversion of the model
    copy to sRGB;
  - an ONNX Runtime session on the CPU provider only;
  - the fast guided filter and blur fusion, matching `refine_ref` to 4.8e-7;
  - streaming PNG and TIFF writers and a WebP writer;
  - a single-file CLI with the spec's exit codes.
- **Tests:**
  - `ctest` runs the GoogleTest suite. Its first test, `golden_data`, writes
    `build/golden/` from the Python reference.
  - `bgremove_model_tests` is only built when the model file is present.
  - `python -m pytest -q` runs the Python tests.
  - libFuzzer targets per decoder are built with `-DBGREMOVE_FUZZ=ON`.
- **Mac numbers for comparison:**
  - 12 MP took 10 s in total on CPU, 8 s of it inference.
  - Peak RSS at 50 MP was 4.0 to 4.4 GB, almost all of it ONNX Runtime.
  - Homebrew's ONNX Runtime was about half the speed of Microsoft's build.
  - The C++ A0 was within 5.9e-5 of PyTorch.

Things that are Mac-specific or may behave differently here:

- **Fuzz targets** link with `ld64.lld` on macOS only. On Linux the normal clang
  toolchain should work.
- **Display P3 profile:** `make_synthetic.py` and `make_golden.py` read it from
  `/System/Library/ColorSync/...` and fall back to an sRGB profile elsewhere. The
  P3-specific checks will then be exercising sRGB; say so in the report rather than
  hiding it.
- **Bit-exact library behavior:**
  - The decode tests expect bit-exact agreement with Pillow. That held on the Mac
    because Homebrew and Pillow's wheels had the same libjpeg-turbo (3.2.0), LittleCMS
    (2.19) and libwebp (1.6.0).
  - If Arch ships different versions and a test breaks for that reason, find out
    exactly why and report it.
  - Don't loosen the tolerance. The spec's tolerances stay as they are. Tightening
    "exact" back to the spec's own numbers is the owner's call, not yours.

## How we work: one phase at a time

- You write and edit files, run builds and run tests. **You never run `git add`,
  `git commit`, `git push`, `git stash`, `git reset` or any other command that
  changes git state.** Read-only git commands (`git status`, `git diff`, `git log`)
  are fine.
- Work on exactly one phase, then stop. At the end of a phase, run every check for
  it, give the phase report (below), and wait. The owner reviews, commits, and
  tells you to start the next phase.
- Within a phase, the milestones run in order and each ends with a check you
  actually run. If a check fails and you can't fix it, stop there and report rather
  than moving on.
- Don't start work from a later phase early.

**This session is Phase 4: milestones M7 to M11 below.** Phase 5 (M12 to M14) is
described so the owner can hand it to you next; don't start it until told to.

## Phase 4: speed

### M7. Bring-up on Linux (CPU)

- Install the dependencies, create the venv, get the model as described above.
- Build from a clean `build/` and run everything that passed on the Mac:
  - `cmake -G Ninja -B build && ninja -C build && ctest --test-dir build`, with the
    model tests;
  - `python -m pytest -q`;
  - `tools/export_onnx.py --parity-only`;
  - `tools/parity_cpp.py` on a fake manifest (`make_manifest.py fake work/fake --count 6`);
  - `tools/scale_test.py`;
  - the fuzz targets, briefly.
- Keep the build warning-free with GCC as well as Clang, if GCC is the default
  here.
- **Check:** every one of those passes on CPU. Anything that doesn't is explained
  down to its cause, as described under "Mac-specific" above.

### M8. CUDA and TensorRT execution providers

- Add `--device auto|cpu|cuda|tensorrt|dml` as in the spec.
  - `auto` tries TensorRT, then CUDA, then DirectML, then CPU, and logs the one it
    picked.
  - DirectML is Windows-only; here it just has to fail cleanly with exit 4.
  - Use `BGREMOVE_ENABLE_CUDA` and `BGREMOVE_ENABLE_TENSORRT` (already in
    `CMakeLists.txt`, unused so far) to compile the providers in.
- Keep deterministic compute on where the provider supports it. Input and output
  tensor names still come from the session.
- **TensorRT engine cache:**
  - It lives in the model cache directory (`$XDG_CACHE_HOME/bgremove/models`), as
    the spec says.
  - Its file names must change when the model hash, the TensorRT version, the GPU or
    the precision changes.
  - The first run builds the engine and later runs reuse it. Report how long the
    build takes.
- **Watch the graph partitioning.** BiRefNet has deformable convolutions, and
  TensorRT may not take the `DeformConv` node, so the graph could split into many
  subgraphs. Log how many nodes land on each provider. If DeformConv ends up on the
  CPU, measure what that costs before deciding anything. The spec's risk list falls
  back to libtorch if ONNX Runtime can't get there; don't start down that road
  without asking.
- **FP32 on the GPU first.** A0 from CUDA and from TensorRT has to be within 1/255
  mean and 4/255 max of the Python reference on the golden images. That's the same
  test as `Model.AlphaMatchesPythonReference`, so parameterize it by device.
- **Determinism:** two runs on the same provider give byte-identical output (the
  spec's requirement). If a provider can't do that with its documented settings,
  report it with evidence.
- **Check:** the FP32 parity and determinism tests pass on CUDA and TensorRT, and
  `--device auto` picks TensorRT and says so.

### M9. FP16

- TensorRT: the FP16 flag on the provider. CUDA: an FP16 copy of the model with
  FP32 inputs and outputs, made by a script in `tools/` with its SHA-256 recorded
  in `MODEL.lock` (for example `onnx_fp16_sha256`).
- The spec allows FP16 only after a parity check: FP16 MAD within 2% of FP32. MAD
  is the matting metric against ground truth, so this needs a manifest with ground
  truth. Use the D646 test split if `$BGREMOVE_DATA` exists here. Otherwise use the
  fake manifest, and say clearly that the real check is still to do.
- Also report the raw FP16 vs FP32 A0 differences (mean and max).
- **Check:** the FP16 MAD check passes on whatever data you had, and the report says
  which data that was.

### M10. Faster refinement and output

- **Measure before changing anything.** `--timings` breaks out decode, preprocess,
  model load, inference, alpha, foreground and compose+encode. At 12 and 50 MP on
  the GPU, find out which stages matter.
- Then use SIMD and better threading where the numbers say so. Candidates include:
  - the box blur and the guided filter's full-resolution pass;
  - compose;
  - the resampler;
  - PNG encoding. Homebrew's libspng used the system zlib; building against
    zlib-ng is one option, so measure it.
- **The golden tests are the safety net.**
  - The C++ refinement currently matches `refine_ref` almost bit for bit, and the
    spec's bound is alpha within 1/255 mean.
  - If a vectorized version changes the last bits, that's fine within the spec. Say
    which tests went from exact to within-tolerance, and by how much.
  - Don't make a test pass by loosening it.
- Hot loops: no per-pixel allocation, no virtual calls, contiguous row-major
  buffers, work split into row strips.
- **Check:** `scale_test.py` shows the improvement stage by stage, and all tests
  still pass.

### M11. Batch processing with decode overlapped with inference

The spec puts "batch decode overlapped with inference" in Phase 4 and batch mode
itself in Phase 5. The overlap only makes sense inside batch mode, so build the core
here:
- a directory as INPUT, with `-o` as an output directory;
- one ONNX Runtime session for the whole run;
- the next image decoded (and its model input prepared) while the current one is
  on the GPU.

Leave the rest of the batch user experience for M13: `--recursive`, the summary,
exit code 1. Record that split in `docs/DECISIONS.md`.

- **Memory:** keep it bounded, with at most one image decoded ahead.
- **Timing:** measure throughput on a folder of 12 MP images against running them
  one at a time.
- **Check:**
  - 12 MP median of 10 runs under 3 s on the 4070, not counting session creation or
    the engine build. Measure on a warm session.
  - CPU under 30 s.
  - VRAM under 6 GB on a 50 MP image, measured properly (NVML, or ONNX Runtime's
    own allocator stats). Say how.
  - Peak RAM under 8 GB at 50 MP.
  - The batch run gives byte-identical outputs to single-file runs.

**End of Phase 4.** Run every Phase 4 check again from a clean `build/` and give
the phase report: the table of timings (CPU, CUDA FP32, TensorRT FP32, TensorRT
FP16), VRAM and RAM peaks, the engine build time, provider partitioning, and
FP16 parity. Then stop.

## Phase 5: packaging (only after the owner says to start it)

### M12. `download-model`

- `bgremove download-model [general|lite]`:
  - fetches the ONNX file into the model cache directory;
  - checks the SHA-256 against `MODEL.lock`, and keeps no file whose hash is wrong;
  - prints progress, and resumes or restarts cleanly after an interrupted download.
- The URL is set at build time (a CMake cache variable). **Ask the owner where the
  files will be hosted.** Don't invent a URL, and don't upload anything anywhere.
- **Network access:** the spec allows it only in this command. Make sure no other
  code path can reach the network, and test it by running the test set with
  networking off.
- **The lite model:** pin `ZhengPeng7/BiRefNet_lite` the same way as the general
  one (revision, training sets, export, parity, hash in `MODEL.lock`), on CPU first.
- A cached model with a bad hash is refused. `--model PATH` skips the check, as it
  already does.
- **Check:**
  - a download from the real URL into an empty cache works, and its hash is
    verified;
  - a corrupted cache file is refused with exit 4;
  - a run with the network off still works.

### M13. Batch mode, finished

- On top of M11's batch processing:
  - `--recursive`, mirroring subfolders under the output directory;
  - existing outputs skipped unless `--overwrite`;
  - continue after a failed file;
  - a summary at the end;
  - exit code 1 if any file failed, 0 if all succeeded or were skipped.
- **Check:** CLI tests for each of those, including a folder with a corrupt file
  in it.

### M14. Packaging

- `cmake --install` installs the binary, and whatever ONNX Runtime and provider
  libraries it needs, with working rpaths.
- A short script builds a release tarball for Linux. Windows and macOS packaging
  are open questions in the spec; **ask the owner** before doing either.
- **License notices**, gathered into one file:
  - BiRefNet (MIT); ONNX Runtime (MIT);
  - libjpeg-turbo, libspng, libwebp, libtiff, LittleCMS and zlib(-ng);
  - CUDA, cuDNN and TensorRT, if any of their libraries are shipped. Check their
    redistribution terms and report what they allow.
  - RMBG-2.0 is never shipped.
- **Final README:** install, `download-model`, single and batch use, every flag,
  the exit codes, and how to run the test set.
- **Check:** in a clean container (a fresh Arch or Ubuntu image with the NVIDIA
  container toolkit), following only the README:
  - install from the tarball;
  - `download-model`;
  - run the test set;
  - get the documented results with no manual steps.

**End of Phase 5.** Same as before: rerun everything clean, give the phase report,
and stop.

## Open items from Phase 1 (only if the owner asks)

These are blocked on datasets. If the owner puts them under `$BGREMOVE_DATA` on this
machine and asks:
- **Build the manifests** for D646, AIM-500 and AM-2k. Never P3M-500-NP; the pinned
  weights trained on it.
- **Cache A0** for those manifests.
- **Run `tools/tune.py`** on the 200-image D646 slice. That freezes `params.json`.
- **Run the comparison checks:**
  - `eval.py --with-baseline` on the test sets;
  - `export_onnx.py --parity-only` on 20 images;
  - `parity_cpp.py` on the D646 test split.
- **Ship the plain path if refinement doesn't win.** If refined doesn't beat
  `--no-refine` on test MAD and Grad, the spec says to ship the plain path, with the
  guided filter behind a flag.
- **Port multi-level foreground** only if the tuning decision rule picks it.

## Rules

- **The spec wins over your defaults.** If the spec is wrong or ambiguous, make the
  smallest reasonable choice, note it in `docs/DECISIONS.md` (date, decision,
  reason), and keep going.
- **Network only for downloads.** No network access in the C++ binary except
  `download-model`. Python tools may download weights only.
- **Output rules:**
  - Never write JPEG output.
  - Never premultiply alpha.
  - Never modify the decoded source buffer.
- **Tolerances come from the spec.** Every number in a test tolerance comes from the
  spec. Don't loosen a tolerance to make a test pass; report the failure instead.
- **Keep the tree clean:**
  - the build warning-free;
  - no stray scratch files;
  - no generated outputs outside ignored paths;
  - something the owner can commit as one coherent phase.
- **Match the existing style.** Write code, comments and docs that read like the
  rest of the repo:
  - plain names, short comments that say why rather than what, no boilerplate;
  - in `DECISIONS.md`, the same short-paragraph style as the existing entries.
  The owner reviews for this and has asked for cleanup passes twice already.

## Phase report (end of every phase)

Reply with:
- Each milestone in the phase, done or not, with the exact commands run for its
  check and their output.
- The list of files created or changed (`git status` output), so the owner can
  review before committing.
- New entries in `docs/DECISIONS.md`.
- Anything that failed, was skipped, or needs the owner's input.
- A suggested commit message for the phase.

---

# Spec: Local Image Background Removal, Implementation Plan

## 1. Goal and scope
A command-line tool that removes the background from one still image at a time, on the user's own machine, and returns a full-resolution cutout with no visible quality loss. Any subject, not only people. Images up to 50 MP. Nothing is uploaded, and no network is needed after the model is downloaded once.

No model is trained. The tool runs BiRefNet general's released weights at 1024 px, and refinement is classical image processing with a handful of tuned settings.

Inputs: JPEG, PNG, WebP, TIFF. Out of scope for v1: video, any server or upload queue, manual trimap or brush editing, model training or fine-tuning, CMYK input, HEIC or AVIF input.

## 2. Requirements

| Requirement | Target | How we check |
| --- | --- | --- |
| Output size | Same pixel dimensions as the input, up to 50 MP | Size assertion on a 50 MP test image |
| Opaque pixels | Identical to the input wherever alpha is 1 | Pixel diff over the test set |
| Color and metadata | ICC profile kept, EXIF orientation applied, no color shift | Round-trip tests on wide-gamut and rotated images |
| Edge quality | Error below the same model's unrefined output | MAD, MSE, Grad, Conn |
| Speed | 12 MP in under 3 s on a recent discrete GPU, under 30 s on CPU | Timing harness, median of 10 runs |
| Memory | Under 8 GB RAM and 6 GB VRAM on a 50 MP image | Peak-memory measurement |
| Output formats | PNG (8 or 16-bit), lossless WebP, TIFF, all with alpha | Decode-and-compare per format |
| Input formats | JPEG, PNG (8/16-bit, palette, gray), WebP, TIFF (8/16-bit); detected by magic bytes | One fixture per format and variant |
| Determinism | Same input, settings and execution provider give byte-identical output | Run twice, compare hashes; ORT deterministic compute on |
| Network | None except the explicit `download-model` command | Run the test set with networking disabled |

Speed and memory numbers are initial targets; Phases 3 and 4 confirm them from measured results.

## 3. Architecture
Five stages run in order: Decode → Downscale → Model → Refine → Encode. The decoded original stays in memory untouched. Only a downscaled copy goes to the model; the refine stage rebuilds alpha and edge colors from the original at full resolution.

The core is a C++17 library with a thin CLI, built with CMake and Ninja. Python lives only in `tools/`.

| Concern | Choice | Notes |
| --- | --- | --- |
| Inference | ONNX Runtime C++ API | CPU EP in Phase 2; CUDA and TensorRT EPs in Phase 4 |
| JPEG | libjpeg-turbo (TurboJPEG API) | APP1 EXIF, APP2 ICC (may span several markers) |
| PNG | libspng with zlib-ng | Reads and writes iCCP and eXIf |
| WebP | libwebp + libwebpmux | Lossless encode; ICCP and EXIF chunks |
| TIFF | libtiff | 8/16-bit, Deflate, unassociated alpha extra sample |
| Color | Little CMS 2 | Only converts the model's downscaled copy to sRGB |
| Resize | Own separable triangle-filter resampler | Must match PIL's antialiased bilinear |
| Threads | std::thread pool, work split by row strips | OpenMP acceptable |
| Tests | GoogleTest; libFuzzer for decoders | Python harness supplies golden data |

```
bgremove/
  CMakeLists.txt
  include/bgremove/   Image, Matte, Params, Error types
  src/io/             decode.cpp encode.cpp metadata.cpp (EXIF, ICC) color.cpp
  src/infer/          session.cpp (ORT) preprocess.cpp postprocess.cpp
  src/refine/         fast_guided_filter.cpp foreground.cpp compose.cpp
  src/cli/            main.cpp args.cpp batch.cpp
  params/params.json  tuned settings, embedded at build time
  tests/              unit, golden, metadata, scale
  fuzz/               one target per decoder
  tools/              reference inference, refine, eval, tune, export_onnx (Python)
  tools/MODEL.lock    pinned HF commit and ONNX SHA-256
```

| Stage | Input | Output | Type and layout |
| --- | --- | --- | --- |
| Decode | File bytes | `Image` W×H, RGB or gray, optional source alpha, ICC and EXIF bytes | uint8 or uint16, interleaved, EXIF orientation applied |
| Downscale | `Image` | Model tensor | float32 NCHW 1×3×1024×1024, sRGB, ImageNet-normalized |
| Model | Tensor | Coarse alpha A₀ | float32 1024×1024 in [0,1], sigmoid applied |
| Refine | `Image`, A₀ | Alpha W×H; foreground F in the edge band | float32 [0,1]; F only where 0 < α < 1 |
| Encode | `Image`, α, F, metadata | File | Straight (not premultiplied) RGBA or gray+alpha, 8 or 16-bit |

Full-resolution steps run in horizontal strips (256 rows by default) and never hold a whole float RGB copy. At 50 MP the 8-bit source is 150 MB and a float32 alpha 200 MB.

## 4. Model
BiRefNet general (`ZhengPeng7/BiRefNet`, MIT) at 1024×1024, no training, no bake-off.

| Role | Model | When used |
| --- | --- | --- |
| Default | BiRefNet general, 1024 px, Swin-L | Always unless overridden |
| Low-memory fallback | BiRefNet lite, 1024 px, Swin-T | `--model lite` |
| Optional quality mode | BiRefNet HR-matting, 2048 px | Not in v1 |
| Reference only | RMBG-2.0 | Never shipped (CC BY-NC 4.0) |

Model contract (from the maintainer's reference inference code):

| Item | Value |
| --- | --- |
| Weights | Pinned commit in `tools/MODEL.lock` |
| Input | float32 NCHW [1, 3, 1024, 1024], RGB |
| Color | Convert the downscaled copy to sRGB when the source has a non-sRGB ICC profile |
| Resize | Stretch to 1024×1024 (no padding); antialiased bilinear on encoded values, as PIL does |
| Normalize | /255 (16-bit sources reduced to 8-bit first), then mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225] |
| Output | Last decoder output, logits [1, 1, 1024, 1024]; apply sigmoid |
| Tensor names | Read from the session; never hardcode |
| Precision | FP32; FP16 only in Phase 4 after a parity check |

ONNX export (`tools/export_onnx.py`): export at fixed 1×3×1024×1024. The decoder uses torchvision deformable convolution, which the stock exporter cannot write: try opset 19 native DeformConv first; if the execution provider cannot run it, use `deform_conv2d_onnx_exporter` (opset ≥ 12). Parity on 20 validation images: max |Δα| < 1e-3, mean < 1e-4 in FP32. Record SHA-256 in `MODEL.lock`. The maintainer's GitHub v1-release ONNX files are only a cross-check.

## 5. Refinement and output rules
All math runs in float32 on encoded (not linearized) values in [0, 1].

1. **Decode** at full resolution, apply EXIF orientation, keep ICC and EXIF bytes. The source buffer is read-only from here on.
2. **Inference** once, giving A₀ at 1024×1024.
3. **Fast guided filter** (He & Sun 2015, Algorithm 2), source RGB as 3-channel guide I, A₀ as input p:
    1. I′ = I box-downsampled by factor s; p′ = A₀ resized bilinearly to I′'s size; r′ = r / s.
    2. With box filters of radius r′: mean_I, mean_p, 3×3 covariance Σ of I, cov(I, p).
    3. Per pixel: a = (Σ + εU)⁻¹ cov(I, p), b = mean_p − aᵀ mean_I. Box-filter a and b with radius r′.
    4. Per output strip: bilinearly upsample mean_a, mean_b to W×H; α = clamp(mean_aᵀ I + mean_b, 0, 1).
4. **Source alpha and snapping:** if the input has alpha, α ← α × α_src. Then α < τ₀ → 0 and α > 1 − τ₁ → 1.
5. **Foreground colors** only for band pixels (0 < α < 1):
    - Blur fusion (Forte 2021; BiRefNet's own code): two passes, box sizes 90 then 6 px.
    - Multi-level (Germer et al. 2020), PyMatting `estimate_foreground_ml` defaults: regularization 1e-5, 10 small-scale and 2 full-scale iterations, small_size 32, gradient_weight 1.
    - Decision: blur fusion unless multi-level lowers fgMSE on the tuning slice by more than 10%. Only the winner is ported to C++.
    - Compute F only in strips containing band pixels, with a halo as wide as the largest filter.
6. **Compose:** α_q = round(α × M), M = 255 or 65535. α_q = M → RGB = source pixel, bit-exact (8→16-bit multiplies by 257). α_q = 0 → RGB = 0. Otherwise RGB = round(clamp(F, 0, 1) × M). Alpha is straight in every format.
7. **Encode** losslessly, never JPEG. Embed the source ICC profile; copy EXIF with orientation set to 1. PNG zlib level 2 by default.

Box filters use running sums so cost is independent of radius. `--no-refine` replaces steps 3 and 5 with bilinear upsampling and source colors.

| Setting | Start value | Tuned over |
| --- | --- | --- |
| Subsample factor s | max(1, round(long side / 2048)) | Checked against s = 1 |
| Radius r | r₁₀₂₄ × long side / 1024, r₁₀₂₄ = 8 | {2, 4, 8, 16} |
| ε | 1e-4 | 1e-6 to 1e-2 in ×10 steps |
| τ₀, τ₁ | 0 (off) | {0, 1/255, 4/255, 0.02} |
| Foreground method | Blur fusion | Decision rule above |
| Blur fusion box sizes | 90, 6 px | Fixed vs scaled by long side / 1024 |
| PNG zlib level | 2 | Not tuned; flag |

Tuned values live in `params/params.json`, embedded into the C++ build as defaults.

## 6. CLI and file handling
```
bgremove INPUT [-o OUTPUT] [options]
bgremove INPUT_DIR -o OUTPUT_DIR [--recursive] [options]
bgremove download-model [general|lite]
```

| Flag | Default | Effect |
| --- | --- | --- |
| `-o, --output` | `<stem>_nobg.<ext>` beside input | Output file, or folder in batch mode |
| `--format png\|webp\|tiff` | png | Output container |
| `--depth 8\|16` | Same as input | WebP is 8-bit only; 16 with WebP is a usage error |
| `--device auto\|cpu\|cuda\|tensorrt\|dml` | auto | auto tries TensorRT, CUDA, DirectML, then CPU and logs the choice |
| `--model general\|lite\|PATH` | general | Cached name or explicit .onnx |
| `--mask-only` | off | Write alpha as single-channel image |
| `--no-refine` | off | Bilinear upsample and source colors only |
| `--params FILE` | Built-in | Override tuned settings |
| `--threads N` | All cores | Refine and CPU EP threads |
| `--png-level 0-9` | 2 | zlib level |
| `--max-megapixels N` | 64 | Reject larger images before allocating |
| `--overwrite` | off | Otherwise existing outputs are skipped |
| `--timings` | off | Per-stage times and peak memory as JSON on stderr |

Input rules: detect format by magic bytes and enforce the size cap from the header. Grayscale is replicated to RGB for the model only; PNG and TIFF output stay gray+alpha, WebP becomes RGB. Palette PNGs expand. Existing alpha is multiplied in. No ICC profile means sRGB and none is written. CMYK, HEIC, AVIF and animated files exit with code 3. Multi-page TIFF uses page 1 and warns.

Models live in `$XDG_CACHE_HOME/bgremove/models` (Linux), `~/Library/Caches/bgremove/models` (macOS), `%LOCALAPPDATA%\bgremove\models` (Windows). `download-model` fetches from a build-time URL and checks the SHA-256 in `MODEL.lock`; a cached model with a bad hash is refused; explicit `--model PATH` skips the check. TensorRT engine cache lives there too.

Batch mode reuses one ORT session, continues after failures, mirrors subfolders with `--recursive`, and prints a summary.

| Exit code | Meaning |
| --- | --- |
| 0 | Every file succeeded or was skipped |
| 1 | At least one file failed in batch mode |
| 2 | Bad arguments |
| 3 | Unsupported, corrupt or oversized input |
| 4 | Model missing, hash mismatch, or execution provider failure |
| 5 | Output could not be written |

## 7. Evaluation data and tuning

| Dataset | Tests | Split | Ground truth |
| --- | --- | --- | --- |
| Distinctions-646 test | Any subject | 1,000 composites of 50 foregrounds: 10 foregrounds (200 images) tune, 40 (800) test | Alpha and foreground |
| AIM-500 | Real natural photos | All 500, test only | Alpha |
| AM-2k validation | Animals, fur | 200, test only | Alpha |
| P3M-500-NP | Portraits, hair | 500, test only | Alpha |
| Own hard cases | Glass, products, plants, hair, motion blur | 30–50 photos, several over 40 MP | None; by eye |

Rules: tune only on the 200-image slice; report test numbers once after settings freeze. Never test on a set the pinned weights trained on (check the README model-zoo row for the pinned commit). Check each dataset's license before downloading or publishing.

| Metric | Definition | Reported as |
| --- | --- | --- |
| MAD | mean \|α − α_gt\| | × 10³ |
| MSE | mean (α − α_gt)² | × 10³ |
| Grad | Rhemann et al. 2009 | ÷ 10³ |
| Conn | Rhemann et al. 2009 | ÷ 10³ |
| fgMSE | mean (F − F_gt)² over α_gt > 0, per channel | × 10³ |

Metrics at each image's full resolution. Grid search over the refinement settings (about 160 runs on 200 images, A₀ cached). Score = mean of MAD and Grad, each normalized by the `--no-refine` baseline; ties go to the cheaper setting. Own photos are reviewed as composites over black, white, a checkerboard and a busy photo.

## 8. Implementation phases

| Phase | Deliverables | Exit criterion |
| --- | --- | --- |
| 1. Reference and tuning (Python) | Pinned weights, FP32 reference inference, Python refine (both foreground methods), loaders, eval, tune, export with parity, `params.json`, results table | Settings frozen; refined beats `--no-refine` on test MAD and Grad (else ship the plain path); ONNX parity passes |
| 2. Core pipeline (C++, CPU EP) | All decoders with EXIF/ICC, sRGB model copy, resampler, ORT session, bilinear upsample, compose rules, PNG encode, single-file CLI | A₀ within 1/255 mean, 4/255 max of Python; opaque pixels bit-identical; metadata tests pass |
| 3. Quality stage (C++) | Fast guided filter, chosen foreground method, strips, 16-bit path, WebP and TIFF encode, `--mask-only` | Alpha within 1/255 mean of Python refine; test metrics within 1% of Python; 50 MP peak RAM < 8 GB |
| 4. Speed (RTX 4070 machine) | CUDA and TensorRT EPs with FP16, engine cache, SIMD and threading in refine, batch decode overlapped with inference | 12 MP < 3 s median of 10 on the 4070, excluding session creation and engine build; CPU < 30 s; FP16 MAD within 2% of FP32 |
| 5. Packaging | `download-model` with SHA-256, batch mode, README, license notices, platform builds | Clean machine runs the test set from the README with no manual steps |

## 9. Testing
- Unit: resampler vs PIL; box filter vs naive; guided filter and foreground vs Python on 256×256 crops; 3×3 solve on near-singular windows.
- Stage parity: C++ A₀, refined α and F vs stored Python outputs on 20 tuning images, tolerances as in phases.
- Metric regression on test slices; CI fails if any metric worsens by more than 1%.
- Output rules: α_q = M → RGB equals source exactly; α_q = 0 → RGB is 0; at 8 and 16 bits.
- Color and metadata: Display P3 and Adobe RGB keep their profile; all eight EXIF orientations; 16-bit PNG and TIFF round-trip; CMYK rejected with exit code 3.
- Formats: decode-and-compare for each output format; gray, palette and existing-alpha inputs.
- Scale: 1, 12 and 50 MP on every build with `--timings`, peak RSS and VRAM.
- Determinism: two runs per execution provider give identical hashes.
- Decoder safety: libFuzzer targets per decoder and the EXIF parser, under ASan and UBSan.

## 10. Risks and open questions
- Deformable convolution export: if neither route passes parity, run PyTorch weights through libtorch.
- ONNX speed: BiRefNet's README reports ONNX about 90% slower than PyTorch for the default backbone on an A100. Fallback: TensorRT EP, then libtorch.
- Hair at 1024 px: fallbacks in order are a second matting pass on the edge band, the 2048 px HR-matting mode, then fine-tuning lite at 512 px, batch 1, BF16.
- Refinement may not help: if tuning shows no gain, ship the plain path with the guided filter behind a flag.
- Multi-level foreground cost at 50 MP: band-only strips and the decision rule limit it.
- Licenses: BiRefNet MIT; RMBG-2.0 non-commercial, never shipped; check dataset terms.
- Newer weights: a BiRefNet-V2 collection exists; evaluate before pinning, pipeline unchanged by a swap.
- Open: the professor's machine (GPU, OS), distribution (personal or shipped), platforms (Linux required; Windows and macOS undecided).
