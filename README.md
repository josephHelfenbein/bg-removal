# bgremove

A command-line tool that removes the background from photos on your own machine. It
runs BiRefNet at 1024x1024, then rebuilds the alpha and edge colors at full resolution
with a fast guided filter and blur-fusion foreground estimation. Nothing gets uploaded,
and nothing uses the network except `bgremove download-model`.

It reads JPEG, PNG, WebP and TIFF up to 64 MP and writes PNG, lossless WebP or TIFF with
straight alpha, at the input's size and bit depth, keeping the ICC profile and EXIF
(with the orientation applied). On an RTX 4070 a 12 MP photo takes about 0.6 s once the
model is loaded; on a 6-core Ryzen 5 3600, about 11 s.

There's also **BG Remove**, a desktop app for the Mac and Linux that does the same for
one image at a time: drop it in, look at the cutout, save it (see The desktop app on
[macOS](#the-desktop-app-macos) and [Linux](#the-desktop-app-linux)).

## Install (Linux, from the release tarball)

The tarball holds `bin/bgremove` and the ONNX Runtime 1.32 libraries it needs. It's
built on Arch Linux, so it wants a system that new. The rest comes from the system:

```sh
sudo pacman -S --needed libjpeg-turbo libspng libwebp libtiff lcms2 zlib-ng curl
tar xzf bgremove-0.1.0-linux-x86_64.tar.gz
export PATH=$PWD/bgremove-0.1.0-linux-x86_64/bin:$PATH
bgremove --version
```

That's enough to run on the CPU. For the GPU you also need the NVIDIA driver, CUDA 13
and cuDNN 9 (`sudo pacman -S cuda cudnn`) and, for TensorRT, NVIDIA's TensorRT
10.14.1.48 for CUDA 13.0 (see [Building from source](#arch-linux-nvidia-gpu) for where
to get it) with its `lib` folder on the library path:

```sh
export LD_LIBRARY_PATH=$HOME/.local/opt/TensorRT-10.14.1.48/lib:$LD_LIBRARY_PATH
```

Without TensorRT, `--device auto` uses CUDA; without CUDA, the CPU. `tools/package_linux.sh`
builds the tarball (see below).

## Install (macOS, from the release tarball)

The tarball holds `bin/bgremove`, ONNX Runtime 1.32 and the image libraries it needs,
so it doesn't need Homebrew. It's built for Apple Silicon and needs the macOS version
it was built on (15) or newer. It runs on the CPU.

```sh
tar xzf bgremove-0.1.0-macos-arm64.tar.gz
export PATH=$PWD/bgremove-0.1.0-macos-arm64/bin:$PATH
bgremove --version
```

It's signed ad hoc, not notarized. If macOS refuses to open it because it can't check
the developer, clear the quarantine flag the browser set:
`xattr -dr com.apple.quarantine bgremove-0.1.0-macos-arm64`. `tools/package_macos.sh`
builds the tarball (see below).

## The desktop app (macOS)

BG Remove comes as a disk image, `BG-Remove-0.1.0-macos-arm64.dmg`, with the model
inside, so there's nothing else to install or download. It's built for Apple Silicon
and needs macOS 15 or newer. Open the disk image and drag BG Remove to Applications.

It's signed ad hoc, not notarized, so the first time macOS says it can't check the app
for malicious software. Choose Done, then open System Settings › Privacy & Security,
find BG Remove near the bottom and choose Open Anyway. (Or clear the flag the browser
set: `xattr -dr com.apple.quarantine "/Applications/BG Remove.app"`.)

To use it, drop a JPEG, PNG, WebP or TIFF on the window or on its Dock icon, or choose
File › Open (⌘O). It shows the file name and what it's doing while the model runs, a
few seconds to half a minute on the CPU depending on the Mac and the image, then the
cutout over a checkerboard, fitted to the window. Pinch or ⌘-scroll to zoom around the
pointer, scroll or drag to pan, and double-click (or double-tap with two fingers) to go
between fit and 100%; the View menu has Zoom In (⌘+), Zoom Out (⌘−), Actual Size (⌘0)
and Zoom to Fit (⌘9), and the status bar shows the zoom. Zoomed in, it shows the
cutout's own pixels, sharp rather than smoothed from 200% on, so you can check the edges
and hair. Opening another image stops the one that's running.

To touch up the cutout, pick Erase (E) or Restore (R) from the toolbar or the Edit menu
and paint: Erase takes away what the model kept, Restore brings back what it dropped,
and while restoring the original shows faintly behind the cutout, so you can see what's
there. The brush has a soft edge; set its size with the slider or `[` and `]` (it's in
screen points, so zooming in gives a finer brush). A stroke shows tinted at once and
then as it will be saved, edge colors and all, a moment later. Holding Space pans while
a brush is chosen, and Pan (H) goes back to dragging to pan. Undo (⌘Z) and Redo (⇧⌘Z)
go a stroke at a time. Edits last until you open another image or close the window,
which ask first if they haven't been saved.

File › Save As (⇧⌘S) writes it as PNG, lossless WebP or TIFF, at the image's own bit depth
(WebP is 8-bit), with its color profile and EXIF, exactly as `bgremove` would write the
same image (with your edits). It uses the same model and settings as the command, runs on the CPU, and
never uses the network. The first launch checks the bundled model's SHA-256, which
takes a few seconds; later launches don't. While it's open it uses a few GB of memory,
most of it ONNX Runtime keeping the model ready.

## The desktop app (Linux)

`BG-Remove-0.1.0-linux-x86_64.tar.gz` is the Linux tarball above plus BG Remove
(`bin/bg-remove`), its `.desktop` file and the model, in `share/bgremove/models`, so
there's nothing to download. Like the command, it's built on Arch Linux and takes the
image libraries from the system, and Qt too:

```sh
sudo pacman -S --needed qt6-base qt6-wayland libjpeg-turbo libspng libwebp libtiff lcms2 zlib-ng curl
tar xzf BG-Remove-0.1.0-linux-x86_64.tar.gz
BG-Remove-0.1.0-linux-x86_64/bin/bg-remove
```

To have it in the application menu and in Open With for images, install the `.desktop`
file pointing at where you unpacked it:

```sh
cd BG-Remove-0.1.0-linux-x86_64
sed -e "s|^Exec=bg-remove|Exec=$PWD/bin/bg-remove|" -e "s|^TryExec=bg-remove|TryExec=$PWD/bin/bg-remove|" \
  share/applications/com.josephhelfenbein.bgremove.desktop > ~/.local/share/applications/com.josephhelfenbein.bgremove.desktop
```

It works as on the Mac (above), with Ctrl in place of ⌘. With the NVIDIA driver, CUDA
13 and cuDNN 9 installed (as for the command), it runs the model with CUDA and the
status bar says "on the GPU"; without them it runs on the CPU and logs why (on the
terminal, or in the journal when started from the menu). It doesn't use TensorRT, whose
first run spends minutes building an engine.
`BGREMOVE_APP_DEVICE` (`cpu`, `cuda`, `tensorrt` or `auto`, as `--device`) picks the
provider instead.

## Getting the model

```sh
bgremove download-model                  # BiRefNet general, 929 MB
bgremove download-model lite             # BiRefNet lite, 181 MB, for --model lite
bgremove download-model --precision fp16 # the FP16 copy CUDA uses for --precision fp16
```

The files go into `$XDG_CACHE_HOME/bgremove/models` (`~/.cache/bgremove/models` if that
isn't set; `~/Library/Caches/bgremove/models` on macOS), and their SHA-256 has to match
`tools/MODEL.lock`, which is built into the binary. A file with the wrong hash is
deleted, never kept, and a cached model with the wrong hash is refused (exit 4) until
`download-model` fetches it again. An interrupted download resumes from where it
stopped. `--model PATH` uses any `.onnx` file instead and skips the check.

## Using it

```sh
bgremove photo.jpg                       # writes photo_nobg.png next to it
bgremove photo.jpg -o out.webp           # the format follows the extension
bgremove scan.tif --format tiff --depth 16
bgremove photo.jpg --mask-only -o mask.png
bgremove photo.jpg --refine colors       # the model's edge, cleaned-up edge colors
bgremove photo.jpg --no-refine --timings
bgremove photo.jpg --device cuda --precision fp16
bgremove photos/ -o cutouts/             # every image in photos/, one model session
bgremove photos/ -o cutouts/ --recursive # and its subfolders, mirrored in cutouts/
```

| Flag | Default | Effect |
| --- | --- | --- |
| `-o, --output FILE\|DIR` | `NAME_nobg.EXT` next to the input | the output file, or the output folder in batch mode |
| `--format png\|webp\|tiff` | from OUTPUT's extension, else png | output container |
| `--depth 8\|16` | the input's (8 for WebP) | output bit depth; 16 with WebP is an error |
| `--device auto\|cpu\|cuda\|tensorrt\|dml` | auto | where the model runs; auto tries TensorRT, CUDA, DirectML, then the CPU |
| `--precision fp32\|fp16` | fp32 | model precision on the GPU |
| `--model general\|lite\|PATH` | general | a cached model, or an `.onnx` file |
| `--mask-only` | off | write just the alpha as a one-channel image |
| `--refine full\|colors\|none` | full | how the edge is rebuilt, see below |
| `--no-refine` | off | the same as `--refine none` |
| `--params FILE` | built in | refinement settings, params.json style; missing keys keep the built-in values |
| `--threads N` | all cores | threads for refinement, compression and the CPU provider |
| `--png-level 0-9` | 2 | zlib level for PNG and TIFF, lossless preset for WebP |
| `--max-megapixels N` | 64 | refuse larger images before decoding them |
| `--recursive` | off | in batch mode, take subfolders too |
| `--overwrite` | off | replace outputs that exist; otherwise they're skipped |
| `--timings` | off | stage times, peak RAM and GPU memory as JSON on stderr |
| `-h, --help`, `--version` | | |

`--refine full` runs the guided filter on the alpha and estimates the edge colors with
blur fusion. Where the photo can't tell subject from background, such as a dark sleeve
on a dark stage, the filter could only blur the model's edge, so there the alpha falls
back to the plain upsampled one (`fallback` in params.json). Where the model's edge is
soft rather than a crisp line, as around hair, a second pass with a larger window takes
over and pulls the strands out of the model's blur (`soft_pass`). `--refine colors` keeps
the plain upsampled alpha everywhere but still estimates the edge colors, which takes
the background's tint out of hair and other soft edges. `--refine none` uses the plain
alpha and the source's colors.

WebP output is 8-bit only and turns gray images into RGB. PNG and TIFF keep gray as
gray+alpha. TIFF output has no EXIF.

`--device auto` says on stderr which provider it picked and how many of the model's
nodes each provider got. Asking for a provider that isn't there exits with 4, and
DirectML only exists on Windows. `--precision fp16` uses TensorRT's FP16 mode, or on
CUDA the FP16 copy of the model; FP32 on the GPU really is FP32 (TF32 is off). With
`--model PATH`, CUDA in FP16 uses PATH's FP16 copy, `NAME_fp16.onnx` next to it, which
`tools/convert_fp16.py` makes.

TensorRT builds an engine for the model the first time, which takes two to four
minutes and up to 10 GB of RAM, and keeps it in `tensorrt/` in the model cache folder.
Its file name has the model's hash, the TensorRT version, the GPU and the precision in
it, so a change to any of them builds a new one. Delete the folder to start over.

A folder as INPUT is batch mode. Every `.jpg`, `.jpeg`, `.png`, `.webp`, `.tif` and
`.tiff` file in it goes through one model session, and the next image is decoded while
the current one is on the model. Outputs are `NAME_nobg.EXT` in the `-o` folder, which
can't be the input folder or inside it. A file that fails is reported and the rest
carry on; at the end comes a line like `9 written, 1 skipped, 1 failed, of 11`.

The exit codes are the spec's:

| Code | Meaning |
| --- | --- |
| 0 | done, or skipped because the output exists (in batch mode: every file) |
| 1 | batch mode: at least one file failed |
| 2 | bad arguments |
| 3 | unsupported, corrupt or oversized input |
| 4 | model missing, wrong hash, download failed, or the execution provider failed |
| 5 | output couldn't be written |

## Building from source

### Arch Linux, NVIDIA GPU

These are the versions it was built and tested with, on an RTX 4070 with driver
620.73.04:

| Package | Version | From |
| --- | --- | --- |
| `cmake`, `ninja`, `pkgconf` | 4.5.1, 1.13.2, 3.0.11 | pacman |
| `libjpeg-turbo`, `libspng`, `libwebp`, `libtiff` | 3.2.1, 0.7.4, 1.6.0, 4.7.2 | pacman |
| `lcms2`, `zlib-ng`, `gtest` | 2.20, 2.3.3, 1.18.0 | pacman |
| `curl` (libcurl) | 8.23.0 | pacman |
| `cuda`, `cudnn` | 13.5.0, 9.28.1.4 | pacman |
| `gcc`, `clang` | 16.2.1, 23.1.5 | pacman |
| ONNX Runtime | 1.32.0, `onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz` | GitHub release |
| TensorRT | 10.14.1.48, `TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz` | NVIDIA |
| Python | 3.12.13 | `uv python install 3.12` |

```sh
sudo pacman -S --needed cmake ninja pkgconf libjpeg-turbo libspng libwebp libtiff lcms2 \
                        zlib-ng curl gtest cuda cudnn
mkdir -p ~/.local/opt && cd ~/.local/opt
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz
tar xzf onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz
curl -LO https://developer.download.nvidia.com/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz
tar xzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz
cd -
uv python install 3.12
$(uv python find 3.12) -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

Arch's own `onnxruntime-cuda` is 1.29 and has no TensorRT provider, so ONNX Runtime
comes from Microsoft's CUDA 13 release, unpacked outside the repo. That release's
TensorRT provider links `libnvinfer.so.10`, and it was built against TensorRT
10.14.1.48; the AUR's `tensorrt` package is TensorRT 11, so TensorRT comes from
NVIDIA's tarball instead (7 GB, 9 GB unpacked). The two tarballs above have SHA-256
`f7f4bdaa2db5edd0652e9c205f2cba18317f74af3bf2fdeefa34b5af160f10f0` and
`c74af67db57f1a0d7e66bb01ab93f1ecda5facac491ca76e680d832f1e035ce6`. Python 3.12 isn't in
pacman any more and the AUR's `python312` needs building, so the venv uses uv's
prebuilt 3.12; on Linux the default PyPI torch wheel is the CUDA build, but the Python
tools only run it on the CPU.

### macOS, Apple Silicon

```sh
brew install cmake ninja pkgconf jpeg-turbo libspng webp libtiff little-cms2 \
             zlib-ng onnxruntime googletest python@3.12

/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

A few Homebrew names differ from what you might expect. libjpeg-turbo is `jpeg-turbo`,
and pkg-config is now `pkgconf`, though `pkg-config` still works as an alias. PNG and
TIFF output use zlib-ng's own API, which is the `zlib-ng` formula; `zlib-ng-compat`,
the drop-in zlib, isn't used. `download-model` links the libcurl that comes with
macOS, which Homebrew's pkg-config already finds, so Homebrew's `curl` isn't needed.

There's no GPU provider on the Mac, so `--device auto` uses the CPU. Homebrew's ONNX
Runtime is the slower of the two builds tried (see `docs/DECISIONS.md`, Phase 2); for
speed, point CMake at Microsoft's macOS release with `-DONNXRUNTIME_ROOT`, as the
packaging script does.

### Building

```sh
cmake -G Ninja -B build
ninja -C build
```

On the GPU machine, point CMake at the unpacked releases and turn the providers on:

```sh
cmake -G Ninja -B build -DONNXRUNTIME_ROOT=$HOME/.local/opt/onnxruntime-linux-x64-gpu_cuda13-1.32.0 \
      -DBGREMOVE_ENABLE_CUDA=ON -DBGREMOVE_ENABLE_TENSORRT=ON \
      -DTENSORRT_ROOT=$HOME/.local/opt/TensorRT-10.14.1.48
```

Without `ONNXRUNTIME_ROOT`, ONNX Runtime is found with pkg-config (`libonnxruntime`), as
on the Mac. The release's own `.pc` and CMake files point at paths it doesn't ship, so
they aren't used. `TENSORRT_ROOT` goes into the binary's search path; CUDA and cuDNN
come from the system. The binary opens NVML and TensorRT at run time, so a GPU build
still starts, and runs on the CPU, on a machine without them.

`-DBGREMOVE_MODEL_URL=...` sets where `download-model` fetches from (the default is
this repo's `models-v1` release); `BGREMOVE_MODEL_URL` in the environment overrides it
at run time, for a mirror or the tests.

The fuzz targets are off by default. On Linux the system clang works
(`-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`). Apple's clang doesn't ship
libFuzzer, so on macOS build them with Homebrew's llvm. Apple's linker can't link that
compiler's objects, so this also needs `brew install lld`:

```sh
cmake -G Ninja -B build-fuzz -DBGREMOVE_FUZZ=ON -DBGREMOVE_BUILD_TESTS=OFF \
      -DCMAKE_C_COMPILER=/opt/homebrew/opt/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/homebrew/opt/llvm/bin/clang++
ninja -C build-fuzz
build-fuzz/fuzz_png -max_total_time=60 some_corpus_dir/
```

There's one target per decoder (`fuzz_jpeg`, `fuzz_png`, `fuzz_webp`, `fuzz_tiff`) and
one for the EXIF and JPEG marker parsing (`fuzz_exif`). The files in
`build/golden/decode/` make a decent seed corpus.

The desktop app is off by default too. It needs Qt 6 Widgets, which on the Mac is
Homebrew's `qtbase` (it doesn't need the rest of Qt):

```sh
brew install qtbase
cmake -G Ninja -B build -DBGREMOVE_GUI=ON
ninja -C build
open "build/BG Remove.app"
```

On Linux it's pacman's `qt6-base` (tested with 6.12.0), and `qt6-wayland` to run it
under Wayland. The app is `build/bg-remove`; with CUDA compiled in it runs on CUDA (see
[The desktop app (Linux)](#the-desktop-app-linux)):

```sh
sudo pacman -S --needed qt6-base qt6-wayland
cmake -G Ninja -B build -DBGREMOVE_GUI=ON ...  # the rest of the configure line above
ninja -C build
build/bg-remove
```

Built like this it finds the model in the cache `download-model` fills, or wherever
`BGREMOVE_APP_MODEL` points. Its code is in `src/gui/`, as a library the tests link too.
`"BG Remove.app/Contents/MacOS/BG Remove" --check IMAGE OUTPUT` (on Linux,
`bg-remove --check IMAGE OUTPUT`) cuts out IMAGE and saves
it as OUTPUT without a window and exits, with the command's exit codes (0 done, 2 bad
arguments, 3 can't open, 4 model problem, 5 can't save); the packaging script uses it to
try the finished app.

### Running the tests

```sh
ctest --test-dir build              # the C++ tests, including the model tests
.venv/bin/python -m pytest -q       # the Python reference's tests
```

Most of the C++ tests compare against data from the Python reference. The first test ctest
runs, `golden_data`, writes that data to `build/golden/` with `tools/make_golden.py`,
which needs the venv. The inference tests (`bgremove_model_tests`) are only built when
the exported model is at `work/models/birefnet_general_1024.onnx`, or wherever
`-DBGREMOVE_TEST_MODEL=...` points. They take a few minutes on CPU. In a GPU build the
A0 and determinism tests run on every provider the build has; the first TensorRT run
builds the engine, which takes a few minutes. The FP16 test also wants
`work/models/birefnet_general_1024_fp16.onnx` (see below) and skips CUDA without it.

With the models fetched by `download-model` instead of exported, point the build at
them: `-DBGREMOVE_TEST_MODEL=$HOME/.cache/bgremove/models/birefnet_general_1024.onnx`
(`$HOME/Library/Caches/bgremove/models/...` on macOS), and likewise
`BGREMOVE_TEST_MODEL_FP16` and `BGREMOVE_TEST_MODEL_LITE`. The download tests serve the
lite model from a small HTTP server on 127.0.0.1 and skip without it.
To check that nothing else needs the network, run them in a network namespace with
only loopback:

```sh
unshare -rn sh -c 'ip link set lo up; ctest --test-dir build'
```

With `-DBGREMOVE_GUI=ON` and the model configured, ctest also runs `gui`
(`bgremove_gui_tests`), which drives the app's window without a screen
(`QT_QPA_PLATFORM=offscreen`): it opens images the way a drop does and checks that the
saved files are the command's, that files it can't open or save are refused, that an
image opened while the model loads opens when it's ready, that a broken model is
reported, and runs `--check`; paints Erase and Restore strokes with the mouse and checks
that the saved file is the library's cutout with the same strokes (and, with them all
undone, the command's again); and zooms, pans and paints in the image view (fit,
zooming around the pointer, panning stopping at the edges, full-size pixels when zoomed
in, brushes painting instead of panning). It runs the app on the CPU
(`BGREMOVE_APP_DEVICE=cpu`, which it sets itself), as it runs the command, so the files
match byte for byte in a CUDA build too. It takes about four minutes. Run it by hand with
`QT_QPA_PLATFORM=offscreen BGREMOVE_APP_MODEL=MODEL build/bgremove_gui_tests`;
`BGREMOVE_GUI_SNAPSHOT_DIR=DIR` saves a picture of the window for each image.

macOS has no network namespaces; `sandbox-exec` (deprecated, but still there) does the
same job with a profile that only allows loopback:

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)
  (allow network* (local ip "localhost:*"))(allow network* (remote ip "localhost:*"))' \
  ctest --test-dir build
```

### Packaging

```sh
tools/package_linux.sh ~/.local/opt/onnxruntime-linux-x64-gpu_cuda13-1.32.0 ~/.local/opt/TensorRT-10.14.1.48
```

builds a release tree in `build-release/`, installs it with `cmake --install`, and
writes `work/release/bgremove-VERSION-linux-x86_64.tar.gz` and its SHA-256. The binary
finds ONNX Runtime in the `lib` folder next to it. `THIRD_PARTY_NOTICES.md` (installed
with it) has the licenses; no NVIDIA files are shipped.

With `--app` first, it builds the desktop app as well, in `build-app/`, and writes
`work/release/BG-Remove-VERSION-linux-x86_64.tar.gz` (about 770 MB, most of it the model):

```sh
tools/package_linux.sh --app ~/.local/opt/onnxruntime-linux-x64-gpu_cuda13-1.32.0 ~/.local/opt/TensorRT-10.14.1.48
```

That's the same tree plus `bin/bg-remove`, `share/applications/com.josephhelfenbein.bgremove.desktop`
and the model in `share/bgremove/models`, checked first against `tools/MODEL.lock` (the
one download-model cached, or `BGREMOVE_MODEL`). Qt isn't shipped: it's the system's,
like the image libraries. Before packing, the script runs `bg-remove --check` once with
an empty environment and a fresh home on `BGREMOVE_CHECK_IMAGE` (by default the first
picture in `/usr/share/backgrounds`, `wallpapers` or `pixmaps`), and fails unless it
loaded ONNX Runtime from the tree and nothing from the build's ONNX Runtime, TensorRT or
build folders.

On the Mac, unpack Microsoft's macOS release outside the repo and pass it in:

```sh
cd ~/.local/opt
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-osx-arm64-1.32.0.tgz
tar xzf onnxruntime-osx-arm64-1.32.0.tgz
cd -
tools/package_macos.sh ~/.local/opt/onnxruntime-osx-arm64-1.32.0
```

It builds and installs the same way and writes
`work/release/bgremove-VERSION-macos-arm64.tar.gz` and its SHA-256. A Mac has no
system copies of the image libraries, so the script also copies the Homebrew ones the
binary loads into `lib/`: libjpeg-turbo, libspng, libwebp, libtiff, Little CMS,
zlib-ng, and libtiff's zstd and liblzma. It repoints them with `install_name_tool` to
load from there, fails if anything outside `lib/` and the system is left, and signs
every file again, since editing a file voids its signature. libcurl, zlib and libc++
are the system's. The signatures are ad hoc; with
`CODESIGN_IDENTITY="Developer ID Application: ..."` it signs with that certificate and
the hardened runtime instead, and notarizing (`xcrun notarytool`) is up to you. The
oldest macOS the tarball runs on is the newest that any of its files was built for,
which for Homebrew's bottles is the build machine's; the script prints it.

The desktop app, BG Remove, is packaged the same way, with the same ONNX Runtime
release and Homebrew's Qt (`brew install qtbase`):

```sh
tools/package_macos_app.sh ~/.local/opt/onnxruntime-osx-arm64-1.32.0
```

It writes `work/release/BG-Remove-VERSION-macos-arm64.dmg` (about 570 MB; the app is
about 1 GB, most of it the model) and its SHA-256. It checks the model download-model
cached (or `BGREMOVE_MODEL`) against `tools/MODEL.lock`, builds the app in
`build-app/`, and lets `macdeployqt` copy Qt and every library into the app. Then it
drops Qt's image plugins (the app decodes with bgremove's own decoder), removes search
paths that lead outside the app, copies in the model and each library's license files
from Homebrew, fails if any file in the app loads something from outside the app or
the system, writes the oldest macOS the files run on into `Info.plist`, and signs
everything ad hoc (`CODESIGN_IDENTITY` as above). Before packing it runs the app once
with `--check`, which cuts out a test image (a desktop picture, or
`BGREMOVE_CHECK_IMAGE`) and saves it without a window, under an empty `HOME` with
`DYLD_PRINT_LIBRARIES`, and fails if anything loaded from outside the app.

## Python tools

Run everything from the repo root with the venv activated. Generated files go under
`work/`, which git ignores; set `BGREMOVE_WORK` to put them somewhere else. Every script
takes `-h`.

```sh
python -m pytest -q

python tools/check_model.py                     # pinned weights load and run
python tools/make_synthetic.py work/synthetic   # five test images, one per input variant
python tools/infer_ref.py work/synthetic        # A0 for each image, cached in work/a0_cache/
python tools/refine_ref.py work/synthetic/* -o work/out
python tools/export_onnx.py                     # work/models/birefnet_general_1024.onnx
python tools/convert_fp16.py                    # work/models/birefnet_general_1024_fp16.onnx
```

`infer_ref.py` accepts files, directories or manifest CSVs. It caches the model output
by the SHA-256 of each input file, so the later steps never run the model again. It
uses MPS when available; on the test images MPS agrees with CPU to about 1e-5.
`refine_ref.py` takes `--refine full|colors|none` (or `--no-refine`),
`--foreground multilevel` and `--depth 16`.

`convert_fp16.py` checks the FP32 file against `MODEL.lock` first, and records the FP16
copy's hash there; `--check-only` hashes an existing copy against it. The conversion
gives the same bytes every time.

These scripts check the C++ build against the Python reference and the spec's targets:

```sh
M=work/models/birefnet_general_1024.onnx
python tools/parity_cpp.py MANIFEST --exe build/bgremove --model $M
python tools/fp16_parity.py MANIFEST --exe build/bgremove --model $M
python tools/scale_test.py --exe build/bgremove --model $M [--device tensorrt] [--precision fp16]
python tools/scale_test.py --exe build/bgremove --model $M --device tensorrt --batch 10
```

`parity_cpp.py` runs both implementations over a manifest and fails if any mean metric
differs by more than 1%. `fp16_parity.py` runs the C++ build in FP32 and FP16 on
TensorRT and CUDA and fails if FP16's MAD is more than 2% from FP32's. `scale_test.py`
times 1, 12 and 50 MP images, checks that the output size matches the input, and checks
that peak memory stays under 8 GB and GPU memory under 6 GB. With `--batch 10` it times
ten different 12 MP images as one batch and one at a time, and fails if the median time
per image on the batch's warm session is over 3 s on the GPU or 30 s on the CPU.
`eval.py --predictions DIR` scores outputs that were already written, from either
implementation.

### Datasets

The scripts never download datasets. Several of them have license terms you need to
accept first. Put them under `$BGREMOVE_DATA` and build a manifest for each one. A
manifest is a CSV with the columns `image,alpha,fg`:

```sh
export BGREMOVE_DATA=~/data/matting
python tools/make_manifest.py d646 $BGREMOVE_DATA/Distinctions-646 --split-tune 10
python tools/make_manifest.py aim500 $BGREMOVE_DATA/AIM-500
python tools/make_manifest.py am2k $BGREMOVE_DATA/AM-2k
```

`make_manifest.py -h` lists the directory layouts each preset expects, and how to
override them for a different layout.

Don't use P3M-500-NP for testing. The pinned weights were trained on it (see
`tools/MODEL.lock`), and `make_manifest.py` refuses to build a manifest for it.

Then cache A0 for each manifest, tune on the 200-image D646 slice, and evaluate on the
test sets:

```sh
D646=$BGREMOVE_DATA/Distinctions-646
python tools/infer_ref.py $D646/manifest_tune.csv $D646/manifest_test.csv
python tools/tune.py $D646/manifest_tune.csv --jobs 8
python tools/eval.py $D646/manifest_test.csv --with-baseline --jobs 8
python tools/export_onnx.py --parity-only --parity $D646/manifest_tune.csv --limit 20 --min-images 20
```

`tune.py` writes the winning settings to `params/params.json` and every run to
`work/tune/runs.csv`. To try it without any data:

```sh
python tools/make_manifest.py fake work/fake
python tools/tune.py work/fake/manifest.csv --dry-run
```

Metrics are reported in the units the spec uses: MAD, MSE and fgMSE multiplied by
1000, and Grad and Conn divided by 1000. Where Grad and Conn come from is noted at the
top of `tools/metrics.py`.

## Layout

```
include/bgremove/    public headers
src/                 io, infer, refine, cli, gui (the desktop app)
params/params.json   refinement settings, embedded into the C++ build
tests/               GoogleTest
fuzz/                libFuzzer targets
tools/               Python reference implementation and scripts
tools/MODEL.lock     pinned model revisions (general, lite), training sets, ONNX hashes
tools/licenses/      license texts the app needs that Homebrew doesn't ship (Qt's)
docs/DECISIONS.md    choices the spec left open
```
