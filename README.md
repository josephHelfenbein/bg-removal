# BG Remove

A desktop app for the Mac and Linux that removes the background from photos on your own
machine: drop an image in, look at the cutout, touch it up with a brush, save it. It
runs BiRefNet at 1024x1024, then rebuilds the alpha and edge colors at full resolution
with a fast guided filter and blur-fusion foreground estimation. Nothing gets uploaded,
and it never uses the network.

It reads JPEG, PNG, WebP and TIFF up to 64 MP and writes PNG, lossless WebP or TIFF with
straight alpha, at the input's size and bit depth, keeping the ICC profile and EXIF
(with the orientation applied).

The repo also builds `bgremove`, a command-line tool that runs the same pipeline on one
file. It's there for development and the tests (see [The command-line
tool](#the-command-line-tool)).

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
(WebP is 8-bit), with its color profile and EXIF, exactly as the `bgremove` command would
write the same image (with your edits). It runs on the CPU and never uses the network. The first launch checks the bundled model's SHA-256, which
takes a few seconds; later launches don't. While it's open it uses a few GB of memory,
most of it ONNX Runtime keeping the model ready.

## The desktop app (Linux)

`BG-Remove-0.1.0-linux-x86_64.tar.gz` holds BG Remove (`bin/bg-remove`), its `.desktop`
file, the model (in `share/bgremove/models`) and the ONNX Runtime 1.32 libraries it
needs, so there's nothing to download. It's built on Arch Linux and takes Qt and the
image libraries from the system:

```sh
sudo pacman -S --needed qt6-base qt6-wayland libjpeg-turbo libspng libwebp libtiff lcms2 zlib-ng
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

It works as on the Mac (above), with Ctrl in place of ⌘. With the NVIDIA driver, CUDA 13
and cuDNN 9 installed (`sudo pacman -S cuda cudnn`), it runs the model with CUDA and the
status bar says "on the GPU"; without them it runs on the CPU and logs why (on the
terminal, or in the journal when started from the menu). It doesn't use TensorRT, whose
first run spends minutes building an engine. `BGREMOVE_APP_DEVICE` (`cpu`, `cuda`,
`tensorrt` or `auto`) picks the provider instead.

## Building from source

The build needs the C++ libraries below, and Python 3.12 with `tools/requirements.txt`
in a venv at `.venv`: the first time CMake configures a build tree, it downloads the
pinned BiRefNet weights from Hugging Face and exports them to ONNX (see
[The model](#the-model)). The tests use the same venv.

### Arch Linux, NVIDIA GPU

These are the versions it was built and tested with, on an RTX 4070 with driver
620.73.04:

| Package | Version | From |
| --- | --- | --- |
| `cmake`, `ninja`, `pkgconf` | 4.5.1, 1.13.2, 3.0.11 | pacman |
| `libjpeg-turbo`, `libspng`, `libwebp`, `libtiff` | 3.2.1, 0.7.4, 1.6.0, 4.7.2 | pacman |
| `lcms2`, `zlib-ng`, `gtest` | 2.20, 2.3.3, 1.18.0 | pacman |
| `cuda`, `cudnn` | 13.5.0, 9.28.1.4 | pacman |
| `qt6-base`, `qt6-wayland` | 6.12.0 | pacman |
| `gcc`, `clang` | 16.2.1, 23.1.5 | pacman |
| ONNX Runtime | 1.32.0, `onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz` | GitHub release |
| TensorRT | 10.14.1.48, `TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz` | NVIDIA |
| Python | 3.12.13 | `uv python install 3.12` |

```sh
sudo pacman -S --needed cmake ninja pkgconf libjpeg-turbo libspng libwebp libtiff lcms2 \
                        zlib-ng gtest cuda cudnn qt6-base qt6-wayland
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
             zlib-ng onnxruntime googletest qtbase python@3.12

/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

A few Homebrew names differ from what you might expect. libjpeg-turbo is `jpeg-turbo`,
and pkg-config is now `pkgconf`, though `pkg-config` still works as an alias. PNG and
TIFF output use zlib-ng's own API, which is the `zlib-ng` formula; `zlib-ng-compat`,
the drop-in zlib, isn't used. The app needs Qt 6 Widgets, which is Homebrew's `qtbase`;
it doesn't need the rest of Qt.

There's no GPU provider on the Mac, so the model runs on the CPU. Homebrew's ONNX
Runtime is the slower of the two builds tried; for speed, point CMake at Microsoft's
macOS release with `-DONNXRUNTIME_ROOT`, as the packaging script does.

### The model

The model is BiRefNet (`ZhengPeng7/BiRefNet`) at the Hugging Face revision pinned in
`tools/MODEL.lock`. The first `cmake` in a build tree runs `tools/export_onnx.py`, which
downloads that revision (450 MB, kept in Hugging Face's cache in `~/.cache/huggingface`),
checks the weights' SHA-256 against `hf_weights_sha256` in the lock file, and exports
them to ONNX at `BUILD/models/birefnet_general_1024.onnx` (929 MB). That takes about
half a minute and 7 GB of RAM after the download. Configuring again reuses the file.

The export is an FP32 model with a fixed 1x3x1024x1024 input that outputs logits, and
maps torchvision's deformable convolution to ONNX's `DeformConv` (opset 19), which ONNX
Runtime runs natively. On macOS it gives the same bytes every time, whose SHA-256 is
`onnx_sha256` in the lock file; CMake warns if a build's export differs, which may
happen on other platforms, and uses it anyway. The SHA-256 of the build's copy goes
into the binaries, and the app checks the model against it on its first launch.

`-DBGREMOVE_MODEL=FILE` uses an export you already have instead, for example one copied
from another build tree, and skips the download.

### Building

```sh
cmake -G Ninja -B build -DBGREMOVE_GUI=ON
ninja -C build
open "build/BG Remove.app"     # macOS
build/bg-remove                # Linux
```

On the GPU machine, point CMake at the unpacked releases and turn the providers on:

```sh
cmake -G Ninja -B build -DBGREMOVE_GUI=ON \
      -DONNXRUNTIME_ROOT=$HOME/.local/opt/onnxruntime-linux-x64-gpu_cuda13-1.32.0 \
      -DBGREMOVE_ENABLE_CUDA=ON -DBGREMOVE_ENABLE_TENSORRT=ON \
      -DTENSORRT_ROOT=$HOME/.local/opt/TensorRT-10.14.1.48
```

Without `ONNXRUNTIME_ROOT`, ONNX Runtime is found with pkg-config (`libonnxruntime`), as
on the Mac. The release's own `.pc` and CMake files point at paths it doesn't ship, so
they aren't used. `TENSORRT_ROOT` goes into the binary's search path; CUDA and cuDNN
come from the system. The binary opens NVML and TensorRT at run time, so a GPU build
still starts, and runs on the CPU, on a machine without them.

`-DBGREMOVE_GUI=OFF` builds just the library, the command-line tool and the tests,
without Qt. The app run from the build tree uses the build's model, or wherever
`BGREMOVE_APP_MODEL` points. Its code is in `src/gui/`, as a library the tests link too.
`"BG Remove.app/Contents/MacOS/BG Remove" --check IMAGE OUTPUT` (on Linux,
`bg-remove --check IMAGE OUTPUT`) cuts out IMAGE and saves it as OUTPUT without a window
and exits, with the command's exit codes (0 done, 2 bad arguments, 3 can't open, 4 model
problem, 5 can't save); the packaging scripts use it to try the finished app.

### Running the tests

```sh
ctest --test-dir build              # the C++ tests, including the model and app tests
.venv/bin/python -m pytest -q       # the Python reference's tests
```

Most of the C++ tests compare against data from the Python reference. The first test ctest
runs, `golden_data`, writes that data to `build/golden/` with `tools/make_golden.py`,
which runs the pinned PyTorch model on the CPU once. The inference tests
(`bgremove_model_tests`) use the build's model, or wherever `-DBGREMOVE_TEST_MODEL=...`
points, and take a few minutes on CPU. In a GPU build the A0 and determinism tests run
on every provider the build has; the first TensorRT run builds the engine, which takes
a few minutes. Several tests load the 929 MB model at once if ctest runs them in
parallel, a few GB of RAM each, so on a machine with 16 GB or less keep to the default
of one at a time.

With `-DBGREMOVE_GUI=ON`, ctest also runs `gui`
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

Nothing in the tests uses the network. To check, run them in a network namespace with
only loopback:

```sh
unshare -rn sh -c 'ip link set lo up; ctest --test-dir build'
```

macOS has no network namespaces; `sandbox-exec` (deprecated, but still there) does the
same job with a profile that only allows loopback:

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)
  (allow network* (local ip "localhost:*"))(allow network* (remote ip "localhost:*"))' \
  ctest --test-dir build
```

### Packaging

On the Mac, unpack Microsoft's macOS release of ONNX Runtime outside the repo and pass
it in:

```sh
cd ~/.local/opt
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-osx-arm64-1.32.0.tgz
tar xzf onnxruntime-osx-arm64-1.32.0.tgz
cd -
tools/package_macos.sh ~/.local/opt/onnxruntime-osx-arm64-1.32.0
```

It writes `work/release/BG-Remove-VERSION-macos-arm64.dmg` (about 570 MB; the app is
about 1 GB, most of it the model) and its SHA-256. It configures and builds the app in
`build-app/` (exporting the model there the first time) and lets `macdeployqt` copy Qt
and every library into the app. Then it drops Qt's image plugins (the app decodes with
its own decoder), removes search paths that lead outside the app, copies in the model
and each library's license files from Homebrew, fails if any file in the app loads
something from outside the app or the system, writes the oldest macOS the files run on
into `Info.plist`, and signs everything again, since editing a file voids its signature.
The signatures are ad hoc; with `CODESIGN_IDENTITY="Developer ID Application: ..."` it
signs with that certificate and the hardened runtime instead, and notarizing
(`xcrun notarytool`) is up to you. Before packing it runs the app once with `--check`,
which cuts out a test image (a desktop picture, or `BGREMOVE_CHECK_IMAGE`) and saves it
without a window, under an empty `HOME` with `DYLD_PRINT_LIBRARIES`, and fails if
anything loaded from outside the app.

Both scripts export the model into `build-app/` the first time, like any new build tree.
To reuse an export you already have, set `BGREMOVE_MODEL`, e.g.
`BGREMOVE_MODEL=build/models/birefnet_general_1024.onnx tools/package_macos.sh ...`.

On Linux:

```sh
tools/package_linux.sh ~/.local/opt/onnxruntime-linux-x64-gpu_cuda13-1.32.0 ~/.local/opt/TensorRT-10.14.1.48
```

configures and builds the app in `build-app/` with CUDA and TensorRT, installs it with
`cmake --install`, and writes `work/release/BG-Remove-VERSION-linux-x86_64.tar.gz`
(about 770 MB, most of it the model) and its SHA-256. The app finds ONNX Runtime in the
`lib` folder next to it. `THIRD_PARTY_NOTICES.md` (installed with it) has the licenses;
no NVIDIA files and no Qt are shipped. Before packing, the script runs `bg-remove --check`
once with an empty environment and a fresh home on `BGREMOVE_CHECK_IMAGE` (by default the
first picture in `/usr/share/backgrounds`, `wallpapers` or `pixmaps`), and fails unless
it loaded ONNX Runtime from the tree and nothing from the build's ONNX Runtime, TensorRT
or build folders.

## The command-line tool

`build/bgremove` runs the app's pipeline on one file and writes the result. The tests
compare the app's output with it, and it's handy for trying settings.

```sh
build/bgremove photo.jpg                     # writes photo_nobg.png next to it
build/bgremove photo.jpg -o out.webp         # the format follows the extension
build/bgremove scan.tif --format tiff --depth 16
build/bgremove photo.jpg --mask-only -o mask.png
build/bgremove photo.jpg --refine colors     # the model's edge, cleaned-up edge colors
build/bgremove photo.jpg --device cuda
```

| Flag | Default | Effect |
| --- | --- | --- |
| `-o, --output FILE` | `NAME_nobg.EXT` next to the input | the output file |
| `--format png\|webp\|tiff` | from OUTPUT's extension, else png | output container |
| `--depth 8\|16` | the input's (8 for WebP) | output bit depth; 16 with WebP is an error |
| `--device auto\|cpu\|cuda\|tensorrt` | auto | where the model runs; auto tries TensorRT, CUDA, then the CPU |
| `--model general\|PATH` | general | the build's model, or another `.onnx` file |
| `--mask-only` | off | write just the alpha as a one-channel image |
| `--refine full\|colors\|none` | full | how the edge is rebuilt, see below |
| `--no-refine` | off | the same as `--refine none` |
| `--params FILE` | built in | refinement settings, params.json style; missing keys keep the built-in values |
| `--threads N` | all cores | threads for refinement, compression and the CPU provider |
| `--png-level 0-9` | 2 | zlib level for PNG and TIFF, lossless preset for WebP |
| `--max-megapixels N` | 64 | refuse larger images before decoding them |
| `--overwrite` | off | replace the output if it exists; otherwise it's skipped |
| `-h, --help`, `--version` | | |

`--refine full`, what the app does, runs the guided filter on the alpha and estimates the
edge colors with blur fusion. Where the photo can't tell subject from background, such
as a dark sleeve on a dark stage, the filter could only blur the model's edge, so there
the alpha falls back to the plain upsampled one (`fallback` in params.json). Where the
model's edge is soft rather than a crisp line, as around hair, a second pass with a
larger window takes over and pulls the strands out of the model's blur (`soft_pass`).
`--refine colors` keeps the plain upsampled alpha everywhere but still estimates the edge
colors, which takes the background's tint out of hair and other soft edges.
`--refine none` uses the plain alpha and the source's colors.

WebP output is 8-bit only and turns gray images into RGB. PNG and TIFF keep gray as
gray+alpha. TIFF output has no EXIF.

`--device auto` says on stderr which provider it picked and how many of the model's
nodes each provider got. Asking for a provider that isn't there exits with 4. The model
always runs in FP32, and FP32 on the GPU really is FP32 (TF32 is off).

TensorRT builds an engine for the model the first time, which takes two to four
minutes and up to 10 GB of RAM, and keeps it in `tensorrt/` in bgremove's cache folder
(`~/.cache/bgremove`, or `$XDG_CACHE_HOME/bgremove`). Its file name has the model's hash,
the TensorRT version and the GPU in it, so a change to any of them builds a new one.
Delete the folder to start over.

The exit codes:

| Code | Meaning |
| --- | --- |
| 0 | done, or skipped because the output exists |
| 2 | bad arguments |
| 3 | unsupported, corrupt or oversized input |
| 4 | model missing, wrong hash, or the execution provider failed |
| 5 | output couldn't be written |

## The Python reference

`tools/` also holds the Python reference implementation the C++ was checked against:
decoding and the model's input (`common.py`), refinement (`refine_ref.py`) and the test
images (`make_synthetic.py`, `make_manifest.py fake`). `make_golden.py` uses them to
write the data the C++ tests compare against, and with `--a0` runs the pinned PyTorch
model on the CPU, caching its output in `work/a0_cache/` (`BGREMOVE_WORK` moves `work/`).
`python -m pytest -q` runs the reference's own tests.

## Layout

```
include/bgremove/    public headers
src/                 io, infer, refine, gui (the desktop app), cli (the command-line tool)
params/params.json   refinement settings, embedded into the build
tests/               GoogleTest
tools/               model export, packaging scripts, and the Python reference the tests use
tools/MODEL.lock     the pinned model revision and the hashes of its weights and ONNX export
tools/licenses/      license texts the app needs that Homebrew doesn't ship (Qt's)
```
