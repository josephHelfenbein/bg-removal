# BG Remove

BG Remove is a desktop app for macOS and Linux that removes the background from photos.
You open an image, it shows the cutout, you can touch it up with a brush, and you save
it as a PNG, WebP or TIFF with transparency. Everything runs on your own machine; the
app never uses the network.

It's written in C++, with Qt for the window and ONNX Runtime to run the neural
network. The network is [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), a published
segmentation model. The code here handles everything around it: reading and writing
images, and turning the network's low-resolution output into a clean full-resolution
cutout (see [How it works](#how-it-works)).

![BG Remove showing a cutout of a portrait over a checkerboard](docs/images/app.jpg)

Some results, with the originals on top and what the app saved underneath:

![Three photos and their cutouts: a man waving in front of a crowd, a man holding up a graphics card on a stage, and two people standing in a lobby](docs/images/before-after.jpg)

## Building and running

The build downloads the model from Hugging Face the first time, so it needs an internet
connection, about 3 GB of free disk space and 8 GB of RAM. After that, nothing uses the
network.

### macOS (Apple Silicon)

Install the libraries with [Homebrew](https://brew.sh), and make a Python environment
for the model download:

```sh
brew install cmake ninja pkgconf jpeg-turbo libspng webp libtiff little-cms2 zlib-ng \
             onnxruntime qtbase python@3.12
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

Then build and run:

```sh
cmake -G Ninja -B build
ninja -C build
open "build/BG Remove.app"
```

On a Mac the model runs on the CPU, which takes from a few seconds to half a minute
per image depending on the Mac and the image. Homebrew's ONNX Runtime works but was the
slower of the two builds tried; Microsoft's release is faster (pass its folder with
`-DONNXRUNTIME_ROOT`, as on Linux below).

### Linux, with Docker (any distribution)

This builds the same self-contained app as the Linux download, inside Docker, so the
only thing to install is [Docker](https://docs.docker.com/engine/install/) (you need
to be in the `docker` group, or run it with `sudo`). It works the same on Ubuntu,
Debian, Arch or Fedora, needs about 10 GB of free disk space, and makes an x86_64 app:

```sh
tools/package_linux_docker.sh
cd work/release
tar xzf BG-Remove-0.1.0-linux-x86_64.tar.gz
BG-Remove-0.1.0-linux-x86_64/bg-remove
```

The first run takes a while: it exports the model in one container (as described in
[What the first build does](#what-the-first-build-does)), sets up Qt and the image
libraries in another and builds the app there, then checks the result by running it
once. Later runs reuse the model and the build environment. The finished app runs
the model on an NVIDIA GPU if the NVIDIA driver, CUDA 13 and cuDNN 9 are installed,
and on the CPU otherwise. `README.txt` in the unpacked folder says how to add it to
the applications menu.

### Linux, built natively (Arch)

These steps are for Arch Linux, where the app was developed. Other distributions need
Qt 6.5 or newer, libjpeg-turbo 3.0 or newer, libtiff 4.5 or newer, and zlib-ng.
Ubuntu and Debian don't package new enough versions of all of these, so use Docker
there.

```sh
sudo pacman -S --needed cmake ninja pkgconf libjpeg-turbo libspng libwebp libtiff lcms2 \
                        zlib-ng qt6-base qt6-wayland uv
uv python install 3.12
$(uv python find 3.12) -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

(The Python packages are pinned to versions tested on Python 3.12, which Arch no
longer packages, so this uses [uv](https://docs.astral.sh/uv/) to get it.)

ONNX Runtime comes from Microsoft's release, unpacked anywhere outside the repo. Pick
the CPU version, or the GPU version if you have an NVIDIA card:

```sh
mkdir -p ~/.local/opt && cd ~/.local/opt
# CPU:
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz
tar xzf onnxruntime-linux-x64-1.32.0.tgz
# or NVIDIA GPU (also: sudo pacman -S cuda cudnn):
curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz
tar xzf onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz
cd -
```

Then build, pointing CMake at it, and run:

```sh
cmake -G Ninja -B build -DONNXRUNTIME_ROOT=$HOME/.local/opt/onnxruntime-linux-x64-1.32.0
# or, for the GPU version:
cmake -G Ninja -B build -DONNXRUNTIME_ROOT=$HOME/.local/opt/onnxruntime-linux-x64-gpu_cuda13-1.32.0 \
      -DBGREMOVE_ENABLE_CUDA=ON
ninja -C build
build/bg-remove
```

A CUDA build runs the model on the GPU when it can, and falls back to the CPU (saying
why on the terminal) when the driver, CUDA 13 or cuDNN 9 is missing.

It was tested with CMake 4.5, GCC 16, Qt 6.12, ONNX Runtime 1.32, and CUDA 13.5 with
cuDNN 9.28 on an RTX 4070.

### What the first build does

The first `cmake` in a build folder runs `tools/export_onnx.py`. That downloads
BiRefNet (450 MB) at the exact revision pinned in `tools/MODEL.lock`, checks its hash,
and converts it to the ONNX format the app runs, writing
`build/models/birefnet_general_1024.onnx` (929 MB). It takes about half a minute and
7 GB of RAM after the download. Later builds reuse the file.

BiRefNet is only published as PyTorch weights, which is why the build needs Python.
The app itself doesn't use Python.

### Build options

| Option | Default | What it does |
| --- | --- | --- |
| `-DONNXRUNTIME_ROOT=DIR` | none | use an unpacked ONNX Runtime release; without it, pkg-config finds one |
| `-DBGREMOVE_ENABLE_CUDA=ON` | off | run the model on an NVIDIA GPU (needs the GPU release of ONNX Runtime) |
| `-DBGREMOVE_MODEL=FILE` | none | use an ONNX export you already have instead of making one |
| `-DBGREMOVE_PYTHON=FILE` | `.venv/bin/python` | the Python that exports the model |
| `-DBGREMOVE_BUILD_TESTS=ON` | off | build the tests (see [Tests](#tests)) |
| `-DBGREMOVE_GUI=OFF` | on | skip the app; build only the library and command-line tool, without Qt |

## Using the app

Open an image by dropping it on the window (or on the Dock icon on a Mac), with
File › Open, or by naming it on the command line. JPEG, PNG, WebP and TIFF up to
64 megapixels work. The status bar says what's happening while the model runs, then
the cutout appears over a checkerboard.

- **Zoom and pan** like in Preview: pinch or ⌘-scroll to zoom, scroll or drag to pan,
  double-click to switch between fit and 100%. The View menu has the same commands.
- **Touch up** with Erase (E) and Restore (R): Erase removes what the model kept,
  Restore brings back what it removed. While restoring, the original image shows
  faintly behind the cutout. `[` and `]` change the brush size, Space pans while a
  brush is selected, and Pan (H) goes back to plain dragging. Undo and Redo work a
  stroke at a time.
- **Save** with File › Save As (⇧⌘S) as PNG, lossless WebP or TIFF. The file is the
  same size and bit depth as the original (WebP is always 8-bit) and keeps its color
  profile and EXIF data.

On Linux the shortcuts use Ctrl instead of ⌘. The app uses a few GB of memory while
open, most of it the loaded model.

![Zoomed in to 100% on a 3072x2125 photo with the Restore brush selected: individual strands of gray hair are kept, and the original background shows faintly behind the cutout](docs/images/editing.jpg)

Above, a 3072x2125 photo zoomed in to 100% to check the hair, with the Restore brush
selected. The original's background (the green logo, top left) shows faintly so you can
see what there is to bring back; the circle is the brush.

## How it works

1. **Decode.** The image is read with libjpeg-turbo, libspng, libwebp or libtiff,
   rotated according to its EXIF data, and kept at full resolution and bit depth.
2. **Run the model.** BiRefNet always takes a 1024x1024 sRGB image, so the app makes
   a resized copy (converting the colors with Little CMS if the photo isn't sRGB) and
   runs it through ONNX Runtime. Out comes a 1024x1024 alpha matte: for each pixel,
   how likely it is to be the subject.
3. **Refine the edges.** Scaled back up to a 12 or 50 megapixel photo, that matte is
   blurry. A fast guided filter (He & Sun, 2015) uses the full-size photo to sharpen
   it, snapping the edge to where the colors actually change. Where the photo has no
   visible edge (a dark sleeve on a dark background) the filter can't help, so the app
   falls back to the model's own edge there. Hair gets a second pass with a bigger
   window, which pulls individual strands out of the model's blur.
4. **Fix edge colors.** Pixels at a soft edge are a mix of the subject and the old
   background, which leaves colored fringes. Blur-fusion foreground estimation (Forte,
   2021) estimates the subject's own color there.
5. **Save.** The cutout is written with its alpha channel, color profile and EXIF.
   PNG and TIFF are compressed on several threads, because single-threaded compression
   was one of the slowest steps for large images.

The filter settings are in `params/params.json`. They were chosen by comparing results
on a set of real photos (dark clothing on dark backgrounds, hair against busy scenes)
and are compiled into the app.

The C++ pipeline was first written in Python (in `tools/`), and the tests check that
the two agree, so the Python version documents the math in a shorter form.

Brush edits don't re-run the model or the filter. The app keeps the refined matte,
applies the strokes on top, and re-renders only the rows a stroke touched, which is
what makes painting on a large image feel immediate.

## Tests

The tests are off by default. They need GoogleTest (`googletest` in Homebrew, `gtest`
on Arch) and a few more Python packages:

```sh
.venv/bin/pip install -r tools/requirements-tests.txt
cmake -G Ninja -B build -DBGREMOVE_BUILD_TESTS=ON
ninja -C build
ctest --test-dir build           # C++ tests, about 10 minutes
.venv/bin/python -m pytest -q    # tests of the Python reference
```

Most C++ tests compare against results from the Python reference. The first test,
`golden_data`, generates those with `tools/make_golden.py`, which also runs the model
once in PyTorch. Then:

- the decoders, resizing, filter and edge colors are checked against Python on small
  synthetic images;
- the full pipeline is checked against Python's on real model output;
- the app's window is driven without a screen, and its saved files are checked to be
  identical to the command-line tool's, with and without brush edits.

Several tests load the model, a few GB of RAM each, so leave ctest running one test at
a time (the default) on a machine with 16 GB or less.

## Packaging

To build a self-contained app to hand to someone else:

```sh
tools/package_macos.sh ONNXRUNTIME_DIR   # macOS: a .dmg with everything inside
tools/package_linux_docker.sh            # Linux: a tarball with everything but CUDA inside
```

On macOS, `ONNXRUNTIME_DIR` is Microsoft's macOS release
([onnxruntime-osx-arm64-1.32.0.tgz](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0)),
unpacked, rather than Homebrew's copy, because it's faster. The script builds the app
in `build-app/`. Set `BGREMOVE_MODEL=build/models/birefnet_general_1024.onnx` to reuse
the model from your normal build instead of exporting it again.

The Linux package is built in Docker, from Linux or a Mac (where the x86_64 build is
emulated and slower), on Ubuntu 22.04 so it runs on most distributions from 2022 on.
The image from `tools/linux/Dockerfile` has Qt, ONNX Runtime's GPU release and the
image libraries, each pinned to a version and checksum. The tarball bundles all of them
and the model. To use an NVIDIA GPU, the system needs the driver, CUDA 13 and cuDNN 9.
Without them it runs on the CPU. It uses the model from `build/models/`, and exports
one there first if there isn't one.

Both scripts run the finished app once on a test image to check that it doesn't depend
on anything from the build machine, and write the result to `work/release/`. The
comments at the top of each script have the details.

## The command-line tool

The build also makes `build/bgremove`, which runs the same pipeline on one file. The
tests use it, and it's handy for trying settings:

```sh
build/bgremove photo.jpg                   # writes photo_nobg.png next to it
build/bgremove photo.jpg -o out.webp       # the format follows the extension
build/bgremove photo.jpg --refine colors   # skip the guided filter
build/bgremove photo.jpg --params my.json  # try other filter settings
build/bgremove --help                      # all options
```

`--refine` takes `full` (what the app does), `colors` (keep the model's edge, but fix
its colors) or `none` (the model's edge and the original colors), which makes it easy
to see what each step contributes.

## Project layout

```
src/io/              image decoding and encoding, color profiles, EXIF
src/infer/           preparing the model's input, running it with ONNX Runtime
src/refine/          the guided filter, edge colors, and composing the cutout
src/gui/             the app's window (Qt)
src/cli/             the command-line tool
include/bgremove/    the library's public API, which the app uses
params/params.json   the filter settings
docs/images/         the pictures in this README
tests/               C++ tests (GoogleTest)
tools/export_onnx.py downloads the model and converts it to ONNX (run by CMake)
tools/MODEL.lock     the pinned model revision and its hashes
tools/               also: the Python reference the tests compare against, and the
                     packaging scripts
```

`THIRD_PARTY_NOTICES.md` lists the libraries and the model, with their licenses.
