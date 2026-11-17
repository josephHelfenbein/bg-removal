# bgremove

A command-line tool that removes the background from photos on your own machine. It
runs BiRefNet at 1024x1024, then rebuilds the alpha and edge colors at full resolution
with a fast guided filter and blur-fusion foreground estimation. Nothing gets uploaded.

This is Phase 1, which covers the Python reference implementation, the evaluation and
tuning scripts, and the ONNX export. The C++ side is only a build skeleton for now;
`bgremove --version` works and that's all.

## Setup (macOS, Apple Silicon)

```sh
brew install cmake ninja pkgconf jpeg-turbo libspng webp libtiff little-cms2 \
             zlib-ng-compat onnxruntime googletest python@3.12

/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

A few Homebrew names differ from what you might expect. libjpeg-turbo is `jpeg-turbo`,
and pkg-config is now `pkgconf`, though `pkg-config` still works as an alias.
`zlib-ng-compat` is keg-only, so once Phase 2 links against it, CMake will need
`/opt/homebrew/opt/zlib-ng-compat` on `CMAKE_PREFIX_PATH`.

## C++ build

```sh
cmake -G Ninja -B build
ninja -C build
ctest --test-dir build
```

The fuzz targets are off by default. Apple's clang doesn't ship libFuzzer, so build
them with Homebrew's llvm:

```sh
cmake -G Ninja -B build-fuzz -DBGREMOVE_FUZZ=ON -DCMAKE_CXX_COMPILER=/opt/homebrew/opt/llvm/bin/clang++
```

`BGREMOVE_ENABLE_CUDA` and `BGREMOVE_ENABLE_TENSORRT` exist but don't do anything yet.
They're for Phase 4.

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
```

`infer_ref.py` accepts files, directories or manifest CSVs. It caches the model output
by the SHA-256 of each input file, so the later steps never run the model again. It
uses MPS when available; on the test images MPS agrees with CPU to about 1e-5.
`refine_ref.py` takes `--no-refine`, `--foreground multilevel` and `--depth 16`.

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
src/                 io, infer, refine, cli
params/params.json   refinement settings, embedded into the C++ build from Phase 2
tests/               GoogleTest
fuzz/                libFuzzer targets
tools/               Python reference implementation and scripts
tools/MODEL.lock     pinned model revision, its training sets, ONNX hash
docs/DECISIONS.md    choices the spec left open
```
