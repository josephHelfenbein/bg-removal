# bgremove

A command-line tool that removes the background from photos on your own machine. It
runs BiRefNet at 1024x1024, then rebuilds the alpha and edge colors at full resolution
with a fast guided filter and blur-fusion foreground estimation. Nothing gets uploaded.

Phase 1 built the Python reference implementation, the evaluation and tuning scripts,
and the ONNX export. Phase 2 added the C++ pipeline on ONNX Runtime's CPU provider:
decoding (JPEG, PNG, WebP, TIFF), the model, and PNG output. Phase 3 added the
refinement in C++ (the fast guided filter and blur-fusion foreground colors), 16-bit
output, WebP and TIFF output, and `--mask-only`.

## Setup (macOS, Apple Silicon)

```sh
brew install cmake ninja pkgconf jpeg-turbo libspng webp libtiff little-cms2 \
             zlib-ng-compat onnxruntime googletest python@3.12

/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

A few Homebrew names differ from what you might expect. libjpeg-turbo is `jpeg-turbo`,
and pkg-config is now `pkgconf`, though `pkg-config` still works as an alias.
`zlib-ng-compat` is installed but nothing links it yet, because Homebrew's libspng is
built against the system zlib.

## C++ build

```sh
cmake -G Ninja -B build
ninja -C build
ctest --test-dir build
```

Most of the tests compare against data from the Python reference. The first test ctest
runs, `golden_data`, writes that data to `build/golden/` with `tools/make_golden.py`,
which needs the venv. The inference tests (`bgremove_model_tests`) are only built when
the exported model is at `work/models/birefnet_general_1024.onnx`, or wherever
`-DBGREMOVE_TEST_MODEL=...` points. They take a few minutes on CPU.

The fuzz targets are off by default. Apple's clang doesn't ship libFuzzer, so build
them with Homebrew's llvm. Apple's linker can't link that compiler's objects, so this
also needs `brew install lld`:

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

`BGREMOVE_ENABLE_CUDA` and `BGREMOVE_ENABLE_TENSORRT` exist but don't do anything yet.
They're for Phase 4.

## Running it

```sh
build/bgremove photo.jpg                       # writes photo_nobg.png next to it
build/bgremove photo.jpg -o out.webp           # the format follows the extension
build/bgremove scan.tif --format tiff --depth 16
build/bgremove photo.jpg --mask-only -o mask.png
build/bgremove photo.jpg --no-refine --timings
```

WebP output is 8-bit only and turns gray images into RGB. PNG and TIFF keep gray as
gray+alpha. `--params FILE` takes a params.json-style file; any keys it leaves out keep
their built-in values.

The model is looked up at `~/Library/Caches/bgremove/models/birefnet_general_1024.onnx`
(`$XDG_CACHE_HOME/bgremove/models` on Linux), and its SHA-256 has to match
`tools/MODEL.lock`. There's no `download-model` command yet, so copy the file that
`tools/export_onnx.py` wrote there, or skip the lookup and the hash check with
`--model work/models/birefnet_general_1024.onnx`.

Run `bgremove --help` for the flags. An existing output is left alone unless you pass
`--overwrite`. The exit codes are the spec's:

| Code | Meaning |
| --- | --- |
| 0 | done, or skipped because the output exists |
| 2 | bad arguments |
| 3 | unsupported, corrupt or oversized input |
| 4 | model missing, wrong hash, or ONNX Runtime failed |
| 5 | output couldn't be written |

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

Two scripts check the C++ build against the Python reference:

```sh
python tools/parity_cpp.py MANIFEST --exe build/bgremove --model work/models/birefnet_general_1024.onnx
python tools/scale_test.py --exe build/bgremove --model work/models/birefnet_general_1024.onnx
```

`parity_cpp.py` runs both implementations over a manifest and fails if any mean metric
differs by more than 1%. `scale_test.py` times 1, 12 and 50 MP images, checks that the
output size matches the input, and checks that peak memory stays under 8 GB.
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
src/                 io, infer, refine, cli
params/params.json   refinement settings, embedded into the C++ build
tests/               GoogleTest
fuzz/                libFuzzer targets
tools/               Python reference implementation and scripts
tools/MODEL.lock     pinned model revision, its training sets, ONNX hash
docs/DECISIONS.md    choices the spec left open
```
