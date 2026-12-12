#!/bin/sh
# Builds the Linux release tarball: bgremove with the CUDA and TensorRT
# providers, plus the ONNX Runtime libraries it needs, installed with
# cmake --install into bgremove-VERSION-linux-x86_64/ and packed with tar.
# CUDA, cuDNN and TensorRT aren't included; the README says what to install.
#
#   tools/package_linux.sh [--app] ONNXRUNTIME_ROOT TENSORRT_ROOT [OUT_DIR]
#
# OUT_DIR defaults to work/release. The build tree is build-release/.
#
# --app builds BG-Remove-VERSION-linux-x86_64/ instead, in build-app/: the
# same, plus BG Remove, the desktop app (bin/bg-remove), its .desktop file and
# the model in share/bgremove/models. Qt isn't included; it comes from the
# system (qt6-base, and qt6-wayland under Wayland). The model is the one
# download-model caches, or BGREMOVE_MODEL; its SHA-256 has to match
# tools/MODEL.lock. The script runs the app once on BGREMOVE_CHECK_IMAGE (by
# default the first picture in /usr/share/backgrounds, wallpapers or pixmaps)
# and checks that it loaded ONNX Runtime from the tarball.
set -eu

app=
if [ "${1:-}" = --app ]; then
  app=1
  shift
fi
if [ $# -lt 2 ]; then
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
ort=$1
trt=$2
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${3:-$repo/work/release}
fail() {
  echo "package_linux.sh: $*" >&2
  exit 1
}

if [ -n "$app" ]; then
  # The model, checked before anything is built.
  lock_value() { sed -n "s/^$1 *= *//p" "$repo/tools/MODEL.lock"; }
  model_file=$(lock_value onnx_file)
  model=${BGREMOVE_MODEL:-${XDG_CACHE_HOME:-$HOME/.cache}/bgremove/models/$model_file}
  [ -f "$model" ] || fail "no model at $model; run bgremove download-model or set BGREMOVE_MODEL"
  echo "checking $model"
  [ "$(sha256sum "$model" | cut -d' ' -f1)" = "$(lock_value onnx_sha256)" ] ||
    fail "$model doesn't match the SHA-256 in tools/MODEL.lock"
  build=$repo/build-app
  gui=ON
else
  build=$repo/build-release
  gui=OFF
fi

cmake -G Ninja -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBGREMOVE_BUILD_TESTS=OFF -DBGREMOVE_GUI=$gui \
  -DONNXRUNTIME_ROOT="$ort" -DBGREMOVE_ENABLE_CUDA=ON -DBGREMOVE_ENABLE_TENSORRT=ON -DTENSORRT_ROOT="$trt"
ninja -C "$build"

version=$("$build/bgremove" --version | cut -d' ' -f2)
if [ -n "$app" ]; then
  name=BG-Remove-$version-linux-x86_64
else
  name=bgremove-$version-linux-x86_64
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cmake --install "$build" --prefix "$stage/$name"

if [ -n "$app" ]; then
  root=$stage/$name
  mkdir -p "$root/share/bgremove/models"
  cp "$model" "$root/share/bgremove/models/$model_file"

  # Run it once, as a user without a model cache or the build's library paths
  # would: --check opens the image, finds and checks the bundled model, runs it
  # and saves the cutout. LD_DEBUG=libs lists each library as it's initialized.
  check_image=${BGREMOVE_CHECK_IMAGE:-$(find /usr/share/backgrounds /usr/share/wallpapers /usr/share/pixmaps \
    -type f \( -name '*.jpg' -o -name '*.png' \) 2> /dev/null | head -n 1)}
  [ -n "$check_image" ] || fail "no picture to test with; set BGREMOVE_CHECK_IMAGE"
  mkdir "$stage/home"
  echo "running the app on $check_image"
  if ! env -i HOME="$stage/home" PATH=/usr/bin:/bin QT_QPA_PLATFORM=offscreen LD_DEBUG=libs \
    "$root/bin/bg-remove" --check "$check_image" "$stage/check_out.png" 2> "$stage/check.log"; then
    grep -v '^ *[0-9]*:' "$stage/check.log" >&2
    fail "the app's --check run failed"
  fi
  # ld.so names them as it found them (bin/../lib/...), so each path, and
  # each folder they're compared with, is resolved first.
  sed -n 's/^ *[0-9]*:[[:space:]]*calling init: //p' "$stage/check.log" | while IFS= read -r f; do
    readlink -f "$f"
  done | sort -u > "$stage/loaded"
  real() { (cd "$1" && pwd -P); }
  grep -q "^$(real "$root/lib")/libonnxruntime" "$stage/loaded" || fail "the app didn't load the tarball's ONNX Runtime"
  # Nothing may come from the build: the ONNX Runtime or TensorRT folders it
  # was built against, or the build tree.
  leaked=$(grep -e "^$(real "$ort")/" -e "^$(real "$trt")/" -e "^$(real "$build")/" "$stage/loaded" || true)
  [ -z "$leaked" ] || { echo "$leaked" >&2; fail "the app loaded libraries from the build's folders"; }
  echo "it loaded $(wc -l < "$stage/loaded") libraries, none from the build"
fi

mkdir -p "$out"
tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$out/$name.tar.gz"
cat "$out/$name.tar.gz.sha256"
