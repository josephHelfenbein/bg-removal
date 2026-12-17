#!/bin/sh
# Builds BG Remove, the desktop app, as a Linux tarball: bin/bg-remove with the
# CUDA and TensorRT providers, its .desktop file, the model in
# share/bgremove/models and the ONNX Runtime libraries it needs, installed with
# cmake --install into BG-Remove-VERSION-linux-x86_64/ and packed with tar. Qt,
# the image libraries, CUDA, cuDNN and TensorRT aren't included; the README
# says what to install.
#
#   tools/package_linux.sh ONNXRUNTIME_ROOT TENSORRT_ROOT [OUT_DIR]
#
# OUT_DIR defaults to work/release; the build tree is build-app/. The model is
# the one CMake exports from Hugging Face when it configures that tree, which
# needs the Python venv (see the README), or BGREMOVE_MODEL, an export you
# already have, such as build/models/birefnet_general_1024.onnx. The script
# runs the app once on BGREMOVE_CHECK_IMAGE (by default the first picture in
# /usr/share/backgrounds, wallpapers or pixmaps) and checks that it loaded ONNX
# Runtime from the tarball.
set -eu

if [ $# -lt 2 ]; then
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
ort=$1
trt=$2
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${3:-$repo/work/release}
build=$repo/build-app
fail() {
  echo "package_linux.sh: $*" >&2
  exit 1
}

# Configuring exports the model from Hugging Face the first time, unless
# BGREMOVE_MODEL names one.
cmake -G Ninja -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBGREMOVE_BUILD_TESTS=OFF -DBGREMOVE_GUI=ON \
  -DONNXRUNTIME_ROOT="$ort" -DBGREMOVE_ENABLE_CUDA=ON -DBGREMOVE_ENABLE_TENSORRT=ON -DTENSORRT_ROOT="$trt" \
  -DBGREMOVE_MODEL="${BGREMOVE_MODEL:-}"
ninja -C "$build" bgremove_app

version=$(sed -n 's/^CMAKE_PROJECT_VERSION:STATIC=//p' "$build/CMakeCache.txt")
name=BG-Remove-$version-linux-x86_64
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
root=$stage/$name
cmake --install "$build" --prefix "$root"

# Run it once, as a user without the build tree or its library paths would:
# --check opens the image, checks and runs the bundled model and saves the
# cutout. LD_DEBUG=libs lists each library as it's initialized.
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
# ld.so names them as it found them (bin/../lib/...), so each path, and each
# folder they're compared with, is resolved first.
sed -n 's/^ *[0-9]*:[[:space:]]*calling init: //p' "$stage/check.log" | while IFS= read -r f; do
  readlink -f "$f"
done | sort -u > "$stage/loaded"
real() { (cd "$1" && pwd -P); }
grep -q "^$(real "$root/lib")/libonnxruntime" "$stage/loaded" || fail "the app didn't load the tarball's ONNX Runtime"
# Nothing may come from the build: the ONNX Runtime or TensorRT folders it was
# built against, or the build tree.
leaked=$(grep -e "^$(real "$ort")/" -e "^$(real "$trt")/" -e "^$(real "$build")/" "$stage/loaded" || true)
[ -z "$leaked" ] || { echo "$leaked" >&2; fail "the app loaded libraries from the build's folders"; }
echo "it loaded $(wc -l < "$stage/loaded") libraries, none from the build"

mkdir -p "$out"
tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$out/$name.tar.gz"
cat "$out/$name.tar.gz.sha256"
