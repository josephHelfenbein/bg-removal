#!/bin/sh
# Builds the Linux release tarball: bgremove with the CUDA and TensorRT
# providers, plus the ONNX Runtime libraries it needs, installed with
# cmake --install into bgremove-VERSION-linux-x86_64/ and packed with tar.
# CUDA, cuDNN and TensorRT aren't included; the README says what to install.
#
#   tools/package_linux.sh ONNXRUNTIME_ROOT TENSORRT_ROOT [OUT_DIR]
#
# OUT_DIR defaults to work/release. The build tree is build-release/.
set -eu

if [ $# -lt 2 ]; then
  sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
ort=$1
trt=$2
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${3:-$repo/work/release}

cmake -G Ninja -S "$repo" -B "$repo/build-release" -DCMAKE_BUILD_TYPE=Release -DBGREMOVE_BUILD_TESTS=OFF \
  -DONNXRUNTIME_ROOT="$ort" -DBGREMOVE_ENABLE_CUDA=ON -DBGREMOVE_ENABLE_TENSORRT=ON -DTENSORRT_ROOT="$trt"
ninja -C "$repo/build-release"

version=$("$repo/build-release/bgremove" --version | cut -d' ' -f2)
name=bgremove-$version-linux-x86_64
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cmake --install "$repo/build-release" --prefix "$stage/$name"

mkdir -p "$out"
tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "$out/$name.tar.gz"
cat "$out/$name.tar.gz.sha256"
