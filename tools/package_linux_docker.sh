#!/bin/sh
# Builds the Linux package (see tools/package_linux.sh) in Docker, so it can
# be made on any Linux machine or on a Mac. It builds the image from
# tools/linux/Dockerfile, the first time only, then runs package_linux.sh in
# it. On a Mac, Docker runs the x86_64 image emulated, which is slower.
#
#   tools/package_linux_docker.sh [OUT_DIR]
#
# OUT_DIR defaults to work/release. The model is BGREMOVE_MODEL, or the one a
# normal build exported to build/models/. JOBS limits the parallel compiles.
set -eu

repo=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$repo/work/release}
fail() {
  echo "package_linux_docker.sh: $*" >&2
  exit 1
}
model_file=$(sed -n "s/^onnx_file *= *//p" "$repo/tools/MODEL.lock")
model=${BGREMOVE_MODEL:-$repo/build/models/$model_file}
[ -f "$model" ] || fail "no model at $model; build once, or set BGREMOVE_MODEL"
model=$(cd "$(dirname "$model")" && pwd -P)/$(basename "$model")
mkdir -p "$out"
out=$(cd "$out" && pwd -P)

image=bgremove-linux-build
docker build --platform linux/amd64 -t "$image" "$repo/tools/linux"
# The repo and model are read-only; the build happens inside the container.
docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$repo:/src:ro" -v "$model:/model.onnx:ro" -v "$out:/out" \
  -e BGREMOVE_MODEL=/model.onnx -e BGREMOVE_BUILD_DIR=/tmp/build -e JOBS="${JOBS:-}" \
  "$image" /src/tools/package_linux.sh /out
