#!/bin/sh
# Builds the Linux package (see tools/package_linux.sh) in Docker, so it can
# be made on any Linux distribution or on a Mac with nothing but Docker. It
# builds the image from tools/linux/Dockerfile, the first time only, then
# runs package_linux.sh in it. On a Mac, Docker runs the x86_64 image
# emulated, which is slower.
#
#   tools/package_linux_docker.sh [OUT_DIR]
#
# OUT_DIR defaults to work/release. The model is BGREMOVE_MODEL, or the one a
# normal build exported to build/models/. If there's neither, it exports one
# there first, in a container from tools/linux/export.Dockerfile (a 450 MB
# download and about 7 GB of RAM). JOBS limits the parallel compiles.
set -eu

repo=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$repo/work/release}
fail() {
  echo "package_linux_docker.sh: $*" >&2
  exit 1
}
command -v docker > /dev/null || fail "needs Docker (https://docs.docker.com/engine/install/)"
docker info > /dev/null 2>&1 || fail "can't reach Docker; is it running, and are you in the docker group?"
model_file=$(sed -n "s/^onnx_file *= *//p" "$repo/tools/MODEL.lock")

if [ -n "${BGREMOVE_MODEL:-}" ]; then
  model=$BGREMOVE_MODEL
  [ -f "$model" ] || fail "BGREMOVE_MODEL is $model, which doesn't exist"
else
  model=$repo/build/models/$model_file
  if [ ! -f "$model" ]; then
    echo "exporting the model to $model"
    mkdir -p "$(dirname "$model")"
    docker build -t bgremove-model-export -f "$repo/tools/linux/export.Dockerfile" "$repo/tools"
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$repo:/src:ro" -v "$(dirname "$model"):/models" \
      bgremove-model-export python /src/tools/export_onnx.py "/models/$model_file"
  fi
fi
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
