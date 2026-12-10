# shellcheck shell=sh
# Shell functions the macOS packaging scripts share (package_macos.sh for the
# CLI tarball, package_macos_app.sh for the app). Source it; POSIX sh. POSIX
# functions share the caller's variables, so the ones set here start with
# macos_lib_ to stay out of the way.

# Exits unless $1 is an unpacked ONNX Runtime release (onnxruntime-osx-*), so a
# wrong path is caught before CMake fails on it. $2 is the calling script.
check_ort_root() {
  if [ ! -f "$1/lib/libonnxruntime.dylib" ] || [ ! -d "$1/include" ]; then
    echo "$2: no ONNX Runtime release at $1 (no lib/libonnxruntime.dylib)" >&2
    echo "usage: $2 ONNXRUNTIME_ROOT [OUT_DIR], ONNXRUNTIME_ROOT being the unpacked onnxruntime-osx-$(uname -m)-VERSION" >&2
    exit 2
  fi
}

# The libraries a Mach-O file loads, one per line, without its own install name.
macho_deps() {
  otool -L "$1" | tail -n +2 | sed 's/^[[:space:]]*//; s/ (compatibility version.*//' |
    grep -vxF "$(otool -D "$1" | tail -n +2)" || true
}

# A Mach-O file's search paths (LC_RPATH), one per line.
macho_rpaths() {
  otool -l "$1" | awk '$2 == "LC_RPATH" {r = 1} r && $1 == "path" {print $2; r = 0}'
}

# The Mach-O files under a directory, one per line.
macho_files() {
  find "$1" -type f | while IFS= read -r f; do
    if file "$f" | grep -q 'Mach-O'; then echo "$f"; fi
  done
}

# install_name_tool, quiet unless it fails. It warns on every signed file that
# the signature is now invalid; the scripts sign everything again afterwards.
relink() {
  if ! macos_lib_out=$(install_name_tool "$@" 2>&1); then
    echo "$macos_lib_out" >&2
    exit 1
  fi
}

# The newest minimum macOS version among the given Mach-O files: the oldest
# macOS they can all run on.
macho_minos() {
  for macos_lib_f in "$@"; do otool -l "$macos_lib_f" | awk '$1 == "minos" {print $2}'; done |
    sort -t. -k1,1n -k2,2n | tail -n 1
}

# codesign IDENTITY FILE...: ad hoc for "-", otherwise with the hardened
# runtime and a timestamp, as notarization needs. Quiet unless it fails.
sign() {
  if [ "$1" = - ]; then
    shift
    set -- --sign - "$@"
  else
    macos_lib_identity=$1
    shift
    set -- --sign "$macos_lib_identity" --options runtime --timestamp "$@"
  fi
  if ! macos_lib_out=$(codesign --force "$@" 2>&1); then
    echo "$macos_lib_out" >&2
    exit 1
  fi
}
