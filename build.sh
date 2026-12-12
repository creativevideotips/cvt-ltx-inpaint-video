#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# cvtLTXInpaintVideo build.sh
#
# From Creative Video Tips (CVT) - LTX Inpaint Video for Fusion Studio and
# DaVinci Resolve's Fusion page, based on the CVT port of LTX Alpha Gen
# (MPL 2.0, see src/LICENSE and src/CVT_PORT.md).
#
# What it does:
#   1. Builds the OFX bundle into build/LTXInpaintVideo.ofx.bundle.
#   2. Runs the tests, including the worker's, in the LTX runtime's Python.
#
#   ./build.sh
#
# Nothing is installed: run ./install.sh afterwards.
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="$HERE/build"
PORT_VERSION="cvt1.19"   # the version shown on the node, and (as 1.10) the plugin version hosts store
LTX_PYTHON="$HOME/LTX-2.5/runtime/ltx2/.venv/bin/python"

command -v cmake >/dev/null || { echo "cmake is missing: brew install cmake" >&2; exit 1; }

echo "== building $PORT_VERSION"
cmake -S "$HERE/src" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLTXIV_VERSION="${PORT_VERSION#cvt}" >/dev/null
# The build's own result, not whether a bundle is there: an older one would hide a failed build.
if ! cmake --build "$BUILD" -j "$(sysctl -n hw.ncpu)" >"$BUILD/build.log" 2>&1; then
  grep -E "error" "$BUILD/build.log" || tail -20 "$BUILD/build.log"
  echo "build FAILED" >&2
  exit 1
fi
grep "warning:" "$BUILD/build.log" || true

echo "== tests"
(cd "$BUILD" && ctest --output-on-failure | tail -3)
if [ -x "$LTX_PYTHON" ]; then
  (cd "$HERE/src/worker" && "$LTX_PYTHON" -B tests/test_inpaint.py 2>&1 | grep -E '^(Ran|OK|FAILED|FAIL:|ERROR:)')
else
  echo "(worker tests skipped: no LTX runtime at $LTX_PYTHON)"
fi
echo "== done: $BUILD/LTXInpaintVideo.ofx.bundle"
