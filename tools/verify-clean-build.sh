#!/usr/bin/env bash
# Clean model-free build gate. No runtime installation or package publication.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# != 1 ]]; then echo "Usage: $0 new-build-directory" >&2; exit 2; fi
build="$(realpath -m "$1")"
if [[ -e "$build" ]]; then echo "Refusing existing build directory: $build" >&2; exit 2; fi
export PYTHONDONTWRITEBYTECODE=1 SIGHT_ONNX_DEVICE=cpu SIGHT_TEST_EXPECT_CPU_ONLY=1
unset SIGHT_GGUF_IMAGE_WORKER
case "${SIGHT_CI_OBS_VERSION:-32.2.0}" in
  32.2.0) export SIGHT_TEST_OBS_MAJOR=32 SIGHT_TEST_OBS_MINOR=2 ;;
  33.0.3) export SIGHT_TEST_OBS_MAJOR=33 SIGHT_TEST_OBS_MINOR=0 ;;
  *) echo "Unsupported qualification OBS version" >&2; exit 2 ;;
esac
if [[ -n "${SIGHT_OBS_SDK_ROOT:-}" ]]; then
  test -s "$SIGHT_OBS_SDK_ROOT/include/obs/obs-config.h"
  export LD_LIBRARY_PATH="$SIGHT_OBS_SDK_ROOT/lib:$SIGHT_OBS_SDK_ROOT/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
python3 "$root/tools/verify-dependency-provenance.py"
# The reusable Linux caller may check out only the top-level repository.
if [[ ! -s "$root/libs/stable-diffusion.cpp/ggml/CMakeLists.txt" ]]; then
    git -C "$root" submodule update --init --recursive -- libs/stable-diffusion.cpp
fi
# CI prepares a pinned wheel; no pip installation or user runtime paths.
runtime_args=()
if [[ -n "${SIGHT_CI_MEDIAPIPE_WHEEL:-}" ]]; then
    runtime_args+=("-DSIGHT_MEDIAPIPE_WHEEL=$SIGHT_CI_MEDIAPIPE_WHEEL")
fi
cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  "-DSIGHT_EXPECTED_LIBOBS_MAJOR=$SIGHT_TEST_OBS_MAJOR" "-DSIGHT_EXPECTED_LIBOBS_MINOR=$SIGHT_TEST_OBS_MINOR" -DSIGHT_ENABLE_UNVERIFIED_EFFECTS=OFF \
  -DSD_CUDA=OFF \
  -DSIGHT_ENABLE_NEURAL_RENDERING=OFF -DSIGHT_ENABLE_RTMW=OFF \
  -DSIGHT_STAGE_LOCAL_MEDIAPIPE=OFF "${runtime_args[@]}"
cmake --build "$build" --parallel 4
# No per-user models, test media or SDKs supplied. Explicitly isolated OBS configuration.
mkdir -p "$build/isolated-home" "$build/isolated-config" "$build/isolated-cache" "$build/isolated-data" "$build/isolated-tmp"
export HOME="$build/isolated-home" XDG_CONFIG_HOME="$build/isolated-config" XDG_CACHE_HOME="$build/isolated-cache" XDG_DATA_HOME="$build/isolated-data" TMPDIR="$build/isolated-tmp"
ctest --test-dir "$build" --output-on-failure --output-junit "$build/model-free.xml"
python3 "$root/tools/verify-model-free-report.py" "$build/model-free.xml" 59
"$root/tools/verify-release-stage.sh" "$build"
