#!/usr/bin/env bash
# Check the install contents using a new private staging prefix.
# No changes to live OBS, system libraries, or any user's home plugin files.
set -euo pipefail
if [[ "$#" != 1 ]]; then
  echo "usage: $0 build-directory" >&2
  exit 2
fi
build="$(realpath "$1")"
if [[ ! -f "$build/CMakeCache.txt" ]]; then
  echo "Not a configured Sight build: $build" >&2
  exit 2
fi
stage="$(mktemp -d "${SIGHT_STAGE_SCRATCH:-/tmp}/sight-release-stage-XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
prefix="$stage/package"
cmake --install "$build" --prefix "$prefix" > "$stage/install.log"
require_file() {
  if [[ ! -s "$prefix/$1" ]]; then
    echo "RELEASE_STAGE_MISSING=$1" >&2
    exit 1
  fi
}
require_file "bin/64bit/live-latent-lab-sight.so"
if grep -Fxq 'SIGHT_NATIVE_BASELINE:BOOL=OFF' "$build/CMakeCache.txt" &&
   grep -Fxq 'SIGHT_ENABLE_UNVERIFIED_EFFECTS:BOOL=OFF' "$build/CMakeCache.txt"; then
  require_file "data/sight-generator-preview.effect"
  require_file "data/sight-live-diffusion-motion.effect"
  require_file "data/licenses/stable-diffusion.cpp/LICENSE"
  require_file "data/licenses/ggml/LICENSE"
  require_file "data/licenses/utf8proc/LICENSE.md"
  require_file "data/licenses/oniguruma/COPYING"
fi
if grep -Eq '^SIGHT_DA3_ROOT:PATH=.+' "$build/CMakeCache.txt"; then
  require_file "bin/64bit/sight-da3-worker"
  require_file "data/licenses/depth-anything.cpp/LICENSE"
  require_file "data/licenses/da3-ggml/LICENSE"
  test -x "$prefix/bin/64bit/sight-da3-worker"
  readelf -d "$prefix/bin/64bit/sight-da3-worker" |
    grep -E 'RPATH|RUNPATH' | grep -Fq '$ORIGIN'
  echo "SIGHT_STAGE_DA3_WORKER_INCLUDED=YES (model and CUDA runtime not bundled by this component)"
fi
module="$prefix/bin/64bit/live-latent-lab-sight.so"
dynamic="$(readelf -d "$module")"
# Match the actual linked SONAME, not the version of a former local build.
mapfile -t needed < <(printf '%s\n' "$dynamic" | sed -n 's/.*(NEEDED).*\[\([^]]*\)\].*/\1/p')
ort_found=0
for soname in "${needed[@]}"; do
  case "$soname" in
    libonnxruntime.so|libonnxruntime.so.*)
      require_file "bin/64bit/$soname"
      ort_found=1 ;;
    libstable-diffusion.so)
      require_file "bin/64bit/$soname"
      require_file "data/sight-generator-preview.effect"
      require_file "data/licenses/stable-diffusion.cpp/LICENSE"
      require_file "data/licenses/ggml/LICENSE"
      require_file "data/licenses/utf8proc/LICENSE.md"
      require_file "data/licenses/oniguruma/COPYING" ;;
    libLiteRt.so)
      require_file "bin/64bit/$soname"
      require_file "data/licenses/litert/LICENSE" ;;
  esac
done
if [[ "$ort_found" != 1 ]]; then
  echo "RELEASE_STAGE_MISSING_ONNX_NEEDED=YES" >&2
  exit 1
fi
if grep -Fxq 'SIGHT_ENABLE_CUDA_TEXTURE_INTEROP:BOOL=ON' "$build/CMakeCache.txt"; then
  require_file "data/sketch-cuda.ptx"
  require_file "bin/64bit/libonnxruntime_providers_cuda.so"
fi
if grep -Fxq 'SIGHT_ENABLE_LONGPIPE_CUDA_WARP:BOOL=ON' "$build/CMakeCache.txt"; then
  require_file "bin/64bit/libsight-longpipe-cuda-warp.so"
  if grep -q 'libsight-longpipe-cuda-warp' <<< "$dynamic"; then
    echo "RELEASE_STAGE_WARP_NOT_OPTIONAL=YES" >&2; exit 1
  fi
  if ! readelf -d "$prefix/bin/64bit/libsight-longpipe-cuda-warp.so" |
      grep -E 'RPATH|RUNPATH' | grep -Fq "\$ORIGIN"; then
    echo "RELEASE_STAGE_WARP_NON_RELOCATABLE_RPATH=YES" >&2; exit 1
  fi
fi
require_file "data/sight-tracking-overlay.effect"
require_file "data/sight-depth-camera.effect"
require_file "data/sight-gpu-detail.effect"
require_file "data/sight-ivme-denoise.effect"
if grep -Fxq 'SIGHT_ENABLE_JEVERATION:BOOL=ON' "$build/CMakeCache.txt"; then
  require_file "data/sight-still-map.effect"
fi
require_file "data/locale/en-US.ini"
require_file "data/licenses/sight/LICENSE"
require_file "data/licenses/sight/LICENSING.md"
cmp -s "$(dirname "$0")/../LICENSE" "$prefix/data/licenses/sight/LICENSE"
grep -Fq "GPL-3.0-only" "$prefix/data/licenses/sight/LICENSING.md"
require_file "data/licenses/onnxruntime/LICENSE"
require_file "data/licenses/onnxruntime/ThirdPartyNotices.txt"
require_file "data/licenses/libfacedetection/LICENSE"
require_file "data/licenses/tinygltf/LICENSE"
require_file "data/licenses/stb/LICENSE"
if [[ -e "$prefix/data/sight-neural-rendering.effect" ]]; then
  for file in LICENSE-OpenDLSS-NR.txt UPSTREAM-NOTICE.txt fused.cu fused.py input_conditioning.py primitives.cuh quantized.py replay.py still.py worker.py; do
    require_file "data/neural-rendering/$file"
  done
  if grep -Eq '^SIGHT_NR_RUNTIME_DIR:PATH=.+' "$build/CMakeCache.txt"; then
    for file in run-neural GRAPH-REVISION requirements.lock torch.lock graph/LICENSE-OpenDLSS-NR graph/NOTICE python/lib/python3.12/LICENSE.txt libnr_fused.so; do
      require_file "data/neural-rendering/runtime/$file"
    done
    test -x "$prefix/data/neural-rendering/runtime/run-neural"
    echo "SIGHT_STAGE_NEURAL_RUNTIME_INCLUDED=YES (checkpoint not included)"
  else
    echo "SIGHT_STAGE_NEURAL_SOURCE_INCLUDED=YES (external graph and weights not included)"
  fi
fi
if grep -Eq '^SIGHT_MEDIAPIPE_WHEEL:FILEPATH=.+' "$build/CMakeCache.txt"; then
  require_file "bin/64bit/libmediapipe-1.2.3.so"
  require_file "data/licenses/mediapipe/LICENSE"
  require_file "data/licenses/mediapipe/NOTICE"
  (cd "$prefix" && sha256sum --check --status <<'HASHES'
7ce8b23159d3fd4e8b727e35afbfb35f3d45d6bde1ec11cc01c316b3bf469f63  bin/64bit/libmediapipe-1.2.3.so
8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8  data/licenses/mediapipe/LICENSE
876344a1cd797b05b0bccf8dd2ebb54a0a1dbf83fc2b379d1f3725c8a02d9186  data/licenses/mediapipe/NOTICE
HASHES
  )
  echo "SIGHT_STAGE_MEDIAPIPE_PACK=VERIFIED"
elif [[ -e "$prefix/bin/64bit/libmediapipe.so" ]]; then
  require_file "data/licenses/mediapipe/LICENSE"
  echo "SIGHT_STAGE_MEDIAPIPE_INCLUDED=YES (redistribution rights still require review)"
else
  echo "SIGHT_STAGE_MEDIAPIPE_INCLUDED=NO (face/body/hand require a separate runtime)"
fi
if find "$prefix" -type f \( -iname '*.onnx' -o -iname '*.task' -o -iname '*.tflite' -o -iname '*.safetensors' -o -iname '*.pt' -o -iname '*.pth' -o -iname '*.gguf' -o -iname '*.ckpt' -o -iname '*.moc3' -o -iname '*.engine' -o -iname '*.plan' -o -iname '*.npz' \) -print -quit | grep -q .; then
  echo "RELEASE_STAGE_UNEXPECTED_MODEL_BUNDLE=YES" >&2
  exit 1
fi
if ! readelf -d "$prefix/bin/64bit/live-latent-lab-sight.so" |
    grep -E 'RPATH|RUNPATH' | grep -Fq "\$ORIGIN"; then
  echo "RELEASE_STAGE_NON_RELOCATABLE_RPATH=YES" >&2
  exit 1
fi
if grep -Fxq 'SIGHT_STAGE_NATIVE_SD_CUDA:BOOL=ON' "$build/CMakeCache.txt"; then
  for name in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
    require_file "bin/64bit/$name"
    test ! -L "$prefix/bin/64bit/$name"
  done
  require_file "data/licenses/cuda/EULA.txt"
  (cd "$prefix" && sha256sum --check --status <<'HASHES'
381c0faae2678098eb2aef376ff04ef7129d86e28d0cc0fd2c83d4b6d75c0098  bin/64bit/libcudart.so.12
6880ea769f9e1e6d3887b1ee457889ff06e7cb576c03fe82f4d6ec181a1f2a6e  bin/64bit/libcublas.so.12
f0daadb9397fbb8b695bd9c7ab5a08d845529c95c53258fdb261e96735e88a41  bin/64bit/libcublasLt.so.12
213f2f1cc4bfecd53eb1579edc89d6e3a024ddd2f77413b69b40e2bf3c114d84  data/licenses/cuda/EULA.txt
HASHES
  )
  test ! -e "$prefix/bin/64bit/libcuda.so.1"
  if [[ -f "$prefix/bin/64bit/libstable-diffusion.so" ]]; then
    [[ "$(patchelf --print-rpath "$prefix/bin/64bit/libstable-diffusion.so")" == '$ORIGIN' ]]
  fi
  echo "SIGHT_STAGE_NATIVE_SD_CUDA_PACK=VERIFIED"
fi
# CUDA is optional and its dependencies may be provisioned by the target.
# Keep host-loader diagnostics distinct from the contents check.
provider="$prefix/bin/64bit/libonnxruntime_providers_cuda.so"
if [[ -e "$provider" ]]; then
  require_file "bin/64bit/libonnxruntime_providers_shared.so"
  if provider_links="$(env -u LD_LIBRARY_PATH ldd "$provider" 2>&1)" &&
      ! grep -q 'not found' <<< "$provider_links"; then
    echo "SIGHT_STAGE_CUDA_PROVIDER_LINKS=RESOLVED (inference not tested)"
  else
    echo "SIGHT_STAGE_CUDA_PROVIDER_LINKS=UNRESOLVED (local GPU qualification required)"
    grep 'not found' <<< "$provider_links" || true
  fi
fi
echo "SIGHT_RELEASE_STAGE_FILES=$(find "$prefix" -type f | wc -l)"
echo "SIGHT_RELEASE_STAGE_BYTES=$(du -sb "$prefix" | awk '{print $1}')"
echo "SIGHT_RELEASE_STAGE_CONTENTS_PASS=1"
echo "This is technical staging only; NOT a public redistribution approval."
