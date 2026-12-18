#!/usr/bin/env bash
# Local developer build. Does not install a plugin or copy model weights.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 PINNED_CANDIDATE_CHECKOUT LIBDIFFUSION_SO CUDA_ROOT NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
repo="$(cd "$(dirname "$0")/.." && pwd)"
source="$(realpath -e "$1")"; lib="$(realpath -e "$2")"
cuda="$(realpath -e "$3")"; out="$(realpath -m "$4")"
[[ "$(git -C "$source" rev-parse HEAD)" == 543a8107c62f4c8ce183df5991bea643d25da39c ]]
[[ -z "$(git -C "$source" status --porcelain --untracked-files=no)" && "$(basename "$lib")" == libdiffusion.so && ! -e "$out" ]]
mkdir "$out"
sha256sum "$lib" "$source/include/stable-diffusion.h" >"$out/runtime.sha256"
c++ -std=c++20 -O2 -Wall -Wextra -Werror -UNDEBUG -I"$repo/src" \
    "$repo/tests/gguf_diffusion_wire_test.cpp" -o "$out/wire-test"
"$out/wire-test"
c++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$repo/src" -I"$source/include" -I"$cuda/include" \
    "$repo/tools/sight-gguf-image-worker.cpp" "$lib" -L"$cuda/lib64" -lcudart \
    -Wl,-rpath,"$(dirname "$lib"):$cuda/lib64" -pthread -o "$out/sight-gguf-image-worker"
env -u LD_LIBRARY_PATH -u LD_PRELOAD ldd "$out/sight-gguf-image-worker" >"$out/dependencies.txt"
grep -F "$lib" "$out/dependencies.txt"
if grep -q 'not found' "$out/dependencies.txt"; then exit 1; fi
env -u LD_LIBRARY_PATH -u LD_PRELOAD "$out/sight-gguf-image-worker" --runtime-info | grep -Fx 'SIGHT_GGUF_IMAGE_V1 commit=543a810'
c++ -std=c++20 -O2 -Wall -Wextra -Werror -UNDEBUG -I"$repo/src" \
    "$repo/tests/sight_gguf_image_worker_test.cpp" -pthread -o "$out/image-worker-test"
