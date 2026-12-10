#!/usr/bin/env bash
# Exercise the installed module with its own CUDA userspace libraries.
set -euo pipefail
[[ $# == 4 ]] || exit 2
build="$(realpath "$1")"
smoke="$(realpath "$2")"
model="$(realpath "$3")"
tae="$(realpath "$4")"
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cmake --install "$build" --prefix "$stage/package" > "$stage/install.log"
lib="$stage/package/bin/64bit"
module="$lib/live-latent-lab-sight.so"
for n in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
    test -s "$lib/$n" || { echo "Missing bundled runtime: $n"; exit 1; }
    test ! -L "$lib/$n"
done
test -s "$stage/package/data/licenses/cuda/EULA.txt"
test ! -e "$lib/libcuda.so.1"
if [[ -f "$lib/libstable-diffusion.so" ]]; then
    [[ "$(patchelf --print-rpath "$lib/libstable-diffusion.so")" == '$ORIGIN' ]]
fi
# Resolve the module's transitive dependencies with no developer search path.
env -u LD_LIBRARY_PATH ldd "$module" > "$stage/links"
cat "$stage/links"
! grep -q 'not found' "$stage/links"
for n in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
    grep -F "$n => $lib/$n " "$stage/links"
done
mkdir -p "$stage/home" "$stage/config" "$stage/cache" "$stage/data" "$stage/plugin_config"
export HOME="$stage/home" XDG_CONFIG_HOME="$stage/config" XDG_CACHE_HOME="$stage/cache" XDG_DATA_HOME="$stage/data"
export SIGHT_SMOKE_MODULE_CONFIG_ROOT="$stage/plugin_config"
unset LD_LIBRARY_PATH
export SIGHT_SD_FEEDBACK_MODEL="$model" SIGHT_SD_FEEDBACK_TAE="$tae" SIGHT_SD_FEEDBACK_DEVICE=CUDA0
export SIGHT_SD_FEEDBACK_FRAMES=3 SIGHT_SD_FEEDBACK_FINITE=1
bash "$root/tests/run_obs_sight_render.sh" "$smoke" "$module" "$stage/package/data"
echo "SIGHT_STAGED_NATIVE_SD_CUDA bundled=3 driver=host pass=1"
