#!/usr/bin/env bash
# Model-backed acceptance of the packaged runtime, without user runtime paths.
set -euo pipefail
if [[ $# != 6 ]]; then
    echo "usage: $0 build smoke image-plugin image model face|holistic" >&2
    exit 2
fi
build="$(realpath "$1")"
smoke="$(realpath "$2")"
image_plugin="$(realpath "$3")"
image="$(realpath "$4")"
model="$(realpath "$5")"
kind="$6"
case "$kind" in face) channel=face;; holistic) channel=holistic/face;; *) exit 2;; esac
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cmake --install "$build" --prefix "$stage/package"
mkdir -p "$stage/home" "$stage/config" "$stage/cache" "$stage/data" "$stage/plugin_config"
export HOME="$stage/home" XDG_CONFIG_HOME="$stage/config" XDG_CACHE_HOME="$stage/cache" XDG_DATA_HOME="$stage/data"
export SIGHT_SMOKE_MODULE_CONFIG_ROOT="$stage/plugin_config"
unset SIGHT_SMOKE_TASK_RUNTIME
export SIGHT_SMOKE_WIDTH=512 SIGHT_SMOKE_HEIGHT=512
export SIGHT_SMOKE_EFFECT=lll.sight.tracking_receiver_filter
export SIGHT_SMOKE_SIGNAL_PRODUCER="$kind" SIGHT_SMOKE_SIGNAL_CHANNEL="$channel"
export SIGHT_SMOKE_STATIC_TRACKING=1 SIGHT_SMOKE_EXPECT_TASK="$kind"
export SIGHT_SMOKE_IMAGE_PLUGIN="$image_plugin" SIGHT_SMOKE_IMAGE_FILE="$image"
# No installed plugin directory or developer inference runtime search path.
# The OBS SDK's own libraries are allowed when explicitly configured.
export LD_LIBRARY_PATH="$stage/package/bin/64bit"
if [[ -n "${SIGHT_OBS_SDK_ROOT:-}" ]]; then
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$SIGHT_OBS_SDK_ROOT/lib:$SIGHT_OBS_SDK_ROOT/lib/x86_64-linux-gnu"
fi
bash "$root/tests/run_obs_sight_render.sh" "$smoke" "$stage/package/bin/64bit/live-latent-lab-sight.so" "$model" "$stage/package/data"
echo "SIGHT_STAGED_TRACKING_RUNTIME kind=$kind user_runtime_path=0 pass=1"
