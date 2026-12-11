#!/usr/bin/env bash
# Real installed CUDA worker with only a local checkpoint configured.
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: $0 build obs-probe checkpoint scratch-parent" >&2; exit 2; }
build="$(realpath "$1")"; probe="$(realpath "$2")"; model="$(realpath "$3")"
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$(mktemp -d "$4/nr-stage.XXXXXX")"
cleanup(){
    if [[ "${SIGHT_TEST_KEEP_NR_STAGE:-0}" == 1 ]]; then
        echo "SIGHT_NR_STAGE=$stage"
    else
        rm -rf -- "$stage"
    fi
}
trap cleanup EXIT
cmake --install "$build" --prefix "$stage/package" >"$stage/install.log"
pack="$stage/package/data/neural-rendering/runtime"
test -x "$pack/run-neural" || { echo SIGHT_NR_PACK_MISSING=1; exit 1; }
test -x "$pack/python/bin/python3.12"
test -s "$pack/graph/LICENSE-OpenDLSS-NR"
test -s "$pack/graph/NOTICE"
test -s "$pack/python/lib/python3.12/LICENSE.txt"
test -s "$pack/libnr_fused.so"
cmp "$root/tools/neural-runtime/requirements.lock" "$pack/requirements.lock"
cmp "$root/tools/neural-runtime/torch.lock" "$pack/torch.lock"
test "$(cat "$pack/GRAPH-REVISION")" = 09befd1ef418c8d23be8db8d33cb8fa1c2b009db
if find "$pack" -type f \( -iname '*.onnx' -o -iname '*.task' -o -iname '*.tflite' -o -iname '*.safetensors' -o -iname '*.pt' -o -iname '*.pth' -o -iname '*.gguf' -o -iname '*.ckpt' -o -iname '*.moc3' -o -iname '*.engine' -o -iname '*.plan' -o -iname '*.npz' \) -print -quit | grep -q .; then
    echo SIGHT_NR_UNEXPECTED_MODEL=1; exit 1
fi
env -u LD_LIBRARY_PATH ldd "$pack/python/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so" > "$stage/torch-links"
! grep -q 'not found' "$stage/torch-links"
grep -E 'libcudart.so.13 => .*runtime/python/.*nvidia/cu13/lib/libcudart.so.13' "$stage/torch-links"
grep -E 'libcublas.so.13 => .*runtime/python/.*nvidia/cu13/lib/libcublas.so.13' "$stage/torch-links"
grep -E 'libcudnn.so.9 => .*runtime/python/.*nvidia/cudnn/lib/libcudnn.so.9' "$stage/torch-links"

if find "$pack/graph" -type f ! -name '*.py' ! -name LICENSE-OpenDLSS-NR ! -name NOTICE -print -quit | grep -q .; then exit 1; fi
mkdir -p "$stage/home" "$stage/config" "$stage/cache" "$stage/data"
export HOME="$stage/home" XDG_CONFIG_HOME="$stage/config" XDG_CACHE_HOME="$stage/cache" XDG_DATA_HOME="$stage/data"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
python3 - "$model" "$stage/model.json" <<'PY'
import sys,json
from pathlib import Path
Path(sys.argv[2]).write_text(json.dumps({"checkpoint":sys.argv[1],"cuda_graph":True}))
PY
export SIGHT_NR_CONFIG="$stage/model.json"
# The ordinary regression includes real rendering, native size, controls,
# frame-locked and motion modes, and missing-config passthrough.
bash "$root/tests/run_obs_sight_render.sh" "$probe" "$stage/package/bin/64bit/live-latent-lab-sight.so" "$stage/package/data" | tee "$stage/obs.log"
grep -F 'SIGHT_NR_MANAGED_RUNTIME' "$stage/obs.log"
grep -F 'SIGHT_NR_REAL_RGB_20261123_C8A4' "$stage/obs.log"
grep -F 'missing_backend_passthrough=1' "$stage/obs.log"
echo SIGHT_NR_STAGED_RUNTIME_PASS=1
