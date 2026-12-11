#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo "usage: $0 pinned-graph-source cuda-toolkit-root new-output" >&2; exit 2; }
root="$(cd "$(dirname "$0")/.." && pwd)"
graph="$(realpath "$1")"; cuda="$(realpath "$2")"; output="$(realpath -m "$3")"
revision=09befd1ef418c8d23be8db8d33cb8fa1c2b009db
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
[[ ! -e "$output" && ! -L "$output" ]]
mkdir -p "$(dirname "$output")"
work="$(mktemp -d "$(dirname "$output")/nr-provision.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
export UV_CACHE_DIR="$work/cache"
uv --no-config python install --install-dir "$work/interpreters" --no-bin 3.12.13
mkdir -p "$work/pack/graph"
mv "$work/interpreters/cpython-3.12.13-linux-x86_64-gnu" "$work/pack/python"
python="$work/pack/python/bin/python3.12"
uv --no-config pip install --python "$python" --target "$work/pack/python/lib/python3.12/site-packages" \
    --index-url https://pypi.org/simple --only-binary :all: --require-hashes --no-deps \
    -r "$root/tools/neural-runtime/requirements.lock"
uv --no-config pip install --python "$python" --target "$work/pack/python/lib/python3.12/site-packages" \
    --index-url https://download.pytorch.org/whl/cu130 --only-binary :all: --require-hashes --no-deps \
    -r "$root/tools/neural-runtime/torch.lock"
rm -rf -- "$work/pack/python/lib/python3.12/site-packages/bin"
# Source-only export, no checkpoint directory, extraction artifacts or original runtime.
git -C "$graph" archive "$revision" dlssnr LICENSE-OpenDLSS-NR NOTICE | tar -x -C "$work/pack/graph"
if find "$work/pack/graph" -type f ! -name '*.py' ! -name LICENSE-OpenDLSS-NR ! -name NOTICE -print -quit | grep -q .; then
    echo "Unexpected graph member" >&2; exit 1
fi
"$cuda/bin/nvcc" -ccbin g++-12 -arch=sm_75 -O3 --fmad=false -Xcompiler=-fPIC -shared \
    "$root/data/neural-rendering/fused.cu" -o "$work/pack/libnr_fused.so"
printf '%s\n' "$revision" > "$work/pack/GRAPH-REVISION"
cp "$root/tools/neural-runtime/"{requirements,torch}.lock "$work/pack/"
"$python" -I -B -c '
import sys
from pathlib import Path
p=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(p/"graph"))
import torch,numpy,dlssnr
assert torch.__version__=="2.14.0+cu130" and torch.version.cuda=="13.0"
assert all(Path(m.__file__).resolve().is_relative_to(p) for m in (torch,numpy,dlssnr))
print("SIGHT_NR_RUNTIME_IMPORT_PASS=1")
' "$work/pack"
mv -T "$work/pack" "$output"
