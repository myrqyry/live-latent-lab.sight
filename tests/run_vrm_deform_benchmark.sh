#!/usr/bin/env bash
# Uses the recorded original renderer revision, not a reconstructed baseline.
set -euo pipefail
if [[ $# == 0 ]]; then echo "Usage: $0 model.vrm [model.vrm ...]" >&2; exit 2; fi
repo="$(cd "$(dirname "$0")/.." && pwd)"
baseline=ff80dd980ada258fb2cdc8bf926686598953d9a2
work="$(mktemp -d /tmp/sight-vrm-benchmark-XXXXXX)"
trap 'rm -rf "$work"' EXIT
git -C "$repo" show "$baseline:src/vrm/vrm_asset.cpp" >"$work/historical.cpp"
python3 - "$repo" "$work" <<'PY'
from pathlib import Path
import sys
repo,work=map(Path,sys.argv[1:])
old=(work/'historical.cpp').read_text()
marker='std::vector<FrameSurface> deform(const Asset &asset, const Pose &pose) {'
assert old.count(marker)==1
body=old[old.index(marker):].rsplit('} // namespace sight::vrm',1)[0]
# Same translation unit and same arithmetic helpers/compiler options.
current=(repo/'src/vrm/vrm_asset.cpp').read_text()
(work/'combined.cpp').write_text(current+'\nnamespace sight::vrm {\n'+body.replace(marker,marker.replace(' deform(',' baseline_deform('),1)+'\n}\n')
PY
"${CXX:-c++}" -std=gnu++20 -O3 -DNDEBUG -I"$repo/src" -I"$repo/src/vrm" \
 "$work/combined.cpp" "$repo/tests/benchmark_vrm_deform.cpp" -o "$work/probe"
for model in "$@"; do
    printf 'Model: %s\n' "$(basename "$model")"
    "$work/probe" "$model"
done
