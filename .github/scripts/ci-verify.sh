#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
pin="$(python "$root/tools/ci-engine-pin.py" "$root/.github/workflows/shared-ci.yml")"
python -B "$root/tests/test_ci_contract.py"
engine="${OBS_CI_ENGINE_ROOT:?Missing verified shared engine}"
[[ "$(git -C "$engine" rev-parse HEAD)" == "$pin" ]]
if [[ "${TARGET:?}" == linux-x86_64 ]]; then
    exec bash "$engine/scripts/run-linux-caller.sh" "$root"
fi
exec python "$engine/scripts/native_caller.py" "$root"
