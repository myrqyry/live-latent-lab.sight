#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
pin="$(python "$root/tools/ci-engine-pin.py" "$root/.github/workflows/shared-ci.yml")"
python -B "$root/tests/test_ci_contract.py"
# The pinned reusable workflow restores and exports the verified engine.
engine="${OBS_CI_ENGINE_ROOT:?Missing verified shared engine}"
if [[ ! -d "$engine" ]] || ! actual="$(git -C "$engine" rev-parse HEAD 2>/dev/null)"; then
    echo "Invalid shared engine checkout: $engine" >&2; exit 2
fi
if [[ "$actual" != "$pin" ]]; then
    echo "Shared engine revision mismatch" >&2; exit 2
fi
if [[ "${TARGET:?}" == linux-x86_64 ]]; then
    exec bash "$engine/scripts/run-linux-caller.sh" "$root"
fi
exec python "$engine/scripts/native_caller.py" "$root"
