#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH="$1${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
shift
# Use a private libobs module configuration; never borrow user settings.
config="$(mktemp -d)"
trap 'rm -rf -- "$config"' EXIT
mkdir -p "$config/plugin_config"
export SIGHT_SMOKE_MODULE_CONFIG_ROOT="$config/plugin_config"
"$@"
