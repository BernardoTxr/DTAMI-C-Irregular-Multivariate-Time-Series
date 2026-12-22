#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

python_bin="${ASOC_PYTHON:-$repo_root/.venv/bin/python}"
export ASOC_PYTHON="$python_bin"

exec "$python_bin" asoc/run_beta_recovery_campaign.py --python "$python_bin" "$@"
