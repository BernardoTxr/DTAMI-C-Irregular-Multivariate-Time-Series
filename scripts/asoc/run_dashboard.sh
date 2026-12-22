#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

exec "${ASOC_PYTHON:-python3}" asoc/run_dashboard.py \
    --host "${ASOC_DASHBOARD_HOST:-127.0.0.1}" \
    --port "${ASOC_DASHBOARD_PORT:-8765}" \
    --refresh-seconds "${ASOC_DASHBOARD_REFRESH:-5}" \
    "$@"
