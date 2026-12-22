#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

exec "${ASOC_PYTHON:-python3}" asoc/run_complete_campaign.py \
    --python "${ASOC_PYTHON:-python3}" \
    "$@"
