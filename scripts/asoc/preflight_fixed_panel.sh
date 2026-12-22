#!/usr/bin/env bash
set -euo pipefail

# One integration cell for every frozen model/dataset pair. These 27 cells are
# feasibility evidence only and never enter publication aggregates.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

export ASOC_RUN_KIND="${ASOC_RUN_KIND:-fixed_panel_preflight}"
export ASOC_ITR=1
export ASOC_TRAIN_EPOCHS="${ASOC_TRAIN_EPOCHS:-2}"

"${ASOC_PYTHON:-python3}" asoc/run_real_data.py --group all "$@"
