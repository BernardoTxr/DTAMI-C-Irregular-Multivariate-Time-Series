#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

# Final mode refuses to launch until the fixed tPatchGNN/Latent_ODE feasibility
# attestation is frozen and bound to the exact campaign configuration.
export ASOC_RUN_KIND="${ASOC_RUN_KIND:-final}"
export ASOC_ITR="${ASOC_ITR:-5}"
export ASOC_TRAIN_EPOCHS="${ASOC_TRAIN_EPOCHS:-300}"

"${ASOC_PYTHON:-python3}" asoc/run_real_data.py --group comparators "$@"
