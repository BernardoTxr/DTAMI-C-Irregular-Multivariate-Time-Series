#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

dataset="${1:-USHCN}"
if [[ $# -gt 0 ]]; then
    shift
fi
case "$dataset" in
    USHCN|HumanActivity)
        ;;
    *)
        echo "Usage: $0 [USHCN|HumanActivity] [run_real_data options]" >&2
        exit 2
        ;;
esac

python_bin="${ASOC_PYTHON:-python3}"
iterations="${ASOC_ITR:-${DTAMI_C_ITR:-5}}"
train_epochs="${ASOC_TRAIN_EPOCHS:-${DTAMI_C_TRAIN_EPOCHS:-300}}"
run_kind_prefix="${DTAMI_C_RUN_KIND:-reliability}"
trigger_args=()

if [[ "$dataset" == "HumanActivity" ]]; then
    trigger_record="${ASOC_HUMAN_ACTIVITY_TRIGGER_RECORD:-asoc/human_activity_beta_trigger.json}"
    "$python_bin" asoc/reliability_gate.py verify \
        --record "$trigger_record" \
        --require-outcome run
    trigger_args=(--human-activity-trigger-record "$trigger_record")
fi

for beta in 0 0.1 0.5 1.0; do
    beta_slug="${beta//./p}"
    "$python_bin" asoc/run_real_data.py \
        "$@" \
        "${trigger_args[@]}" \
        --group proposed \
        --datasets "$dataset" \
        --run-kind "${run_kind_prefix}_beta_${beta_slug}" \
        --iterations "$iterations" \
        --train-epochs "$train_epochs" \
        --dtami-c-beta "$beta"
done
