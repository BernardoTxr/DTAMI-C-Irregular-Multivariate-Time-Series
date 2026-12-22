#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

python_bin="${ASOC_PYTHON:-python3}"
if [[ -n "${ASOC_AUDIT_DIR:-}" ]]; then
    audit_dir="$ASOC_AUDIT_DIR"
    mkdir -p "$audit_dir"
else
    audit_dir="$(mktemp -d "${TMPDIR:-/tmp}/dtami-c-audit.XXXXXX")"
fi

echo "Audit outputs: $audit_dir"
export PYOMNITS_LOG_DIR="$audit_dir/logs"
mkdir -p "$PYOMNITS_LOG_DIR"

"$python_bin" -m pytest -p no:cacheprovider -q \
    tests/test_dtami_c.py \
    tests/test_dataset_storage.py \
    tests/test_dataset_manifest.py \
    tests/test_prepare_datasets.py \
    tests/test_timestamp_collation.py \
    tests/models/test_Warpformer.py \
    tests/models/test_Latent_ODE.py \
    tests/test_last_observation.py \
    tests/test_asoc_aggregation.py \
    tests/test_source_transition.py \
    tests/test_asoc_environment_gate.py \
    tests/test_asoc_real_data_campaign.py \
    tests/test_asoc_selection_gate.py \
    tests/test_asoc_reliability_gate.py \
    tests/test_publication_artifacts.py \
    tests/test_continuation_plan.py \
    tests/test_run_continuation_campaign.py \
    tests/test_beta_recovery_plan.py \
    tests/test_run_beta_recovery_campaign.py \
    tests/test_run_dashboard.py \
    tests/test_run_complete_campaign.py \
    tests/test_license_manifest.py \
    tests/test_exp_main_safety.py \
    tests/test_main_runner.py

selection_status="$("$python_bin" -c 'import json; print(json.load(open("asoc/selection_record.json"))["status"])')"
if [[ "$selection_status" == "not-frozen" ]]; then
    if "$python_bin" asoc/selection_gate.py verify >/dev/null 2>&1; then
        echo "Unfrozen selection template unexpectedly verified." >&2
        exit 1
    fi
else
    "$python_bin" asoc/selection_gate.py verify
fi

trigger_status="$("$python_bin" -c 'import json; print(json.load(open("asoc/human_activity_beta_trigger.json"))["status"])')"
if [[ "$trigger_status" == "not-frozen" ]]; then
    if "$python_bin" asoc/reliability_gate.py verify >/dev/null 2>&1; then
        echo "Unfrozen Human Activity trigger unexpectedly verified." >&2
        exit 1
    fi
else
    "$python_bin" asoc/reliability_gate.py verify
fi

"$python_bin" asoc/prepare_datasets.py --dry-run \
    > "$audit_dir/dataset_preparation_dry_run.txt"
if "$python_bin" asoc/generate_publication_artifacts.py \
    --bundle-dir "$audit_dir/nonexistent-strict-bundle" \
    --output-dir "$audit_dir/unready-publication-output" >/dev/null 2>&1; then
    echo "Publication generator unexpectedly accepted a missing bundle." >&2
    exit 1
fi
[[ ! -e "$audit_dir/unready-publication-output" ]]

"$python_bin" experiments/controlled/verify_frozen_results.py
"$python_bin" experiments/controlled/run_experiment.py \
    --quick \
    --threads 1 \
    --output "$audit_dir/controlled/results.json"
"$python_bin" experiments/controlled/run_beta_study.py \
    --quick \
    --threads 1 \
    --output-dir "$audit_dir/controlled/beta"
"$python_bin" experiments/controlled/benchmark_inference.py \
    --quick \
    --threads 1 \
    --output "$audit_dir/controlled/inference.json"
"$python_bin" experiments/controlled/make_figure.py \
    --output "$audit_dir/controlled/controlled_results.pdf"

"$python_bin" asoc/run_real_data.py \
    --group all \
    --run-kind fixed_panel_preflight \
    --iterations 1 \
    --train-epochs 2 \
    --dry-run > "$audit_dir/fixed_panel_preflight_commands.txt"
[[ "$(wc -l < "$audit_dir/fixed_panel_preflight_commands.txt")" -eq 27 ]]
"$python_bin" asoc/run_real_data.py \
    --group candidates \
    --run-kind candidate_preflight \
    --iterations 1 \
    --train-epochs 2 \
    --dry-run > "$audit_dir/candidate_preflight_commands.txt"
[[ "$(wc -l < "$audit_dir/candidate_preflight_commands.txt")" -eq 6 ]]
"$python_bin" asoc/run_real_data.py \
    --group proposed \
    --run-kind preflight \
    --iterations 1 \
    --train-epochs 2 \
    --dry-run > "$audit_dir/dtami_c_preflight_commands.txt"
ASOC_ITR=1 ASOC_TRAIN_EPOCHS=2 \
    bash scripts/asoc/beta_sweep.sh USHCN --dry-run \
    > "$audit_dir/dtami_c_beta_sweep_commands.txt"

bash -n scripts/asoc/run_continuation_campaign.sh
ASOC_PYTHON="$python_bin" \
    bash scripts/asoc/run_continuation_campaign.sh --dry-run \
    > "$audit_dir/continuation_campaign_commands.txt"
[[ "$(grep -c '^PYTHONHASHSEED=' "$audit_dir/continuation_campaign_commands.txt")" -eq 50 ]]
grep -Fx "Continuation preview verified 15 + 15 + 20 = 50 new commands." \
    "$audit_dir/continuation_campaign_commands.txt" >/dev/null

bash -n scripts/asoc/run_beta_recovery_campaign.sh
ASOC_PYTHON="$python_bin" \
    bash scripts/asoc/run_beta_recovery_campaign.sh --dry-run \
    > "$audit_dir/beta_recovery_campaign_commands.txt"
[[ "$(grep -c '^PYTHONHASHSEED=' "$audit_dir/beta_recovery_campaign_commands.txt")" -eq 20 ]]
grep -Fx "Beta recovery preview verified 4 x 5 = 20 new commands." \
    "$audit_dir/beta_recovery_campaign_commands.txt" >/dev/null

echo "DTAMI-C dataset-free audit passed."
echo "Inspect retained outputs under: $audit_dir"
