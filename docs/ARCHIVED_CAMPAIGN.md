# Archived experiments and October forecasting campaign

For the experiments used in the paper, see the [section index](../README.md#paper-experiments). The October commands below are shown relative to the repository root. The [release checklist](ASOC_RELEASE_CHECKLIST.md) records the campaign audit and release decisions.

## Earlier interpolation and horizon studies

The [univariate RBF interpolation study](../experiments/shukla_synthetic/README.md) is archived. The earlier PhysioNet interpolation studies are available for the [original ICU gaps](../experiments/p12_interpolation/README.md) and the [two-hour heart-rate and temperature experiment](../experiments/p12_interpolation/short_gap_design/README.md).

The USHCN forecast-horizon ablation and the two synthetic extrapolation studies remain available for historical reproduction. [USHCN horizon archive](../experiments/ushcn_horizon/README.md) · [Synthetic study archive](../experiments/extrapolation/README.md)

## Archived October forecasting campaign

The 29 October campaign completed all 143 required runs (123 main and 20 USHCN beta runs). The 15 main DTAMI-C rows used the implementation preceding the singular-value safeguard. The subsequent 20-run coefficient study used the guarded implementation. The current USHCN table reuses the five guarded β = 0.5 fits once. The Human Activity table uses five new fits of that implementation. The original bundle, deterministic publication artifacts and source-transition audit remain available for reproducing the October panel. [Original results](../asoc/results/), [publication artifacts](../asoc/publication/), and [source records](../asoc/results/matrix_reconciliation.json)

### Fixed ASOC panel

The panel was chosen before inspecting new preflight or test results.

| Role | Model | Reason for inclusion |
|---|---|---|
| deterministic | LastObservation | parameter-free persistence floor |
| recurrent | GRU-D | recognizable missingness-aware recurrent baseline |
| irregular attention | mTAN | established continuous-time attention baseline |
| multiscale attention | Warpformer | strong irregular multiscale comparator |
| patch graph | t-PatchGNN | ICML 2024 method on the same benchmark family |
| hypergraph | HyperIMTS | ICML 2025 irregular forecasting comparator |
| continuous time | Latent ODE | canonical numerical continuous-time model |
| adaptive patching | APN | AAAI 2026 Oral accuracy/efficiency comparator |
| proposed | DTAMI-C | analytic complex-spectral time translation |

Preflights are feasibility checks only. They may establish that a fixed model
loads the data, produces finite validation loss, and strictly reloads its
checkpoint. They cannot rank, replace, or select models using validation or
test performance. The compatibility-named selection record is therefore a
**fixed-pair feasibility attestation** for t-PatchGNN and Latent ODE.

APN uses its retained adaptive-patching architecture and the dataset-specific
settings from the PyOmniTS APN scripts, while the shared runner applies one Adam
optimizer to all trainable parameters. This explicit PyOmniTS-level protocol
choice keeps optimizer and batching treatment comparable across the panel; it
is not a claim that every detail of APN's standalone training stack is
reproduced.

The frozen workload is:

- 27 preflight cells: nine models × three datasets × one seed;
- 123 main cells: LastObservation once per dataset plus eight learned models ×
  three datasets × five seeds;
- 20 required USHCN reliability cells: four beta values × five seeds;
- 143 minimum publication cells in total;
- optionally 20 more Human Activity beta cells, but only if its predeclared
  trigger evaluates to `run`.

## Verification and preflight

Run the dataset-free audit from the repository root:

```bash
bash scripts/asoc/verify_artifact.sh
```

Then run the complete fixed-panel feasibility preflight on the experiment host:

```bash
ASOC_PYTHON="$PWD/.venv/bin/python" \
  bash scripts/asoc/preflight_fixed_panel.sh
```

This launches 27 short integration cells and writes launch records under
`storage/asoc_launch_records`. It also emits test-blind feasibility evidence
for the six t-PatchGNN/Latent-ODE dataset cells. After all six qualify, freeze
the attestation using the emitted evidence file:

```bash
python asoc/selection_gate.py freeze \
  --evidence storage/asoc_selection_evidence/REPLACE_WITH_EVIDENCE.json \
  --graph-or-patch tPatchGNN \
  --continuous-time Latent_ODE \
  --rationale-file asoc/fixed_panel_rationale.md
python asoc/selection_gate.py verify
```

The freeze command refuses missing cells, failed/non-finite validation, or
non-strict checkpoint reload. See
[docs/ASOC_SELECTION_AND_RELIABILITY_GATES.md](ASOC_SELECTION_AND_RELIABILITY_GATES.md).

## Live run dashboard

Start the dependency-free, read-only dashboard in a separate terminal:

```bash
bash scripts/asoc/run_dashboard.sh
```

It listens on `127.0.0.1:8765`. View it from your own computer through an SSH
port forward:

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@EXPERIMENT_HOST
```

Then open <http://127.0.0.1:8765>. It derives the full expected matrix from the
frozen configs, so finishing the 123 main cells cannot hide the required 20
USHCN cells. It reads launch records and live metadata but cannot start, stop,
or edit runs. See [docs/RUN_DASHBOARD.md](RUN_DASHBOARD.md).

## Complete campaign

The following commands document how the October campaign was launched. Its completed continuation and recovery records are described below.

Only after the 27 preflight cells pass and the fixed-pair attestation verifies,
start the entire 143-cell minimum campaign with one command:

```bash
ASOC_PYTHON="$PWD/.venv/bin/python" \
  bash scripts/asoc/run_complete_campaign.sh --dry-run
```

That preview asserts 108 + 15 + 20 commands without accessing datasets,
writing campaign state, or starting a run. Then launch the real workflow:

```bash
ASOC_PYTHON="$PWD/.venv/bin/python" \
  bash scripts/asoc/run_complete_campaign.sh
```

The orchestrator runs the 108 comparator cells, 15 DTAMI-C main cells, and 20
required USHCN beta cells in that order. It pins five seeds, 300 epochs, final
run kinds, and the Python executable rather than inheriting potentially unsafe
shell overrides. The reliability cells receive the same final CUDA/environment
probe as the main cells. A process lock rejects concurrent complete launchers.
The orchestrator atomically updates `storage/asoc_campaign_status.json` for the
dashboard; a failed step stops the workflow and remains visible, and completed
launch records are never silently discarded.

Individual audited launchers remain available under `scripts/asoc/` for
diagnosis. They are not substitutes for the complete workflow.

## Frozen failure-specific continuation

The completed continuation retained 93 unaffected comparators, superseded all
15 pre-fix Latent-ODE attempts, and produced 15 repaired Latent-ODE plus 15
DTAMI-C main cells. Its final USHCN beta stage stopped within the first
`beta=0` launch: four seeds completed and seed 2025 failed. The frozen recovery
plan therefore retains the 123 valid main cells and supersedes the entire
five-cell failed-attempt launch. Neither the 93 comparators nor the 30 completed
intermediate-source main cells are rerun.

## Completed audited beta stability recovery

The one-shot corrected-source recovery completed all 20 required cells on
2026-10-29. It must not be launched again. Its frozen scope can still be
previewed without writing state:

```bash
ASOC_PYTHON="$PWD/.venv/bin/python" \
  bash scripts/asoc/run_beta_recovery_campaign.sh --dry-run
```

The preview emits exactly 20 commands (four beta values times five seeds) and
the final verification line. The completed runner verified
`asoc/beta_recovery_plan.json`, the failed continuation
status, the original and intermediate source evidence, the two retained
intermediate-source launch records, and the exact failed beta-zero launch. It
accepts only four new completed five-seed launch records from one corrected
source whose DTAMI-C implementation matches the frozen reviewed SHA-256. The
record binds both a file manifest and an immutable tar snapshot that reproduce
that corrected source tree. Progress was written to
`storage/asoc_beta_recovery_status.json`; the immutable
`storage/asoc_beta_recovery_record.json` was created only after all 20 cells
verified. The earlier failed attempt remains visible and is not partially
published.

## Reproduce the October tables and figures

The completed campaign is materialized with:

```bash
python asoc/aggregate_results.py \
  --runs-root storage/results \
  --output-dir asoc/results \
  --source-transition-record storage/asoc_beta_recovery_record.json \
  --strict

python asoc/generate_publication_artifacts.py \
  --bundle-dir asoc/results \
  --output-dir asoc/publication
```

Strict aggregation fails closed on missing/duplicate cells, non-finite values,
checkpoint or provenance failures, stale dataset manifests, nonuniform
environments, or an incomplete USHCN sweep. The verified recovery record binds
every active cell to exact source-tree and model-file hashes while all
publication outputs use the canonical `DTAMI-C` name. It also preserves
superseded attempts as audit evidence without presenting them as separate model
variants.

Every final row includes MSE/MAE, stopping epoch, total/trainable parameter
counts, training and inference timing, phase-separated training/inference peak
CUDA allocated memory, their backward-compatible maximum, and provenance
hashes. The publication generator produces JSON/LaTeX tables plus deterministic
PDF, PNG, and SVG accuracy–efficiency figures. The beta-sensitivity outputs
report MSE, MAE, basis orthogonality error, and normalized composition defect
with sample SD and Student-t 95% intervals. Figure x is log training time,
y is test MSE with audited 95% intervals, bubble area is proportional to
training peak memory under one global scale, and the fourth panel is a
color-keyed trainable-parameter table rather than per-point text. No plotted
value is inferred outside the strict aggregate bundle.
