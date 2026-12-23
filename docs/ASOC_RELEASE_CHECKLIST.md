# Archived October 2026 campaign checklist

This checklist records the state of the October campaign on 29 October 2026. Its checkboxes reflect the decisions and work outstanding on that date. The [repository README](../README.md) lists the experiments and results in the current manuscript.

## Already done

- [x] Initialize the destination as a fresh repository with no inherited
  PyOmniTS commit history.
- [x] Implement DTAMI-C with causal analytic complex-spectral time translation.
- [x] Freeze and verify the dataset-free controlled-study evidence.
- [x] Fix the nine-model panel before new empirical results:
  LastObservation, GRU_D, mTAN, Warpformer, tPatchGNN, HyperIMTS, Latent_ODE,
  APN, and DTAMI_C.
- [x] Record the panel rationale and make preflights feasibility-only.
- [x] Freeze datasets, five seeds, main beta, and USHCN reliability sweep in
  machine-readable campaign files.
- [x] Reconcile the USHCN split cardinalities with the retained loader and
  scikit-learn's ceil-based `test_size` behavior: 901 train, 101 validation,
  and 112 test samples, before any experiment was launched.
- [x] Prune unrelated model/layer/script/dataset components from the public
  snapshot and record the retained closure in `docs/PRUNING.md`.
- [x] Remove tPatchGNN's hard-coded CUDA allocation so the runner controls the
  device.
- [x] Add strict dataset manifests, environment validation, per-run provenance,
  checkpoint reload checks, aggregation, and fail-closed publication output.
- [x] Measure training and inference peak CUDA allocated memory separately,
  retain their maximum for compatibility, and add the audited
  accuracy–efficiency figure.
- [x] Add a dependency-free, read-only dashboard and secure SSH-forwarding
  instructions.
- [x] Add one complete-campaign command with atomic workflow status.
- [x] Pin publication controls in that launcher, add a no-write 143-command
  preview, apply the final CUDA probe to reliability cells, and reject
  concurrent complete launchers.
- [x] Keep the working tree uncommitted as requested.

## Fixed protocol

- Preflight: 27 cells = nine models × three datasets × one seed.
- Main: 123 cells = LastObservation on three datasets + eight learned models ×
  three datasets × five seeds.
- Required reliability: 20 USHCN cells = four beta values × five seeds.
- Minimum publication total: 143 cells.
- Optional Human Activity beta sweep: +20 cells only if the predeclared trigger
  evaluates to `run`.

The identities of tPatchGNN and Latent_ODE are fixed. Their six preflight cells
feed the compatibility-named `selection_record.json`, which now attests
feasibility; it does not select or rank models.

## Required before preflight

- [x] Regenerate and review `requirements.lock` from the pruned direct
  dependency set.
- [x] Install the lock into a clean CPython 3.12 environment and pass the
  dataset-free audit.
- [ ] Independently review/accept dataset source terms and access requirements.
- [x] Acquire P12, Human Activity, and USHCN under the frozen storage roots.
- [x] Write and check all three content-addressed dataset manifests.
- [x] Confirm the experiment host exposes the intended CUDA GPU, driver, and
  sufficient disk space.
- [x] Review the exact 27 dry-run commands and APN's documented shared-optimizer
  choice.

## Fixed-panel feasibility preflight

- [x] Run `scripts/asoc/preflight_fixed_panel.sh` on the experiment host.
- [x] Confirm exactly 27 attempted cells in the launch record.
- [x] Confirm every learned cell has finite validation evidence and a strict,
  exact checkpoint reload.
- [x] Retain every failure/exit code; do not replace a comparator automatically.
- [x] Confirm all six tPatchGNN/Latent-ODE dataset cells qualify.
- [x] Freeze `asoc/selection_record.json` with the emitted evidence and
  `asoc/fixed_panel_rationale.md`.
- [x] Re-run `selection_gate.py verify` and the dataset-free audit.

Successful preflight record: `20261027T225141197926Z_fixed_panel_preflight.json`;
27/27 cells verified, 27/27 finite test metrics, and 24/24 learned checkpoints
strictly reloaded. The selection record and post-freeze artifact audit verify.

## Completed campaign and audited recovery

- [x] Start the dashboard and verify the expected totals are 123 main and
  20 required USHCN cells.
- [x] Retain 93 valid comparator cells from the original launch and preserve
  all 15 superseded pre-fix Latent-ODE attempts.
- [x] Complete 15 repaired Latent-ODE cells and all 15 DTAMI-C main cells.
- [x] Preserve the failed five-cell beta-zero attempt, including its four
  invalid completed metrics and one non-finite training failure.
- [x] Apply and audit the DTAMI-C expansive-basis stability correction.
- [x] Complete the corrected four-beta, five-seed USHCN recovery: 20/20 cells.
- [x] Freeze `storage/asoc_beta_recovery_record.json`, retaining 123 valid main
  cells and superseding the complete failed-attempt beta-zero launch.
- [x] Preserve every preflight, failed, superseded, and replacement attempt in
  the audit trail.
- [x] Leave the optional Human Activity sweep absent; it is not required by the
  strict minimum publication protocol.

## Evidence and paper update

- [x] Run strict aggregation and obtain
  `ready_for_publication: true`.
- [x] Confirm one uniform validated CUDA/software environment across final runs.
- [x] Confirm all active parameter, timing, training/inference memory, accuracy,
  and DTAMI-C diagnostic values are finite and reconciled.
- [x] Generate all JSON, LaTeX, PDF, PNG, and SVG publication artifacts.
- [x] Update the ASOC paper tables/figures only from those generated files.
- [x] Report the full panel, five seeds, uncertainty, failures, and compute
  protocol in the manuscript.
- [x] Check that the paper's title/name expansion and one-sentence explanation
  match the repository metadata.

## Decisions still requiring human approval

- [ ] Accept each dataset's upstream terms and authorize acquisition.
- [ ] Confirm the final paper title. Current working title:
  *DTAMI-C: A Lightweight Spectral Recurrent Model for Irregular Multivariate Time Series*.
- [x] Keep the Human Activity beta sweep absent for the simplified ASOC scope;
  the strict gate records it as optional and non-blocking.
- [ ] Approve the final public repository name/URL.
- [ ] Approve the first commit, release tag, and push after clean-checkout
  verification.

## Release gate

- [ ] Verify tests and paper artifacts from a clean checkout.
- [ ] Confirm no datasets, checkpoints, credentials, host paths, caches, or
  inherited Git objects are included.
- [ ] Review `LICENSE`, `NOTICE`, `ASOC_MANIFEST.json`, and citation
  metadata.
- [ ] Record the release commit/tag in `ASOC_MANIFEST.json`.
- [ ] Commit/tag/push only after explicit approval.
