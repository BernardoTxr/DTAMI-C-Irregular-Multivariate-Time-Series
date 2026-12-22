# Fixed-panel feasibility and reliability gates

The artifact has two independent audit gates:

1. a **fixed-panel feasibility attestation** for the predeclared tPatchGNN and
   Latent ODE comparator pair; and
2. a **Human Activity reliability trigger** controlling only the optional
   DTAMI-C beta sweep.

Neither gate may inspect test performance to choose a model or decide whether a
reported result is favorable.

## Fixed-pair feasibility attestation

The full nine-model panel was fixed before new runs. The compatibility-named
`candidate_selection_policy`, `selection_gate.py`, and
`selection_record.json` fields remain stable so older audit tooling can read
them, but they do not perform empirical model selection.

The unified fixed-panel preflight launches 27 cells:

```bash
ASOC_PYTHON="$PWD/.venv/bin/python" \
  bash scripts/asoc/preflight_fixed_panel.sh
```

After the launch record is finalized, the runner emits test-blind evidence
under `storage/asoc_selection_evidence/`. That evidence contains only the six
fixed-pair cells:

- tPatchGNN × P12, Human Activity, USHCN;
- Latent_ODE × P12, Human Activity, USHCN.

For each attempted cell it records the model/category/dataset/seed, process
exit code, finite best validation loss, strict checkpoint-reload record,
metadata reference, and failure reason. It contains no test MSE/MAE.

A qualifying cell must satisfy all of the following:

- the process was attempted and exited zero;
- the recorded status is completed;
- `best_validation_loss` is finite;
- exactly one run-metadata artifact is referenced;
- checkpoint reload is required, succeeded, strict, and has no missing or
  unexpected keys.

All six cells must qualify. A failed model remains in the audit trail and
requires an explicit protocol decision; the gate never substitutes another
model.

Freeze the attestation only after reviewing the evidence:

```bash
python asoc/selection_gate.py freeze \
  --evidence storage/asoc_selection_evidence/REPLACE_WITH_EVIDENCE.json \
  --graph-or-patch tPatchGNN \
  --continuous-time Latent_ODE \
  --rationale-file asoc/fixed_panel_rationale.md \
  --output asoc/selection_record.json

python asoc/selection_gate.py verify
```

The frozen record hashes the exact campaign file, matrix, rationale, and
evidence. Final launchers and strict aggregation reproduce it and reject any
later change.

An evidence attempt has this constrained shape:

```json
{
  "attempt_id": "fixed-panel-preflight:tPatchGNN:P12:seed2024",
  "model": "tPatchGNN",
  "category": "graph_or_patch",
  "dataset": "P12",
  "seed": 2024,
  "attempted": true,
  "process_exit_code": 0,
  "status": "completed",
  "best_validation_loss": 0.123,
  "checkpoint_reload": {
    "required": true,
    "status": "succeeded",
    "succeeded": true,
    "strict": true,
    "missing_keys": [],
    "unexpected_keys": []
  },
  "run_metadata": {
    "path": "storage/results/.../run_metadata.json",
    "sha256": "..."
  },
  "failure_reason": null
}
```

The actual gate additionally validates exact allowed fields, portable paths,
SHA-256 syntax, unique attempt IDs, campaign/dataset membership, and
reproducibility of the final record.

## Required USHCN reliability sweep

The USHCN sweep is unconditional and is part of the minimum publication
campaign:

- model: DTAMI_C;
- beta: 0, 0.1, 0.5, 1.0;
- seeds: 2024–2028;
- expected cells: 20.

`scripts/asoc/run_complete_campaign.sh` runs it after the 123 main cells.
Strict aggregation refuses publication readiness if any of the 20 identities
is missing, duplicated, failed, or inconsistent.

## Optional Human Activity reliability trigger

Human Activity adds 20 cells only if a criterion is written down and hashed
before inspecting the relevant result. The template is
`asoc/human_activity_beta_trigger.json`.

The workflow is:

1. write the exact evidence source and deterministic criterion;
2. freeze the predeclaration hash before inspecting that evidence;
3. evaluate the criterion exactly once;
4. record outcome `run` or `skip`;
5. run `bash scripts/asoc/beta_sweep.sh HumanActivity` only for outcome
   `run`.

The launcher and strict aggregator both verify the record. Human Activity rows
without one uniform, valid trigger are rejected. An outcome of `skip`
is a valid documented decision and does not block the required 143-cell
campaign.

