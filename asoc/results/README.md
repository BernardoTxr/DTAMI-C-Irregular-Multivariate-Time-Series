# Frozen result bundle

This directory receives exactly five generated files:

- `runs.csv`;
- `summary.csv`;
- `summary.json`;
- `matrix_reconciliation.json`; and
- `failure_inventory.json`.

Generate the current bundle only from the completed immutable recovery record:

```bash
python asoc/aggregate_results.py \
  --runs-root storage/results \
  --output-dir asoc/results \
  --source-transition-record storage/asoc_beta_recovery_record.json \
  --strict
```

The current strict bundle is publication-ready: it contains 219 audited rows,
including 123 active main cells, 20 active USHCN beta cells, 20 superseded rows,
and 56 preflight rows. The seven retained missing-metric records belong only to
preflight or superseded attempts and are non-blocking. Required reliability
rows are publication evidence for the beta-sensitivity analysis; preflight and
superseded rows remain audit evidence rather than active final-panel results.
The verified gate carries exact source-tree and model-file hashes for every
active result set while publication renderers use one canonical DTAMI-C
identity. Strict mode exits nonzero unless every publication gate passes.

The per-run inventory follows `asoc/experiment_matrix.json`: it retains run
status, accuracy metrics, stopping epoch, parameter counts, timing, peak
allocated memory in bytes, model diagnostics, hardware/software metadata, and
SHA-256 hashes for source, configurations, checkpoints, and metric files.
Missing values and failures remain explicit rather than being imputed or
silently discarded.
