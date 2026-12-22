# Focused snapshot pruning

This repository is a fresh, auditable derivative of PyOmniTS rather than a
second copy of the full model zoo. Pruning changes only the public artifact
surface; it does not rewrite or inherit the upstream Git history.

## Retained experimental closure

- Models: `APN`, `DTAMI_C`, `GRU_D`, `HyperIMTS`,
  `LastObservation`, `Latent_ODE`, `Warpformer`, `mTAN`, and
  `tPatchGNN`.
- Supporting layers: `layers/Latent_ODE`, `layers/Warpformer`, and
  `layers/mTAN`.
- Dataset loaders: P12, Human Activity, and USHCN.
- Launch surface: only `scripts/asoc`; the campaign configuration is the
  single source of model hyperparameters.
- CLI surface: only the nine retained model identifiers, three retained
  datasets, and short-term forecasting task are accepted.
- Evidence surface: controlled experiments, strict aggregation, publication
  generation, dashboard, provenance checks, and focused tests.

The bundled `data/dependencies/tsdm` tree is retained as one dependency
closure. P12 and USHCN import its dataset/task registries eagerly; selectively
deleting internal modules would create a less auditable local fork of that
dependency.

## Removed categories

The snapshot removes unrelated forecasting/classification model adapters,
their layer trees, per-model shell-script matrix, MIMIC and regular-grid
dataset adapters, optional losses used only by removed models, legacy top-level
launchers, legacy tests tied to removed models, and license texts whose scoped
sources are no longer distributed.

The authoritative retained lists are machine-readable in
`ASOC_MANIFEST.json`. The license and source attribution boundary is recorded
in `NOTICE`.
