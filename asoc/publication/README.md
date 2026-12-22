# Generated publication artifacts

The completed strict campaign currently produces 14 deterministic artifacts
from 123 active main cells and the required 20-cell USHCN beta panel. The
manifest binds every generated file to the five-file strict aggregate bundle.

This directory is the destination for paper tables derived from the frozen
strict aggregate bundle. Build that bundle only from the completed immutable
beta-recovery record:

```bash
python asoc/aggregate_results.py \
  --runs-root storage/results \
  --output-dir asoc/results \
  --source-transition-record storage/asoc_beta_recovery_record.json \
  --strict
```

Then generate the publication artifacts:

```bash
python asoc/generate_publication_artifacts.py \
  --bundle-dir asoc/results \
  --output-dir asoc/publication
```

The recovery attestation validates 123 active main cells and the complete
20-cell USHCN beta study while preserving superseded attempts as audit evidence.
All forecasting, rank, accuracy--cost, beta-sensitivity, and efficiency outputs
use the canonical `DTAMI-C` name. Exact source-tree and model-file hashes remain
machine-readable for reproducibility.

The generator reads only the five files emitted by `aggregate_results.py`. It
cross-checks the JSON and CSV copies, both publication-readiness records, the
final rectangular dataset--model panel, per-run provenance, and the complete
audited USHCN beta sweep before writing anything. Missing, non-finite,
duplicate, stale, or inconsistent evidence causes a nonzero exit; values are
never filled in or inferred.

On success it writes paired JSON and LaTeX artifacts for forecasting accuracy,
average ranks, accuracy--cost results, beta sensitivity, and the retained
failure inventory, plus the efficiency figure as PDF, PNG, and SVG.
`publication_manifest.json` records SHA-256 hashes of the five inputs and every
generated artifact. Its `model_provenance` policy and the top-level
`model_provenance` object in the relevant result JSON bind the canonical
`DTAMI_C` key to exact source-tree and model-file hashes. Numeric rows retain
the canonical model key. The outputs omit timestamps and absolute paths, so
identical evidence produces byte-identical files.

Average ranks use lower-is-better ordering separately for MSE and MAE. Exactly
equal full-precision means receive the midrank of their occupied positions;
every model must have a result on every dataset. Datasets are weighted equally,
and the overall rank is the equal-weight mean of the MSE and MAE average ranks.

Forecasting JSON and LaTeX include the arithmetic mean, sample standard
deviation, run count, and a two-sided 95% Student-t interval. The beta
sensitivity JSON and LaTeX apply the same estimator to MSE, MAE, basis
orthogonality error, and normalized composition defect. The interval uses
the same finite critical-value table and large-sample fallback as the strict
aggregator; its stored `*_ci95` half-width is recomputed and cross-checked.
Singleton deterministic cells report the interval as unavailable.

The accuracy--cost artifact jointly reports MSE, MAE, training milliseconds per
iteration, inference milliseconds per sample, phase-separated training and
inference peak CUDA allocated bytes, their backward-compatible maximum, and
total/trainable parameter counts. Learned-model training time and peak memory
must be positive; deterministic models report both training fields as
explicitly not applicable. Parameter counts must be nonnegative integers and
constant across seeds.

`efficiency_tradeoff.pdf`, `.png`, and `.svg` use one facet per dataset, log
training time on x, test MSE with the audited Student-t 95% interval on y, and
bubble **area** proportional to training peak memory under one global scale.
The fourth panel is a color-keyed trainable-parameter table with one model row
and one column per dataset; scatter panels intentionally have no point text.
The DTAMI-C row uses the canonical `DTAMI-C` label. The renderer consumes only
`accuracy_cost.json` values and produces byte-deterministic outputs.

A HumanActivity beta sweep is accepted only when every row includes the same
frozen trigger-record and predeclaration hashes, outcome `run`, and the
`reliability_trigger_verified: true` attestation computed by strict aggregation.
