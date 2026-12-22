# Controlled-result files

`frozen/` contains the machine-readable evidence used for the ASOC paper:

- `main_results.json` and `.csv`: per-seed and aggregate controlled accuracy;
- `beta_*.json` and `.csv`: the three separately executed Parseval sweeps;
- `beta_study.json` and `.csv`: the four-setting table, with beta 0.5 taken
  from the first three seeds of the main run as declared in the paper;
- `inference_benchmark.json`: the repeated one-thread CPU benchmark; and
- `provenance.json`: source and frozen-file SHA-256 checksums.

The public normalization changes only the proposed model's machine identifier
to `dtami_c` and omits repository-revision metadata. Numeric fields are
unchanged. The provenance ledger hashes the fixed public reproduction sources
directly, without relying on a private or inherited Git revision. Run
`verify_frozen_results.py` to recompute aggregates, paired claims, beta
summaries, parameter counts, and source/evidence checksums.

Wall-clock measurements depend on hardware and host load. A rerun on a
different machine is not expected to reproduce latency or training time
bit-for-bit; predictive metrics should be compared using the recorded protocol
and software environment.

