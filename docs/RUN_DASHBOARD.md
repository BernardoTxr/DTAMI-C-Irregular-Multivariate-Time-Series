# Read-only run dashboard

The campaign dashboard summarizes the frozen expected matrix, launch records,
failures, and the active run's latest metadata. It uses only Python's standard
library and cannot launch, stop, or modify experiments.

Start it on the experiment machine in a separate terminal or persistent
session:

```bash
bash scripts/asoc/run_dashboard.sh
```

The safe default listens only on `127.0.0.1:8765`. From your own computer,
forward that port over SSH and open <http://127.0.0.1:8765>:

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@EXPERIMENT_HOST
```

If the host is already protected by a firewall or private network, an explicit
network bind is also available:

```bash
ASOC_DASHBOARD_HOST=0.0.0.0 ASOC_DASHBOARD_PORT=8765 \
  bash scripts/asoc/run_dashboard.sh
```

The server has no authentication, so do not expose that bind directly to the
public internet. Host, port, and automatic refresh interval can be set with
`ASOC_DASHBOARD_HOST`, `ASOC_DASHBOARD_PORT`, and
`ASOC_DASHBOARD_REFRESH`. Equivalent command-line options are available.

For a terminal-readable snapshot without starting a server:

```bash
python asoc/run_dashboard.py --once
```

## What the numbers mean

- **Main final panel** is derived dynamically from
  `asoc/real_data_campaign.json`, including deterministic one-seed models and
  learned five-seed models.
- **Required USHCN beta sweep** is derived independently from
  `asoc/experiment_matrix.json`; it cannot be hidden by an earlier final-panel
  record reaching 100%.
- **Discovered records** summarizes every valid JSON launch record currently
  under `storage/asoc_launch_records`.
- A running cell may show its live `training`, `trained`, or `evaluating` state,
  latest validation update, and metadata age. The dashboard reads only
  `run_metadata.json` below `storage/results` and exposes no arbitrary files.

The optional complete-campaign launcher status is read from
`storage/asoc_campaign_status.json`. The dashboard remains functional if that
file has not yet been created.
