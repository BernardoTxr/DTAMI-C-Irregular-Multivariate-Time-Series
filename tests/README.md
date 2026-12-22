# Tests

Run the supported dataset-free audit from the repository root:

```bash
bash scripts/asoc/verify_artifact.sh
```

Or run the focused suite directly after installing `requirements.lock` and
`requirements-dev.txt`:

```bash
python -m pytest -q
```

`tests/data/test_USHCN.py` exercises a configured local dataset and is not part
of the dataset-free audit. Publication evidence comes from the audited campaign
and strict aggregation, not from unit-test metrics.
