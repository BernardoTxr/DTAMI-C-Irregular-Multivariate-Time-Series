"""Paired stay-bootstrap intervals for the short-gap test comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_errors(folder, summary, keys):
    fit = json.loads((folder / "fit.json").read_text())
    path = folder / "per_stay_errors.npz"
    if (fit["coverage"] != summary["coverage"]
            or fit["protocol_sha256"] != summary["protocol_sha256"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != fit["errors_sha256"]):
        raise ValueError(f"Incompatible paired data in {folder}")
    with np.load(path, allow_pickle=False) as archive:
        values = np.column_stack([archive[key] for key in keys])
    if values.shape != (summary["coverage"]["eligible_stays"], len(keys)) or not np.isfinite(values).all():
        raise ValueError(f"Invalid per-stay errors in {folder}")
    return values


def compare(root):
    summary = json.loads((root / "summary.json").read_text())
    if summary["pending"] or any(not entry["complete"] for entry in summary["methods"]):
        raise ValueError("Paired comparisons require the complete experiment.")
    keys = list(summary["methods"][0]["metrics"])
    per_stay = {}
    for entry in summary["methods"]:
        name = entry["name"]
        fits = entry["seeds"] if name != "linear" else ["reference"]
        per_stay[name] = np.mean([load_errors(root / "fits" / name / str(fit), summary, keys)
                                  for fit in fits], axis=0)
    others = ["linear", "mtan", "grafiti"]
    deltas = np.stack([per_stay["dtami_c"] - per_stay[name] for name in others], axis=1)
    n = len(deltas)
    rng = np.random.default_rng(2026)
    boot = np.empty((10000, len(others), len(keys)))
    for start in range(0, len(boot), 100):
        indices = rng.integers(0, n, size=(100, n))
        boot[start:start + 100] = deltas[indices].mean(axis=1)
    bands = np.quantile(boot, (0.025, 0.975), axis=0)
    means = deltas.mean(axis=0)
    return {
        "protocol_sha256": summary["protocol_sha256"], "eligible_stays": n,
        "estimand": "Mean paired test loss difference (DTAMI-C minus comparator), conditional on the fitted seeds.",
        "interval": "Pointwise two-sided 95% percentile bootstrap over stays; 10000 replicates, PCG64 seed 2026.",
        "contrasts": {
            name: {key: {"difference": means[i, j], "low": bands[0, i, j], "high": bands[1, i, j]}
                   for j, key in enumerate(keys)} for i, name in enumerate(others)
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="Completed short-gap run directory.")
    args = cli.parse_args()
    report = compare(args.output)
    path = args.output / "paired_intervals.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
