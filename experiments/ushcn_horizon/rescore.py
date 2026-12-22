"""Verify USHCN horizon errors from the released NumPy arrays without loading model weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HORIZONS = (3, 6, 12, 24)
COUNTS = {3: 369, 6: 743, 12: 1477, 24: 2955}
MODELS = ("DTAMI_C", "APN", "GRU_D", "tPatchGNN", "LastObservation")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def score(residual, mask):
    errors = residual[mask]
    check(len(errors) > 0 and np.isfinite(errors).all(), "Invalid observed residuals")
    return {"mse": np.mean(np.square(errors)), "mae": np.mean(np.abs(errors)),
            "n_observed": len(errors)}


def compare(actual, record, tol=1e-10):
    for key in actual:
        np.testing.assert_allclose(actual[key], record[key], rtol=tol, atol=tol, err_msg=key)


def check_mean_sd(values, mean, sd):
    np.testing.assert_allclose(np.mean(values, axis=0), mean, rtol=1e-10, atol=1e-10)
    if len(values) == 1:
        check(sd is None, "A deterministic forecast has no seed SD")
    else:
        np.testing.assert_allclose(np.std(values, axis=0, ddof=1), sd, rtol=1e-10, atol=1e-10)


def verify_cohort(folder, summary):
    coverage = read_json(folder / "coverage.json")
    check(digest(folder / "cohort.npz") == summary["cohort_sha256"], "Forecast cohort checksum mismatch")
    check(digest(folder / "test_targets.npz") == coverage["source"]["target_archive_sha256"], "Target archive checksum mismatch")
    with np.load(folder / "cohort.npz", allow_pickle=False) as cohort, np.load(folder / "test_targets.npz", allow_pickle=False) as reference:
        y = cohort["y"].astype(np.float64)
        mask = cohort["y_mask"]
        times = reference["time"]
        ids = reference["station_id"]
        check(y.shape == mask.shape == (112, 24, 5) and times.shape == (112, 24), "Unexpected dimensions")
        check(np.isin(mask, [0, 1]).all() and len(np.unique(ids)) == 112, "Invalid cohort mask or identities")
        mask = mask.astype(bool)
        np.testing.assert_array_equal(cohort["station_id"], ids)
        np.testing.assert_array_equal(cohort["sample_ID"], reference["native_sample_id"])
        np.testing.assert_array_equal(y, reference["y"])
        np.testing.assert_array_equal(mask, reference["y_mask"])
        np.testing.assert_array_equal(cohort["y_mark"][:, :, 0], times / coverage["model_time_divisor"])
    check((np.diff(times, axis=1) > 0).all() and (times > coverage["context_cutoff"]).all(), "Nonfuture query")
    for h in HORIZONS:
        check(int(mask[:, :h].sum()) == COUNTS[h] == coverage["cumulative"][str(h)]["observed_entries"], f"H={h} coverage mismatch")
    return y, mask, times, ids


def verify_model(folder, name, model_summary, horizons, published, y, mask, times, ids):
    seeds = [2024] if name == "LastObservation" else list(range(2024, 2029))
    check(model_summary["seeds"] == seeds, f"Unexpected seeds for {name}")
    bands = {group: {h: [] for h in horizons} for group in ("cumulative", "disjoint")}
    ranks = []
    for seed in seeds:
        path = folder / name / f"seed_{seed}_predictions.npz"
        report = read_json(folder / name / f"seed_{seed}.json")
        check(report["model"] == name and report["seed"] == seed and digest(path) == report["predictions_sha256"], f"Invalid archive for {name} seed {seed}")
        archive = published[name, str(seed), report["archival_run"]["launch_record_id"], report["archival_run"]["config_sha256"]]
        with np.load(path, allow_pickle=False) as predictions:
            check(set(predictions.files) == {*(f"prediction_{h}" for h in horizons), "native_H3_mask"}, f"Unexpected forecasts in {path}")
            native = predictions["native_H3_mask"]
            check(native.dtype == bool, "Native mask must be Boolean")
            expected = mask[:, :3].copy()
            if name == "tPatchGNN":
                expected &= times[:, :3, None] < 160
                missing = np.nonzero(mask[:, :3] & ~expected)
                np.testing.assert_array_equal(ids[missing[0]], [298, 298])
            np.testing.assert_array_equal(native, expected)
            start = 0
            for h in horizons:
                pred = predictions[f"prediction_{h}"]
                check(pred.shape == (len(y), h, 5) and np.isfinite(pred).all(), f"Invalid H={h} output in {path}")
                residual = pred.astype(np.float64) - y[:, :h]
                for group, first in (("cumulative", 0), ("disjoint", start)):
                    result = score(residual[:, first:], mask[:, first:h])
                    compare(result, report[group][str(h)])
                    bands[group][h].append(result)
                if h == 3:
                    # Native and compact query evaluations agree to GPU rounding on the same cells.
                    result = score(residual, native)
                    compare(result, report["native_H3"], 2e-6)
                    for key in ("mse", "mae"):
                        raw = float(archive[key.upper()])
                        np.testing.assert_allclose(raw, report["original_H3"][key.upper()], rtol=1e-10, atol=1e-10)
                        np.testing.assert_allclose(result[key], raw, atol=1e-5, rtol=0)
                start = h
            rank = [score(residual[:, i], mask[:, i]) for i in range(horizons[-1])]
            for i, record in enumerate(rank):
                compare(record, report["rank"][i])
            ranks.append(rank)
    for group, lead_bands in bands.items():
        for h, entries in lead_bands.items():
            total = model_summary[group][str(h)]
            check(all(r["n_observed"] == total["n_observed"] for r in entries), f"{name} aggregate count mismatch")
            for key in ("mse", "mae"):
                check_mean_sd([r[key] for r in entries], total[f"{key}_mean"], total[f"{key}_sd"])
    for key in ("mse", "mae"):
        check_mean_sd([[r[key] for r in values] for values in ranks], model_summary[f"rank_{key}_mean"], model_summary[f"rank_{key}_sd"])


def main(folder):
    summary = read_json(folder / "summary.json")
    check(tuple(summary["horizons"]) == HORIZONS and summary["stations"] == 112, "Unexpected study protocol")
    check(set(summary["models"]) == set(MODELS) and set(summary["reference_only"]) == {"Warpformer"}, "Unexpected model panel")
    with (ROOT / "asoc/results/runs.csv").open() as source:
        published = {(r["model"], r["seed"], r["launch_record_id"], r["config_sha256"]): r
                     for r in csv.DictReader(source) if r["dataset"] == "USHCN"}
    cohort = verify_cohort(folder, summary)
    for name in (*MODELS, "Warpformer"):
        is_reference = name == "Warpformer"
        entry = summary["reference_only" if is_reference else "models"][name]
        verify_model(folder, name, entry, (3,) if is_reference else HORIZONS, published, *cohort)
    print("Verified cumulative, disjoint and per-rank MSE/MAE, seed SDs, and native three-target scores for 26 forecast records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    main(parser.parse_args().results)
