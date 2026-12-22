"""Verify held-out prediction archives and collect per-lead and per-band scores."""

import hashlib
import json
from pathlib import Path

import numpy as np

from data import PROTOCOL, load_split


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEEDS = range(2024, 2029)
BANDS = PROTOCOL["forecast"]["bands"]


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def band_means(profile, leads):
    return np.array([profile[(leads > a) & (leads <= b)].mean() for a, b in BANDS])


def records_for(key):
    if key in {"tpatchgnn", "apn"}:
        directory, suffix, field = RESULTS / key, ".json", "prediction"
    else:
        directory, suffix, field = RESULTS / "recurrent" / key, "_test.json", "predictions"
    for seed in SEEDS:
        base = f"seed_{seed}"
        yield seed, directory / (base + suffix), directory / (base + "_predictions.npz"), directory / (base + ".pt"), field


def scores_for(key, truth, posterior_mean, leads):
    bands, profiles, excess, records = [], [], [], []
    for seed, report, archive, weights, field in records_for(key):
        row = read(report)
        if row["seed"] != seed:
            raise ValueError(f"{report}: seed mismatch")
        if file_hash(archive) != row["predictions_sha256"] or file_hash(weights) != row["checkpoint_sha256"]:
            raise ValueError(f"{report}: artifact digest mismatch")
        np.testing.assert_array_equal(row.get("lead_times", row.get("profile_leads")), leads)
        with np.load(archive, allow_pickle=False) as data:
            pred = data[field].astype(np.float64)
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid forecast in {archive}")
        profile = np.square(pred - truth).mean(axis=(0, 2))
        band = band_means(profile, leads)
        np.testing.assert_allclose(profile, row["lead_mse"], rtol=2e-6, atol=1e-12)
        np.testing.assert_allclose(band, row["band_mse"], rtol=2e-6, atol=1e-12)
        # Exact risk above the conditional mean for the observed test prefixes.
        risk_gap = band_means(np.square(pred - posterior_mean).mean(axis=(0, 2)), leads)
        profiles.append(profile)
        bands.append(band)
        excess.append(risk_gap)
        records.append(dict(seed=seed, result=str(report.relative_to(HERE)), band_mse=band.tolist(),
                            conditional_excess_mse=risk_gap.tolist()))
    return dict(records=records, lead_mse=np.mean(profiles, axis=0).tolist(),
                band_mse=np.mean(bands, axis=0).tolist(),
                band_sd=np.std(bands, axis=0, ddof=1).tolist(),
                conditional_excess_mse=np.mean(excess, axis=0).tolist())


def main():
    dataset = load_split("test")
    truth = dataset["y"].double().numpy()
    leads = dataset["y_mark"][0, :, 0].numpy().astype(np.float64)
    oracle = read(RESULTS / "oracle.json")
    np.testing.assert_array_equal(oracle["lead_times"], leads)
    oracle_archive = RESULTS / "oracle_test.npz"
    if file_hash(oracle_archive) != oracle["oracle_test_sha256"]:
        raise ValueError("Oracle archive digest mismatch")
    with np.load(oracle_archive) as f:
        posterior_mean = f["posterior_mean"]
        variance = f["posterior_variance"]
    np.testing.assert_allclose(oracle["references"]["oracle_realized"]["by_lead"],
                               np.square(truth - posterior_mean).mean(axis=(0, 2)))
    np.testing.assert_allclose(oracle["references"]["oracle_floor"]["by_lead"], variance.mean(axis=(0, 2)))
    results = {key: scores_for(key, truth, posterior_mean, leads) for key in
               ["dtami", "gru", "ode", "tpatchgnn", "apn"]}
    for key, row in oracle["references"].items():
        np.testing.assert_allclose(band_means(np.asarray(row["by_lead"]), leads), row["by_band"])
        results[key] = dict(lead_mse=row["by_lead"], band_mse=row["by_band"], band_sd=None)
    summary = dict(lead_times=leads.tolist(), bands=BANDS, test_trajectories=len(truth), methods=results)
    path = RESULTS / "benchmark_summary.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    for key, row in results.items():
        print(key, " ".join(f"{n:.7g}" for n in row["band_mse"]))


if __name__ == "__main__":
    main()
