"""Export fixed-rank held-out examples for Figure 2 from a verified checkpoint."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiment import HERE, PLAN, P, Model, config, digest, estimate, extract, snapshot, split
from run import MIX


def simulator_for_plot(seed, count, test, selected, dense_t):
    """Replay only the simulator parameter/time draws so dense truth is exact."""
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, (count, 1, 3))
    amplitudes = rng.uniform(*P["amplitude_range"], (count, 1, 3))
    windows = []
    for (lo, hi), points in zip(P["time_windows"], P["point_counts"], strict=True):
        t = lo + (hi - lo) * (np.arange(points) + rng.random((count, points))) / points
        windows.append(t[:, :, None])
    exact_t = np.concatenate(windows, axis=1)
    if not np.array_equal(exact_t.astype(np.float32), test["t_all"].numpy()):
        raise ValueError("full-precision simulator times do not reproduce the archived grid")
    freq = np.array(P["frequencies"])
    rates = np.array(P["decay_rates"])

    def clean_signal(t, amplitude, phase):
        sources = amplitude * np.exp(-rates * t) * np.cos(2 * np.pi * freq * t + phase)
        return sources @ MIX.T

    reconstructed = clean_signal(exact_t, amplitudes, phases)
    if not np.array_equal(reconstructed.astype(np.float32), test["clean_all"].numpy()):
        raise ValueError("simulator truth does not reproduce all stored clean channels exactly")
    dense = clean_signal(dense_t[None, :, None], amplitudes[selected], phases[selected])
    return dense[:, :, 0]


def export(results):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train_seed = PLAN["seeds"][0]
    test_seed = PLAN["fresh_paired_holdout_seed"]
    count = PLAN["fresh_paired_holdout_trajectories"]
    with patch.dict(P["split_seeds"], {"test": test_seed}), patch.dict(P["split_sizes"], {"test": count}):
        test = split("test")
    summary_path = results / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["source_hashes"] != snapshot():
        raise ValueError("source tree no longer matches the original verified results")
    weights = results / f"seed_{train_seed}.pt"
    holdout = results / f"seed_{train_seed}_holdout.npz"
    for path in (weights, holdout):
        if digest(path) != summary["artifact_hashes"][path.name]:
            raise ValueError(f"{path.name} differs from its verified artifact")
    model = Model(config()).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    inputs = extract(test)
    # Pass no query labels into this evaluation. Observed prefix/suffix and times are sufficient.
    inputs["y"] = torch.zeros_like(inputs["y"])
    with torch.no_grad():
        pred = estimate(model, inputs)[0].numpy()
    with np.load(holdout, allow_pickle=False) as archive:
        if not np.array_equal(pred, archive["intervention"]):
            raise ValueError("checkpoint failed to reproduce every stored prediction")
    truth = test["clean"].numpy()
    squared_error = (pred.astype(np.float64) - truth.astype(np.float64)) ** 2
    rmse_by_track_channel = np.sqrt(squared_error.mean(axis=1))
    # Stable sorting preserves the original 0-based trajectory order on ties.
    ordered_ids = np.argsort(rmse_by_track_channel[:, 0], kind="stable")
    percentiles = (50, 90)
    original_rank = int(np.flatnonzero(ordered_ids == 0)[0]) + 1
    ranks = np.array([original_rank, *(math.ceil(p * count / 100) for p in percentiles)])
    selected = ordered_ids[ranks - 1]
    labels = ["original", "p50", "p90"]
    rmse = rmse_by_track_channel[selected, 0]
    # Check that each selected index occupies its specified rank, including tie-breaking.
    for index, rank, error in zip(selected, ranks, rmse, strict=True):
        errors = rmse_by_track_channel[:, 0]
        actual_rank = 1 + np.sum(errors < error) + np.sum((errors == error) & (np.arange(count) < index))
        if rank != actual_rank:
            raise ValueError("nearest-rank calculation mismatch")
    reference = next(r for r in summary["records"] if r["seed"] == train_seed)
    if not np.isclose(squared_error.mean(), reference["intervention"]["holdout"]["clean_channel_mse"], rtol=1e-12, atol=1e-14):
        raise ValueError("per-channel errors do not reproduce the aggregate")
    dense_t = np.linspace(0.0, 2.0, 801)
    dense_clean = simulator_for_plot(test_seed, count, test, selected, dense_t)
    times = test["t_all"].numpy()[selected, :, 0]
    noisy = test["noisy_all"].numpy()[selected]
    clean = test["clean_all"].numpy()[selected]
    nleft, ngap, nright = P["point_counts"]
    context = np.r_[0:nleft, nleft + ngap:nleft + ngap + nright]
    out = results / "figure2_ranked_examples.npz"
    np.savez_compressed(out, case_labels=np.array(labels), empirical_percentile=100*ranks/count, ranks=ranks, test_ids=selected,
                        rmse=rmse, t_all=times, noisy_all=noisy, clean_all=clean,
                        query_t=test["y_mark"].numpy()[selected, :, 0], pred=pred[selected],
                        clean_query=truth[selected], context_t=times[:, context],
                        context_noisy=noisy[:, context], dense_t=dense_t, dense_clean_ch1=dense_clean,
                        ranked_test_ids=ordered_ids, cohort_rmse_by_track_channel=rmse_by_track_channel)
    metadata = {
        "holdout_seed": test_seed, "training_seed": train_seed, "holdout_tracks": count,
        "channel": "first mixed observed channel (zero-based column 0)",
        "selection_rule": "First row repeats prespecified trajectory 0 for comparison. Remaining rows rank all 192 tracks by ascending eight-query clean-channel RMSE; ties use original zero-based trajectory index. One-based nearest rank ceil(p*n).",
        "case_labels": labels, "target_percentiles": [None, *percentiles], "one_based_ranks": ranks.tolist(),
        "zero_based_test_ids": selected.tolist(), "channel_1_rmse": rmse.tolist(),
        "observation_layout": "24 noisy prefix values, 8 hidden interior values, 12 noisy suffix values; only context_noisy enters the model.",
        "dense_curve": "Physical simulator evaluated on 801 times [0,2] using the original seeded amplitudes/phases, recovered only after ranking. All 192 x 44 x 3 clean samples reproduced bit-for-bit after the original float32 cast.",
        "hashes": {p.name: digest(p) for p in (weights, holdout, summary_path, Path(__file__), out)},
    }
    (results / "figure2_ranked_examples.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    export(parser.parse_args().results)
