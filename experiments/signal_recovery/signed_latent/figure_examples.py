"""Reproduce the two waveform examples in Figure 2 from the signed-time checkpoint."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from run_signed import Model, PLAN, config, dataset, parent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "validation_patience"))
from ranked_figure_data import simulator_for_plot


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(results):
    seed, holdout_seed = PLAN["seeds"][0], PLAN["test_seed"]
    record = json.loads((results / f"seed_{seed}.json").read_text())
    checkpoint = results / f"seed_{seed}.pt"
    holdout = results / f"seed_{seed}_holdout.npz"
    for path, key in [(checkpoint, "checkpoint_sha256"), (holdout, "holdout_sha256")]:
        if record[key] != sha256(path):
            raise ValueError(f"{path.name} does not match the stored fit digest")

    test = dataset("original", "test")
    inputs = parent.extract(test)
    model = Model(config()).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    with torch.inference_mode():
        pred = model.interpolate(inputs["left"], inputs["lt"], inputs["right"],
                                 inputs["rt"], inputs["qt"])["pred"].numpy()
    truth = test["clean"].numpy()
    query_t = test["y_mark"].numpy()[:, :, 0]
    with np.load(holdout, allow_pickle=False) as archive:
        np.testing.assert_array_equal(pred, archive["pred"])
        np.testing.assert_array_equal(truth, archive["clean"])
        np.testing.assert_array_equal(query_t, archive["query_t"])
    rmse = np.sqrt(np.mean((pred[:, :, 0].astype(np.float64) - truth[:, :, 0]) ** 2, axis=1))
    full_mse = np.mean((pred.astype(np.float64) - truth.astype(np.float64)) ** 2)
    np.testing.assert_allclose(full_mse, record["clean_gap_mse"], rtol=1e-12, atol=1e-14)
    count = len(rmse)
    order = np.argsort(rmse, kind="stable")
    percentiles = np.array([10, 90])
    ranks = (percentiles * count + 99) // 100
    selected = order[ranks - 1]
    dense_t = np.linspace(0, 2, 801)
    dense_clean = simulator_for_plot(holdout_seed, count, test, selected, dense_t)

    context_t = torch.cat((inputs["lt"], inputs["rt"]), dim=1).numpy()[selected, :, 0]
    context_noisy = torch.cat((inputs["left"], inputs["right"]), dim=1).numpy()[selected]
    out = results / "figure2_ranked_examples.npz"
    np.savez_compressed(out, test_ids=selected, percentiles=percentiles, ranks=ranks, rmse=rmse[selected],
                        pred=pred[selected], clean_query=truth[selected], query_t=query_t[selected],
                        context_t=context_t, context_noisy=context_noisy, dense_t=dense_t,
                        dense_clean_ch1=dense_clean)
    peaks = []
    for case in selected:
        k = truth[case, :, 0].argmax()
        peaks.append(dict(time=float(query_t[case, k]), clean=float(truth[case, k, 0]),
                          prediction=float(pred[case, k, 0])))
    meta = dict(
        training_seed=seed, holdout_seed=holdout_seed, test_trajectories=count,
        selection="Nearest-rank percentiles of first-channel clean gap RMSE. The original trajectory index breaks ties.",
        percentiles=percentiles.tolist(),
        zero_based_test_ids=selected.tolist(), one_based_ranks=ranks.tolist(),
        channel_1_rmse=rmse[selected].tolist(), maximum_sampled_gap_values=peaks,
        checkpoint_sha256=sha256(checkpoint), holdout_sha256=sha256(holdout), figure_data_sha256=sha256(out),
    )
    (results / "figure2_ranked_examples.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results/original")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    export(parser.parse_args().results)
