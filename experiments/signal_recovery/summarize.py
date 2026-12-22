"""Reload every recorded checkpoint and verify the predictions and reported metrics."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from run import HERE, MIX, P, Model, model_input, score, source_hashes, spectrum, split


def summarize(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    expected_hashes = source_hashes()
    test = split("test")
    mses, corrs, errors, spectral = [], [], [], []
    heldout = output / "first_test_trajectory.npz"
    with np.load(heldout, allow_pickle=False) as record:
        for key in test:
            if not np.array_equal(record[key], test[key][0].numpy()):
                raise ValueError(f"{key} differs from regenerated first trajectory")
        if not np.allclose(record["source_all"] @ MIX.T, record["clean_all"], atol=1e-6):
            raise ValueError("first trajectory clean components do not reconstruct observed channels")
    inputs = model_input(test)
    controls = score(test["x"][:, -1:, :].expand_as(test["clean"]), test)
    file_hashes = {"first_test_trajectory.npz": hashlib.sha256(heldout.read_bytes()).hexdigest()}
    for seed in P["training_seeds"]:
        stem = f"seed_{seed}"
        paths = [output / f"{stem}.json", output / f"{stem}.pt", output / f"{stem}_predictions.npz"]
        result = json.loads(paths[0].read_text())
        if result["seed"] != seed or result["hashes"] != expected_hashes:
            raise ValueError(f"{seed} source, configuration or identity mismatch")
        if np.argmin(result["validation_trace"]) + 1 != result["selected_epoch"]:
            raise ValueError(f"{seed} checkpoint did not minimize validation loss")
        cfg = SimpleNamespace(enc_in=3, d_model=P["width"], dtami_c_beta=P["beta"],
                              task_name="short_term_forecast", pred_len=P["point_counts"][1],
                              pred_len_max_irr=None)
        torch.manual_seed(seed)
        model = Model(cfg)
        if spectrum(model) != result["initial"]:
            raise ValueError(f"{seed} recorded initial modes differ from fresh initialization")
        model.load_state_dict(torch.load(paths[1], map_location="cpu", weights_only=True), strict=True)
        model.eval()
        with torch.no_grad():
            pred = model(**{**inputs, "y": torch.zeros_like(inputs["y"])}, exp_stage="test")["pred"]
        with np.load(paths[2], allow_pickle=False) as archive:
            if not np.array_equal(pred.numpy(), archive["pred"]):
                raise ValueError(f"{seed} checkpoint predictions differ from archive")
        if seed == P["training_seeds"][0]:
            with np.load(heldout, allow_pickle=False) as record:
                if not np.array_equal(record["pred"], pred[0].numpy()):
                    raise ValueError("first trajectory predictions differ from checkpoint")
        if score(pred, test) != result["test"] or spectrum(model) != result["trained"]:
            raise ValueError(f"{seed} score or trained spectrum mismatch")
        mses.append(result["test"]["clean_channel_mse"])
        errors.append(result["test"]["component_mse"])
        corrs.append(result["test"]["component_correlation"])
        spectral.append([result[stage][metric] for stage in ["initial", "trained"]
                         for metric in ["frequency_mae", "decay_mae"]])
        file_hashes.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

    def stats(x):
        a = np.asarray(x)
        return {"mean": a.mean(axis=0).tolist(), "sample_sd": a.std(axis=0, ddof=1).tolist()}

    spectral = np.asarray(spectral)
    summary = {
        "seeds": P["training_seeds"], "test_trajectories": P["split_sizes"]["test"],
        "test_queries_per_trajectory": P["point_counts"][1],
        "clean_channel_mse": stats(mses), "component_mse": stats(errors),
        "component_correlation": stats(corrs), "last_observation": controls,
        "zero_prediction_mse": float(test["clean"].square().mean()),
        "improved_over_last_observation_seeds": int((np.asarray(mses) < controls["clean_channel_mse"]).sum()),
        "initial_frequency_mae": stats(spectral[:, 0]), "trained_frequency_mae": stats(spectral[:, 2]),
        "initial_decay_mae": stats(spectral[:, 1]), "trained_decay_mae": stats(spectral[:, 3]),
        "decreased_frequency_mae_seeds": int((spectral[:, 2] < spectral[:, 0]).sum()),
        "decreased_decay_mae_seeds": int((spectral[:, 3] < spectral[:, 1]).sum()),
        "hashes": expected_hashes, "artifact_sha256": file_hashes,
        "verified": "Fresh initial spectra and strict checkpoint reloads on all five seeds; regenerated fixed holdout data and exact test predictions.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ["hashes", "artifact_sha256"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    summarize(parser.parse_args().output)
