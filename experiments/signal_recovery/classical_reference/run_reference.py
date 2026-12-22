"""Fit a classical variable-projection reference and independently score two held-out cohorts."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import torch

from estimator import P as settings, fit, predict, profile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "two_sided"))
import run as generator
import fit as paired

MODES = ("prefix", "two_sided")
FRESH_SEED = 44004
COUNT = 192


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_info():
    return {str(p.relative_to(BASE)): sha(p) for p in (
        HERE / "estimator.py", HERE / "run_reference.py", HERE / "protocol.json",
        BASE / "run.py", BASE / "protocol.json", BASE / "two_sided" / "fit.py")}


def visible(data, mode):
    prefix_times = data["x_mark"].numpy()[:, :, 0]
    prefix = data["x"].numpy()
    query_times = data["y_mark"].numpy()[:, :, 0]
    if not np.all(prefix_times[:, -1:] < query_times[:, :1]):
        raise ValueError("Prefix overlaps forecast queries")
    if mode == "prefix":
        return prefix_times, prefix
    all_times = data["t_all"].numpy()[:, :, 0]
    suffix_mask = all_times > query_times[:, -1:]
    count = len(all_times)
    if not np.all(suffix_mask.sum(axis=1) == 12):
        raise ValueError("Expected 12 visible times strictly after the gap")
    suffix_times = all_times[suffix_mask].reshape(count, -1)
    suffix = data["noisy_all"].numpy()[suffix_mask].reshape(count, -1, prefix.shape[-1])
    return np.concatenate((prefix_times, suffix_times), axis=1), np.concatenate((prefix, suffix), axis=1)


def check_gradient(t, y):
    point = np.array([0.63, 2.52, 4.24, 0.42, 0.58, 0.72])
    t, y = t[:4].astype(float), y[:4].astype(float)
    analytic = profile(point, t, y)[1]
    eps = 1e-6
    numerical = np.array([(profile(point + v, t, y)[0] - profile(point - v, t, y)[0]) / (2 * eps)
                          for v in eps * np.eye(len(point))])
    np.testing.assert_allclose(numerical, analytic, rtol=3e-5, atol=1e-8)


def train(output):
    training = generator.split("train")
    for mode in MODES:
        times, observed = visible(training, mode)
        check_gradient(times, observed)
        solution = fit(times, observed)
        subsets = [fit(times[j::5], observed[j::5]) for j in range(5)]
        write(output / f"fit_{mode}.json", dict(model=solution, training_subsets=subsets,
              n_train=len(times), visible_per_trajectory=times.shape[1], sources=source_info()))


def reference_predictions(mode, data, original, seed):
    directory = BASE / "results" if mode == "prefix" else BASE / "two_sided" / "results"
    summary = json.loads((directory / "summary.json").read_text())
    weights = directory / f"seed_{seed}.pt"
    if summary["artifact_sha256"][weights.name] != sha(weights):
        raise ValueError(f"Checkpoint hash mismatch: {weights}")
    expected_source = generator.source_hashes() if mode == "prefix" else paired.hashes()
    if summary["hashes"] != expected_source:
        raise ValueError("Archived checkpoints use different model or experimental source")
    model = paired.Model(paired.config()).cpu().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    with torch.no_grad():
        batch = paired.extract(data)
        if mode == "prefix":
            prediction = model(x=batch["left"], x_mark=batch["lt"], y=torch.zeros_like(batch["y"]),
                               y_mark=batch["qt"], exp_stage="test")["pred"]
        else:
            prediction = paired.estimate(model, batch)[0]
    predictions = prediction.numpy()
    if original:
        saved = directory / f"seed_{seed}_predictions.npz"
        if summary["artifact_sha256"][saved.name] != sha(saved):
            raise ValueError(f"Prediction archive hash mismatch: {saved}")
        with np.load(saved, allow_pickle=False) as archive:
            np.testing.assert_array_equal(predictions, archive["pred"])
    return predictions.astype(float), sha(weights)


def score(output):
    docs = {mode: json.loads((output / f"fit_{mode}.json").read_text()) for mode in MODES}
    if any(d["sources"] != source_info() for d in docs.values()):
        raise ValueError("Frozen fit or driver source changed")
    if FRESH_SEED in generator.P["split_seeds"].values():
        raise ValueError("Fresh seed overlaps an original cohort")
    info = dict(training_series=generator.P["split_sizes"]["train"], targets_per_series=8,
                definitions="Clean MSE over all three mixed channels and all eight hidden times; intervals resample paired test series, conditional on fitted models.",
                sources=source_info(), source_model_sha256=sha(BASE.parents[1] / "models" / "DTAMI_C.py"),
                runtime=dict(python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__, torch=torch.__version__, device="cpu"),
                shared_parameters={}, cohorts={})
    for mode, doc in docs.items():
        model = doc["model"]
        f, d = np.array(model["f"]), np.array(model["decay"])
        fs = np.array([r["f"] for r in doc["training_subsets"]])
        ds = np.array([r["decay"] for r in doc["training_subsets"]])
        # Generating rates are read here only, after both reference fits are fixed on disk.
        info["shared_parameters"][mode] = dict(frequency=f.tolist(), damping=d.tolist(),
            frequency_mae=float(np.abs(f - generator.P["frequencies"]).mean()),
            decay_mae=float(np.abs(d - generator.P["decay_rates"]).mean()),
            fold_frequency_range=[fs.min(axis=0).tolist(),fs.max(axis=0).tolist()],
            fold_decay_range=[ds.min(axis=0).tolist(),ds.max(axis=0).tolist()],
            fit_file_sha256=sha(output / f"fit_{mode}.json"))
    for data_seed in (generator.P["split_seeds"]["test"], FRESH_SEED):
        is_original = data_seed == generator.P["split_seeds"]["test"]
        with patch.dict(generator.P["split_seeds"], {"test": data_seed}), patch.dict(generator.P["split_sizes"], {"test": COUNT}):
            data = generator.split("test")
        q = data["y_mark"].numpy()[:, :, 0]
        truth = data["clean"].numpy().astype(float)
        cohort = dict(n_test=len(q), methods={})
        for mode, doc in docs.items():
            t, observed = visible(data, mode)
            predictions = predict(doc["model"], t, observed, q)
            classical = np.mean((predictions - truth)**2, axis=(1, 2))
            all_errors, ckpts = [], {}
            for seed in generator.P["training_seeds"]:
                other, ref_hash = reference_predictions(mode, data, is_original, seed)
                ckpts[str(seed)] = ref_hash
                all_errors.append(np.mean((other - truth)**2, axis=(1, 2)))
            dtami_errors = np.stack(all_errors)
            diff = classical - dtami_errors.mean(axis=0)
            rng = np.random.default_rng(settings["bootstrap_seed"])
            indices = rng.integers(0, len(q), (settings["bootstrap_draws"], len(q)))
            ci = lambda x: np.quantile(x[indices].mean(axis=1), [.025, .975]).tolist()
            series_path = output / f"series_{data_seed}_{mode}.npz"
            np.savez_compressed(series_path, classical_mse=classical, dtami_seed_series_mse=dtami_errors)
            cohort["methods"][mode] = dict(classical_mse=float(classical.mean()), classical_rmse=float(np.sqrt(classical.mean())),
                classical_ci95=ci(classical), dtami_mse=float(dtami_errors.mean()), dtami_seed_mse=dtami_errors.mean(axis=1).tolist(),
                paired_classical_minus_dtami=float(diff.mean()), paired_ci95=ci(diff), checkpoints=ckpts, series_sha256=sha(series_path))
        info["cohorts"][str(data_seed)] = cohort
    write(output / "summary.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory for fitted models, scores and summary")
    parser.add_argument("--stage", choices=("all", "fit", "score"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage in ("all", "fit"):
        train(args.output)
    if args.stage in ("all", "score"):
        score(args.output)
