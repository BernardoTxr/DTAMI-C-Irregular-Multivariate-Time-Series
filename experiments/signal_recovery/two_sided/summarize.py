"""Verify predictions from reloaded two-sided and matched causal checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fit import BASE, HERE, P, Model, check_controls, config, digest, estimate, extract, hashes, score, spectrum, split


def stats(values):
    array = np.asarray(values)
    return {"mean": array.mean(axis=0).tolist(), "sample_sd": array.std(axis=0, ddof=1).tolist()}


def summarize(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    test = split("test")
    batch = extract(test)
    records, file_hashes = [], {}
    for seed in P["training_seeds"]:
        stem = f"seed_{seed}"
        metadata = output / f"{stem}.json"
        archive = output / f"{stem}_predictions.npz"
        checkpoint = output / f"{stem}.pt"
        result = json.loads(metadata.read_text())
        if result["seed"] != seed or result["hashes"] != hashes():
            raise ValueError(f"{seed} source mismatch")
        if np.argmin(result["validation_trace"]) + 1 != result["selected_epoch"]:
            raise ValueError(f"{seed} epoch selection mismatch")
        torch.manual_seed(seed)
        model = Model(config()).eval()
        assert spectrum(model) == result["initial"]
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
        assert spectrum(model) == result["trained"]
        cref = BASE / "results" / f"{stem}.pt"
        if digest(cref) != result["matched_causal_checkpoint_sha256"]:
            raise ValueError(f"{seed} paired one-sided checkpoint mismatch")
        causal = Model(config()).eval()
        causal.load_state_dict(torch.load(cref, weights_only=True, map_location="cpu"), strict=True)
        with torch.no_grad():
            pred, linear, left, right, _ = estimate(model, batch)
            changes = check_controls(model, batch, pred)
            cpred = causal(x=batch["left"], x_mark=batch["lt"], y=torch.zeros_like(batch["y"]),
                           y_mark=batch["qt"], exp_stage="test")["pred"]
        if changes != result["context_permutation_mean_absolute_prediction_change"]:
            raise ValueError(f"{seed} contextual sensitivity check failed")
        for label, tensor in [("two_sided", pred), ("linear", linear), ("causal", cpred)]:
            if score(tensor, test) != result[label]:
                raise ValueError(f"{seed} {label} score mismatch")
        with np.load(archive, allow_pickle=False) as saved:
            if not np.array_equal(pred.numpy(), saved["pred"]):
                raise ValueError(f"{seed} archived predictions differ after reload")
        if seed == P["training_seeds"][0]:
            path = output / "first_test_trajectory.npz"
            with np.load(path, allow_pickle=False) as example:
                checked = dict(test, pred=pred, linear=linear, causal=cpred, left=left, right=right)
                for key, tensor in checked.items():
                    if not np.array_equal(example[key], tensor[0].numpy()):
                        raise ValueError(f"first trajectory {key} mismatch")
            file_hashes[path.name] = digest(path)
        records.append(result)
        file_hashes.update({p.name: digest(p) for p in (metadata, archive, checkpoint)})

    summary = {"seeds": P["training_seeds"], "test_trajectories": P["split_sizes"]["test"],
               "queries_per_trajectory": P["point_counts"][1]}
    for method in ["two_sided", "linear", "causal"]:
        summary[method] = {key: stats([r[method][key] for r in records])
                           for key in ["clean_channel_mse", "component_mse", "component_correlation"]}
    for control in ["linear", "causal"]:
        deltas = [r["two_sided"]["clean_channel_mse"] - r[control]["clean_channel_mse"] for r in records]
        summary[f"paired_two_sided_minus_{control}_mse"] = stats(deltas)
        summary[f"seeds_two_sided_beats_{control}"] = sum(d < 0 for d in deltas)
    for stage in ["initial", "trained"]:
        summary[stage] = {key: stats([r[stage][key] for r in records]) for key in ["frequency_mae", "decay_mae"]}
    for metric in ["frequency_mae", "decay_mae"]:
        summary[f"seeds_improving_{metric}"] = sum(r["trained"][metric] < r["initial"][metric] for r in records)
    summary["selected_epochs"] = [r["selected_epoch"] for r in records]
    summary["target_invariance_verified_all_seeds"] = all(r["target_invariance_verified"] for r in records)
    summary["mean_absolute_change_on_context_permutation"] = {
        side: stats([r["context_permutation_mean_absolute_prediction_change"][side] for r in records])
        for side in ["left", "right"]
    }
    summary["hashes"] = hashes()
    summary["artifact_sha256"] = file_hashes
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ["hashes", "artifact_sha256"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    summarize(parser.parse_args().output)
