"""Reproduce the fixed first trajectory and audit scores for the fresh holdout figure."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiment import HERE, REFERENCE, PLAN, P, Model, config, digest, estimate, extract, score, split


def export(output):
    summary = json.loads((output / "summary.json").read_text())
    with patch.dict(P["split_seeds"], {"test": PLAN["fresh_paired_holdout_seed"]}), patch.dict(
        P["split_sizes"], {"test": PLAN["fresh_paired_holdout_trajectories"]}):
        test = split("test")
    batch = extract(test)
    seed = PLAN["seeds"][0]
    paths = [output / f"seed_{seed}.pt", REFERENCE / "results" / f"seed_{seed}.pt"]
    with torch.no_grad(), np.load(output / f"seed_{seed}_holdout.npz", allow_pickle=False) as archive:
        predictions = {}
        for label, path in zip(("intervention", "reference"), paths, strict=True):
            model = Model(config()).eval()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
            pred, linear, _, _, _ = estimate(model, batch)
            if not np.array_equal(pred.numpy(), archive[label]):
                raise ValueError(f"{label} score archive differs from strict checkpoint reload")
            predictions[label] = pred.numpy()
    t = test["t_all"].numpy()
    noisy = test["noisy_all"].numpy()
    left_n, gap_n, _ = P["point_counts"]
    q = test["y_mark"].numpy()
    l, r = left_n - 1, left_n + gap_n
    weight = (t[:, r:r+1] - q)/(t[:, r:r+1] - t[:, l:l+1])
    independent_linear = weight * noisy[:, l:l+1] + (1 - weight) * noisy[:, r:r+1]
    if not np.array_equal(independent_linear, linear.numpy()):
        raise ValueError("linear interpolation differs from endpoint calculation")
    example_path = output / "first_test_trajectory.npz"
    np.savez_compressed(example_path, t_all=t[0], noisy_all=noisy[0], clean_all=test["clean_all"][0].numpy(),
                        source_all=test["source_all"][0].numpy(), y_mark=q[0], linear=linear[0].numpy(),
                        pred=predictions["intervention"][0], reference=predictions["reference"][0])
    common_epochs = {}
    for seed in PLAN["seeds"]:
        old = json.loads((REFERENCE / "results" / f"seed_{seed}.json").read_text())
        new = json.loads((output / f"seed_{seed}_fit.json").read_text())
        upto = min(new["reduction_epoch"], len(old["validation_trace"]))
        if new["validation_trace"][:upto] != old["validation_trace"][:upto]:
            raise ValueError(f"{seed} validation traces differ prior to the first LR difference")
        common_epochs[str(seed)] = upto
    audit = {"training_seed": PLAN["seeds"][0], "fresh_holdout_seed": PLAN["fresh_paired_holdout_seed"],
             "trajectory_index": 0, "linear_full_holdout": score(linear, test),
             "identical_pre_reduction_validation_epochs": common_epochs,
             "example_sha256": digest(example_path), "summary_sha256": digest(output/"summary.json")}
    output_path = output / "figure_audit.json"
    output_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    export(parser.parse_args().output)
