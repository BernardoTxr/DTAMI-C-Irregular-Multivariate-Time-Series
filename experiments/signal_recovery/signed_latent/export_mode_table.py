"""Export the validation-selected native modes with signed forward radial rates."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


def export(results):
    records = json.loads((results / "summary.json").read_text())["records"]
    target = results / "mode_parameters.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["training_seed", "native_mode_zero_based", "selected_epoch",
                         "true_frequency", "initial_frequency", "fitted_frequency",
                         "true_forward_rho", "initial_forward_rho", "fitted_forward_rho"])
        for record in records:
            seed = record["seed"]
            checkpoint = results / record["corpus"] / f"seed_{seed}.pt"
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed for seed {seed}")
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            for mode in record["modes"]:
                index = mode["native_mode"]
                frequency = abs(float(state["theta"][index])) / (2 * math.pi)
                rho = float(state["log_radius"][index])
                np.testing.assert_allclose([frequency, rho], [mode["fitted_frequency"], -mode["fitted_decay"]],
                                           rtol=1e-14, atol=1e-14)
                writer.writerow([seed, index, record["selected_epoch"], mode["true_frequency"],
                                 mode["initial_frequency"], frequency, -mode["true_decay"],
                                 -mode["initial_decay"], rho])
    temporary.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    print(export(parser.parse_args().results))
