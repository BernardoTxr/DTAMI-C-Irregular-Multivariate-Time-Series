"""Read the Figure 2 and matched prefix-control checkpoints and report modal damping."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import run_initialization as original
from shifted import run_shift

HERE = Path(__file__).resolve().parent


def read_fit(directory, access, corpus, seed, frequencies, decay):
    checkpoint = directory / f"seed_{seed}.pt"
    record_name = f"seed_{seed}.json" if access == "past_only" else f"seed_{seed}_fit.json"
    record = json.loads((directory / record_name).read_text())
    checksum = original.digest(checkpoint)
    if checksum != record.get("checkpoint_sha256", record.get("sha256")):
        raise ValueError(f"{checkpoint}: checkpoint hash differs from fit record")
    selected_epoch = record["trace"]["selected_epoch"]
    if selected_epoch != 1 + np.argmin(record["trace"]["validation_trace"]):
        raise ValueError(f"{checkpoint}: recorded selection differs from the validation minimum")

    torch.manual_seed(seed)
    model = original.Model(original.config())
    if original.non_frequency_digest(model) != record["initialization"]["non_theta_sha256"]:
        raise ValueError(f"{checkpoint}: initial non-frequency parameters could not be reproduced")
    initial_decay = -model.log_radius.detach().double().numpy()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    frequency = model.theta.detach().double().abs().numpy() / (2 * math.pi)
    rho = model.log_radius.detach().double().numpy()
    # Sorted one-to-one pairing minimizes total absolute frequency distance in one dimension.
    # Both original protocols order the planted modes by increasing frequency.
    modes = []
    for mode, target_f, target_decay in zip(np.argsort(frequency, kind="stable"), frequencies, decay, strict=True):
        modes.append(dict(
            native_mode_zero_based=int(mode), target_frequency=float(target_f),
            selected_frequency=float(frequency[mode]), target_decay=float(target_decay),
            initial_decay=float(initial_decay[mode]), selected_log_radius=float(rho[mode]),
            selected_decay=-float(rho[mode]),
        ))
    return dict(access=access, mixture=corpus, seed=seed, selected_epoch=selected_epoch,
                checkpoint=str(checkpoint.relative_to(HERE)), sha256=checksum, modes=modes)


def summarize(fits, frequency_tolerance):
    modes = [fit["modes"] for fit in fits]
    selected = np.array([[m["selected_decay"] for m in row] for row in modes])
    initial = np.array([[m["initial_decay"] for m in row] for row in modes])
    target = np.array([[m["target_decay"] for m in row] for row in modes])
    frequency_pass = np.array([all(abs(m["selected_frequency"] - m["target_frequency"])
                                   <= frequency_tolerance for m in row) for row in modes])
    error = np.abs(selected - target)
    return dict(
        access=fits[0]["access"], mixture=fits[0]["mixture"], fits=len(fits),
        modes=int(selected.size), growing_modes=int((selected < 0).sum()),
        decaying_modes=int((selected > 0).sum()), neutral_modes=int((selected == 0).sum()),
        mean_selected_decay_by_target_frequency=selected.mean(axis=0).tolist(),
        initial_decay_mae=float(np.abs(initial - target).mean()), selected_decay_mae=float(error.mean()),
        all_frequencies_within_tolerance_seeds=[row["seed"] for row, passed in zip(fits, frequency_pass) if passed],
        selected_decay_mae_in_frequency_successes=float(error[frequency_pass].mean()) if frequency_pass.any() else None,
    )


def main():
    run_shift.corpora.sources()  # Check the model and generator against the frozen experiment hashes.
    shifted_f = run_shift.corpora.triplets()
    shifted_plan = run_shift.PLAN
    original_f = original.P["frequencies"]
    decay = original.P["decay_rates"]  # The shifted generator inherits these same three rates.
    control_plan = json.loads((HERE / "past_only/protocol.json").read_text())
    tolerance = original.PLAN["absolute_frequency_tolerance_cycles_per_time"]
    if shifted_plan["tolerance_cycles"] != tolerance:
        raise ValueError("Frequency tolerance differs across corpora")
    groups = [("two_sided", "original", HERE / "results", original.PLAN["seeds"], original_f)]
    for corpus in shifted_plan["corpora"]:
        groups.append(("two_sided", corpus, HERE / "shifted/results" / corpus,
                       shifted_plan["training_seeds"], shifted_f[corpus]))
    groups.append(("past_only", "original", HERE / "past_only/results", control_plan["seeds"], original_f))
    summaries, records = [], []
    for access, corpus, directory, seeds, frequencies in groups:
        fits = [read_fit(directory, access, corpus, seed, frequencies, decay) for seed in seeds]
        summaries.append(summarize(fits, tolerance))
        records.extend(fits)
    report = dict(
        decay_convention="Amplitude exp(-decay * elapsed_time). For positive elapsed time in a model pass, "
                        "selected_decay = -log_radius. The same parameter acts in the forward and reversed clocks.",
        units=dict(frequency="cycles per simulation time unit", decay="per simulation time unit"),
        pairing="Rank absolute selected frequencies in ascending order, carrying each native mode's rates with it.",
        frequency_tolerance=tolerance, summaries=summaries, fits=records,
    )
    json.dump(report, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
