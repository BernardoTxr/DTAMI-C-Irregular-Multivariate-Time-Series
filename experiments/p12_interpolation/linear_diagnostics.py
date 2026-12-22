"""Measure proximity to visible observations and absolute-error quantiles on the P12 test gaps."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from . import data, methods, run


@torch.inference_mode()
def measure(folder, settings, cohort, name, seed):
    saved = folder / "fits" / name / ("reference" if seed is None else str(seed))
    fit = run.read_json(saved / "fit.json")
    if (fit["name"], fit["seed"]) != (name, seed):
        raise ValueError(f"Unexpected fit in {saved}")
    model = methods.build_model(name, cohort.n_features, hidden_size=settings["hidden_size"])
    if seed is not None:
        weights = saved / "best.pt"
        if run.digest(weights) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs from the evaluated fit in {saved}")
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    errors = {g: [] for g in data.GAP_HOURS}
    adjacent = {g: 0 for g in data.GAP_HOURS}
    for batch in run.loader(cohort.splits["test"], settings["batch_size"]):
        predicted = methods.predict(model, batch)
        scored = batch["score_mask"]
        if seed is None:
            visible = batch["visible_mask"]
            near = torch.zeros_like(visible)
            near[:, 1:] |= visible[:, :-1]
            near[:, :-1] |= visible[:, 1:]
        for gap in batch["gap_hours"].unique().tolist():
            indices = (batch["gap_hours"] == gap)[:, None, None] & scored
            delta = predicted[indices].double() - batch["target"][indices].double()
            errors[gap].append(delta.abs().numpy())
            if seed is None:
                adjacent[gap] += int((near & indices).sum())

    result = {}
    for gap in data.GAP_HOURS:
        absolute = np.concatenate(errors[gap])
        expected = fit["by_gap"][str(gap)]
        if len(absolute) != expected["observed_targets"] or not np.allclose(
            [absolute.mean(), np.square(absolute).mean()], [expected["mae"], expected["mse"]],
            rtol=1e-5, atol=1e-8,
        ):
            raise ValueError(f"Coverage or errors differ from the saved {name} fit for the {gap} h gap.")
        quantiles = np.quantile(absolute, [.50, .95, .99])
        result[gap] = dict(zip(("p50", "p95", "p99"), map(float, quantiles)))
    return result, adjacent


def generate(folder, source, output):
    protocol = run.read_json(folder / "protocol.json")
    if protocol["protocol"] != "publication" or tuple(protocol["fit_seeds"]) != run.SEEDS:
        raise ValueError("Use the complete five-seed P12 publication protocol.")
    settings = protocol["settings"]
    cohort = data.load_cohort(source, mask_seed=settings["mask_seed"])
    if cohort.provenance != protocol["source"]:
        raise ValueError("The input data or evaluation masks differ from the publication run.")
    torch.set_num_threads(1)
    linear, adjacent = measure(folder, settings, cohort, "linear", None)
    comparisons = {}
    for seed in protocol["fit_seeds"]:
        comparisons[seed], _ = measure(folder, settings, cohort, "dtami_c", seed)

    audit = protocol["source"]["splits"]["test"]["by_gap_hours"]
    by_gap = {}
    for gap in data.GAP_HOURS:
        fits = {seed: values[gap] for seed, values in comparisons.items()}
        by_gap[gap] = {
            "scored_observations": audit[str(gap)]["scored_observations"],
            "visible_same_channel_one_hour_away": adjacent[gap],
            "linear": linear[gap],
            "dtami_c": {
                "by_seed": fits,
                "mean_of_fit_quantiles": {key: mean(row[key] for row in fits.values()) for key in linear[gap]},
            },
        }
    output.parent.mkdir(exist_ok=True, parents=True)
    run.write_json(output, {
        "test_gap_sha256": protocol["source"]["splits"]["test"]["gap_sha256"],
        "quantity": "Absolute error in training-set SD units, pooled over scored test measurements at each gap length.",
        "by_gap_hours": by_gap,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=data.ROOT / "storage/p12_interpolation/full",
                     help="Completed publication run containing protocol.json and fits/ checkpoints.")
    cli.add_argument("--data", type=Path, default=data.DEFAULT_DATA, help="Prepared PyOmniTS P12 dataset directory.")
    cli.add_argument("--output", type=Path, default=Path(__file__).parent / "results/linear_diagnostics.json",
                     help="Destination for the aggregate-only JSON diagnostics.")
    args = cli.parse_args()
    generate(args.run, args.data, args.output)
