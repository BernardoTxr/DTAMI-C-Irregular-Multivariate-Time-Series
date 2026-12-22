"""Reproduce the three heart-rate intervals in the P12 interpolation figure."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import data, methods, run

HR = data.FEATURE_NAMES.index("HR")
FLANK = 2
PLOT_METHODS = ("linear", "mtan", "grafiti", "dtami_c")


def select_windows(dataset):
    """First test stay with measured HR throughout all three gaps and both flanks."""
    candidates = {}
    for index, (stay, start, hours) in enumerate(dataset.examples):
        stop = start + hours
        if start < FLANK or stop + FLANK > data.HOURS:
            continue
        if dataset.observed[stay, start - FLANK : stop + FLANK, HR].all():
            candidates.setdefault(stay, {})[int(hours)] = index
    for stay in sorted(candidates):
        if candidates[stay].keys() == set(data.GAP_HOURS):
            return candidates[stay]
    raise ValueError("No test stay has complete heart-rate coverage across all three examples.")


@torch.inference_mode()
def replay(name, folder, protocol, cohort, selected):
    """Replay the published test order, including mTAN's latent draws and batch padding."""
    seed = protocol["fit_seeds"][0]
    fit_dir = folder / "fits" / name / ("reference" if name == "linear" else str(seed))
    fit = run.read_json(fit_dir / "fit.json")
    device = torch.device(protocol["hardware"]["device"])
    model = methods.build_model(name, cohort.n_features).to(device)
    model.eval()
    if name != "linear":
        checkpoint = fit_dir / "best.pt"
        if run.digest(checkpoint) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs from the evaluated {name} fit.")
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    test = cohort.splits["test"]
    batches = run.loader(test, protocol["settings"]["batch_size"])
    run.seed_all(0 if name == "linear" else seed)
    by_gap = {}
    first = 0
    squared_error = 0.0
    n_scored = 0
    for cpu in batches:
        batch = run.to_device(cpu, device)
        prediction = methods.predict(model, batch).cpu()
        for hours, index in selected.items():
            local = index - first
            if 0 <= local < len(prediction):
                start = int(cpu["gap_start"][local])
                if not cpu["score_mask"][local, start : start + hours, HR].all():
                    raise ValueError("A plotted hour is outside the evaluation mask.")
                by_gap[hours] = prediction[local, start : start + hours, HR].double().numpy()
        mask = cpu["score_mask"]
        errors = prediction[mask].double() - cpu["target"][mask].double()
        squared_error += errors.square().sum().item()
        n_scored += errors.numel()
        first += len(prediction)

    # Replaying the full split checks that stochastic inference matches the saved fit.
    expected_targets = sum(row["observed_targets"] for row in fit["by_gap"].values())
    if first != fit["windows"] or n_scored != expected_targets or by_gap.keys() != selected.keys():
        raise ValueError(f"Incomplete replay of the {name} test split.")
    if not np.isclose(squared_error / n_scored, fit["pooled_mse"], rtol=1e-5, atol=1e-8):
        raise ValueError(f"Replayed errors differ from the published {name} fit.")
    return by_gap


def generate(folder, source, output):
    protocol = run.read_json(folder / "protocol.json")
    if protocol["protocol"] != "publication":
        raise ValueError("Use checkpoints from the full P12 publication protocol.")
    torch.set_num_threads(protocol["hardware"]["cpu_threads"])
    cohort = data.load_cohort(source, mask_seed=protocol["settings"]["mask_seed"])
    if cohort.provenance != protocol["source"]:
        raise ValueError("P12 data or masks differ from the training run.")
    test = cohort.splits["test"]
    selected = select_windows(test)
    forecasts = {name: replay(name, folder, protocol, cohort, selected) for name in PLOT_METHODS}
    scale = cohort.provenance["scaling"]["HR"]
    seed = protocol["fit_seeds"][0]
    output.mkdir(parents=True, exist_ok=True)
    for hours in data.GAP_HOURS:
        index = selected[hours]
        sample = test[index]
        start, stop = sample["gap_start"], sample["gap_end"]
        offsets = np.arange(-FLANK, hours + FLANK)
        values = np.full((len(offsets), 2 + len(PLOT_METHODS)), np.nan)
        inside = (offsets >= 0) & (offsets < hours)
        values[~inside, 0] = sample["x"][start + offsets[~inside], HR].numpy()
        values[inside, 1] = sample["target"][start:stop, HR].numpy()
        for column, name in enumerate(PLOT_METHODS, start=2):
            values[inside, column] = forecasts[name][hours]
        values = values * scale["scale"] + scale["mean"]
        dest = output / f"trajectory_{hours}h.dat"
        header = (
            "# PhysioNet Challenge 2012 v1.0.0 (Silva, Moody, Mark and Celi), ODC-By 1.0.\n"
            "# https://physionet.org/content/challenge-2012/1.0.0/\n"
            f"# Test window index {index}, gap starts at ICU hour {start}; predictions from fit seed {seed}.\n"
            "# time = hours relative to gap start; all other columns = heart rate (beats/min).\n"
            "time context truth linear mtan grafiti dtami"
        )
        np.savetxt(dest, np.column_stack((offsets, values)), fmt=["%d"] + ["%.6f"] * values.shape[1],
                   header=header, comments="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=data.ROOT / "storage/p12_interpolation/full")
    cli.add_argument("--data", type=Path, default=data.DEFAULT_DATA)
    cli.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = cli.parse_args()
    generate(args.run, args.data, args.output)
