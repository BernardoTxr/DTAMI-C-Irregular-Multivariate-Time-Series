"""Export the first three eligible short-gap test stays in native units."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from .. import run as common
from . import data, methods, run

N_CASES = 3
SIGNALS = ("HR", "Temp")
REPLAY_ATOL = 1e-5  # Float32 CUDA replay differences in native-unit per-stay metrics.
DEFAULT_DEST = run.DEFAULT_OUTPUT.parent / "trajectories"


@torch.inference_mode()
def replay(folder, manifest, cohort, name, seed, scales):
    key = "reference" if name == "linear" else str(seed)
    fit_dir = folder / "fits" / name / key
    fit = common.read_json(fit_dir / "fit.json")
    if (fit["protocol_sha256"] != run.fingerprint(manifest) or fit["name"] != name
            or fit["seed"] != (None if name == "linear" else seed)):
        raise ValueError(f"Unexpected fit at {fit_dir}")
    common.seed_all(seed)
    device = torch.device(manifest["hardware"]["device"])
    model = methods.build_model(name, cohort.n_features).to(device).eval()
    if name != "linear":
        checkpoint = fit_dir / "best.pt"
        if common.digest(checkpoint) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed for {name} {key}")
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))

    test = cohort.splits["test"]
    batches = common.loader(test, manifest["settings"]["batch_size"])
    methods.predict(model, common.to_device(next(iter(batches)), device))
    common.sync(device)
    common.seed_all(seed)
    scores, keys, examples = [], [], []
    for cpu in batches:
        pred = methods.predict(model, common.to_device(cpu, device)).cpu()
        scores.append(run.losses(cpu, pred, scales)[0])
        keys.append(np.column_stack((cpu["stay_id"].numpy(), cpu["gap_start"].numpy())))
        for i in range(min(len(pred), N_CASES - len(examples))):
            start = cpu["gap_start"][i].item()
            examples.append(pred[i, start:start + data.GAP, run.COLS].double().numpy())
    support = hashlib.sha256(np.concatenate(keys).astype("<i8").tobytes()).hexdigest()
    if fit["coverage"]["support_sha256"] != support or len(np.concatenate(keys)) != len(test):
        raise ValueError(f"Test support or order changed for {name} {key}")
    errors = fit_dir / "per_stay_errors.npz"
    if common.digest(errors) != fit["errors_sha256"]:
        raise ValueError(f"Saved losses changed for {name} {key}")
    scores = np.concatenate(scores)
    with np.load(errors, allow_pickle=False) as archive:
        original = np.column_stack([archive[metric] for metric in run.METRICS])
    np.testing.assert_allclose(scores, original, rtol=1e-5, atol=REPLAY_ATOL,
                               err_msg=f"Replayed errors differ for {name} {key}")
    np.testing.assert_allclose(scores.mean(axis=0), [fit["metrics"][m] for m in run.METRICS],
                               rtol=1e-5, atol=REPLAY_ATOL)
    return np.stack(examples), dict(method=name, seed=fit["seed"], support_sha256=support,
                                    max_abs_per_stay_error_difference=float(np.abs(scores-original).max()))


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def generate(folder, source, output):
    manifest = common.read_json(folder / "protocol.json")
    if manifest["protocol"] != "publication":
        raise ValueError("Use the full short-gap experiment.")
    for path, digest in manifest["code_sha256"].items():
        if common.digest(run.archive_data.ROOT / path) != digest:
            raise ValueError(f"Evaluation source changed: {path}")
    torch.set_num_threads(manifest["hardware"]["cpu_threads"])
    cohort = data.load_cohort(source, mask_seed=manifest["settings"]["mask_seed"])
    if cohort.provenance != manifest["source"]:
        raise ValueError("Rebuilt data or evaluation masks differ from the run.")
    test = cohort.splits["test"]
    if len(test) < N_CASES or not np.all(np.diff(test.examples[:, 0]) > 0):
        raise ValueError("Expected distinct stays in native test order.")
    scaling = cohort.provenance["scaling"]
    means = np.array([scaling[s]["mean"] for s in SIGNALS])
    scales = np.array([scaling[s]["scale"] for s in SIGNALS])
    pred, seed_rows, checks = {}, [], []
    for name in manifest["methods"]:
        fits = []
        for seed in ([0] if name == "linear" else manifest["fit_seeds"]):
            values, audit = replay(folder, manifest, cohort, name, seed, scales)
            values = values * scales + means
            fits.append(values)
            checks.append(audit)
            for i, example in enumerate(values):
                for offset, hour_values in enumerate(example):
                    for signal, value in zip(SIGNALS, hour_values, strict=True):
                        seed_rows.append(dict(case=i + 1, signal=signal, offset=offset,
                                              method=name, seed=audit["seed"], prediction=value))
            print(f"Verified {name} {audit['seed']} over {len(test)} test stays.", flush=True)
        pred[name] = np.mean(fits, axis=0)

    rows = []
    for case in range(N_CASES):
        sample = test[case]
        start, stop = sample["gap_start"], sample["gap_end"]
        for j, (signal, col) in enumerate(zip(SIGNALS, run.COLS, strict=True)):
            for hour in range(start-data.SIDE, stop+data.SIDE):
                hidden = start <= hour < stop
                measured = sample["score_mask" if hidden else "visible_mask"][hour, col]
                value = sample["target" if hidden else "x"][hour, col].item()
                row = dict(case=case+1, signal=signal, hour=hour, offset=hour-start,
                           role="hidden" if hidden else "context",
                           observed=value * scales[j] + means[j] if measured else None)
                if hidden:
                    for name in manifest["methods"]:
                        row[name] = pred[name][case, hour-start, j]
                rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "examples.csv", ["case", "signal", "hour", "offset", "role",
              "observed", *manifest["methods"]], rows)
    write_csv(output / "predictions_by_seed.csv", ["case", "signal", "offset", "method",
              "seed", "prediction"], seed_rows)
    common.write_json(output / "replay_audit.json", {
        "selection": "First three eligible stays in native test order, shared for both signals.",
        "prediction": "Arithmetic mean of predictions across five restored fits for each learned model.",
        "units": {"HR": "beats/min", "Temp": "degrees Celsius"},
        "data": "PhysioNet Challenge 2012 v1.0.0, Silva et al., https://physionet.org/content/challenge-2012/1.0.0/",
        "protocol_sha256": run.fingerprint(manifest), "test_stays": len(test),
        "replay_rtol": 1e-5, "replay_atol": REPLAY_ATOL, "checks": checks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=run.DEFAULT_OUTPUT)
    cli.add_argument("--data", type=Path, default=data.DEFAULT_DATA)
    cli.add_argument("--output", type=Path, default=DEFAULT_DEST)
    args = cli.parse_args()
    generate(args.run, args.data, args.output)
