"""Refit the current two-sided model separately on two independently drawn spectra."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE / "validation_patience"))
from engine import fit_model
from fit import Model, check_controls, config, estimate, extract

PLAN = json.loads((HERE / "protocol.json").read_text())
PARENT = json.loads((BASE / "protocol.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [HERE / "experiment.py", HERE / "protocol.json",
             BASE / "run.py", BASE / "protocol.json", BASE / "two_sided/fit.py",
             BASE / "two_sided/protocol.json", BASE / "validation_patience/engine.py",
             ROOT / "models/DTAMI_C.py", ROOT / "loss_fns/MSE.py"]
    hashes = {str(f.relative_to(ROOT)): digest(f) for f in files}
    if (hashes["models/DTAMI_C.py"] != PLAN["frozen_model_sha256"]
            or digest(BASE / "protocol.json") != PLAN["frozen_parent_sha256"]):
        raise ValueError("Reference protocol or current model changed")
    return hashes


def triplets():
    draw = PLAN["spectrum_draw"]
    rng = np.random.default_rng(draw["seed"])
    spectra = {}
    for corpus in PLAN["split_seeds"]:
        while True:
            candidate = np.sort(rng.uniform(draw["low"], draw["high"], 3))
            if np.min(np.diff(candidate)) >= draw["minimum_separation"]:
                spectra[corpus] = candidate
                break
    return spectra


def split(frequencies, seeds, name):
    """Pure reproduction of the parent's generator with explicit corpus parameters."""
    rng = np.random.default_rng(seeds[name])
    n = PARENT["split_sizes"][name]
    phases = rng.uniform(0, 2 * np.pi, (n, 1, 3))
    amplitudes = rng.uniform(*PARENT["amplitude_range"], (n, 1, 3))
    pieces = []
    for (lo, hi), count in zip(PARENT["time_windows"], PARENT["point_counts"], strict=True):
        t = lo + (hi - lo) * (np.arange(count) + rng.random((n, count))) / count
        pieces.append(t[:, :, None])
    t = np.concatenate(pieces, axis=1)
    rates = np.asarray(PARENT["decay_rates"])
    truth = amplitudes * np.exp(-rates * t) * np.cos(2 * np.pi * frequencies * t + phases)
    mixing = np.array(PARENT["mix_numerator"]) / PARENT["mix_denominator"]
    clean = truth @ mixing.T
    noisy = clean + rng.normal(0.0, PARENT["channel_noise_sd"], clean.shape)
    start, size, _ = PARENT["point_counts"]
    gap = slice(start, start + size)
    arrays = {"t_all": t, "noisy_all": noisy, "y_mark": t[:, gap],
              "y": noisy[:, gap], "clean": clean[:, gap]}
    return {k: torch.from_numpy(v.astype(np.float32)) for k, v in arrays.items()}


def matched(model, truth):
    f = model.theta.detach().cpu().double().abs().numpy() / (2 * math.pi)
    order = np.argsort(f, kind="stable")
    f = f[order]
    decay = -model.log_radius.detach().cpu().double().numpy()[order]
    delta = f - truth
    return {"frequency": f.tolist(), "frequency_signed_error": delta.tolist(),
            "frequency_absolute_error": np.abs(delta).tolist(),
            "frequency_mae": float(abs(delta).mean()),
            "all_within_tolerance": bool(np.all(abs(delta) <= PLAN["frequency_tolerance"])),
            "decay": decay.tolist(),
            "decay_absolute_error": np.abs(decay - PARENT["decay_rates"]).tolist()}


def run(corpus, seed):
    hashes = sources()
    truth = triplets()[corpus]
    seeds = PLAN["split_seeds"][corpus]
    train = extract(split(truth, seeds, "train"))
    val = extract(split(truth, seeds, "validation"))
    # The trainer never receives simulator frequencies, clean curves or split metadata.
    model, trace = fit_model(seed, train, val, config(),
                             batch_size=PARENT["batch_size"], learning_rate=PARENT["adam_lr"])
    if trace["selected_epoch"] != int(np.argmin(trace["validation_trace"])) + 1:
        raise ValueError("Retained checkpoint disagrees with global validation minimum")
    out = HERE / "results" / corpus
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"seed_{seed}.pt"
    torch.save(model.state_dict(), checkpoint)
    test = split(truth, seeds, "test")
    inputs = extract(test)
    torch.manual_seed(seed)
    replica = Model(config()).cpu().eval()
    initial = matched(replica, truth)
    initialization = hashlib.sha256()
    for k, tensor in replica.state_dict().items():
        initialization.update(k.encode())
        initialization.update(tensor.detach().contiguous().numpy().tobytes())
    replica.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    with torch.no_grad():
        pred, linear, *_ = estimate(replica, inputs)
        if not torch.equal(pred, estimate(model, inputs)[0]):
            raise ValueError("Reloaded checkpoint changes the prediction")
        sensitivity = check_controls(replica, inputs, pred)
    result = {"corpus": corpus, "seed": seed, "truth": truth.tolist(),
              "true_decay": PARENT["decay_rates"], "split_seeds": seeds,
              "initial_state_sha256": initialization.hexdigest(),
              "initial": initial, "trained": matched(replica, truth),
              "clean_gap_mse": float((pred.double() - test["clean"].double()).square().mean()),
              "linear_gap_mse": float((linear.double() - test["clean"].double()).square().mean()),
              "sensitivity_to_context_permutation": sensitivity, "validation": trace,
              "checkpoint_sha256": digest(checkpoint), "hashes": hashes,
              "torch": torch.__version__, "numpy": np.__version__, "device": "cpu"}
    target = checkpoint.with_suffix(".json")
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    print(corpus, seed, trace["selected_epoch"], trace["stopped_epoch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=PLAN["split_seeds"])
    parser.add_argument("seed", type=int, choices=PLAN["training_seeds"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.corpus, args.seed)
