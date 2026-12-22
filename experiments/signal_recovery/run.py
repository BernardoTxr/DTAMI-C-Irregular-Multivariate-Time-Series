"""Fit the current public adapter on synthetic noisy prefixes, with fixed splits."""
import argparse
import copy
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from models.DTAMI_C import Model
from loss_fns.MSE import Loss

P = json.loads((HERE / "protocol.json").read_text())
MIX = np.array(P["mix_numerator"]) / P["mix_denominator"]
assert np.allclose(MIX @ MIX.T, np.eye(3))


def split(name):
    """Draw independent trajectories and a stratified, jittered grid in each window."""
    rng = np.random.default_rng(P["split_seeds"][name])
    count = P["split_sizes"][name]
    phases = rng.uniform(0, 2 * np.pi, (count, 1, 3))
    amplitudes = rng.uniform(*P["amplitude_range"], (count, 1, 3))
    windows = []
    for (lo, hi), points in zip(P["time_windows"], P["point_counts"], strict=True):
        times = lo + (hi - lo) * (np.arange(points) + rng.random((count, points))) / points
        windows.append(times[:, :, None])
    t = np.concatenate(windows, axis=1)
    frequencies, rates = np.array(P["frequencies"]), np.array(P["decay_rates"])
    truth = amplitudes * np.exp(-rates * t) * np.cos(2 * np.pi * frequencies * t + phases)
    clean = truth @ MIX.T
    noisy = clean + rng.normal(0.0, P["channel_noise_sd"], clean.shape)
    end, length, _ = P["point_counts"]
    target = slice(end, end + length)
    return {
        key: torch.from_numpy(value.astype(np.float32))
        for key, value in {
            "x": noisy[:, :end], "x_mark": t[:, :end], "y_mark": t[:, target],
            "y": noisy[:, target], "clean": clean[:, target], "components": truth[:, target],
            "t_all": t, "clean_all": clean, "noisy_all": noisy, "source_all": truth
        }.items()
    }


def spectrum(model):
    # Positive frequencies represent conjugate pairs uniquely up to sign.
    frequencies = (model.theta.detach().abs() / (2 * math.pi)).numpy()
    order = np.argsort(frequencies, kind="stable")
    f = frequencies[order]
    decay = -model.log_radius.detach().numpy()[order]
    return {
        "frequency": f.tolist(), "decay": decay.tolist(),
        "predicted_indices_in_truth_order": order.tolist(),
        "frequency_mae": float(abs(f - P["frequencies"]).mean()),
        "decay_mae": float(abs(decay - P["decay_rates"]).mean())
    }


def model_input(data):
    return {key: data[key] for key in ("x", "x_mark", "y", "y_mark")}


def score(pred, test):
    pred = pred.double()
    estimates = pred @ torch.from_numpy(MIX)
    errors = estimates - test["components"].double()
    return {
        "clean_channel_mse": float((pred - test["clean"]).square().mean()),
        "component_mse": errors.square().mean(dim=(0, 1)).tolist(),
        "component_correlation": [
            float(torch.corrcoef(torch.stack((estimates[:, :, i].flatten(),
                                              test["components"][:, :, i].flatten())))[0, 1])
            for i in range(3)
        ],
    }


def source_hashes():
    paths = [ROOT / "models/DTAMI_C.py", ROOT / "loss_fns/MSE.py", HERE / "protocol.json", HERE / "run.py"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def train(seed, output):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train_data, val = split("train"), split("validation")
    config = SimpleNamespace(enc_in=3, d_model=P["width"], dtami_c_beta=P["beta"],
                             task_name="short_term_forecast", pred_len=P["point_counts"][1],
                             pred_len_max_irr=None)
    model = Model(config).cpu()
    initial = spectrum(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=P["adam_lr"])
    criterion = Loss(config)
    generator = torch.Generator().manual_seed(seed + 50000)
    best, best_epoch, state = math.inf, 0, None
    trace = []
    for epoch in range(1, P["max_epochs"] + 1):
        model.train()
        order = torch.randperm(train_data["x"].shape[0], generator=generator)
        for indices in order.split(P["batch_size"]):
            batch = {key: value[indices] for key, value in model_input(train_data).items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = criterion(**out)["loss"]
            if not torch.isfinite(loss):
                raise ArithmeticError(f"nonfinite train loss for seed {seed}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            model.post_step()
        model.eval()
        with torch.no_grad():
            validation = float(criterion(**model(**model_input(val), exp_stage="val"))["loss"])
        trace.append(validation)
        if validation < best:
            best, best_epoch, state = validation, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= P["patience"]:
            break
    if state is None:
        raise ArithmeticError("no finite validation checkpoint")
    model.load_state_dict(state, strict=True)
    model.eval()
    test = split("test")
    with torch.no_grad():
        batch = model_input(test)
        pred = model(**{**batch, "y": torch.zeros_like(batch["y"])}, exp_stage="test")["pred"]
        check = model(**batch, y_mask=torch.zeros_like(batch["y"]), exp_stage="test")["pred"]
        if not torch.equal(pred, check):
            raise AssertionError("query values or target mask affected predictions")
        scores = score(pred, test)
        base = score(test["x"][:, -1:, :].expand_as(pred), test)
    result = {
        "seed": seed, "selected_epoch": best_epoch, "stopped_epoch": epoch,
        "validation_mse": best, "validation_trace": trace, "initial": initial,
        "trained": spectrum(model), "test": scores, "last_observation": base,
        "zero_prediction_mse": float(test["clean"].square().mean()),
        "diagnostics": model.artifact_metrics(), "target_invariance_verified": True,
        "hashes": source_hashes(), "python": platform.python_version(),
        "numpy": np.__version__, "torch": torch.__version__, "device": "cpu",
    }
    output.mkdir(parents=True, exist_ok=True)
    stem = f"seed_{seed}"
    torch.save(state, output / f"{stem}.pt")
    np.savez_compressed(output / f"{stem}_predictions.npz", pred=pred.numpy())
    if seed == P["training_seeds"][0]:
        np.savez_compressed(output / "first_test_trajectory.npz", pred=pred[0].numpy(),
                            **{k: v[0].numpy() for k, v in test.items()})
    pending = output / f"{stem}.json.tmp"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(output / f"{stem}.json")
    print(f"finished {seed}; selected epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, choices=P["training_seeds"], type=int)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    train(args.seed, args.output)
