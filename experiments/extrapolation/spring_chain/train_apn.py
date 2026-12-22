"""Fresh native PyOmniTS APN fits on the undamped spring-chain benchmark."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYOMNITS_LOG_DIR", str(Path(tempfile.gettempdir()) / "spring-chain-pyomnits"))
from models.APN import Model
from data import load_split

PROTOCOL = json.loads((HERE / "apn_protocol.json").read_text())
BATCH = PROTOCOL["batch_size"]
SEEDS = PROTOCOL["seeds"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [Path(__file__), HERE / "data.py", HERE / "protocol.json",
             HERE / "apn_protocol.json", ROOT / "models/APN.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def input_at(data, index):
    return {k: data[k][index] for k in ("x", "x_mask", "x_mark", "y_mark")}


def on_device(split, device):
    return {k: v.to(device) for k, v in load_split(split).items()}


def model_on(device):
    return Model(SimpleNamespace(**PROTOCOL["architecture"])).to(device)


def forecast(model, inputs, placeholder=0.):
    x, mask = inputs["x"], inputs["x_mask"]
    shift, divisor = PROTOCOL["time_shift"], PROTOCOL["time_divisor"]
    query = (inputs["y_mark"] + shift) / divisor
    dummy = x.new_full((len(x), query.shape[1], x.shape[-1]), placeholder)
    return model(x=x, x_mask=mask.to(x.dtype), x_mark=(inputs["x_mark"] + shift) / divisor,
                 y_mark=query, y=dummy)["pred"]


@torch.no_grad()
def all_predictions(model, data):
    model.eval()
    slices = [slice(s, s + BATCH) for s in range(0, len(data["x"]), BATCH)]
    return torch.cat([forecast(model, input_at(data, sl)) for sl in slices])


def train(seed, directory, device):
    torch.manual_seed(seed)
    train_data, val = on_device("train", device), on_device("validation", device)
    assert train_data["y_mark"].max() == val["y_mark"].max() == 1
    model = model_on(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL["lr"])
    shuffler = torch.Generator().manual_seed(seed + 50000)
    best = reference = float("inf")
    checks = first_plateau = epoch = 0
    trace = []
    start = time.monotonic()
    while True:
        epoch += 1
        model.train()
        order = torch.randperm(len(train_data["x"]), generator=shuffler).to(device)
        for indices in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            out = forecast(model, input_at(train_data, indices))
            loss = (out - train_data["y"][indices]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), PROTOCOL["gradient_clip_norm"],
                                           error_if_nonfinite=True)
            optimizer.step()
        pred = all_predictions(model, val)
        mse = (pred.double() - val["y"].double()).square().mean().item()
        if not np.isfinite(mse):
            raise FloatingPointError((seed, epoch, mse))
        trace.append(mse)
        if mse < best:
            best, selected = mse, epoch
            saved = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        if mse <= .99 * reference:
            checks, reference = 0, mse
        else:
            checks += 1
        if epoch % 10 == 0:
            print(f"seed={seed} epoch={epoch} validation={mse:.6f}", flush=True)
        if checks == 8:
            if first_plateau:
                break
            for group in optimizer.param_groups:
                group["lr"] *= .5
            first_plateau, checks = epoch, 0
    path = directory / f"seed_{seed}.pt"
    temp = path.with_suffix(".pt.tmp")
    torch.save(saved, temp)
    temp.replace(path)
    write_json(directory / f"seed_{seed}_fit.json", dict(
        method="APN", seed=seed, config=PROTOCOL["architecture"], initial_lr=PROTOCOL["lr"],
        batch_size=BATCH, gradient_clip_norm=PROTOCOL["gradient_clip_norm"], validation_mse=trace,
        selected_epoch=selected, stopped_epoch=epoch, lr_reduction_epoch=first_plateau,
        parameters=sum(v.numel() for v in model.parameters()), device=str(device),
        torch_version=str(torch.__version__), fit_seconds=time.monotonic()-start,
        sources=sources(), checkpoint_sha256=sha(path)))
    print(f"seed={seed} best={best:.7f} selected={selected}/{epoch}", flush=True)


def evaluate(directory, device):
    records = []
    for seed in SEEDS:
        fit = json.loads((directory / f"seed_{seed}_fit.json").read_text())
        if fit["sources"] != sources() or sha(directory / f"seed_{seed}.pt") != fit["checkpoint_sha256"]:
            raise ValueError(f"Unverified fit for {seed}")
        if fit["selected_epoch"] != 1 + np.argmin(fit["validation_mse"]):
            raise ValueError(f"Invalid selected epoch for {seed}")
        records.append(fit)
    validation = on_device("validation", device)
    test = on_device("test", device)
    for fit in records:
        seed = fit["seed"]
        model = model_on(device)
        model.load_state_dict(torch.load(directory / f"seed_{seed}.pt", map_location=device, weights_only=True))
        val_pred = all_predictions(model, validation)
        val_mse = (val_pred.double() - validation["y"].double()).square().mean().item()
        if not np.isclose(val_mse, min(fit["validation_mse"]), rtol=2e-5, atol=1e-8):
            raise ValueError(f"Selected validation score failed to replay for {seed}")
        prediction = all_predictions(model, test)
        inputs = input_at(test, slice(0, 3))
        with torch.no_grad():
            first = forecast(model, inputs)
            torch.testing.assert_close(first, forecast(model, inputs, placeholder=78.), atol=0, rtol=0)
            sparse = {**inputs, "y_mark": inputs["y_mark"][:, ::7]}
            torch.testing.assert_close(first[:, ::7], forecast(model, sparse), atol=2e-5, rtol=2e-5)
            masked = {**inputs, "x": torch.where(inputs["x_mask"].bool(), inputs["x"], 78.)}
            torch.testing.assert_close(first, forecast(model, masked), atol=0, rtol=0)
        profile = (prediction.double() - test["y"].double()).square().mean((0,2)).cpu().numpy()
        archive = directory / f"seed_{seed}_predictions.npz"
        np.savez_compressed(archive, prediction=prediction.cpu().numpy())
        row = dict(method="APN", seed=seed, lead_times=test["y_mark"][0,:,0].tolist(),
                   lead_mse=profile.tolist(),
                   band_mse=[float(v.mean()) for v in (profile[:32], profile[32:64], profile[64:])],
                   selected_epoch=fit["selected_epoch"], validation_mse=val_mse,
                   checkpoint_sha256=fit["checkpoint_sha256"], predictions_sha256=sha(archive),
                   target_value_invariant=True, query_subset_invariant=True,
                   masked_input_invariant=True, test_trajectories=len(prediction))
        write_json(directory / f"seed_{seed}.json", row)
        print(seed, row["band_mse"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("--seed", type=int, choices=SEEDS, help="fit one seed; defaults to all five")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=HERE / "results/apn")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if sha(ROOT / "models/APN.py") != PROTOCOL["model_sha256"]:
        raise ValueError("The native APN source differs from the frozen protocol")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if args.action == "train":
        for run in ([args.seed] if args.seed is not None else SEEDS):
            train(run, args.output, torch.device(args.device))
    else:
        evaluate(args.output, torch.device(args.device))
