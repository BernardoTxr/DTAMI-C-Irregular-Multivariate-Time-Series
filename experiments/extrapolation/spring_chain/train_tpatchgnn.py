"""Fit and evaluate the native PyOmniTS t-PatchGNN on irregular mass positions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
# Isolate the native adapter's run-time logger from the public artifact tree.
os.environ.setdefault("PYOMNITS_LOG_DIR", str(Path(tempfile.gettempdir()) / "spring-chain-pyomnits"))
from models.tPatchGNN import Model
from data import load_split

SEEDS = list(range(2024, 2029))
CONFIG = dict(enc_in=4, d_model=24, seq_len=64, pred_len=32, pred_len_max_irr=None,
              patch_len=8, node_dim=10, n_layers=1, n_heads=2, tpatchgnn_te_dim=16,
              dropout=0.0, task_name="long_term_forecast", features="M")
BATCH_SIZE = 32


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    return {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__), HERE / "data.py", ROOT / "models/tPatchGNN.py")}


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def input_at(batch, index, device):
    return {k: batch[k][index].to(device) for k in ("x", "x_mask", "x_mark", "y_mark")}


def predict(model, inputs, time_scale, dummy_value=0.0):
    x, mask = inputs["x"], inputs["x_mask"]
    marks = inputs["x_mark"] / time_scale
    query = inputs["y_mark"] / time_scale
    # The native adapter uses y only for output shape and returned metric labels.
    dummy = x.new_full((len(x), query.shape[1], x.shape[-1]), dummy_value)
    return model(x=x, x_mask=mask.to(x.dtype), x_mark=marks, y_mark=query, y=dummy)["pred"]


@torch.no_grad()
def all_predictions(model, data, device, time_scale):
    model.eval()
    preds = []
    for start in range(0, len(data["x"]), BATCH_SIZE):
        sub = slice(start, start + BATCH_SIZE)
        preds.append(predict(model, input_at(data, sub, device), time_scale).cpu())
    return torch.cat(preds)


def train(seed, directory, device):
    torch.manual_seed(seed)
    train = load_split("train")
    validation = load_split("validation")
    time_scale = train["x_mark"].diff(dim=1).mean().item()
    model = Model(SimpleNamespace(**CONFIG)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    shuffler = torch.Generator().manual_seed(seed + 50000)
    best = reference = float("inf")
    checks = plateau = epoch = 0
    trace = []
    selected = None
    while True:
        epoch += 1
        model.train()
        order = torch.randperm(len(train["x"]), generator=shuffler)
        for indices in order.split(BATCH_SIZE):
            inputs = input_at(train, indices, device)
            optimizer.zero_grad(set_to_none=True)
            out = predict(model, inputs, time_scale)
            loss = (out - train["y"][indices].to(device)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError((seed, epoch, loss.item()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        pred = all_predictions(model, validation, device, time_scale)
        mse = (pred.double() - validation["y"].double()).square().mean().item()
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
            if plateau:
                break
            for group in optimizer.param_groups:
                group["lr"] *= .5
            plateau, checks = epoch, 0
    path = directory / f"seed_{seed}.pt"
    temp = path.with_suffix(".pt.tmp")
    torch.save(saved, temp)
    temp.replace(path)
    write_json(directory / f"seed_{seed}_fit.json", dict(
        method="t-PatchGNN", seed=seed, config=CONFIG, time_scale=time_scale, initial_lr=.003,
        batch_size=BATCH_SIZE, gradient_clip_norm=1., validation_mse=trace,
        selected_epoch=selected, stopped_epoch=epoch, lr_reduction_epoch=plateau,
        parameters=sum(v.numel() for v in model.parameters()), device=str(device),
        torch_version=str(torch.__version__), sources=sources(), checkpoint_sha256=digest(path)))
    print(f"seed={seed} best={best:.7f} selected={selected}/{epoch}", flush=True)


def evaluate(directory, device):
    records = []
    for seed in SEEDS:
        fit = json.loads((directory / f"seed_{seed}_fit.json").read_text())
        path = directory / f"seed_{seed}.pt"
        if digest(path) != fit["checkpoint_sha256"] or fit["sources"] != sources():
            raise ValueError(f"Unverified fit for {seed}")
        if fit["selected_epoch"] != 1 + np.argmin(fit["validation_mse"]):
            raise ValueError("Invalid selected epoch")
        records.append(fit)
    validation = load_split("validation")
    test = load_split("test")
    for fit in records:
        seed, time_scale = fit["seed"], fit["time_scale"]
        model = Model(SimpleNamespace(**fit["config"])).to(device)
        model.load_state_dict(torch.load(directory / f"seed_{seed}.pt", map_location=device, weights_only=True))
        val_pred = all_predictions(model, validation, device, time_scale)
        val_mse = (val_pred.double() - validation["y"].double()).square().mean().item()
        if not np.isclose(val_mse, min(fit["validation_mse"]), rtol=2e-5, atol=1e-8):
            raise ValueError("Selected validation score failed to replay")
        prediction = all_predictions(model, test, device, time_scale)
        inputs = input_at(test, slice(0, 3), device)
        with torch.no_grad():
            first = predict(model, inputs, time_scale)
            torch.testing.assert_close(first, predict(model, inputs, time_scale, dummy_value=78), atol=0, rtol=0)
            sparse_inputs = {**inputs, "y_mark":inputs["y_mark"][:,::7]}
            torch.testing.assert_close(first[:,::7], predict(model, sparse_inputs, time_scale), atol=2e-5, rtol=2e-5)
        profile = (prediction.double() - test["y"].double()).square().mean((0,2)).numpy()
        archive = directory / f"seed_{seed}_predictions.npz"
        np.savez_compressed(archive, prediction=prediction.numpy())
        row = dict(method="t-PatchGNN", seed=seed, lead_times=test["y_mark"][0,:,0].tolist(),
                   lead_mse=profile.tolist(), band_mse=[float(v.mean()) for v in (profile[:32],profile[32:64],profile[64:])],
                   selected_epoch=fit["selected_epoch"], validation_mse=val_mse,
                   checkpoint_sha256=fit["checkpoint_sha256"], predictions_sha256=digest(archive),
                   target_value_invariant=True, query_subset_invariant=True, test_trajectories=len(prediction))
        write_json(directory/f"seed_{seed}.json",row)
        print(seed, row["band_mse"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train","evaluate"])
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output",type=Path,default=HERE/"results/tpatchgnn")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if args.action=="train":
        if args.seed is None: parser.error("train requires --seed")
        train(args.seed,args.output,torch.device(args.device))
    else:
        evaluate(args.output,torch.device(args.device))
