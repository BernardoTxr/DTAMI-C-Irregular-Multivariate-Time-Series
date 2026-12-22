"""Fresh guarded recurrent and continuous-time benchmark fits for the spring chain."""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from data import load_split
from experiments.extrapolation import run as legacy
from models.DTAMI_C import Model as GuardedDTAMI

PROTOCOL = HERE / "recurrent_protocol.json"
PLAN = json.loads(PROTOCOL.read_text())
OUT = HERE / "results/recurrent"
METHODS = PLAN["methods"]
SEEDS = PLAN["seeds"]
INPUTS = ("x", "x_mask", "x_mark", "y_mark")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def sources():
    files = [Path(__file__), PROTOCOL, HERE / "data.py", Path(legacy.__file__),
             legacy.PROTOCOL, ROOT / "models/DTAMI_C.py"]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def cohort_digest(batch):
    h = hashlib.sha256()
    for key in (*INPUTS, "y"):
        h.update(key.encode())
        h.update(batch[key].contiguous().numpy().tobytes())
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class TimeAwareGRU(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.cell = nn.GRU(2 * channels + 1, width, batch_first=True)
        self.decoder = nn.Linear(width, channels)

    def forward(self, x, mask, times, queries):
        timestamps = torch.cat((times, queries), dim=1)
        gaps = torch.diff(timestamps, dim=1, prepend=times[:, :1])
        features = torch.cat((x, mask), dim=-1)
        empty = x.new_zeros(x.size(0), queries.size(1), features.size(-1))
        full = torch.cat((features, empty), dim=1)
        states, _ = self.cell(torch.cat((full, gaps.unsqueeze(-1)), dim=-1))
        return self.decoder(states[:, times.size(1):])


class ODERNN(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.cell = nn.GRUCell(2 * channels, width)
        self.decoder = nn.Linear(width, channels)
        self.field = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, width))

    # Use the same one-step classical RK4 implementation as the earlier oscillator experiment.
    advance = legacy.RecurrentBaseline.advance

    def forward(self, x, mask, times, queries):
        feats = torch.cat((x, mask), dim=-1)
        hidden = x.new_zeros(x.size(0), self.cell.hidden_size)
        hidden = self.cell(feats[:, 0], hidden)
        for i in range(1, times.size(1)):
            gap = (times[:, i] - times[:, i-1]).unsqueeze(-1)
            hidden = self.cell(feats[:, i], self.advance(hidden, gap))
        previous = times[:, -1:]
        outputs = []
        for current in queries.split(1, dim=1):
            hidden = self.advance(hidden, current - previous)
            outputs.append(hidden)
            previous = current
        return self.decoder(torch.stack(outputs, dim=1))


def make_model(key):
    width = PLAN["width"]
    if key == "dtami":
        return GuardedDTAMI(SimpleNamespace(task_name="short_term_forecast", enc_in=4, d_model=width,
                           pred_len=32, pred_len_max_irr=None, dtami_c_beta=PLAN["dtami_beta"]))
    return (TimeAwareGRU if key == "gru" else ODERNN)(4, width)


def forward(model, key, x, mask, timestamps, queries, training):
    if key == "dtami":
        dummy = x.new_zeros(x.shape[0], queries.shape[1], x.shape[-1])
        result = model(x=x, x_mask=mask, x_mark=timestamps, y_mark=queries, y=dummy,
                       y_mask=torch.zeros_like(dummy), exp_stage="train" if training else "test")
        return result["pred"], result.get("regularization", 0)
    return model(x, mask, timestamps[..., 0], queries[..., 0]), 0


def fit(key, seed):
    data = load_split("train")
    val = load_split("validation")
    assert data["y"].shape == (384, 32, 4) and val["y"].shape == (96, 32, 4)
    for batch in (data, val):
        if float(batch["y_mark"].max()) > PLAN["train_val_horizon"]:
            raise ValueError("A long-horizon target was supplied to training/selection")
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"seed_{seed}_fit.json"
    provenance = sources()
    if output.exists():
        info = json.loads(output.read_text())
        if info["sources"] != provenance or digest(folder / f"seed_{seed}.pt") != info["checkpoint_sha256"]:
            raise RuntimeError(f"Existing fit differs: {output}")
        print(f"Verified completed {key} {seed}", flush=True)
        return
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 50000)
    model = make_model(key)
    optimizer = torch.optim.Adam(model.parameters(), lr=PLAN["learning_rate"])
    history = []
    best = anchor = math.inf
    best_state = None
    reduced = None
    wait = 0
    start = time.monotonic()
    epoch = 0
    while True:
        epoch += 1
        model.train()
        for ids in torch.randperm(data["x"].shape[0], generator=generator).split(PLAN["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            prediction, reg = forward(model, key, *(data[k][ids] for k in INPUTS), training=True)
            loss = (prediction - data["y"][ids]).square().mean() + reg
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), PLAN["clip_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            if key == "dtami":
                model.post_step()
        model.eval()
        with torch.no_grad():
            pred, _ = forward(model, key, *(val[k] for k in INPUTS), training=False)
            value = (pred - val["y"]).square().mean().item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite {key} validation at {epoch}")
        history.append(value)
        if value < best:
            best, best_epoch, best_state = value, epoch, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 25 == 0:
            print(key, seed, epoch, f"validation={value:.6g}", f"elapsed={time.monotonic()-start:.1f}s", flush=True)
        if value <= (1 - PLAN["meaningful_relative_improvement"]) * anchor:
            anchor, wait = value, 0
        else:
            wait += 1
        if wait == PLAN["patience_checks"]:
            if reduced is not None:
                break
            for group in optimizer.param_groups:
                group["lr"] *= PLAN["lr_multiplier"]
            reduced, wait = epoch, 0
    path = folder / f"seed_{seed}.pt"
    temp = path.with_suffix(".pt.tmp")
    torch.save(best_state, temp)
    temp.replace(path)
    write_json(output, dict(model=METHODS[key], seed=seed, n_parameters=sum(p.numel() for p in model.parameters()),
               validation_mse=best, best_epoch=best_epoch, reduced_epoch=reduced, stopped_epoch=epoch,
               validation_history=history, train_seconds=time.monotonic()-start, sources=provenance,
               train_sha256=cohort_digest(data), validation_sha256=cohort_digest(val), checkpoint_sha256=digest(path),
               runtime=dict(torch=str(torch.__version__), python=platform.python_version(), device="cpu", dtype="float32")))
    print(key, seed, "selected", best_epoch, "stopped", epoch, "validation", best, flush=True)


def composition(model, batch):
    x, mask, t = (batch[k] for k in ("x", "x_mask", "x_mark"))
    hlast = model._causal_states(x, mask, t[..., 0])[:, -1]
    result = []
    for lead in (1, 2, 4):
        elapsed = lead - t[:, -1, 0]
        direct = model.time_translation(hlast, elapsed)
        endpoint = batch["y"][:, 32 * lead - 1]
        for parts in (2, 4, 8):
            split = hlast
            for _ in range(parts):
                split = model.time_translation(split, elapsed / parts)
            decoded = model.output_projection(split)-model.output_projection(direct)
            result.append(dict(lead=lead, subdivisions=parts, relative_state_norm=float((split-direct).norm()/direct.norm()),
                          relative_decoded_rms=float(decoded.norm()/endpoint.norm())))
    return result


def verified_fit(key, seed):
    path = OUT / key / f"seed_{seed}.pt"
    fit = json.loads((path.parent / f"seed_{seed}_fit.json").read_text())
    if fit["sources"] != sources() or fit["checkpoint_sha256"] != digest(path):
        raise ValueError(f"{path}: source or checkpoint digest mismatch")
    if np.argmin(fit["validation_history"])+1 != fit["best_epoch"]:
        raise ValueError(f"{path}: incorrect validation selection")
    return path, fit


def evaluate():
    fitted = {(key, seed): verified_fit(key, seed) for key in METHODS for seed in SEEDS}
    test, val = load_split("test"), load_split("validation")
    assert test["y"].shape == (256, 128, 4)
    fingerprint = cohort_digest(test)
    profiles = {key: [] for key in METHODS}
    for (key, seed), (path, info) in fitted.items():
        model = make_model(key)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        with torch.no_grad():
            vp, _ = forward(model, key, *(val[k] for k in INPUTS), training=False)
            replay = float((vp-val["y"]).square().mean())
            if not np.isclose(replay, info["validation_mse"], rtol=1e-6, atol=1e-9):
                raise ValueError("Failed validation replay")
            pred, _ = forward(model, key, *(test[k] for k in INPUTS), training=False)
            small = [test[k][:8] for k in INPUTS]; small[-1] = small[-1][:, :32]
            prefix, _ = forward(model, key, *small, training=False)
            torch.testing.assert_close(pred[:8, :32], prefix, rtol=2e-5, atol=2e-5)
            if not torch.isfinite(pred).all():
                raise FloatingPointError(f"{key} {seed} produced nonfinite forecasts")
            profile = (pred.double()-test["y"].double()).square().mean(dim=(0, 2)).numpy()
            lead = test["y_mark"][0, :, 0].numpy()
            bands = [float(profile[(lead>lo)&(lead<=hi)].mean()) for lo,hi in PLAN["score_bands"]]
            diag = {}
            if key == "dtami":
                diag = dict(composition=composition(model, test), operator_metrics=model.artifact_metrics(),
                            forward_radial_rates=model.log_radius.detach().double().tolist(),
                            frequencies_cycles_per_time=(model.theta.detach().double().abs()/(2*math.pi)).tolist())
        archive = path.parent / f"seed_{seed}_predictions.npz"
        np.savez_compressed(archive, predictions=pred.numpy(), leads=lead)
        with np.load(archive) as check: np.testing.assert_array_equal(pred.numpy(), check["predictions"])
        rec = dict(model=METHODS[key], seed=seed, profile_leads=lead.tolist(), lead_mse=profile.tolist(),
                   band_mse=bands, diagnostics=diag, checkpoint_sha256=info["checkpoint_sha256"],
                   predictions_sha256=digest(archive), test_cohort_sha256=fingerprint)
        write_json(path.parent / f"seed_{seed}_test.json", rec)
        profiles[key].append(rec)
    summary = {}
    for key, records in profiles.items():
        lead_scores = np.asarray([r["lead_mse"] for r in records])
        bands = np.asarray([r["band_mse"] for r in records])
        summary[key] = dict(name=METHODS[key], records=[dict(seed=r["seed"],band_mse=r["band_mse"]) for r in records],
                    lead_mse_mean=lead_scores.mean(0).tolist(), lead_mse_sd=lead_scores.std(0,ddof=1).tolist(),
                    band_mse_mean=bands.mean(0).tolist(), band_mse_sd=bands.std(0,ddof=1).tolist())
    write_json(OUT/"summary.json",dict(methods=summary, test_cohort_sha256=fingerprint, profile_leads=lead.tolist(),
               seeds=SEEDS, bands=PLAN["score_bands"], sources=sources()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","evaluate"))
    parser.add_argument("--model",choices=METHODS)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.action == "fit":
        if args.model is None or args.seed is None:
            parser.error("Provide --model and --seed for training")
        fit(args.model,args.seed)
    else:
        evaluate()
