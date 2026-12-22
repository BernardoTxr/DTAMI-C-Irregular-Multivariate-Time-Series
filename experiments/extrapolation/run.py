"""Fit the frozen protocol or score its validation-selected checkpoints."""
import argparse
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from models.DTAMI_C import Model as GuardedDTAMI

PROTOCOL = HERE / "protocol.json"
P = json.loads(PROTOCOL.read_text())
METHODS = {"dtami": "DTAMI-C", "gru": "Time-aware GRU", "ode": "ODE-RNN"}
WIDTH = P["training"]["width"]
RESULTS = HERE / "results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {str(p.relative_to(ROOT)): digest(p) for p in (PROTOCOL, HERE / "run.py", ROOT / "models/DTAMI_C.py")}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def signal(times, amplitude, phase):
    cfg = P["signal"]
    angle = times * (2 * math.pi * cfg["cycles_per_time"]) + phase
    scale = amplitude * torch.exp(-cfg["decay_per_time"] * times)
    return torch.stack((scale * torch.cos(angle), scale * torch.sin(angle)), dim=-1)


def dataset(split):
    seed, n = P["split"][split]
    g = torch.Generator().manual_seed(seed)
    cfg = P["context"]
    count = cfg["points"]
    t = torch.linspace(cfg["start"], cfg["end"], count).repeat(n, 1)
    jitter = (2 * torch.rand(n, count - 2, generator=g) - 1) * cfg["interior_jitter_fraction_of_spacing"]
    t[:, 1:-1] += jitter * (cfg["end"] - cfg["start"]) / (count - 1)
    a, b = P["signal"]["amplitude_uniform"]
    amplitude = a + (b - a) * torch.rand(n, 1, generator=g)
    phase = (2 * math.pi) * torch.rand(n, 1, generator=g)
    x = signal(t, amplitude, phase) + P["signal"]["noise_sd"] * torch.randn(n, count, 2, generator=g)
    mask = torch.rand(n, count, 2, generator=g) >= cfg["missing_probability_per_coordinate"]
    empty = ~mask.any(-1)
    row, col = torch.where(empty)
    mask[row, col, torch.randint(0, 2, (len(row),), generator=g)] = True
    mask[:, -1] = True
    step = P["query"]["step"]
    end = P["query"]["test_max" if split == "test" else "train_val_max"]
    q = (torch.arange(1, round(end / step) + 1) * step).repeat(n, 1)
    return (x * mask, mask.float(), t, q, signal(q, amplitude, phase))


def make_model(key):
    if key == "dtami":
        return GuardedDTAMI(SimpleNamespace(task_name="short_term_forecast", enc_in=2, d_model=WIDTH,
            pred_len_max_irr=None, pred_len=8, dtami_c_beta=P["training"]["beta"]))
    return RecurrentBaseline(key)


class RecurrentBaseline(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.cell = nn.GRUCell(5 if kind == "gru" else 4, WIDTH)
        self.decoder = nn.Linear(WIDTH, 2)
        if kind == "ode":
            self.field = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH))

    def advance(self, h, gap):
        # One RK4 step per observed/query interval; gaps are <= 1.5/11 in this protocol.
        k1 = self.field(h)
        k2 = self.field(h + gap * k1 / 2)
        k3 = self.field(h + gap * k2 / 2)
        k4 = self.field(h + gap * k3)
        return h + gap * (k1 + 2*k2 + 2*k3 + k4) / 6

    def forward(self, x, mask, t, q):
        h = x.new_zeros(x.size(0), WIDTH)
        feats = torch.cat((x, mask), -1)
        for i in range(t.size(1)):
            gap = t[:, i:i+1] - t[:, max(0, i-1):max(0, i-1)+1]
            if self.kind == "gru":
                h = self.cell(torch.cat((feats[:, i], gap), -1), h)
            else:
                if i:
                    h = self.advance(h, gap)
                h = self.cell(feats[:, i], h)
        previous = t[:, -1:]
        outputs = []
        empty = x.new_zeros(x.size(0), 4)
        for current in q.split(1, dim=1):
            gap = current - previous
            if self.kind == "gru":
                h = self.cell(torch.cat((empty, gap), -1), h)
            else:
                h = self.advance(h, gap)
            outputs.append(self.decoder(h))
            previous = current
        return torch.stack(outputs, dim=1)


def predict(model, key, batch, train):
    x, mask, t, q, _ = batch
    if key != "dtami":
        return model(x, mask, t, q), 0
    # Deliberately pass zero placeholders: even the adapter receives no target values.
    y0 = x.new_zeros(x.size(0), q.size(1), x.size(-1))
    out = model(x=x, x_mark=t.unsqueeze(-1), x_mask=mask, y=y0,
                y_mark=q.unsqueeze(-1), y_mask=torch.zeros_like(y0), exp_stage="train" if train else "test")
    return out["pred"], out["regularization"] if train else 0


def fit(seed):
    train = dataset("train")
    validation = dataset("validation")
    folder = RESULTS / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    for key in METHODS:
        torch.manual_seed(seed)
        batches = torch.Generator().manual_seed(seed + 50000)
        model = make_model(key)
        cfg = P["training"]
        optim = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
        history = []
        best_loss = math.inf
        started = time.monotonic()
        for epoch in range(1, cfg["epochs"]+1):
            model.train()
            for ids in torch.randperm(train[0].size(0), generator=batches).split(cfg["batch_size"]):
                batch = [v[ids] for v in train]
                pred, regularization = predict(model, key, batch, True)
                loss = (pred - batch[-1]).square().mean() + regularization
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
                optim.step()
                if key == "dtami":
                    model.post_step()
            model.eval()
            with torch.no_grad():
                pred, _ = predict(model, key, validation, False)
                mse = (pred - validation[-1]).square().mean().item()
            if not math.isfinite(mse):
                raise ValueError(f"{key} nonfinite validation")
            history.append(mse)
            if mse < best_loss:
                best_loss = mse
                best_epoch = epoch
                torch.save(model.state_dict(), folder / f"{key}.pt")
        write_json(folder / f"{key}_fit.json", dict(seed=seed, model=METHODS[key], n_parameters=sum(p.numel() for p in model.parameters()),
            best_epoch=best_epoch, validation_mse=best_loss, validation_history=history,
            train_seconds=time.monotonic()-started, sources=sources(), checkpoint_sha256=digest(folder / f"{key}.pt")))
        print(f"seed {seed}: {METHODS[key]} fit complete, best epoch {best_epoch}", flush=True)


def evaluate(seed):
    folder = RESULTS / str(seed)
    batch = dataset("test")
    x, mask, t, q, truth = batch
    predictions = {"Persistence": x[:, -1:].expand_as(truth), "Zero": torch.zeros_like(truth)}
    comp = []
    with torch.no_grad():
        for key, name in METHODS.items():
            meta = json.loads((folder / f"{key}_fit.json").read_text())
            ckpt = folder / f"{key}.pt"
            if meta["sources"] != sources() or meta["checkpoint_sha256"] != digest(ckpt):
                raise ValueError("Source or checkpoint has changed since fit")
            model = make_model(key)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            model.eval()
            predictions[name] = predict(model, key, batch, False)[0]
            if key == "dtami":
                h0 = model._causal_states(x, mask, t)[:, -1]
                for lead in P["endpoints"]:
                    d = h0.new_full((h0.size(0),), lead)
                    direct = model.time_translation(h0, d)
                    endpoint = truth[:, round(lead / P["query"]["step"])-1]
                    for k in P["subdivisions"]:
                        subdiv = h0
                        for _ in range(k):
                            subdiv = model.time_translation(subdiv, d/k)
                        difference = model.output_projection(subdiv) - model.output_projection(direct)
                        comp.append(dict(lead=lead, subdivisions=k,
                            relative_state_error=((subdiv-direct).norm()/direct.norm()).item(),
                            decoded_error_relative_to_truth_rms=(difference.norm()/endpoint.norm()).item()))
                native_diagnostics = model.artifact_metrics()
        scores = []
        arrays = {}
        for name, pred in predictions.items():
            if not torch.isfinite(pred).all():
                raise ValueError(f"{name} nonfinite test predictions")
            for lo, hi in P["query"]["lead_bands"]:
                band = (q[0] > lo) & (q[0] <= hi)
                mse = (pred[:, band]-truth[:, band]).square().mean((1,2))
                nmse = mse/truth[:, band].square().mean((1,2))
                scores.append(dict(model=name, band=f"({lo},{hi}]", mse=mse.mean().item(), nmse=nmse.mean().item()))
                arrays[f"{name}_{lo}_{hi}_mse"] = mse.numpy()
                arrays[f"{name}_{lo}_{hi}_nmse"] = nmse.numpy()
        np.savez_compressed(folder / "trajectory_errors.npz", **arrays)
        write_json(folder / "test.json", dict(seed=seed, sources=sources(), scores=scores, composition=comp,
                   native_diagnostics=native_diagnostics, n_test=x.size(0),
                   runtime=dict(torch=torch.__version__, python=platform.python_version(), numpy=np.__version__, device="cpu")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze","fit","evaluate"])
    parser.add_argument("--seed", type=int, choices=P["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    record = HERE / "frozen_sources.json"
    if args.action == "freeze":
        with record.open("x") as f:
            json.dump(dict(frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), sha256=sources()), f, indent=2)
            f.write("\n")
    else:
        if json.loads(record.read_text())["sha256"] != sources():
            raise SystemExit("Frozen sources do not match")
        if args.seed is None:
            parser.error("--seed required to fit or evaluate")
        (fit if args.action == "fit" else evaluate)(args.seed)
