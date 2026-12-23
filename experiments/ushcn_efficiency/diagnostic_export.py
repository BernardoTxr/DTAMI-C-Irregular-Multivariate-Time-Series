"""Replay the three USHCN reference forecasters and export observed test coordinates.

Run from the repository root with its Python environment. Weights, scores,
dataset and model code are verified against the paper's original artifacts.
"""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "storage/results"
DATA = ROOT / "storage/datasets/USHCN"
HERE = Path(__file__).resolve().parent
MODELS = ("LastObservation", "DTAMI_C", "Warpformer")
CUTOFF = 149.5


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def points(batch, side, index):
    time = batch[side + "_mark"][index, :, 0] * 200 - CUTOFF
    values = batch[side][index]
    return [[round(float(time[t]), 4), c, float(values[t, c])]
            for t, c in batch[side + "_mask"][index].bool().nonzero().tolist()]


def worker(jobs, output, device):
    # Each worker imports the model, dataset and collation from the matching
    # fingerprinted snapshot. The current source tree is not on its import path.
    sys.path.insert(0, str(Path.cwd()))
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from data.data_provider.datasets.USHCN import Data, collate_fn
    from torch.utils.data import DataLoader

    frame = pd.read_parquet(DATA / "processed/USHCN_DeBrouwer2019.parquet")
    ids = frame.index.get_level_values("ID").unique().tolist()
    _, held = train_test_split(ids, test_size=0.1, random_state=1)
    # The task emits held-out stations in source order. The wrapper's sample_ID
    # uses shuffled fold order, so it is distinct from the original station ID.
    held = set(held)
    stations = [station for station in ids if station in held]
    windows = []
    metrics = {}
    batches = None
    torch.set_num_threads(2)
    for job in jobs:
        name, seed = job["model"], job["seed"]
        cfg_file = RESULTS / job["config_path"]
        cfg = SimpleNamespace(**yaml.safe_load(cfg_file.read_text()))
        assert digest(cfg_file) == job["config_sha256"]
        assert (cfg.dataset_name, cfg.model_name, cfg.seed, cfg.batch_size, cfg.collate_fn) == (
            "USHCN", name, seed, 16, "collate_fn")
        cfg.gpu_id = device
        cfg.dataset_root_path = str(DATA)
        if batches is None:
            data = Data(cfg, flag="test")
            batches = list(DataLoader(data, batch_size=16, collate_fn=collate_fn, shuffle=False))
            for batch in batches:
                for i, sample_id in enumerate(batch["sample_ID"].tolist()):
                    station = stations[len(windows)]
                    raw = frame.loc[station]
                    # Cross-check both contexts and targets against this station,
                    # independently of the wrapper's sample_ID.
                    truth = raw[raw.index > CUTOFF].iloc[:3]
                    past = raw[raw.index <= CUTOFF]
                    entries = {}
                    for side, part, key in [("x", past, "context"), ("y", truth, "targets")]:
                        observed = points(batch, side, i)
                        t, c = np.where(np.isfinite(part.values))
                        expected = np.column_stack((part.index.values[t] - CUTOFF, c, part.values[t, c]))
                        if observed:
                            np.testing.assert_allclose(observed, expected, atol=6e-5, rtol=0)
                        assert len(observed) == len(expected)
                        entries[key] = observed
                    windows.append(dict(id=int(sample_id), record_id=int(station), **entries, predictions={}))
        module = importlib.import_module("models." + name)
        net = module.Model(cfg).to(device)
        if job.get("checkpoint_path"):
            checkpoint = RESULTS / job["checkpoint_path"]
            fingerprint = hashlib.sha256(checkpoint.name.encode() + b"\0" + checkpoint.read_bytes() + b"\0").hexdigest()
            assert fingerprint == job["checkpoint_sha256"]
            net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
        net.eval()
        label = "deterministic" if name == "LastObservation" else str(seed)
        errors = []
        cursor = 0
        with torch.inference_mode():
            for batch in batches:
                cast = {k: v.float().to(device) for k, v in batch.items()}
                out = net(**cast, exp_stage="test")
                for i in range(len(cast["x"])):
                    mask = cast["y_mask"][i].bool()
                    assert torch.equal(out["mask"][i].bool(), mask)
                    predictions = out["pred"][i][mask].detach().cpu().double().tolist()
                    win = windows[cursor]
                    assert len(predictions) == len(win["targets"])
                    actual = [p[2] for p in win["targets"]]
                    errors.extend(np.subtract(predictions, actual))
                    win["predictions"].setdefault(name, {})[label] = predictions
                    cursor += 1
        assert cursor == 112 and len(errors) == 369
        score = dict(mse=float(np.mean(np.square(errors))), mae=float(np.mean(np.abs(errors))))
        for k, v in score.items():
            np.testing.assert_allclose(v, job["measurements"][k.upper()], atol=1e-5, rtol=1e-5)
        metrics.setdefault(name, {})[label] = score
        print(name, label, score, flush=True)
    output.write_text(json.dumps(dict(metrics=metrics, windows=windows), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "storage/ushcn_efficiency/diagnostics/forecast.json")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(read(args.worker), args.output, args.device)
        return
    summary = read(HERE / "summary.json")
    paper_path = ROOT / summary["source"]
    assert digest(paper_path) == summary["source_sha256"]
    paper = read(paper_path)
    manifest_path = ROOT / "storage/asoc_dataset_manifests/USHCN.json"
    assert digest(manifest_path) == paper["protocol"]["dataset_manifest_sha256"]
    manifest = read(manifest_path)
    for split in ("processed", "raw"):
        for record in manifest[split]["files"]:
            assert digest(DATA / split / record["path"]) == record["sha256"]
    ledger = ROOT / "asoc/results/runs.csv"
    assert digest(ledger) == summary["strict_bundle_sha256"]["runs.csv"]
    persistence, = [g for g in paper["models"] if g["model"] == "LastObservation"]
    with ledger.open() as csv_file:
        record, = [r for r in csv.DictReader(csv_file) if r["dataset"] == "USHCN"
                   and r["model"] == "LastObservation" and r["launch_record_id"] == persistence["runs"][0]["launch_record_id"]]
    groups = {}
    refs = {}
    for group in [persistence, *summary["models"]]:
        name = group["model"]
        if name not in MODELS:
            continue
        for row in group["runs"]:
            job = dict(row, model=name)
            if name == "LastObservation":
                job.update(config_path=record["config_path"], measurements={k: group["estimates"][k]["mean"] for k in ("MSE","MAE")})
            groups.setdefault(row["source_tree_sha256"], []).append(job)
            label = "deterministic" if name == "LastObservation" else str(row["seed"])
            refs.setdefault(name, {})[label] = {k: row[k] for k in ("source_tree_sha256", "config_sha256", "checkpoint_sha256", "metric_sha256")}
    result = dict(schema_version=1, channels=[f"Value_{i}" for i in range(5)], models={}, windows=[], metrics={}, metadata={
        "dataset":"USHCN", "time_unit":"benchmark time units relative to cutoff 149.5",
        "target_definition":"Next three observed timestamps per station; masked scalar observations only.",
        "station_identity":"record_id is the released matrix ID, verified by matching both context and targets; id is the loader sample_ID.",
        "value_scale":"Released benchmark coordinates. Channels retain their original file labels.",
        "dataset_manifest_sha256":digest(manifest_path), "source_summary_sha256":digest(HERE / "summary.json"),
        "run_hashes":refs, "replay_device":args.device})
    for tree, jobs in groups.items():
        snapshot, = [s for s in summary["source_snapshots"] if s["source_tree_sha256"] == tree]
        archive = ROOT / snapshot["path"]
        assert digest(archive) == snapshot["archive_sha256"]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            with tarfile.open(archive) as stream:
                stream.extractall(folder, filter="data")
            request = folder / "jobs.json"
            response = folder / "result.json"
            request.write_text(json.dumps(jobs))
            subprocess.run([sys.executable, __file__, "--worker", str(request), "--output", str(response), "--device", args.device],
                           cwd=folder, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                           PYOMNITS_LOG_DIR=str(folder / "logs")))
            packet = read(response)
        if result["windows"]:
            for a,b in zip(result["windows"], packet["windows"], strict=True):
                for key in ("id", "record_id", "context", "targets"):
                    assert a[key] == b[key]
                a["predictions"].update(b["predictions"])
        else:
            result["windows"] = packet["windows"]
        result["metrics"].update(packet["metrics"])
    result["models"] = {name: list(result["metrics"][name]) for name in MODELS}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as tmp:
        json.dump(result, tmp, allow_nan=False, separators=(",",":"))
    Path(tmp.name).replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
