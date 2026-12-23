"""Replay published Human Activity forecasts and export observed test coordinates for diagnostics.

Run from the repository with .venv/bin/python experiments/human_activity_forecasting/diagnostic_export.py.
Inference uses the saved weights on CPU. No training or native evaluation files are modified.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace

import numpy as np
from sklearn.model_selection import train_test_split
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from asoc.aggregate_results import sha256_file, sha256_file_set
from asoc.dataset_manifest import canonical_json_bytes

DATA = ROOT / "storage/datasets/HumanActivity"
FRESH = ROOT / "storage/human_activity_forecasting/source"
OUTPUT = ROOT / "storage/human_activity_forecasting/diagnostics/forecast.json"
MODELS = ("LastObservation", "DTAMI_C", "HyperIMTS")
CHANNELS = [f"{tag} {axis}" for tag in ("Left ankle", "Right ankle", "Chest", "Belt") for axis in "xyz"]


def verify_file(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def verify_sources(groups, summary, manifest):
    # Prove the loader, collator and model definitions executed below match each original run.
    by_tree = {row["source_tree_sha256"]: row for row in summary["source_snapshots"]}
    for group in groups:
        name = group["model"]
        trees = {run["source_tree_sha256"] for run in group["runs"]}
        for tree in trees:
            snapshot = by_tree[tree]
            archive = ROOT / snapshot["path"]
            verify_file(archive, snapshot["archive_sha256"])
            paths = [item["path"] for item in manifest["preprocessing_sources"]["files"]]
            paths.extend(["data/data_provider/data_factory.py", f"models/{name}.py"])
            with tarfile.open(archive, "r:gz") as source:
                for path in paths:
                    if source.extractfile(path).read() != (ROOT / path).read_bytes():
                        raise ValueError(f"Working source differs from {tree}: {path}")
    for kind in ("processed", "raw"):
        for item in manifest[kind]["files"]:
            verify_file(DATA / kind / item["path"], item["sha256"])


def load_run(name, record):
    base = FRESH if name == "DTAMI_C" else ROOT
    result = base / "storage/results"
    config_path = result / record["config_path"]
    metric_path = result / record["metric_path"]
    verify_file(config_path, record["config_sha256"])
    if sha256_file_set([metric_path], relative_to=config_path.parent) != record["metric_sha256"]:
        raise ValueError(f"Metric digest mismatch: {metric_path}")
    expected = json.loads(metric_path.read_text())
    for key in ("MSE", "MAE"):
        if expected[key] != record["measurements"][key]:
            raise ValueError(f"{key} mismatch in published run {metric_path}")
    cfg = SimpleNamespace(**yaml.safe_load(config_path.read_text()))
    if (cfg.model_name, cfg.seed, cfg.dataset_name, cfg.collate_fn, cfg.seq_len, cfg.pred_len,
        cfg.enc_in, cfg.batch_size, cfg.missing_rate, cfg.features) != (
            name, record["seed"], "HumanActivity", "collate_fn", 3000, 300, 12, 32, 0.0, "M"):
        raise ValueError(f"Unexpected forecast/configuration: {config_path}")
    cfg.dataset_root_path = str(DATA)
    cfg.num_workers = 0
    cfg.gpu_id = "cpu"
    torch.manual_seed(cfg.seed)
    model = importlib.import_module("models." + name).Model(cfg).eval()
    checkpoint = None
    if name != "LastObservation":
        checkpoint = result / record["checkpoint_path"]
        if sha256_file_set([checkpoint], relative_to=config_path.parent) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint digest mismatch: {checkpoint}")
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    evidence = {k: record[k] for k in ("source_tree_sha256", "config_sha256", "checkpoint_sha256", "metric_sha256")}
    evidence.update(config=str(config_path.relative_to(ROOT)), metrics=str(metric_path.relative_to(ROOT)),
                    checkpoint=str(checkpoint.relative_to(ROOT)) if checkpoint else None)
    return cfg, model, expected, evidence


def observed_rows(times, values, mask):
    t, c = np.nonzero(mask.numpy())
    return [[int(times[i]), int(j), float(v)] for i, j, v in zip(t, c, values.numpy()[t, c])]


def test_windows(dataset, manifest):
    # The published sampler returns normalized query marks. Reconstruct physical times
    # from the same processed records, verifying values, masks and normalized marks in order.
    records = torch.load(DATA / "processed/data.pt", weights_only=True, map_location="cpu")
    _, test = train_test_split(records, train_size=0.9, random_state=42, shuffle=False)
    windows = []
    for record_id, tt, values, masks in test:
        order = tt.argsort(stable=True)
        tt, values, masks = tt[order], values[order], masks[order]
        maximum = int(tt.max())
        for start in range(0, maximum - 3000, 4000):
            cutoff = start + 3000
            end = cutoff + 300
            past = (tt >= start) & (tt < cutoff)
            future = (tt >= cutoff) & ((tt <= end) if end >= maximum else (tt < end))
            first = tt[past][0]
            last = tt[future][-1] if future.any() else tt[past][-1]
            source = dataset[len(windows)]
            for prefix, rows in (("x", past), ("y", future)):
                normalized = (tt[rows] - first) / (last + 1 - first)
                if (not torch.equal(source[prefix], values[rows])
                        or not torch.equal(source[prefix + "_mask"], masks[rows])
                        or not torch.equal(source[prefix + "_mark"], normalized)):
                    raise ValueError(f"Physical timestamps/values disagree at {record_id} {start} ms")
            windows.append(dict(id=int(source["sample_ID"]), record_id=str(record_id), window_start_ms=start,
                                context=observed_rows(tt[past] - cutoff, values[past], masks[past]),
                                targets=observed_rows(tt[future] - cutoff, values[future], masks[future]),
                                predictions={}))
    identities = [[w["record_id"], w["window_start_ms"]] for w in windows]
    test_manifest = manifest["splits"]["test"]
    if (len(windows) != test_manifest["count"] or len(dataset) != len(windows) or
            hashlib.sha256(canonical_json_bytes(identities)).hexdigest() != test_manifest["identities_sha256"]):
        raise ValueError("Window identities disagree with the published test split")
    return windows


def replay(model, batches, by_id, name, key, expected):
    absolute_error = squared_error = 0.0
    n = 0
    visited = set()
    with torch.inference_mode():
        for batch in batches:
            outputs = model(**batch, exp_stage="test")
            if not torch.equal(outputs["true"], batch["y"]) or not torch.equal(outputs["mask"], batch["y_mask"]):
                raise ValueError("The model's target order or mask differs from the native test loader")
            for sample_id, pred, target, mask in zip(batch["sample_ID"], outputs["pred"], batch["y"], batch["y_mask"]):
                window = by_id[int(sample_id)]
                if window["id"] in visited:
                    raise ValueError("Duplicate sample ID during evaluation")
                visited.add(window["id"])
                observed = mask.bool()
                truth = target[observed].double().numpy()
                if not np.array_equal(truth, [row[2] for row in window["targets"]]):
                    raise ValueError("Mismatch between collated target order and physical observations")
                forecast = pred[observed].double().numpy()
                window["predictions"].setdefault(name, {})[key] = forecast.tolist()
                residual = forecast - truth
                absolute_error += np.abs(residual).sum()
                squared_error += np.square(residual).sum()
                n += residual.size
    scores = {"mse": squared_error / n, "mae": absolute_error / n}
    if n != 5910 or len(visited) != len(by_id):
        raise ValueError(f"Incomplete replay: {len(visited)} windows and {n} features")
    for metric, value in scores.items():
        # CPU and original GPU kernels, and float64 vs float32 accumulation, can differ in roundoff.
        if not np.isclose(value, expected[metric.upper()], atol=1e-6, rtol=0):
            raise ValueError(f"{name} {key} {metric}: replay {value}, benchmark {expected[metric.upper()]}")
    return scores


def export():
    from data.data_provider.data_factory import data_provider
    summary_path = HERE / "summary.json"
    summary = json.loads(summary_path.read_text())
    manifest_path = ROOT / summary["dataset_manifest"]
    verify_file(manifest_path, summary["protocol"]["dataset_manifest_sha256"])
    manifest = json.loads(manifest_path.read_text())
    groups = [g for g in [summary["persistence"], *summary["models"]] if g["model"] in MODELS]
    verify_sources(groups, summary, manifest)
    models, metrics, evidence = {}, {}, {}
    batches = windows = by_id = None
    # The same seven ordered test batches go to every model. Only padding length parameters
    # differ in the stored configs for the parameter-free LastObservation baseline.
    groups.sort(key=lambda g: ("DTAMI_C", "HyperIMTS", "LastObservation").index(g["model"]))
    for group in groups:
        name = group["model"]
        models[name], metrics[name], evidence[name] = [], {}, {}
        for record in group["runs"]:
            key = "deterministic" if name == "LastObservation" else str(record["seed"])
            cfg, model, expected, provenance = load_run(name, record)
            if batches is None:
                dataset, loader = data_provider(cfg, "test")
                windows = test_windows(dataset, manifest)
                batches = list(loader)
                by_id = {w["id"]: w for w in windows}
            scores = replay(model, batches, by_id, name, key, expected)
            print(name, key, scores, flush=True)
            models[name].append(key)
            metrics[name][key], evidence[name][key] = scores, provenance
        keys = ["deterministic"] if name == "LastObservation" else list(map(str, summary["seeds"]))
        if models[name] != keys:
            raise ValueError(f"Unexpected fits for {name}")
    metadata = dict(context_ms=3000, forecast_ms=300, stride_ms=4000, test_windows=len(windows),
                    observed_targets=summary["test_observed_coordinates"], batch_size=summary["batch_size"],
                    timestamp_unit="milliseconds relative to forecast cutoff",
                    coordinate_unit="recorded coordinate units (physical unit unspecified by the UCI codebook)",
                    time_preprocessing="Timestamps rounded to milliseconds since recording start; each model input window is normalized separately using its first context and last available timestamp (+1 ms).",
                    prediction_alignment="Each per-seed prediction vector follows the window's observed targets in timestamp then channel order.",
                    corpus=str(DATA.relative_to(ROOT)), test_split_sha256=manifest["splits"]["test"]["identities_sha256"],
                    summary_sha256=sha256_file(summary_path), runs=evidence)
    if set(models) != set(MODELS):
        raise ValueError("Missing models")
    return dict(schema_version=1, channels=CHANNELS, models=models, metrics=metrics, metadata=metadata, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as work:
        os.environ["PYOMNITS_LOG_DIR"] = work
        result = export()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(args.output)


if __name__ == "__main__":
    main()
