"""Estimate isolated-spike rates using only the benchmark training histories."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.model_selection import train_test_split
import torch

from diagnostic_excursions import isolated_spike_indices
from diagnostic_export import CHANNELS, DATA, HERE, OUTPUT, ROOT, verify_file
from data.dependencies.HumanActivity.HumanActivity import Activity_time_chunk


def summarize():
    summary = json.loads((HERE / "summary.json").read_text())
    manifest_path = ROOT / summary["dataset_manifest"]
    verify_file(manifest_path, summary["protocol"]["dataset_manifest_sha256"])
    manifest = json.loads(manifest_path.read_text())
    source = DATA / "processed/data.pt"
    processed = next(f for f in manifest["processed"]["files"] if f["path"] == source.name)
    verify_file(source, processed["sha256"])
    records = torch.load(source, weights_only=True, map_location="cpu")
    seen, _ = train_test_split(records, train_size=0.9, shuffle=False, random_state=42)
    train, _ = train_test_split(seen, train_size=0.9, shuffle=False, random_state=42)
    windows = Activity_time_chunk(train, history=3000, pred_window=300)
    assert len(windows) == manifest["splits"]["train"]["count"] == 949

    channels = []
    for i, name in enumerate(CHANNELS):
        histories = [w["x"][:, i][w["x_mask"][:, i].bool()] for w in windows]
        values = torch.cat(histories).double()
        steps = torch.cat([h.diff().abs() for h in histories]).double().numpy()
        cutoff = float(np.quantile(steps, 0.95))
        eligible = sum(max(0, len(h) - 2) for h in histories)
        spikes = sum(len(isolated_spike_indices(h, cutoff)) for h in histories)
        large_steps_with_successor = sum(int((h.diff().abs()[:-1] > cutoff).sum()) for h in histories)
        channels.append({
            "channel": i,
            "name": name,
            "spikes": spikes,
            "large_steps_with_successor": large_steps_with_successor,
            "eligible_triples": eligible,
            "rate": spikes / eligible,
            "step_cutoff": cutoff,
            "training_sd": float(values.std(correction=0)),
            "training_observations": len(values),
            "mean_absolute_step": float(steps.mean()),
        })

    return {
        "train_split_sha256": manifest["splits"]["train"]["identities_sha256"],
        "train_recordings": len(train),
        "train_windows": len(windows),
        "history_ms": 3000,
        "stride_ms": 4000,
        "definition": "For each channel, the center of three consecutive observed values in the same training history is a spike if its change from the previous value exceeds the channel's 95th percentile of absolute training-history steps and the third value is within one quarter of that change of the first. Rate is spike centers divided by eligible centers; triples never cross windows.",
        "channels": channels,
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = summarize()
    destination = OUTPUT.with_name("channel_spike_rates.json")
    with NamedTemporaryFile("w", dir=destination.parent, delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
        tmp = Path(f.name)
    tmp.replace(destination)
    for row in sorted(result["channels"], key=lambda x: x["rate"]):
        print(f"{row['name']:14s} {row['spikes']:4d}/{row['eligible_triples']} "
              f"({row['rate']:.4%}) cutoff={row['step_cutoff']:.4f} SD={row['training_sd']:.4f}")
