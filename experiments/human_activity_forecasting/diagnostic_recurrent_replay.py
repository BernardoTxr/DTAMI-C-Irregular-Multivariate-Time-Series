"""Reproduce the two recurrent baseline forecasts on the native Human Activity test set."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from diagnostic_export import HERE, ROOT, OUTPUT, load_run, verify_file, verify_sources


def advance_training_draws(cfg, metadata, device):
    # Latent ODE drew three initial states for each trajectory on every training
    # and validation forward pass. Its post-training CUDA RNG was not checkpointed.
    # Replay those draws with their original shapes before warm-up and scoring.
    from layers.Latent_ODE.utils import sample_standard_gaussian

    bs = cfg.batch_size
    epochs = metadata["stopping_epoch"]
    assert bs == 32 and metadata["optimizer_steps"] == epochs * 30
    assert metadata["best_validation_batch_count"] == 7
    assert metadata["warmup_batches"] == 1
    torch.cuda.manual_seed(cfg.seed)
    sizes = [bs] * (949 // bs) + [949 % bs] + [bs] * (193 // bs) + [193 % bs]
    dummy = {n: torch.zeros(3, n, cfg.d_model, device=device) for n in set(sizes)}
    for _ in range(epochs):
        for size in sizes:
            sample_standard_gaussian(dummy[size], dummy[size])


def run(output):
    from data.data_provider.data_factory import data_provider

    summary = json.loads((HERE / "summary.json").read_text())
    manifest_path = ROOT / summary["dataset_manifest"]
    verify_file(manifest_path, summary["protocol"]["dataset_manifest_sha256"])
    manifest = json.loads(manifest_path.read_text())
    groups = [g for g in summary["models"] if g["model"] in ("GRU_D", "Latent_ODE")]
    verify_sources(groups, summary, manifest)
    replay = json.loads(OUTPUT.read_text())
    assert replay["metadata"]["test_split_sha256"] == manifest["splits"]["test"]["identities_sha256"]
    windows = replay["windows"]
    ids = [w["id"] for w in windows]
    assert len(set(ids)) == len(ids) == 218
    targets = {w["id"]: np.array(w["targets"], dtype=np.float64) for w in windows}
    rows = np.concatenate([targets[i] for i in ids])
    assert len(rows) == 5910
    data = {"target_window_id": np.repeat(ids, [len(targets[i]) for i in ids]),
            "target_time_ms": rows[:, 0].astype(int), "target_channel": rows[:, 1].astype(int),
            "target_value": rows[:, 2], "seeds": np.array(summary["seeds"]),
            "test_split_sha256": np.array(manifest["splits"]["test"]["identities_sha256"])}
    for group in groups:
        name = group["model"]
        predictions = []
        for record in group["runs"]:
            cfg, model, expected, _ = load_run(name, record)
            _, loader = data_provider(cfg, "test")
            device = torch.device("cuda" if name == "Latent_ODE" else "cpu")
            model.to(device)
            batches = [{k: v.to(device) for k, v in batch.items()} for batch in loader]
            by_id = {}
            with torch.no_grad():
                if name == "Latent_ODE":
                    metadata = json.loads((ROOT / "storage/results" / record["metadata_path"]).read_text())
                    advance_training_draws(cfg, metadata, device)
                model(**batches[0], exp_stage="test")
                for batch in batches:
                    out = model(**batch, exp_stage="test")
                    assert torch.equal(out["true"], batch["y"]) and torch.equal(out["mask"], batch["y_mask"])
                    for i, sample_id in enumerate(batch["sample_ID"].tolist()):
                        observed = batch["y_mask"][i].bool()
                        actual = batch["y"][i][observed].cpu().double().numpy()
                        np.testing.assert_array_equal(actual, targets[sample_id][:, 2])
                        assert sample_id not in by_id
                        by_id[sample_id] = out["pred"][i][observed].cpu().double().numpy()
            assert set(by_id) == set(ids)
            p = np.concatenate([by_id[i] for i in ids])
            error = p - rows[:, 2]
            metrics = [np.mean(error ** 2), np.mean(abs(error))]
            native = [expected[k] for k in ("MSE", "MAE")]
            print(name, cfg.seed, "replay", metrics, "native", native, flush=True)
            np.testing.assert_allclose(metrics, native, atol=1e-6, rtol=0)
            predictions.append(p)
        assert [r["seed"] for r in group["runs"]] == summary["seeds"]
        data[name] = np.stack(predictions)
    save(output, data)


def save(output, data):
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **data)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as work:
        os.environ["PYOMNITS_LOG_DIR"] = work
        run(OUTPUT.with_name("recurrent_predictions.npz"))
