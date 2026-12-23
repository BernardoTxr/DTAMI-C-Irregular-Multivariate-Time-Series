"""Measure how published frozen forecasters respond to a common spatial translation.

Translate only the measured context coordinates of one axis across all four
sensors. Preserve the masks, timestamps, loader, target order and model weights.
The gain on a scored coordinate is (f(x+a) - f(x-a)) / (2a).
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from diagnostic_export import CHANNELS, HERE, OUTPUT, ROOT, load_run, sha256_file, verify_file, verify_sources


def sensitivity(model, batches, expected):
    native = []
    actual = []
    channels = []
    ids = []
    for batch in batches:
        out = model(**batch, exp_stage="test")
        if not torch.equal(batch["y_mask"], out["mask"]) or not torch.equal(batch["y"], out["true"]):
            raise ValueError("The model returned a different target ordering or mask")
        observed = out["mask"].bool()
        native.append(out["pred"][observed].double().numpy())
        actual.append(out["true"][observed].double().numpy())
        channels.append(observed.nonzero()[:, 2].numpy())
        ids.extend(batch["sample_ID"].tolist())
    y = np.concatenate(actual)
    base = np.concatenate(native)
    channel = np.concatenate(channels)
    scores = {"MSE": np.square(base - y).mean(), "MAE": np.abs(base - y).mean()}
    if len(y) != 5910 or len(ids) != 218 or len(set(ids)) != 218:
        raise ValueError("Incomplete Human Activity test split")
    for metric, value in scores.items():
        np.testing.assert_allclose(value, expected[metric], atol=1e-6, rtol=0)
    conditions = {}
    for magnitude in (0.1, 0.25):
        by_axis = {}
        for axis, axis_name in enumerate("xyz"):
            perturbed = []
            for sign in (-1, 1):
                values = []
                for batch in batches:
                    # Add only to observed positions. Padding and zero-filled
                    # missing channels remain exactly as in the original input.
                    x = batch["x"].clone()
                    x[:, :, axis::3] += sign * magnitude * batch["x_mask"][:, :, axis::3]
                    output = model(**dict(batch, x=x), exp_stage="test")
                    values.append(output["pred"][batch["y_mask"].bool()].double().numpy())
                perturbed.append(np.concatenate(values))
            gain = (perturbed[1] - perturbed[0]) / (2 * magnitude)
            same = channel % 3 == axis
            other = ~same
            def summary(mask):
                return {"count": int(mask.sum()), "mean_gain": float(gain[mask].mean()),
                        "median_gain": float(np.median(gain[mask]))}
            by_axis[axis_name] = dict(summary(same),
                gain_by_sensor={CHANNELS[c]: summary(channel == c) for c in range(axis, 12, 3)},
                cross_axis_rms_gain=float(np.sqrt(np.mean(gain[other] ** 2))),
                equivariance_rmse=float(np.sqrt(np.mean(np.concatenate([
                    (p[same] - base[same] - sign * magnitude) ** 2
                    for p, sign in zip(perturbed, (-1, 1))])))))
        conditions[str(magnitude)] = by_axis
    return {"original_scores": scores, "conditions": conditions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT.parent / "translation.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as work:
        os.environ["PYOMNITS_LOG_DIR"] = work
        from data.data_provider.data_factory import data_provider
        reference = json.loads((HERE / "summary.json").read_text())
        manifest_path = ROOT / reference["dataset_manifest"]
        verify_file(manifest_path, reference["protocol"]["dataset_manifest_sha256"])
        manifest = json.loads(manifest_path.read_text())
        groups = [g for g in [reference["persistence"], *reference["models"]]
                  if g["model"] in ("LastObservation", "DTAMI_C", "HyperIMTS")]
        verify_sources(groups, reference, manifest)
        result = dict(definition="Central difference (f(x+a)-f(x-a))/(2a) on the scored axis. All observed context positions for that axis are translated equally across sensors. An equivariant position forecast has same-axis gain 1 and cross-axis gain 0.",
                      offsets_in_recorded_coordinate_units=[0.1,0.25],
                      summary_sha256=sha256_file(HERE/"summary.json"),
                      test_identities_sha256=manifest["splits"]["test"]["identities_sha256"], models={})
        for group in groups:
            name = group["model"]
            runs = {}
            batches = None
            for record in group["runs"]:
                cfg, model, expected, provenance = load_run(name, record)
                if batches is None:
                    _, loader = data_provider(cfg, "test")
                    batches = list(loader)
                with torch.inference_mode():
                    row = sensitivity(model, batches, expected)
                seed = str(record["seed"]) if name != "LastObservation" else "deterministic"
                runs[seed] = dict(row, provenance=provenance)
                print(name, seed, row["original_scores"], flush=True)
            result["models"][name] = runs
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
