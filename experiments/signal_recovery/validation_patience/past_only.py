"""Past-only control for the two-sided validation-patience study.

From the public repository, run this script with fit --seed SEED for each of
2024 through 2028, then with evaluate. Set --output to use a separate directory.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from engine import fit_model
from fit import Model, P, config, digest, score, split

HERE = Path(__file__).resolve().parent
HOLDOUT_SEED = 44004


def prefix(data):
    return {"left": data["x"], "times": data["x_mark"],
            "query_times": data["y_mark"], "y": data["y"]}


def forecast(model, batch, training=False):
    output = model(x=batch["left"], x_mark=batch["times"], y_mark=batch["query_times"],
                   y=torch.zeros_like(batch["y"]), exp_stage="train" if training else "test")
    return output["pred"], None, None, None, output.get("regularization")


def train(seed, directory):
    model, trace = fit_model(seed, prefix(split("train")), prefix(split("validation")),
                             config(), batch_size=P["batch_size"], learning_rate=P["adam_lr"],
                             predict=forecast)
    trace["seed"] = seed
    trace["trainer_sha256"] = digest(HERE / "engine.py")
    trace["driver_sha256"] = digest(Path(__file__))
    directory.mkdir(exist_ok=True, parents=True)
    checkpoint = directory / f"seed_{seed}.pt"
    torch.save(model.state_dict(), checkpoint)
    trace["checkpoint_sha256"] = digest(checkpoint)
    (directory / f"seed_{seed}.json").write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
    print(f"Seed {seed} stopped at {trace['stopped_epoch']} epochs", flush=True)


def evaluate(directory):
    results = []
    with patch.dict(P["split_seeds"], {"test": HOLDOUT_SEED}):
        test = split("test")
    batch = prefix(test)
    for seed in P["training_seeds"]:
        trace = json.loads((directory / f"seed_{seed}.json").read_text())
        checkpoint = directory / f"seed_{seed}.pt"
        assert trace["checkpoint_sha256"] == digest(checkpoint)
        assert trace["trainer_sha256"] == digest(HERE / "engine.py")
        assert trace["driver_sha256"] == digest(Path(__file__))
        assert trace["selected_epoch"] == np.argmin(trace["validation_trace"]) + 1
        assert trace["event"].count("reduce") == trace["event"].count("stop") == 1
        model = Model(config()).eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
        with torch.no_grad():
            pred = forecast(model, batch)[0]
            assert torch.equal(pred, forecast(model, {**batch, "y": torch.ones_like(batch["y"])})[0])
        score_record = score(pred, test)
        results.append({"seed": seed, "selected_epoch": trace["selected_epoch"],
                        "reduction_epoch": trace["reduction_epoch"], "stopped_epoch": trace["stopped_epoch"],
                        "clean_channel_mse": score_record["clean_channel_mse"]})
    errors = [row["clean_channel_mse"] for row in results]
    summary = {"holdout_seed": HOLDOUT_SEED, "test_trajectories": len(test["x"]), "seeds": results,
               "mean_clean_gap_mse": float(np.mean(errors)), "sample_sd": float(np.std(errors, ddof=1))}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "evaluate"])
    parser.add_argument("--seed", type=int, choices=P["training_seeds"])
    parser.add_argument("--output", type=Path, default=HERE / "past_only_results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.action == "fit":
        if args.seed is None:
            parser.error("fit requires --seed")
        train(args.seed, args.output)
    else:
        evaluate(args.output)
