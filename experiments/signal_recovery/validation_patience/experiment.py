"""Compare adaptive validation-based stopping against the archived 100-epoch fits."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "two_sided"
sys.path.insert(0, str(REFERENCE))
from fit import Model, P, config, digest, estimate, extract, hashes, score, spectrum, split
from engine import fit_model

PLAN = json.loads((HERE / "protocol.json").read_text())


def verify_protocol():
    if digest(HERE / "engine.py") != PLAN["engine_sha256"]:
        raise ValueError("frozen validation-patience engine changed")
    if digest(REFERENCE / "fit.py") != PLAN["two_sided_fit_driver_sha256"]:
        raise ValueError("reference training driver changed")
    if digest(REFERENCE / "protocol.json") != PLAN["two_sided_protocol_sha256"]:
        raise ValueError("reference protocol changed")
    if PLAN["seeds"] != P["training_seeds"] or P["adam_lr"] != PLAN["base_frequency_learning_rate"]:
        raise ValueError("common training settings changed")


def snapshot():
    return dict(hashes(), intervention_driver=digest(HERE / "experiment.py"), engine=digest(HERE / "engine.py"),
                intervention_protocol=digest(HERE / "protocol.json"))


def initial_state_digest(model):
    h = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit_seed(seed, output):
    torch.manual_seed(seed)
    train, val = extract(split("train")), extract(split("validation"))
    state_hash = initial_state_digest(Model(config()).cpu())
    model, trace = fit_model(seed, train, val, config(), batch_size=P["batch_size"], learning_rate=P["adam_lr"])
    output.mkdir(exist_ok=True, parents=True)
    file = output / f"seed_{seed}.pt"
    torch.save(model.state_dict(), file)
    fit_record = dict(trace, seed=seed, initial_state_sha256=state_hash, hashes=snapshot(),
                      checkpoint_sha256=digest(file), device="cpu",
                      torch_threads=torch.get_num_threads(), shared_initial_lr=P["adam_lr"])
    (output / f"seed_{seed}_fit.json").write_text(json.dumps(fit_record, indent=2, allow_nan=False) + "\n")
    print(f"Finished {seed}, reduced {trace['reduction_epoch']}, stopped {trace['stopped_epoch']}, best {trace['selected_epoch']}", flush=True)


def check_stopping(fit_record):
    """Independently replay both plateau events and verify every per-epoch decision."""
    floor = math.inf
    wait = 0
    reductions = []
    stops = []
    lr = P["adam_lr"]
    for i, value in enumerate(fit_record["validation_trace"]):
        epoch = i + 1
        if lr != fit_record["epoch_learning_rate"][i]:
            raise ValueError(f"{epoch} wrong shared learning rate")
        if value <= 0.99 * floor:
            floor, wait, event = value, 0, "meaningful_improvement"
        else:
            wait += 1
            event = "wait"
        if wait >= 8 and not reductions:
            reductions.append(epoch)
            lr *= 0.5
            wait, event = 0, "reduce"
        elif wait >= 8:
            stops.append(epoch)
            event = "stop"
        if (floor, wait, event) != (fit_record["meaningful_anchor"][i], fit_record["wait_after_check"][i], fit_record["event"][i]):
            raise ValueError(f"{epoch} invalid plateau trace")
    if reductions != [fit_record["reduction_epoch"]] or stops != [fit_record["stopped_epoch"]] or stops[0] != len(fit_record["validation_trace"]):
        raise ValueError("invalid reduction/stop endpoint")



def evaluate_checkpoint(path, batch, test):
    model = Model(config()).eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    with torch.no_grad():
        pred = estimate(model, batch)[0]
    spec = spectrum(model)
    errors = abs(np.array(spec["frequency"]) - P["frequencies"])
    return pred.numpy(), {**spec, "absolute_frequency_errors": errors.tolist(),
                          "all_three_within_tolerance": bool(np.all(errors <= PLAN["absolute_frequency_tolerance_cycles_per_unit"])),
                          "holdout": score(pred, test)}


def stats(x):
    a = np.asarray(x)
    return {"mean": a.mean(axis=0).tolist(), "sample_sd": a.std(axis=0, ddof=1).tolist()}


def evaluate(output):
    # This branch runs only after every fit has finished and validates archived selections.
    fit_records = {s: json.loads((output / f"seed_{s}_fit.json").read_text()) for s in PLAN["seeds"]}
    if PLAN["fresh_paired_holdout_seed"] in P["split_seeds"].values():
        raise ValueError("holdout seed collides with an original data split")
    with patch.dict(P["split_seeds"], {"test": PLAN["fresh_paired_holdout_seed"]}), patch.dict(
        P["split_sizes"], {"test": PLAN["fresh_paired_holdout_trajectories"]}):
        test = split("test")
    batch = extract(test)
    records, file_hashes = [], {}
    for seed, fit_record in fit_records.items():
        check_stopping(fit_record)
        ref = json.loads((REFERENCE / "results" / f"seed_{seed}.json").read_text())
        ref_path = REFERENCE / "results" / f"seed_{seed}.pt"
        new_path = output / f"seed_{seed}.pt"
        if digest(new_path) != fit_record["checkpoint_sha256"] or fit_record["hashes"] != snapshot():
            raise ValueError("intervention checkpoint or source changed")
        ref_summary = json.loads((REFERENCE / "results/summary.json").read_text())
        if digest(ref_path) != ref_summary["artifact_sha256"][ref_path.name] or ref["hashes"] != hashes():
            raise ValueError("reference checkpoint or sources changed")
        torch.manual_seed(seed)
        start = Model(config())
        if initial_state_digest(start) != fit_record["initial_state_sha256"] or spectrum(start) != ref["initial"]:
            raise ValueError("initial state mismatch")
        if np.argmin(fit_record["validation_trace"]) + 1 != fit_record["selected_epoch"]:
            raise ValueError("intervention checkpoint selection mismatch")
        reference_pred, reference_metrics = evaluate_checkpoint(ref_path, batch, test)
        intervention_pred, intervention_metrics = evaluate_checkpoint(new_path, batch, test)
        if reference_metrics["frequency"] != ref["trained"]["frequency"] or reference_metrics["decay"] != ref["trained"]["decay"]:
            raise ValueError("reference checkpoint spectrum differs from earlier record")
        archive = output / f"seed_{seed}_holdout.npz"
        # Save both prediction arrays for auditing; then strictly reload both checkpoints again.
        np.savez_compressed(archive, reference=reference_pred, intervention=intervention_pred)
        with np.load(archive, allow_pickle=False) as save:
            for label, path, metrics in [("reference", ref_path, reference_metrics), ("intervention", new_path, intervention_metrics)]:
                replay, report = evaluate_checkpoint(path, batch, test)
                if not np.array_equal(replay, save[label]) or report != metrics:
                    raise ValueError("reloaded prediction mismatch")
        records.append({"seed": seed, "initial": spectrum(start),
                        "reference": reference_metrics, "intervention": intervention_metrics,
                        "reference_selected_epoch": ref["selected_epoch"],
                        "reference_optimizer_updates": ref["stopped_epoch"] * (P["split_sizes"]["train"] // P["batch_size"]),
                        "intervention_selected_epoch": fit_record["selected_epoch"],
                        "intervention_reduction_epoch": fit_record["reduction_epoch"],
                        "intervention_stopped_epoch": fit_record["stopped_epoch"],
                        "intervention_optimizer_updates": fit_record["optimizer_updates"],
                        "intervention_cpu_seconds": fit_record["training_cpu_seconds"],
                        "intervention_wall_seconds": fit_record["training_wall_seconds"]})
        file_hashes[archive.name] = digest(archive)
        file_hashes[new_path.name] = digest(new_path)
        file_hashes[f"reference/{ref_path.name}"] = digest(ref_path)
    summary = {"fresh_holdout_seed": PLAN["fresh_paired_holdout_seed"], "n_test": len(test["x"]),
               "tolerance_cycles_per_unit": PLAN["absolute_frequency_tolerance_cycles_per_unit"],
               "records": records, "source_hashes": snapshot(), "artifact_hashes": file_hashes}
    for method in ["reference", "intervention"]:
        summary[method] = {k: stats([r[method][k] for r in records])
                           for k in ["frequency_mae", "decay_mae", "absolute_frequency_errors"]}
        summary[method]["clean_gap_mse"] = stats([r[method]["holdout"]["clean_channel_mse"] for r in records])
        summary[method]["all_three_within_tolerance_count"] = sum(r[method]["all_three_within_tolerance"] for r in records)
    for k in ["frequency_mae","decay_mae","clean_gap_mse"]:
        def value(r, method):
            return r[method]["holdout"]["clean_channel_mse"] if k == "clean_gap_mse" else r[method][k]
        deltas = [value(r, "intervention") - value(r, "reference") for r in records]
        summary[f"paired_delta_{k}"] = dict(stats(deltas), improved_count=sum(d < 0 for d in deltas))
    summary["intervention_total_cpu_seconds"] = sum(r["intervention_cpu_seconds"] for r in records)
    summary["intervention_sum_worker_wall_seconds"] = sum(r["intervention_wall_seconds"] for r in records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in ["records","source_hashes","artifact_hashes"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "evaluate"])
    parser.add_argument("--seed", type=int, choices=PLAN["seeds"])
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verify_protocol()
    if args.action == "fit":
        if args.seed is None:
            parser.error("--seed is required for fit")
        fit_seed(args.seed, args.output)
    else:
        evaluate(args.output)
