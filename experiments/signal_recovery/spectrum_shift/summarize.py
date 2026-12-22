"""Verify every selected checkpoint on its own clean test split and summarize paired fits."""
import json
from pathlib import Path

import numpy as np
import torch

from experiment import (HERE, PLAN, Model, check_controls, config, digest, estimate,
                        extract, matched, sources, split, triplets)


def stopping_trace(trace):
    data = trace["validation_trace"]
    if not np.all(np.isfinite(data)):
        raise ValueError("Nonfinite validation MSE")
    anchor, rate, patience, budget_step = np.inf, 0.003, 0, None
    for epoch, value in enumerate(data, 1):
        assert trace["epoch_learning_rate"][epoch - 1] == rate
        if value <= 0.99 * anchor:
            anchor, patience = value, 0
        else:
            patience += 1
        if patience == 8:
            if budget_step is None:
                budget_step, rate, patience = epoch, rate / 2, 0
            else:
                assert epoch == len(data) and trace["event"][epoch-1] == "stop"
        assert trace["meaningful_anchor"][epoch-1] == anchor
        assert trace["wait_after_check"][epoch-1] == patience
    assert trace["reduction_epoch"] == budget_step
    assert trace["stopped_epoch"] == len(data) and patience == 8
    assert trace["selected_epoch"] == np.argmin(data) + 1


def check_run(corpus, seed, freqs, data, batch):
    prefix = HERE / "results" / corpus / f"seed_{seed}"
    record = json.loads(prefix.with_suffix(".json").read_text())
    assert record["hashes"] == sources() and record["checkpoint_sha256"] == digest(prefix.with_suffix(".pt"))
    assert record["seed"] == seed and record["corpus"] == corpus
    assert record["truth"] == freqs.tolist() and record["split_seeds"] == PLAN["split_seeds"][corpus]
    stopping_trace(record["validation"])
    torch.manual_seed(seed)
    replica = Model(config()).cpu().eval()
    assert matched(replica, freqs) == record["initial"]
    replica.load_state_dict(torch.load(prefix.with_suffix(".pt"), weights_only=True, map_location="cpu"), strict=True)
    assert matched(replica, freqs) == record["trained"]
    with torch.no_grad():
        pred, linear, *_ = estimate(replica, batch)
        assert check_controls(replica, batch, pred) == record["sensitivity_to_context_permutation"]
        for key, tensor in [("clean_gap_mse", pred), ("linear_gap_mse", linear)]:
            assert float((tensor.double() - data["clean"].double()).square().mean()) == record[key]
    return record


def stats(values):
    array = np.asarray(values)
    return dict(mean=array.mean(axis=0).tolist(), sample_sd=array.std(axis=0, ddof=1).tolist())


def summarize():
    by_corpus, seeds = {}, PLAN["training_seeds"]
    for corpus, truth in triplets().items():
        test = split(truth, PLAN["split_seeds"][corpus], "test")
        batch = extract(test)
        records = [check_run(corpus, seed, truth, test, batch) for seed in seeds]
        by_corpus[corpus] = records
    result = {"tolerance_cycles_per_unit": PLAN["frequency_tolerance"],
              "training_seeds": seeds, "corpora": {}, "paired_fits": []}
    for corpus, records in by_corpus.items():
        linear = [r["linear_gap_mse"] for r in records]
        assert len(set(linear)) == 1
        result["corpora"][corpus] = {
            "true_frequencies": records[0]["truth"],
            "initial_frequency_mae": stats([r["initial"]["frequency_mae"] for r in records]),
            "trained_frequency_mae": stats([r["trained"]["frequency_mae"] for r in records]),
            "trained_per_mode_absolute_errors": stats([r["trained"]["frequency_absolute_error"] for r in records]),
            "initial_all_three_within_tolerance": sum(r["initial"]["all_within_tolerance"] for r in records),
            "trained_all_three_within_tolerance": sum(r["trained"]["all_within_tolerance"] for r in records),
            "trained_total_modes_within_tolerance": sum(sum(e <= PLAN["frequency_tolerance"] for e in
                                                            r["trained"]["frequency_absolute_error"]) for r in records),
            "clean_gap_mse": stats([r["clean_gap_mse"] for r in records]),
            "linear_gap_mse": linear[0],
            "individual": [
                {"seed": r["seed"], "frequencies": r["trained"]["frequency"],
                 "per_mode_absolute_error": r["trained"]["frequency_absolute_error"],
                 "per_mode_decay_error": r["trained"]["decay_absolute_error"],
                 "all_within_tolerance": r["trained"]["all_within_tolerance"],
                 "trained_frequency_mae": r["trained"]["frequency_mae"],
                 "initial_frequency_mae": r["initial"]["frequency_mae"], "clean_gap_mse": r["clean_gap_mse"],
                 "reduction_epoch": r["validation"]["reduction_epoch"],
                 "selected_epoch": r["validation"]["selected_epoch"],
                 "stopped_epoch": r["validation"]["stopped_epoch"]}
                for r in records
            ]}
    for a,b in zip(by_corpus["A"], by_corpus["B"], strict=True):
        assert a["seed"] == b["seed"]
        assert a["initial"]["frequency"] == b["initial"]["frequency"]
        assert a["initial_state_sha256"] == b["initial_state_sha256"]
        true_change = np.asarray(b["truth"]) - a["truth"]
        learn_change = np.asarray(b["trained"]["frequency"]) - a["trained"]["frequency"]
        result["paired_fits"].append({"seed": a["seed"], "true_change_B_minus_A": true_change.tolist(),
            "est_change_B_minus_A": learn_change.tolist(),
            "number_with_correct_direction": int((np.sign(true_change)==np.sign(learn_change)).sum()),
            "shift_mae": float(abs(learn_change-true_change).mean())})
    result["hashes"] = sources()
    result["checkpoints_verified"] = sum(len(v) for v in by_corpus.values())
    output = HERE/"results"/"summary.json"
    output.with_suffix(".tmp").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    output.with_suffix(".tmp").replace(output)
    print(json.dumps({k: {m:n for m,n in v.items() if m != "individual"} for k,v in result["corpora"].items()},indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    summarize()
