"""Fit tied current DTAMI-C forward/reverse passes across an interior block."""
import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from run import Model, Loss, P, score, source_hashes, spectrum, split

CONTROL = json.loads((HERE / "protocol.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    return dict(source_hashes(), two_sided_protocol=digest(HERE / "protocol.json"),
                two_sided_driver=digest(HERE / "fit.py"))


def config():
    return SimpleNamespace(enc_in=3, d_model=P["width"], dtami_c_beta=P["beta"],
                           task_name="short_term_forecast", pred_len=P["point_counts"][1],
                           pred_len_max_irr=None)


def extract(data):
    nleft, ngap, nright = P["point_counts"]
    start = nleft + ngap
    times, noisy = data["t_all"], data["noisy_all"]
    if times.shape[1] != start + nright or not torch.all(times[:, 1:] > times[:, :-1]):
        raise ValueError("contexts and interior queries must have strictly ordered, disjoint times")
    if not torch.equal(data["y_mark"], times[:, nleft:start]):
        raise ValueError("inconsistent time alignment")
    return {"left": noisy[:, :nleft], "lt": times[:, :nleft],
            "right": noisy[:, start:], "rt": times[:, start:],
            "qt": data["y_mark"], "y": data["y"]}


def estimate(model, batch, *, context_query_values=None, mask=None, training=False):
    """Neither directional model sees a value from the missing window."""
    left, right = batch["left"], batch["right"]
    lt, rt, qt = batch["lt"], batch["rt"], batch["qt"]
    dummy = torch.zeros_like(batch["y"]) if context_query_values is None else context_query_values
    # Query labels never enter either directional encoder. The supervised loss is external.
    stage = "train" if training else "test"
    fwd = model(x=left, x_mark=lt, y=dummy, y_mark=qt, y_mask=mask, exp_stage=stage)
    # No extra parameterization is introduced for decreasing physical time.
    reverse = model(x=right.flip([1]), x_mark=-rt.flip([1]),
                    y=dummy.flip([1]), y_mark=-qt.flip([1]),
                    y_mask=None if mask is None else mask.flip([1]), exp_stage="test")
    lpred, rpred = fwd["pred"], reverse["pred"].flip([1])
    weight = (rt[:, :1] - qt) / (rt[:, :1] - lt[:, -1:])
    if not torch.all((weight > 0) & (weight < 1)):
        raise ValueError("every query must lie strictly inside two supplied endpoints")
    pred = weight * lpred + (1 - weight) * rpred
    linear = weight * left[:, -1:] + (1 - weight) * right[:, :1]
    return pred, linear, lpred, rpred, fwd.get("regularization")


def check_controls(model, batch, prediction):
    decoy = torch.ones_like(batch["y"]) * 173.0
    gate = torch.zeros_like(batch["y"])
    different = estimate(model, batch, context_query_values=decoy, mask=gate)[0]
    if not torch.equal(different, prediction):
        raise AssertionError("prediction depends on values or masks inside the withheld gap")
    changes = {}
    for key in ["left", "right"]:
        permuted = {**batch, key: batch[key].roll(1, dims=0)}
        perturbed = estimate(model, permuted)[0]
        changes[key] = float((perturbed - prediction).abs().mean())
        if changes[key] < 1e-10:
            raise AssertionError(f"interpolator ignores {key} context")
    return changes


def train(seed, output):
    if digest(BASE / "protocol.json") != CONTROL["base_protocol_sha256"]:
        raise ValueError("the common generator configuration changed")
    if digest(BASE / "run.py") != CONTROL["base_driver_sha256"]:
        raise ValueError("the common data generator changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    train_batch, validation = extract(split("train")), extract(split("validation"))
    model = Model(config()).cpu()
    initial = spectrum(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=P["adam_lr"])
    loss_fn = Loss(config())
    shuffler = torch.Generator().manual_seed(seed + 50000)
    best, best_epoch, saved = math.inf, 0, None
    trace = []
    for epoch in range(1, P["max_epochs"] + 1):
        model.train()
        order = torch.randperm(train_batch["left"].shape[0], generator=shuffler)
        for indices in order.split(P["batch_size"]):
            batch = {key: value[indices] for key, value in train_batch.items()}
            optimizer.zero_grad(set_to_none=True)
            pred, _, _, _, penalty = estimate(model, batch, training=True)
            loss = loss_fn(pred=pred, true=batch["y"], regularization=penalty)["loss"]
            if not torch.isfinite(loss):
                raise ArithmeticError(f"nonfinite train loss for seed {seed}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            model.post_step()
        model.eval()
        with torch.no_grad():
            pred = estimate(model, validation)[0]
            value = float(loss_fn(pred=pred, true=validation["y"])["loss"])
        trace.append(value)
        if value < best:
            best, best_epoch, saved = value, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= P["patience"]:
            break
    if saved is None:
        raise ArithmeticError("no finite validation checkpoint")
    model.load_state_dict(saved, strict=True)
    test = split("test")
    batch = extract(test)
    with torch.no_grad():
        pred, linear, lpred, rpred, _ = estimate(model, batch)
        changes = check_controls(model, batch, pred)
        causal = Model(config()).cpu().eval()
        cpath = BASE / "results" / f"seed_{seed}.pt"
        causal.load_state_dict(torch.load(cpath, map_location="cpu", weights_only=True), strict=True)
        cpred = causal(x=batch["left"], x_mark=batch["lt"], y=torch.zeros_like(batch["y"]),
                       y_mark=batch["qt"], exp_stage="test")["pred"]
        with np.load(BASE / "results" / f"seed_{seed}_predictions.npz", allow_pickle=False) as archive:
            if not np.array_equal(cpred.numpy(), archive["pred"]):
                raise AssertionError("one-sided comparison differs from exact previously verified predictions")
    output.mkdir(parents=True, exist_ok=True)
    stem = f"seed_{seed}"
    torch.save(saved, output / f"{stem}.pt")
    np.savez_compressed(output / f"{stem}_predictions.npz", pred=pred.numpy())
    if seed == P["training_seeds"][0]:
        np.savez_compressed(output / "first_test_trajectory.npz", pred=pred[0].numpy(),
                            linear=linear[0].numpy(), causal=cpred[0].numpy(),
                            left=lpred[0].numpy(), right=rpred[0].numpy(),
                            **{k: v[0].numpy() for k, v in test.items()})
    result = {"seed": seed, "selected_epoch": best_epoch, "stopped_epoch": epoch,
              "validation_trace": trace, "initial": initial, "trained": spectrum(model),
              "two_sided": score(pred, test), "linear": score(linear, test), "causal": score(cpred, test),
              "context_permutation_mean_absolute_prediction_change": changes,
              "target_invariance_verified": True, "hashes": hashes(),
              "matched_causal_checkpoint_sha256": digest(cpath)}
    pending = output / f"{stem}.json.tmp"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(output / f"{stem}.json")
    print(f"Finished {seed}, selected {best_epoch}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, choices=P["training_seeds"], type=int)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    train(args.seed, args.output)
