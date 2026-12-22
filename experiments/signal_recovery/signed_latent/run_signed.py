"""Fresh signed latent-state interpolation fits on the original three-source mixture."""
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
BASE = HERE.parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE / "frequency_initialization"))
import run_initialization as parent
from models.DTAMI_C_Interpolation import Model

config = parent.config
PLAN = json.loads((HERE / "protocol.json").read_text())


def dataset(corpus, split):
    if corpus != "original":
        raise ValueError(f"Unknown corpus: {corpus}")
    with patch.dict(parent.P["split_seeds"], {"test": PLAN["test_seed"]}), patch.dict(
        parent.P["split_sizes"], {"test": PLAN["n_test"]}
    ):
        return parent.split(split)


def sources():
    files = [Path(__file__), HERE / "protocol.json", ROOT / "models/DTAMI_C_Interpolation.py",
             ROOT / "models/DTAMI_C.py", ROOT / "loss_fns/MSE.py", BASE / "run.py",
             BASE / "protocol.json", BASE / "two_sided/fit.py", Path(parent.engine.__file__),
             Path(parent.__file__), Path(parent.blind.__file__), parent.CENTER_PATH,
             parent.HERE / "protocol.json"]
    if (parent.digest(parent.CENTER_PATH) != parent.PLAN["center_sha256"] or
            parent.digest(Path(parent.engine.__file__)) != parent.PLAN["engine_sha256"]):
        raise ValueError("Peak estimates or validation engine differ from the matched protocol")
    return {str(path.relative_to(ROOT)): parent.digest(path) for path in files}


def batch_digest(batch):
    result = hashlib.sha256()
    for key, tensor in sorted(batch.items()):
        result.update(key.encode())
        result.update(tensor.contiguous().numpy().tobytes())
    return result.hexdigest()


def initialize(cfg, seed):
    with patch.object(parent, "NATIVE", Model):
        model, state = parent.informed(cfg, seed)
    reference = parent.HERE / "results" / f"seed_{seed}_fit.json"
    archived = json.loads(reference.read_text())["initialization"]
    if state != archived:
        raise ValueError(f"Starting tensors differ from the matched seed {seed}")
    return model, state


def predict(model, batch, training=False):
    output = model.interpolate(batch["left"], batch["lt"], batch["right"], batch["rt"], batch["qt"],
                               exp_stage="train" if training else "test")
    return output["pred"], None, None, None, output.get("regularization")


def fit(seed, output):
    provenance = sources()
    train = parent.extract(dataset("original", "train"))
    val = parent.extract(dataset("original", "validation"))
    captured = []

    def factory(cfg):
        model, initial = initialize(cfg, seed)
        captured.append(initial)
        return model

    with patch.object(parent.engine, "Model", factory):
        model, trace = parent.engine.fit_model(seed, train, val, config(), predict=predict,
                                               batch_size=parent.P["batch_size"], learning_rate=parent.P["adam_lr"])
    parent.blind.check_stopping(trace)
    if len(captured) != 1 or trace["selected_epoch"] != 1 + np.argmin(trace["validation_trace"]):
        raise ValueError("Invalid model construction or checkpoint selection")
    path = output / f"seed_{seed}.pt"
    temp = path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), temp)
    temp.replace(path)
    parent.write(output / f"seed_{seed}_fit.json", dict(
        seed=seed, sources=provenance, trace=trace, initialization=captured[0],
        train_batch_sha256=batch_digest(train), validation_batch_sha256=batch_digest(val),
        checkpoint_sha256=parent.digest(path), torch=str(torch.__version__), numpy=np.__version__, device="cpu"))
    print(f"Seed {seed} selected epoch {trace['selected_epoch']} and stopped at {trace['stopped_epoch']}", flush=True)


def native_spectrum(model):
    return (model.theta.detach().double().abs().numpy() / (2 * math.pi),
            -model.log_radius.detach().double().numpy())


def spectral_rows(initial, final):
    initial_f, initial_d = initial
    final_f, final_d = final
    true_f = np.asarray(parent.P["frequencies"])
    true_d = np.asarray(parent.P["decay_rates"])
    initial_order = np.argsort(initial_f, kind="stable")
    final_order = np.argsort(final_f, kind="stable")
    rows = []
    for mode, rank in enumerate(np.argsort(final_order)):
        rows.append(dict(native_mode=mode, target_rank=int(rank), true_frequency=float(true_f[rank]),
                         true_decay=float(true_d[rank]), initial_frequency=float(initial_f[mode]),
                         initial_decay=float(initial_d[mode]), fitted_frequency=float(final_f[mode]),
                         fitted_decay=float(final_d[mode])))
    metrics = {}
    for stage, freq, decay, order in [("initial", initial_f, initial_d, initial_order),
                                      ("fitted", final_f, final_d, final_order)]:
        f_err = np.abs(freq[order] - true_f)
        metrics[stage] = dict(frequency_mae=float(f_err.mean()), decay_mae=float(np.abs(decay[order] - true_d).mean()),
                              all_three_frequencies=bool(np.all(f_err <= PLAN["frequency_tolerance"])),
                              decaying_modes=int(np.sum(decay > 0)), native_ids_in_frequency_order=order.tolist())
    return rows, metrics


def stats(values):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)))


def evaluate(output):
    provenance = sources()
    verified = []
    for seed in PLAN["seeds"]:
        fit_info = json.loads((output / f"seed_{seed}_fit.json").read_text())
        parent.blind.check_stopping(fit_info["trace"])
        if (fit_info["seed"] != seed or fit_info["sources"] != provenance or
                fit_info["checkpoint_sha256"] != parent.digest(output / f"seed_{seed}.pt")):
            raise ValueError(f"Training provenance mismatch for seed {seed}")
        verified.append(fit_info)
    val = parent.extract(dataset("original", "validation"))
    test = dataset("original", "test")
    batch = parent.extract(test)
    weight = (batch["rt"][:, :1] - batch["qt"]) / (batch["rt"][:, :1] - batch["lt"][:, -1:])
    linear = weight * batch["left"][:, -1:] + (1 - weight) * batch["right"][:, :1]
    truth = test["clean"].double()
    linear_mse = (linear.double() - truth).square().mean().item()
    past_folder = parent.HERE / "past_only/results"
    past_reference = json.loads((past_folder / "summary.json").read_text())
    if (past_reference["holdout_seed"], past_reference["test_trajectories"]) != (PLAN["test_seed"], PLAN["n_test"]):
        raise ValueError("Past-only evaluation cohort differs")
    controls = {r["seed"]: r for r in past_reference["records"]}
    rows = []
    for fit_info in verified:
        seed = fit_info["seed"]
        torch.manual_seed(seed)
        model, init = initialize(config(), seed)
        if init != fit_info["initialization"] or batch_digest(val) != fit_info["validation_batch_sha256"]:
            raise ValueError("Initialization or validation cohort could not be replayed")
        initial = native_spectrum(model)
        state = torch.load(output / f"seed_{seed}.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.eval()
        modes, spectra = spectral_rows(initial, native_spectrum(model))
        with torch.no_grad():
            validation_mse = float((predict(model, val)[0] - val["y"]).square().mean())
            if not np.isclose(validation_mse, min(fit_info["trace"]["validation_trace"]), rtol=1e-6, atol=1e-9):
                raise ValueError("Selected weights do not reproduce the validation minimum")
            pred = predict(model, batch)[0]
            direct = model.interpolate(batch["left"], batch["lt"], batch["right"], batch["rt"], batch["qt"],
                                       return_states=True)
            midpoint = (direct["left_state"] + direct["right_state"]) * 0.5
            torch.testing.assert_close(direct["state"], midpoint, rtol=0, atol=0)
            torch.testing.assert_close(pred, model.output_projection(midpoint), rtol=0, atol=0)
            torch.testing.assert_close(pred, predict(model, {**batch, "y": torch.full_like(batch["y"], -12345)})[0],
                                       rtol=0, atol=0)
            swaps = {}
            for side in ["left", "right"]:
                different = predict(model, {**batch, side: batch[side].roll(1, dims=0)})[0]
                swaps[side] = (different - pred).abs().mean().item()
            if min(swaps.values()) <= 1e-10:
                raise ValueError("A context perturbation had no effect")
        clean_mse = (pred.double() - truth).square().mean().item()
        noisy_mse = (pred.double() - batch["y"].double()).square().mean().item()
        past_file = past_folder / f"seed_{seed}_holdout.npz"
        if parent.digest(past_file) != controls[seed]["holdout_archive_sha256"]:
            raise ValueError("Past-only predictions differ from the matched control")
        with np.load(past_file, allow_pickle=False) as archive:
            past_mse = float(np.mean((archive["past_only_pred"].astype(np.float64) - truth.numpy())**2))
        if not np.isclose(past_mse, controls[seed]["clean_channel_mse"], rtol=1e-12):
            raise ValueError("Past-only scores do not replay on the test cohort")
        archive = output / f"seed_{seed}_holdout.npz"
        np.savez_compressed(archive, pred=pred.numpy(), clean=test["clean"].numpy(), query_t=batch["qt"][..., 0].numpy())
        with np.load(archive, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["pred"], pred.numpy())
        row = dict(seed=seed, corpus="original", modes=modes, spectra=spectra, validation_mse=validation_mse,
                   selected_epoch=fit_info["trace"]["selected_epoch"], stopped_epoch=fit_info["trace"]["stopped_epoch"],
                   clean_gap_mse=clean_mse, noisy_gap_mse=noisy_mse, past_only_clean_gap_mse=past_mse,
                   linear_clean_gap_mse=linear_mse, context_permutation_mae=swaps,
                   heldout_label_independence_verified=True, latent_mean_and_single_readout_verified=True,
                   holdout_sha256=parent.digest(archive), checkpoint_sha256=fit_info["checkpoint_sha256"])
        parent.write(output / f"seed_{seed}.json", row)
        rows.append(row)
    summary = dict(corpus="original", seeds=PLAN["seeds"], test_seed=PLAN["test_seed"], n_test=PLAN["n_test"],
                   n_train=parent.P["split_sizes"]["train"], n_validation=parent.P["split_sizes"]["validation"],
                   frequency_tolerance=PLAN["frequency_tolerance"], frequency_truth=parent.P["frequencies"],
                   decay_truth=parent.P["decay_rates"], sources=provenance, test_batch_sha256=batch_digest(batch),
                   records=rows, linear_clean_gap_mse=linear_mse,
                   clean_mse=stats([r["clean_gap_mse"] for r in rows]),
                   noisy_mse=stats([r["noisy_gap_mse"] for r in rows]),
                   past_only_clean_mse=stats([r["past_only_clean_gap_mse"] for r in rows]),
                   seeds_better_than_past_only=sum(r["clean_gap_mse"] < r["past_only_clean_gap_mse"] for r in rows))
    for stage in ["initial", "fitted"]:
        values = [r["spectra"][stage] for r in rows]
        summary[stage] = dict(frequency_mae=stats([v["frequency_mae"] for v in values]),
                              decay_mae=stats([v["decay_mae"] for v in values]),
                              all_frequencies_recovered=sum(v["all_three_frequencies"] for v in values),
                              decaying_modes=sum(v["decaying_modes"] for v in values))
    parent.write(output.parent / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ["sources", "records"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "evaluate"])
    parser.add_argument("--seed", type=int, choices=PLAN["seeds"])
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = args.output / "original"
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "fit":
        if args.seed is None:
            parser.error("fit requires --seed")
        fit(args.seed, output)
    else:
        evaluate(output)
